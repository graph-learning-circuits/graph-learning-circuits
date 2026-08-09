from __future__ import annotations

from types import SimpleNamespace

from mi.importance.pg_explainer import study


def _split_fixture():
    case_ids = tuple(str(100 + index) for index in range(50))
    group_by_case = {
        case_id: f"group_{index if index < 31 else index - 31}"
        for index, case_id in enumerate(case_ids)
    }
    fold_by_group = {
        f"group_{group_index}": group_index % 5
        for group_index in range(31)
    }
    folds = []
    for fold_index in range(5):
        val_case_ids = tuple(
            case_id
            for case_id in case_ids
            if fold_by_group[group_by_case[case_id]] == fold_index
        )
        train_case_ids = tuple(
            case_id for case_id in case_ids if case_id not in val_case_ids
        )
        folds.append(
            SimpleNamespace(
                fold_index=fold_index,
                val_case_ids=val_case_ids,
                to_dict=lambda fold_index=fold_index, val_case_ids=val_case_ids, train_case_ids=train_case_ids: {
                    "fold_index": fold_index,
                    "train_case_ids": list(train_case_ids),
                    "val_case_ids": list(val_case_ids),
                },
            )
        )
    return case_ids, SimpleNamespace(
        trainval_case_ids=case_ids,
        n_folds=5,
        case_to_leakage_group=group_by_case,
        folds=tuple(folds),
    )


def test_plan_is_exact_18_by_50_with_five_grouped_folds(monkeypatch, tmp_path):
    case_ids, split = _split_fixture()
    monkeypatch.setattr(
        "scripts.line_graph.interpbench_case_selection."
        "default_staged_maintained_case_bank_and_structural_split",
        lambda **kwargs: ([*case_ids, "sealed_test_case"], split),
    )
    monkeypatch.setattr(
        study,
        "list_feature_bank_manifests",
        lambda layout, benchmark: [
            SimpleNamespace(
                case_id=case_id,
                graph=SimpleNamespace(num_edges=10 + index),
            )
            for index, case_id in enumerate(case_ids)
        ],
    )

    plan = study.build_hpo_plan(
        feature_bank_root=tmp_path,
        source_commit="a" * 40,
    )

    assert len(plan["case_ids"]) == 50
    assert len(set(plan["case_to_leakage_group"].values())) == 31
    assert len(plan["grid"]) == 18
    assert len(plan["folds"]) == 5
    assert plan["reference_edge_count"] == 34.5
    assert plan["num_fits"] == 900
    assert len(
        study.hpo_tasks(plan, output_dir=tmp_path, include_completed=True)
    ) == 900
    plan_path = study.write_hpo_plan(tmp_path / "plan.json", plan)
    loaded_plan = study.load_hpo_plan(plan_path)
    assert study.grid_point_from_plan(loaded_plan, 0).config_index == 0


def test_paper_16_has_five_replicates_per_case(tmp_path):
    tasks = study.paper_16_tasks(
        selected_config_index=7,
        output_dir=tmp_path,
        include_completed=True,
    )
    assert len(tasks) == 80
    assert {seed for _, _, seed in tasks} == {0, 1, 2, 3, 4}
    assert {config for _, config, _ in tasks} == {7}


def test_aggregate_selects_from_training_folds_then_all_groups(monkeypatch, tmp_path):
    case_ids, split = _split_fixture()
    plan = {
        "source_commit": "a" * 40,
        "reference_edge_count": 10.0,
        "case_ids": list(case_ids),
        "case_to_leakage_group": split.case_to_leakage_group,
        "fold_by_case": {
            case_id: next(
                fold.fold_index
                for fold in split.folds
                if case_id in fold.val_case_ids
            )
            for case_id in case_ids
        },
        "grid": [
            {
                "config_index": point.config_index,
                "reference_edge_count": point.reference_edge_count,
                "source_size_coefficient": point.source_size_coefficient,
                "config": {
                    "density_coefficient": point.config.density_coefficient,
                    "entropy_coefficient": point.config.entropy_coefficient,
                    "epochs": point.config.epochs,
                    "learning_rate": point.config.learning_rate,
                    "temperature": list(point.config.temperature),
                    "sampling_bias": point.config.sampling_bias,
                },
            }
            for point in study.build_pgexplainer_grid(10.0)
        ],
    }

    def fake_result(path):
        name = path.stem
        config_index = int(name.split("_")[1])
        case_id = path.parent.name.removeprefix("case_")
        return {
            "case_id": case_id,
            "config_index": config_index,
            "training_seed": 0,
            "source_commit": "a" * 40,
            "development_auroc": 0.9 if config_index == 3 else 0.5,
            "mean_density": 0.2,
        }

    monkeypatch.setattr(study, "load_pg_fit_result", fake_result)
    selection = study.aggregate_hpo_results(plan=plan, output_dir=tmp_path)
    assert selection["selected_config_index"] == 3
    assert len(selection["folds"]) == 5
