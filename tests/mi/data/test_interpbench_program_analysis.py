from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

import mi.data.interpbench_program_analysis as program_analysis
from mi.data.exact_circuit_classes import CircuitCase, build_exact_circuit_classes
from mi.data.interpbench import (
    canonical_interpbench_case_ids_by_source,
    load_additional_tracrbench_program_source,
)
from mi.data.interpbench_behavior_distance import (
    BEHAVIOR_DISTANCE_FAMILY_WISE_ALPHA,
    BEHAVIOR_DISTANCE_SAMPLE_SIZE,
    BEHAVIOR_DISTANCE_STABILITY_PREFIX_SIZE,
    BehaviorCaseVector,
    BehaviorDistanceReport,
    BehaviorPairDistance,
    SemanticNormalization,
)
from mi.data.interpbench_program_analysis import (
    ProgramCaseAnalysis,
    analyze_interpbench_case,
    build_leakage_group_ids,
    build_structural_program_split_manifest,
    load_program_source_bundle,
    load_structural_program_split_record,
    load_structural_split_spec,
    retained_case_ids,
    validate_structural_program_split_record,
)
from scripts.inspect_structural_split import write_split_record


def _case_sort_key(case_id: str) -> tuple[int, int | str]:
    return (0, int(case_id)) if case_id.isdigit() else (1, case_id)


def _all_case_ids() -> tuple[str, ...]:
    original_case_ids, additional_case_ids = canonical_interpbench_case_ids_by_source()
    return tuple((*original_case_ids, *additional_case_ids))


def _analysis(case_id: str) -> ProgramCaseAnalysis:
    original_case_ids, _ = canonical_interpbench_case_ids_by_source()
    skeleton_hash = (
        "shared-development-skeleton" if case_id in {"39", "40"} else f"s-{case_id}"
    )
    return ProgramCaseAnalysis(
        case_id=case_id,
        source="original" if case_id in original_case_ids else "new",
        template_hash=f"t-{case_id}",
        template_key=f"template-{case_id}",
        skeleton_hash=skeleton_hash,
        skeleton_key=f"skeleton-{skeleton_hash}",
        primitive_tags=("MAP(identity)",),
        support_hash="",
        support_key="",
        helper_hashes=(),
        helper_names=(),
        main_function_name="make_program",
        root_path=f"case_{case_id}.py",
        root_operator="Map",
        is_map_only=True,
    )


def _circuit_cases(case_ids: tuple[str, ...] | None = None) -> list[CircuitCase]:
    original_case_ids, _ = canonical_interpbench_case_ids_by_source()
    result: list[CircuitCase] = []
    for case_id in _all_case_ids() if case_ids is None else case_ids:
        source_node = f"case_{case_id}.hook_source"
        target_node = f"case_{case_id}.hook_target"
        result.append(
            CircuitCase(
                case_id=case_id,
                source="original" if case_id in original_case_ids else "new",
                program_name=f"case_{case_id}",
                edges=((source_node, target_node),),
                nodes=(source_node, target_node),
            )
        )
    return result


def _pair_id(left_case_id: str, right_case_id: str) -> str:
    left, right = sorted((left_case_id, right_case_id), key=_case_sort_key)
    return f"{left}|{right}"


def _pair_record(
    left_case_id: str,
    right_case_id: str,
    *,
    sample_count: int,
    method: str,
    empirical_pair_count: int,
) -> BehaviorPairDistance:
    if method == "certified_zero":
        return BehaviorPairDistance(
            left_case_id=left_case_id,
            right_case_id=right_case_id,
            method="certified_zero",
            distance=0.0,
            similarity=1.0,
            certified_zero=True,
            sample_count=0,
            observed_mean_loss=0.0,
            observed_disagreement_count=0,
            observed_disagreement_rate=0.0,
            family_wise_alpha=None,
            empirical_pair_count=empirical_pair_count,
            hoeffding_one_sided_width=0.0,
            mean_loss_lower_one_sided=0.0,
            mean_loss_upper_one_sided=0.0,
            zero_observation_upper=0.0,
        )
    if method == "exact_cross_stratum":
        return BehaviorPairDistance(
            left_case_id=left_case_id,
            right_case_id=right_case_id,
            method="exact_cross_stratum",
            distance=1.0,
            similarity=0.0,
            certified_zero=False,
            sample_count=0,
            observed_mean_loss=None,
            observed_disagreement_count=None,
            observed_disagreement_rate=None,
            family_wise_alpha=None,
            empirical_pair_count=empirical_pair_count,
            hoeffding_one_sided_width=None,
            mean_loss_lower_one_sided=1.0,
            mean_loss_upper_one_sided=1.0,
            zero_observation_upper=None,
        )
    assert method == "empirical"
    width = math.sqrt(
        math.log(empirical_pair_count / BEHAVIOR_DISTANCE_FAMILY_WISE_ALPHA)
        / (2.0 * sample_count)
    )
    observed_mean_loss = 0.5
    floor = 1.0 / (sample_count + 1.0)
    return BehaviorPairDistance(
        left_case_id=left_case_id,
        right_case_id=right_case_id,
        method="empirical",
        distance=floor + (1.0 - floor) * observed_mean_loss,
        similarity=1.0 - (floor + (1.0 - floor) * observed_mean_loss),
        certified_zero=False,
        sample_count=sample_count,
        observed_mean_loss=observed_mean_loss,
        observed_disagreement_count=sample_count // 2,
        observed_disagreement_rate=0.5,
        family_wise_alpha=BEHAVIOR_DISTANCE_FAMILY_WISE_ALPHA,
        empirical_pair_count=empirical_pair_count,
        hoeffding_one_sided_width=width,
        mean_loss_lower_one_sided=max(0.0, observed_mean_loss - width),
        mean_loss_upper_one_sided=min(1.0, observed_mean_loss + width),
        zero_observation_upper=None,
    )


def _behavior_report(case_ids: tuple[str, ...] | None = None) -> BehaviorDistanceReport:
    case_ids = _all_case_ids() if case_ids is None else case_ids
    empirical_pair_count = (len(case_ids) - 2) * (len(case_ids) - 3) // 2
    unknown = SemanticNormalization(
        status="UNKNOWN",
        signature=None,
        alphabet_parametric=False,
        proof_trace=(),
        unsupported_nodes=("synthetic",),
    )
    proven_identity = SemanticNormalization(
        status="PROVEN",
        signature="tokens",
        alphabet_parametric=True,
        proof_trace=("synthetic identity proof",),
    )
    vectors = {
        case_id: BehaviorCaseVector(
            case_id=case_id,
            stratum=(
                "alphabet_parametric:causal=true"
                if case_id in {"4", "24"}
                else "numeric:causal=true"
            ),
            normalization=proven_identity if case_id in {"4", "24"} else unknown,
            certified_zero_signature=(
                "tokens|raw_lengths=3:9|causal=true" if case_id in {"4", "24"} else None
            ),
            declared_vocab_size=10,
            declared_vocab_types=(
                ("builtins.str",) if case_id == "24" else ("builtins.int",)
            ),
            raw_min_length=3,
            raw_max_length=9,
            causal=True,
            sample_count=BEHAVIOR_DISTANCE_SAMPLE_SIZE,
            sample_bank_sha256=("2" * 64 if case_id in {"4", "24"} else "1" * 64),
            vector_sha256=(f"{int(case_id):064x}"[-64:]),
            out_of_domain_count=0,
            evaluation_error_count=0,
            tags=np.zeros((1, 1), dtype=np.uint8),
            values=np.zeros((1, 1), dtype=np.float64),
        )
        for case_id in case_ids
    }
    pairs: dict[str, BehaviorPairDistance] = {}
    prefix_pairs: dict[str, BehaviorPairDistance] = {}
    for left_index, left_case_id in enumerate(case_ids):
        for right_case_id in case_ids[left_index + 1 :]:
            pair_id = _pair_id(left_case_id, right_case_id)
            certified_zero = {left_case_id, right_case_id} == {"4", "24"}
            cross_stratum = (left_case_id in {"4", "24"}) != (
                right_case_id in {"4", "24"}
            )
            method = (
                "certified_zero"
                if certified_zero
                else "exact_cross_stratum"
                if cross_stratum
                else "empirical"
            )
            pairs[pair_id] = _pair_record(
                left_case_id,
                right_case_id,
                sample_count=BEHAVIOR_DISTANCE_SAMPLE_SIZE,
                method=method,
                empirical_pair_count=empirical_pair_count,
            )
            prefix_pairs[pair_id] = _pair_record(
                left_case_id,
                right_case_id,
                sample_count=BEHAVIOR_DISTANCE_STABILITY_PREFIX_SIZE,
                method=method,
                empirical_pair_count=empirical_pair_count,
            )
    return BehaviorDistanceReport(
        version=1,
        seed=4065852539,
        sample_size=BEHAVIOR_DISTANCE_SAMPLE_SIZE,
        stability_prefix_size=BEHAVIOR_DISTANCE_STABILITY_PREFIX_SIZE,
        family_wise_alpha=BEHAVIOR_DISTANCE_FAMILY_WISE_ALPHA,
        empirical_pair_count=empirical_pair_count,
        stratum_sample_sha256={
            "alphabet_parametric:causal=true": "2" * 64,
            "numeric:causal=true": "1" * 64,
        },
        stratum_numeric_scale={
            "alphabet_parametric:causal=true": 1.0,
            "numeric:causal=true": 99.0,
        },
        cases=vectors,
        pairs=pairs,
        prefix_pairs=prefix_pairs,
    )


def _spec_dropped_case_ids() -> tuple[str, ...]:
    """Return the dropped case IDs in specification order."""
    return tuple(load_structural_split_spec()["dropped_case_ids"])


def _split_spec_with_dropped(
    dropped_case_ids: tuple[str, ...],
    *,
    reason: str = "released model below its SIIT accuracy threshold",
) -> dict:
    """Return the split specification with its dropped cases replaced."""
    spec = dict(load_structural_split_spec())
    spec["dropped_case_ids"] = list(dropped_case_ids)
    # The specification requires a reason exactly when a case is dropped.
    spec["dropped_case_reason"] = reason if dropped_case_ids else ""
    return spec


def _build_full_manifest(
    monkeypatch,
    *,
    dropped_case_ids: tuple[str, ...] | None = None,
):
    """Build the split from the specification, optionally with other dropped case IDs."""
    monkeypatch.setattr(
        program_analysis,
        "find_unlabeled_isomorphic_matches",
        lambda _exact_classes: [],
    )
    if dropped_case_ids is None:
        split_spec = load_structural_split_spec()
        dropped = _spec_dropped_case_ids()
    else:
        dropped = tuple(dropped_case_ids)
        split_spec = _split_spec_with_dropped(dropped)
        monkeypatch.setattr(
            program_analysis,
            "load_structural_split_spec",
            lambda split_name=None: split_spec,
        )
    case_ids = retained_case_ids(dropped)
    analyses = [_analysis(case_id) for case_id in case_ids]
    exact_classes = build_exact_circuit_classes(_circuit_cases(case_ids))
    return build_structural_program_split_manifest(
        analyses,
        exact_classes=exact_classes,
        split_spec=split_spec,
        behavior_distance_report=_behavior_report(case_ids),
    )


def test_published_source_analysis_uses_template_and_skeleton_relations() -> None:
    case_3 = analyze_interpbench_case("3")
    case_39 = analyze_interpbench_case("39")
    assert case_3.template_hash == case_39.template_hash
    assert case_3.skeleton_hash == case_39.skeleton_hash
    assert case_3.support_hash != case_39.support_hash


def test_additional_tracrbench_bundle_uses_corrected_program_source() -> None:
    case_138 = load_program_source_bundle("138")
    case_141 = load_program_source_bundle("141")
    assert "has_two" in load_additional_tracrbench_program_source("138")
    assert "if x == 1" in load_additional_tracrbench_program_source("141")
    assert case_138.source == case_141.source == "new"


def test_noncanonical_legacy_source_is_unreachable() -> None:
    with pytest.raises(FileNotFoundError, match="Unknown case"):
        load_program_source_bundle("1")


def test_hard_relations_form_one_transitive_leakage_component() -> None:
    analyses = [
        _analysis("2"),
        _analysis("3"),
        _analysis("4"),
        _analysis("7"),
        _analysis("8"),
    ]
    analyses[1] = ProgramCaseAnalysis(
        **{**analyses[1].__dict__, "template_hash": analyses[0].template_hash}
    )
    analyses[2] = ProgramCaseAnalysis(
        **{**analyses[2].__dict__, "skeleton_hash": analyses[1].skeleton_hash}
    )
    groups = build_leakage_group_ids(
        analyses,
        case_to_exact_circuit_class={
            "2": "2",
            "3": "3",
            "4": "4",
            "7": "4",
            "8": "8",
        },
        role_preserving_isomorphic_exact_class_pairs=(("4", "8"),),
        certified_behavior_pairs=(("3", "7"),),
    )
    assert len(set(groups.values())) == 1


def test_split_record_validator_rejects_stale_identity(monkeypatch) -> None:
    record = _build_full_manifest(monkeypatch).to_dict()
    record["diagnostics"]["n_cases"] += 1

    with pytest.raises(ValueError, match="split_identity_sha256 does not match"):
        validate_structural_program_split_record(record)


def test_complete_protocol_excludes_case_24_and_builds_stable_five_folds(
    monkeypatch,
) -> None:
    manifest = _build_full_manifest(monkeypatch)
    expected_test_case_ids = tuple(load_structural_split_spec()["held_out_case_ids"])
    assert manifest.test_case_ids == expected_test_case_ids
    assert "24" in manifest.excluded_case_ids
    assert manifest.case_to_leakage_group["4"] == manifest.case_to_leakage_group["24"]
    assert manifest.case_to_leakage_group["39"] == manifest.case_to_leakage_group["40"]
    assert len(manifest.folds) == 5
    validation_occurrences = {
        case_id: sum(case_id in fold.val_case_ids for fold in manifest.folds)
        for case_id in manifest.trainval_case_ids
    }
    assert set(validation_occurrences.values()) == {1}
    for fold in manifest.folds:
        assert set(fold.train_case_ids).isdisjoint(fold.val_case_ids)
        assert set(fold.train_group_ids).isdisjoint(fold.val_group_ids)
    stability = manifest.diagnostics["fold_assignment_stability"]
    assert stability["applicable"] is True
    assert stability["prefix_sample_count"] == BEHAVIOR_DISTANCE_STABILITY_PREFIX_SIZE
    assert stability["full_sample_count"] == BEHAVIOR_DISTANCE_SAMPLE_SIZE
    assert stability["ordered_group_membership_equal"] is True
    assert stability["ordered_fold_group_ids"] == [
        list(fold.val_group_ids) for fold in manifest.folds
    ]
    retained = retained_case_ids(_spec_dropped_case_ids())
    assert len(manifest.behavior_distance["cases"]) == len(retained)
    assert len(manifest.behavior_distance["pairs"]) == (
        len(retained) * (len(retained) - 1) // 2
    )


def test_complete_record_validator_round_trips(
    monkeypatch,
) -> None:
    manifest = _build_full_manifest(monkeypatch)
    record = manifest.to_dict()
    validated = validate_structural_program_split_record(record)
    assert validated.to_dict() == record


def test_split_record_loader_fails_closed_when_record_is_unavailable(
    tmp_path,
    monkeypatch,
) -> None:
    spec_path = program_analysis.structural_split_paths()[0]
    missing = tmp_path / "missing.json"
    monkeypatch.setattr(
        "mi.data.interpbench_program_analysis.structural_split_paths",
        lambda split_name=None: (spec_path, missing),
    )
    with pytest.raises(FileNotFoundError, match="No split record found"):
        load_structural_program_split_record()


def test_split_record_writer_and_loader_check_the_complete_record(
    tmp_path,
    monkeypatch,
) -> None:
    manifest = _build_full_manifest(monkeypatch)
    spec_path = program_analysis.structural_split_paths()[0]
    record_path = tmp_path / "record.json"
    monkeypatch.setattr(
        "mi.data.interpbench_program_analysis.structural_split_paths",
        lambda split_name=None: (spec_path, record_path),
    )
    assert write_split_record(manifest, record_path).to_dict() == manifest.to_dict()
    assert load_structural_program_split_record().to_dict() == manifest.to_dict()


def test_heldout_case_ids_are_the_named_split_record_test_cases(monkeypatch) -> None:
    record = SimpleNamespace(test_case_ids=("3", "4", "8"))
    requested: list[str | None] = []

    def load(split_name=None):
        requested.append(split_name)
        return record

    monkeypatch.setattr(program_analysis, "load_structural_program_split_record", load)

    assert program_analysis.heldout_case_ids() == ("3", "4", "8")
    assert program_analysis.heldout_case_ids("split_b") == ("3", "4", "8")
    # The loader receives None without a name and the given name otherwise.
    assert requested == [None, "split_b"]


def test_default_split_heldout_case_ids_are_the_submitted_sixteen():
    assert program_analysis.heldout_case_ids() == (
        "2",
        "4",
        "11",
        "15",
        "18",
        "21",
        "45",
        "82",
        "97",
        "110",
        "111",
        "113",
        "124",
        "129",
        "130",
        "169",
    )


def test_split_circuit_classes_use_official_low_level_ground_truth(
    monkeypatch,
) -> None:
    task = SimpleNamespace(model=SimpleNamespace(cfg=SimpleNamespace(n_heads=3)))
    correspondence = object()

    class FakeCase:
        def get_correspondence(self, *, same_size):
            assert same_size is False
            return correspondence

        def get_ll_gt_circuit(self, *args, **kwargs):
            raise AssertionError("The split must use InterpBench's get_gt_circuit.")

    case = FakeCase()
    full = SimpleNamespace(
        edges=(("full-source", "full-target"), ("truth-source", "truth-target")),
        nodes=("full-source", "full-target", "truth-source", "truth-target"),
    )
    truth = SimpleNamespace(
        edges=(("truth-source", "truth-target"),),
        nodes=("truth-source", "truth-target"),
    )
    api = SimpleNamespace(prepare_circuit_for_evaluation=lambda circuit: circuit)

    monkeypatch.setattr(
        "mi.data.interpbench.load_interpbench_task",
        lambda case_id, *, device: task,
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_adapter.load_interpbench_benchmark_case",
        lambda case_id, *, task: case,
    )
    monkeypatch.setattr(
        "mi.evaluation.official_interpbench_api.load_official_interpbench_structural_api",
        lambda: api,
    )

    def build_ground_truth(**kwargs):
        assert kwargs == {
            "case": case,
            "ll_model": task.model,
            "hl_ll_corr": correspondence,
            "api": api,
        }
        return full, truth

    monkeypatch.setattr(
        "mi.evaluation.official_interpbench_evaluation.build_official_interpbench_ground_truth_circuits",
        build_ground_truth,
    )

    circuit_cases = program_analysis._load_official_ground_truth_circuit_cases(("3",))

    assert len(circuit_cases) == 1
    assert circuit_cases[0].case_id == "3"
    assert circuit_cases[0].edges == (("truth-source", "truth-target"),)
    assert circuit_cases[0].nodes == ("truth-source", "truth-target")


def test_split_spec_is_explicit_fixed_five_fold_behavior_protocol() -> None:
    spec = load_structural_split_spec()
    assert spec["benchmark"] == "interpbench"
    assert spec["version"] == 4
    assert spec["canonicalizer_version"] == 3
    assert spec["n_folds"] == 5
    assert len(spec["held_out_case_ids"]) == 16
    assert spec["fold_assignment"] == {
        "strategy": "behavior_weighted_balance",
        "reference": "",
        "reference_fold_case_ids": [[], [], [], [], []],
    }
    assert spec["behavior_distance"] == {
        "protocol_version": 1,
        "seed": 4065852539,
        "sample_size": 8192,
        "stability_prefix_size": 4096,
        "family_wise_alpha": 0.05,
    }


def test_split_spec_accepts_additional_tracrbench_held_out_cases() -> None:
    spec = dict(load_structural_split_spec())
    held_out = list(spec["held_out_case_ids"])
    held_out[-1] = "169"
    spec["held_out_case_ids"] = held_out

    _payload, validated_held_out, _dropped = program_analysis._validated_split_spec(
        spec
    )

    assert validated_held_out[-1] == "169"


def test_split_spec_rejects_unknown_held_out_cases() -> None:
    spec = dict(load_structural_split_spec())
    held_out = list(spec["held_out_case_ids"])
    held_out[-1] = "9999"
    spec["held_out_case_ids"] = held_out

    with pytest.raises(ValueError, match="known InterpBench or AdditionalTracrBench"):
        program_analysis._validated_split_spec(spec)


def test_split_b_spec_records_the_agreed_held_out_and_thinning_rules() -> None:
    spec = load_structural_split_spec("split_b")

    assert spec["held_out_case_ids"] == [
        "2",
        "4",
        "11",
        "15",
        "18",
        "21",
        "45",
        "82",
        "97",
        "110",
        "111",
        "113",
        "124",
        "129",
        "130",
        "169",
    ]
    assert spec["fold_assignment"] == {
        "strategy": "behavior_weighted_balance",
        "reference": "",
        "reference_fold_case_ids": [[], [], [], [], []],
    }
    assert spec["dropped_case_ids"] == [
        "8",
        "13",
        "20",
        "26",
        "30",
        "31",
        "33",
        "34",
        "35",
        "36",
        "37",
        "41",
        "43",
        "49",
        "51",
        "52",
        "54",
        "55",
        "60",
        "62",
        "64",
        "65",
        "66",
        "68",
        "69",
        "70",
        "72",
        "73",
        "75",
        "77",
        "79",
        "80",
        "83",
        "84",
        "85",
        "86",
        "87",
        "90",
        "91",
        "95",
        "101",
        "102",
        "104",
        "105",
        "106",
        "114",
        "121",
        "122",
        "123",
        "132",
        "133",
        "135",
        "138",
        "143",
        "147",
        "150",
        "151",
        "154",
        "155",
        "157",
        "161",
        "162",
        "164",
        "165",
        "172",
        "173",
        "174",
        "175",
        "176",
        "179",
        "180",
    ]
    _payload, held_out_case_ids, dropped_case_ids = (
        program_analysis._validated_split_spec(spec)
    )
    assert held_out_case_ids == tuple(spec["held_out_case_ids"])
    assert dropped_case_ids == tuple(spec["dropped_case_ids"])
    assert "48 members" in spec["dropped_case_reason"]


def test_shipped_split_b_record_validates_against_its_active_spec() -> None:
    spec = load_structural_split_spec("split_b")
    record = load_structural_program_split_record("split_b")

    assert record.test_case_ids == tuple(spec["held_out_case_ids"])
    assert record.dropped_case_ids == tuple(spec["dropped_case_ids"])


def test_split_spec_declares_its_dropped_inventory_with_a_reason() -> None:
    spec = load_structural_split_spec()
    dropped = spec["dropped_case_ids"]
    assert isinstance(dropped, list)
    assert all(isinstance(case_id, str) for case_id in dropped)
    assert bool(dropped) == bool(spec["dropped_case_reason"].strip())
    # Held-out cases cannot be dropped.
    assert not set(dropped) & set(spec["held_out_case_ids"])
    # Both an empty and a nonempty list of dropped cases are accepted.
    for candidate in ((), ("172", "141")):
        _, _, normalized = program_analysis._validated_split_spec(
            _split_spec_with_dropped(candidate)
        )
        assert set(normalized) == set(candidate)


def test_complete_record_mirrors_the_dropped_inventory(monkeypatch) -> None:
    spec_dropped = _spec_dropped_case_ids()
    manifest = _build_full_manifest(monkeypatch)
    record = manifest.to_dict()
    retained = retained_case_ids(spec_dropped)

    assert manifest.version == 4
    assert set(record["dropped_case_ids"]) == set(spec_dropped)
    assert bool(record["dropped_case_reason"]) == bool(spec_dropped)
    assert record["diagnostics"]["n_dropped_cases"] == len(spec_dropped)
    assert record["diagnostics"]["n_cases"] == len(retained)
    assert (
        record["diagnostics"]["identity_schema"]
        == "interpbench_corrected_program_split/v4"
    )
    # The partitions cover exactly the cases that are not dropped.
    # Together with the dropped cases, they cover the full case list.
    partitioned = (
        set(record["trainval_case_ids"])
        | set(record["test_case_ids"])
        | set(record["excluded_case_ids"])
    )
    assert partitioned == set(retained)
    assert partitioned | set(record["dropped_case_ids"]) == set(_all_case_ids())


def test_empty_dropped_inventory_keeps_the_whole_benchmark(monkeypatch) -> None:
    manifest = _build_full_manifest(monkeypatch, dropped_case_ids=())
    record = manifest.to_dict()

    assert record["dropped_case_ids"] == []
    assert record["dropped_case_reason"] == ""
    assert record["diagnostics"]["n_dropped_cases"] == 0
    assert record["diagnostics"]["n_cases"] == len(_all_case_ids())
    partitioned = (
        set(record["trainval_case_ids"])
        | set(record["test_case_ids"])
        | set(record["excluded_case_ids"])
    )
    assert partitioned == set(_all_case_ids())


def test_dropping_a_case_removes_it_from_the_whole_split(monkeypatch) -> None:
    # Drop one case.
    retained = retained_case_ids(_spec_dropped_case_ids())
    dropped_case_id = retained[-1]
    manifest = _build_full_manifest(
        monkeypatch,
        dropped_case_ids=(dropped_case_id,),
    )

    assert manifest.dropped_case_ids == (dropped_case_id,)
    assert manifest.dropped_case_reason
    assert manifest.diagnostics["n_dropped_cases"] == 1
    assert manifest.diagnostics["n_cases"] == len(_all_case_ids()) - 1
    for case_ids in (
        manifest.trainval_case_ids,
        manifest.test_case_ids,
        manifest.excluded_case_ids,
    ):
        assert dropped_case_id not in case_ids
    for group_map in (
        manifest.case_to_template_group,
        manifest.case_to_skeleton_group,
        manifest.case_to_exact_circuit_class,
        manifest.case_to_behavior_group,
        manifest.case_to_leakage_group,
        manifest.case_to_primitive_seen,
    ):
        assert dropped_case_id not in group_map
    for fold in manifest.folds:
        assert dropped_case_id not in fold.train_case_ids
        assert dropped_case_id not in fold.val_case_ids
    # The dropped case is also absent from the behavior distances.
    assert dropped_case_id not in manifest.behavior_distance["cases"]
    assert all(
        dropped_case_id not in pair_id.split("|")
        for pair_id in manifest.behavior_distance["pairs"]
    )


def test_dropped_record_round_trips_through_the_validator(monkeypatch) -> None:
    retained = retained_case_ids(_spec_dropped_case_ids())
    manifest = _build_full_manifest(
        monkeypatch,
        dropped_case_ids=(retained[-1],),
    )
    record = manifest.to_dict()

    assert validate_structural_program_split_record(record).to_dict() == record


def test_record_validator_rejects_the_previous_schema(monkeypatch) -> None:
    manifest = _build_full_manifest(monkeypatch)
    record = manifest.to_dict()
    del record["dropped_case_ids"]
    del record["dropped_case_reason"]

    with pytest.raises(ValueError, match="wrong fields"):
        validate_structural_program_split_record(record)


def test_record_validator_rejects_a_dropped_case_that_is_still_partitioned(
    monkeypatch,
) -> None:
    manifest = _build_full_manifest(monkeypatch)
    record = manifest.to_dict()
    kept = record["trainval_case_ids"][0]
    # Mark a case as dropped while it stays among the cross-validation cases.
    extended = (*record["dropped_case_ids"], kept)
    record["dropped_case_ids"] = sorted(
        extended,
        key=program_analysis.case_sort_key,
    )
    record["dropped_case_reason"] = "released model below its SIIT accuracy threshold"
    substituted = _split_spec_with_dropped(tuple(extended))
    monkeypatch.setattr(
        program_analysis,
        "load_structural_split_spec",
        lambda: substituted,
    )
    record["split_identity_sha256"] = (
        program_analysis.structural_program_split_record_identity_sha256(record)
    )

    with pytest.raises(ValueError, match="cannot also be a cross-validation"):
        validate_structural_program_split_record(record)
