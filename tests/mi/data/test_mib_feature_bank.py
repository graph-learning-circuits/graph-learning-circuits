from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from mi.data.feature_bank import (
    FeatureBankLayout,
    FeatureBankPool,
    GROUPED_EDGE_COMPONENT_STATES_COMPLETE_ROLES_PAYLOAD_FORMAT,
    GROUPED_EDGE_COMPONENT_STATES_PAYLOAD_FORMAT,
    load_feature_bank_manifest,
    require_complete_line_graph_feature_metadata,
)
from mi.data.mib_feature_bank import (
    _mib_ground_truth_mask,
    materialize_mib_task_feature_bank,
)
from mi.data.mib_localization_identity import (
    MIB_LOCALIZATION_IDENTITY_METADATA_FIELD,
    MIB_LOCALIZATION_PREFIX_RULE,
    MIB_LOCALIZATION_PUBLIC_TEST_ORDER,
    MIBLocalizationIdentity,
)
from mi.evaluation.official_mib_api import official_mib_source_identity


class _NamedEdge:
    def __init__(self, name: str) -> None:
        self.name = name


def _task(
    *,
    task_id: str = "gpt2_ioi",
    has_ground_truth: bool = False,
    model: object | None = None,
):
    resolved_model = object() if model is None else model
    return SimpleNamespace(
        task_id=task_id,
        model_name=task_id.rsplit("_", maxsplit=1)[0],
        task_name=task_id.rsplit("_", maxsplit=1)[1],
        model=resolved_model,
        has_ground_truth=has_ground_truth,
        gt_graph=None,
    )


def _pool_payload(example_count: int = 4) -> dict[str, torch.Tensor]:
    return {
        "position_mask": torch.ones(example_count, 1, dtype=torch.bool),
        "clean_inputs": torch.arange(
            example_count * 2,
            dtype=torch.long,
        ).reshape(example_count, 2),
        "corrupt_inputs": torch.arange(
            example_count * 2,
            dtype=torch.long,
        ).reshape(example_count, 2)
        + 10,
    }


def _raw_graph_payload() -> dict[str, object]:
    return {
        "edge_index": torch.tensor([[0], [1]], dtype=torch.long),
        "ground_truth_mask": None,
        "node_names": ["source", "destination"],
        "edge_records": [],
        "num_nodes": 2,
        "num_edges": 1,
    }


def _localization_identity(
    *,
    task_id: str = "gpt2_ioi",
    count: int = 4,
) -> MIBLocalizationIdentity:
    evaluator = official_mib_source_identity()
    return MIBLocalizationIdentity(
        task_id=task_id,
        source_commit="a" * 40,
        source_tree="b" * 40,
        mib_gitlink=evaluator["mib_fork_commit"],
        model_id="gpt2-small",
        model_revision="c" * 40,
        tokenizer_id="gpt2",
        tokenizer_revision="d" * 40,
        evaluator_identity=tuple(sorted(evaluator.items())),
        public_test_fingerprint="filtered-public-test-fingerprint",
        public_test_total_count=count,
        public_test_order=MIB_LOCALIZATION_PUBLIC_TEST_ORDER,
        prefix_rule=MIB_LOCALIZATION_PREFIX_RULE,
        realized_count=count,
    )


@pytest.mark.parametrize(
    ("require_complete_component_roles", "expected_payload_format"),
    [
        (False, GROUPED_EDGE_COMPONENT_STATES_PAYLOAD_FORMAT),
        (True, GROUPED_EDGE_COMPONENT_STATES_COMPLETE_ROLES_PAYLOAD_FORMAT),
    ],
)
def test_materialize_feature_bank_writes_only_localization_context(
    tmp_path,
    require_complete_component_roles: bool,
    expected_payload_format: str,
) -> None:
    layout = FeatureBankLayout(tmp_path)
    task = _task()
    patch_model = object()
    graph_data = SimpleNamespace(
        num_nodes=2,
        num_edges=1,
        data=None,
    )
    context = SimpleNamespace()
    localization_identity = _localization_identity()

    with patch(
        "mi.data.mib_feature_bank.load_mib_task",
        return_value=task,
    ) as mock_load_task, patch(
        "mi.data.mib_feature_bank.build_mib_localization_context",
        return_value=context,
    ) as mock_context, patch(
        "mi.data.mib_feature_bank.patchable_model",
        return_value=patch_model,
    ) as mock_patchable, patch(
        "mi.data.mib_feature_bank.CircuitGraphBuilder",
    ) as mock_builder_class, patch(
        "mi.data.mib_feature_bank.build_autocircuit_raw_graph_payload",
        return_value=_raw_graph_payload(),
    ), patch(
        "mi.data.mib_feature_bank.AutoCircuitComponentFeatureExtractor",
        return_value=object(),
    ), patch(
        "mi.data.mib_feature_bank.materialize_prompt_pool_payload",
        return_value=_pool_payload(),
    ) as mock_materialize_pool, patch(
        "mi.data.mib_feature_bank.raw_graph_artifact_hash",
        return_value="graph-sha256",
    ), patch(
        "mi.data.mib_feature_bank.build_mib_localization_identity",
        return_value=localization_identity,
    ) as mock_identity, patch(
        "mi.data.mib_feature_bank.write_graph_statistics_sidecar",
    ) as mock_statistics:
        mock_builder_class.return_value.build.return_value = graph_data
        complete_roles_kwargs = (
            {"require_complete_component_roles": True}
            if require_complete_component_roles
            else {}
        )
        manifest = materialize_mib_task_feature_bank(
            "gpt2_ioi",
            layout=layout,
            batch_size=8,
            device="cpu",
            n_devices=2,
            **complete_roles_kwargs,
        )

    mock_load_task.assert_called_once_with(
        "gpt2_ioi",
        device="cpu",
        n_devices=2,
    )
    mock_context.assert_called_once_with(
        task,
        batch_size=8,
        device="cpu",
    )
    mock_identity.assert_called_once_with(task, realized_count=4)
    mock_patchable.assert_called_once_with(
        task.model,
        factorized=True,
        separate_qkv=True,
        device=torch.device("cpu"),
    )
    mock_materialize_pool.assert_called_once()
    assert (
        mock_materialize_pool.call_args.kwargs[
            "require_complete_component_roles"
        ]
        is require_complete_component_roles
    )
    assert manifest.benchmark == "mib"
    assert manifest.case_id == "gpt2_ioi"
    assert [shard.pool for shard in manifest.shards] == [
        FeatureBankPool.TEST_SUPPORT
    ]
    assert manifest.shards[0].example_count == 4
    assert manifest.metadata["localization_split"] == "test"
    assert manifest.metadata["localization_max_examples"] == 100
    assert manifest.metadata["localization_examples"] == 4
    assert manifest.metadata["dynamic_payload_format"] == expected_payload_format
    authenticated_metadata = require_complete_line_graph_feature_metadata(
        manifest.metadata,
        surface="test MIB feature-bank manifest",
    )
    assert authenticated_metadata.dynamic_payload_format == expected_payload_format
    assert manifest.metadata[MIB_LOCALIZATION_IDENTITY_METADATA_FIELD] == (
        localization_identity.to_metadata()
    )
    assert manifest.metadata["ground_truth_evaluation"] == "cmd_cpr"
    assert layout.graph_path("mib", "gpt2_ioi").is_file()
    assert layout.pool_path(
        "mib",
        "gpt2_ioi",
        FeatureBankPool.TEST_SUPPORT,
    ).is_file()
    assert (
        load_feature_bank_manifest(layout, "mib", "gpt2_ioi")
        == manifest
    )
    mock_statistics.assert_called_once()


def test_materialize_feature_bank_rejects_existing_case_before_model_load(
    tmp_path,
) -> None:
    layout = FeatureBankLayout(tmp_path)
    case_dir = layout.case_dir("mib", "gpt2_ioi")
    case_dir.mkdir(parents=True)
    (case_dir / "existing").write_text("preserve", encoding="utf-8")

    with patch(
        "mi.data.mib_feature_bank.load_mib_task",
    ) as mock_load_task:
        with pytest.raises(FileExistsError, match="already contains data"):
            materialize_mib_task_feature_bank(
                "gpt2_ioi",
                layout=layout,
                batch_size=1,
            )

    mock_load_task.assert_not_called()


def test_materialize_feature_bank_rejects_missing_model(tmp_path) -> None:
    layout = FeatureBankLayout(tmp_path)
    task = _task()
    task.model = None

    with patch(
        "mi.data.mib_feature_bank.load_mib_task",
        return_value=task,
    ):
        with pytest.raises(ValueError, match="Failed to load the MIB model"):
            materialize_mib_task_feature_bank(
                "gpt2_ioi",
                layout=layout,
                batch_size=1,
            )


def test_ground_truth_mask_preserves_complete_cached_edge_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reference_graph = SimpleNamespace(
        edges={
            "q": SimpleNamespace(in_graph=True),
            "k": SimpleNamespace(in_graph=False),
            "v": SimpleNamespace(in_graph=True),
        }
    )
    task = _task(
        task_id="interpbench_ioi",
        has_ground_truth=True,
    )
    task.gt_graph = reference_graph
    graph_data = SimpleNamespace(
        num_edges=3,
        edge_to_idx={
            _NamedEdge("q"): 0,
            _NamedEdge("k"): 1,
            _NamedEdge("v"): 2,
        },
    )
    monkeypatch.setattr(
        "mi.evaluation.mib_methods.autocircuit_edge_to_mib_name",
        lambda edge: edge.name,
    )

    mask = _mib_ground_truth_mask(task, graph_data)

    assert torch.equal(mask, torch.tensor([1.0, 0.0, 1.0]))


def test_ground_truth_mask_rejects_missing_reference_edge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task = _task(
        task_id="interpbench_ioi",
        has_ground_truth=True,
    )
    task.gt_graph = SimpleNamespace(
        edges={"missing": SimpleNamespace(in_graph=True)}
    )
    graph_data = SimpleNamespace(
        num_edges=1,
        edge_to_idx={_NamedEdge("present"): 0},
    )
    monkeypatch.setattr(
        "mi.evaluation.mib_methods.autocircuit_edge_to_mib_name",
        lambda edge: edge.name,
    )

    with pytest.raises(ValueError, match="absent from the cached graph"):
        _mib_ground_truth_mask(task, graph_data)


def test_behavior_task_has_no_ground_truth_mask() -> None:
    assert _mib_ground_truth_mask(
        _task(),
        SimpleNamespace(num_edges=1),
    ) is None
