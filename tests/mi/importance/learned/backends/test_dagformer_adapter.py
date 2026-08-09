from dataclasses import replace
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import torch
import pytest
from torch import nn

from mi.data.feature_bank import FeatureBankPool
from mi.data.line_graph_feature_bank import DensePromptPool
from mi.graphs.connectivity_controls import (
    GRAPH_CONNECTIVITY_COMPLETE_DAG,
    GRAPH_CONNECTIVITY_NO_EDGES,
    GRAPH_CONNECTIVITY_OBSERVED,
    complete_dag_edge_index_from_order,
)
from mi.graphs.line_graph import DirectedLineGraph
from mi.graphs.raw_graph_artifact import RawGraphArtifact, RawGraphEdgeRecord
from mi.graphs.structural_heterograph import StructuralHeterograph, build_structural_heterograph
from mi.importance.learned.backends.dagformer_adapter import (
    DAGformerConfig,
    DAGformerLineGraphClassifier,
    HeterographRelationMessagePassingLayer,
    StructuralHeterographDAGformerClassifier,
    _ISOLATED_DAGFORMER_MODULES,
    _dagformer_import_isolation,
    _dagformer_modules_registered,
    _load_dagformer_class,
    _module_resolves_under,
    build_dagformer_adjs,
)
from mi.importance.learned.backends.factorized_attention import (
    DAGFORMER_CANDIDATE_A_NUMERICAL_STABILIZER,
    DAGFORMER_CANDIDATE_A_PROJECTION_SEED,
    DAGFORMER_CANDIDATE_A_RANDOM_FEATURE_RANK,
    DAGFORMER_CANDIDATE_A_RB_ORDER,
)
from mi.importance.learned.component_edge_pipeline import (
    ComponentEdgePromptClassifier,
    IdentityComponentEdgeReadout,
    IndexedComponentEdgeReadout,
)
from mi.importance.learned.prompt_pooling import DeepSetsPool, PromptPoolDeepSetsReducer
from mi.utils.paths import get_repo_root


class _ZeroModule(nn.Module):
    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(values)


def _candidate_a_dagformer_config(**overrides: object) -> DAGformerConfig:
    values: dict[str, object] = {
        "nb_random_features": DAGFORMER_CANDIDATE_A_RANDOM_FEATURE_RANK,
        "factorized_projection_seed": DAGFORMER_CANDIDATE_A_PROJECTION_SEED,
        "factorized_numerical_stabilizer": (
            DAGFORMER_CANDIDATE_A_NUMERICAL_STABILIZER
        ),
        "use_bn": True,
        "use_gumbel": False,
        "rb_order": DAGFORMER_CANDIDATE_A_RB_ORDER,
        "use_edge_loss": False,
        "tau": 0.5,
        "sat": 0,
        "attention_backend": "factorized",
    }
    values.update(overrides)
    return DAGformerConfig(**values)


def _identity_deepsets_pool(feature_dim: int) -> DeepSetsPool:
    pool = DeepSetsPool(feature_dim)
    with torch.no_grad():
        pool.phi.weight.copy_(torch.eye(feature_dim))
        pool.phi.bias.zero_()
        pool.rho.weight.copy_(torch.eye(feature_dim))
        pool.rho.bias.zero_()
    return pool


class _PublicPromptPoolBackbone:
    __slots__ = ("config", "component_edge_pipeline", "__device", "__reducer")

    def __init__(self, *, hidden_channels: int = 1) -> None:
        self.config = DAGformerConfig(
            hidden_channels=hidden_channels,
            out_channels=1,
            use_edge_loss=False,
            max_context_edges_per_batch=0,
        )
        self.__device = torch.device("cpu")
        self.component_edge_pipeline = ComponentEdgePromptClassifier(
            hidden_channels=hidden_channels,
            out_channels=1,
        )
        self.component_edge_pipeline.classifier = nn.Identity()
        self.__reducer = PromptPoolDeepSetsReducer(
            position_pool=_identity_deepsets_pool(hidden_channels),
            support_pool=_identity_deepsets_pool(hidden_channels),
        )

    def prompt_pool_reducer(self) -> PromptPoolDeepSetsReducer:
        return self.__reducer

    def prompt_pool_device(self) -> torch.device:
        return self.__device


def _demo_prompt_pool() -> DensePromptPool:
    line_graph = DirectedLineGraph(
        edge_index=torch.tensor([[0, 1], [1, 2]], dtype=torch.long),
        pivot_node_index=torch.tensor([1, 2], dtype=torch.long),
        num_nodes=3,
    )
    dense_features = torch.tensor(
        [
            [
                [1.0, 0.0, 0.5, 0.5],
                [0.0, 1.0, 0.5, 0.0],
                [0.5, 0.5, 1.0, 0.0],
            ],
            [
                [0.5, 0.0, 0.0, 1.0],
                [0.0, 0.5, 1.0, 0.5],
                [1.0, 0.0, 0.5, 0.5],
            ],
        ],
        dtype=torch.float32,
    )
    return DensePromptPool(
        pool=FeatureBankPool.TRAIN_SUPPORT,
        line_graph=line_graph,
        dense_features=dense_features,
        node_labels=torch.tensor([1.0, 0.0, 1.0], dtype=torch.float32),
        original_edge_index=torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long),
        position_mask=torch.ones(2, 1, dtype=torch.bool),
        clean_inputs=torch.arange(8, dtype=torch.long).reshape(2, 4),
        corrupt_inputs=torch.arange(8, 16, dtype=torch.long).reshape(2, 4),
    )


def _demo_raw_graph() -> RawGraphArtifact:
    return RawGraphArtifact(
        edge_index=torch.tensor([[0, 1], [1, 2]], dtype=torch.long),
        ground_truth_mask=torch.tensor([1.0, 0.0], dtype=torch.float32),
        node_names=("input", "m0.out", "resid_post"),
        edge_records=(
            RawGraphEdgeRecord(
                edge_idx=0,
                src_idx=0,
                dst_idx=1,
                src_name="input",
                dst_name="m0.out",
                src_module_name="hook_embed",
                dst_module_name="blocks.0.hook_mlp_out",
                src_head_idx=None,
                dst_head_idx=None,
                write_matrix=torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32),
                read_matrix=torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32),
            ),
            RawGraphEdgeRecord(
                edge_idx=1,
                src_idx=1,
                dst_idx=2,
                src_name="m0.out",
                dst_name="resid_post",
                src_module_name="blocks.0.hook_mlp_out",
                dst_module_name="blocks.0.hook_resid_post",
                src_head_idx=None,
                dst_head_idx=None,
                write_matrix=torch.tensor([[0.5, 0.0], [0.0, 0.5]], dtype=torch.float32),
                read_matrix=torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32),
            ),
        ),
        num_nodes=3,
        num_edges=2,
    )


def _stub_line_graph_classifier(
    *,
    max_context_edges_per_batch: int = 0,
    complete_dag_eval_contexts_per_batch: int = 0,
    attention_backend: str = "quadratic",
    calls: list[tuple[torch.Size, torch.Tensor]] | None = None,
    feature_devices: list[torch.device] | None = None,
    encoded_features: list[torch.Tensor] | None = None,
) -> DAGformerLineGraphClassifier:
    classifier = DAGformerLineGraphClassifier.__new__(DAGformerLineGraphClassifier)
    nn.Module.__init__(classifier)
    config_kwargs = {
        "hidden_channels": 2,
        "out_channels": 1,
        "use_edge_loss": False,
        "dropout": 0.0,
        "use_bn": False,
        "use_gumbel": False,
        "max_context_edges_per_batch": max_context_edges_per_batch,
        "complete_dag_eval_contexts_per_batch": (
            complete_dag_eval_contexts_per_batch
        ),
    }
    classifier.config = (
        _candidate_a_dagformer_config(tau=1.0, **config_kwargs)
        if attention_backend == "factorized"
        else DAGformerConfig(**config_kwargs)
    )
    classifier.model = nn.Linear(1, 1)
    classifier.stub_proj = nn.Linear(1, 2, bias=False)
    classifier.component_edge_pipeline = ComponentEdgePromptClassifier(
        hidden_channels=2,
        out_channels=1,
    )
    classifier.component_edge_readout = IdentityComponentEdgeReadout(2)

    def _encode_graph_slice_for_prompt_pool(
        features: torch.Tensor,
        edge_index: torch.Tensor,
        *,
        factorized_plan: object | None = None,
    ):
        del factorized_plan
        if calls is not None:
            calls.append((features.shape, edge_index.detach().cpu()))
        if feature_devices is not None:
            feature_devices.append(features.device)
        if encoded_features is not None:
            encoded_features.append(features.detach().cpu())
        return classifier.stub_proj(features), []

    classifier._encode_graph_slice_for_prompt_pool = _encode_graph_slice_for_prompt_pool
    with torch.no_grad():
        classifier.stub_proj.weight.copy_(torch.tensor([[1.0], [2.0]]))
        for pool in (
            classifier.component_edge_pipeline.position_pool,
            classifier.component_edge_pipeline.support_pool,
        ):
            pool.phi.weight.copy_(torch.eye(2))
            pool.phi.bias.zero_()
            pool.rho.weight.copy_(torch.eye(2))
            pool.rho.bias.zero_()
        classifier.component_edge_pipeline.classifier.weight.copy_(
            torch.tensor([[1.0, 1.0]])
        )
        classifier.component_edge_pipeline.classifier.bias.zero_()
    return classifier


def _line_graph_prompt_pool_4d(
    position_mask: torch.Tensor,
    *,
    graph_connectivity: str = GRAPH_CONNECTIVITY_OBSERVED,
) -> DensePromptPool:
    batch_size, num_positions = map(int, position_mask.shape)
    complete_dag = graph_connectivity == GRAPH_CONNECTIVITY_COMPLETE_DAG
    line_graph = DirectedLineGraph(
        edge_index=(
            torch.empty((2, 0), dtype=torch.long)
            if complete_dag
            else torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
        ),
        pivot_node_index=(
            torch.empty(0, dtype=torch.long)
            if complete_dag
            else torch.tensor([0, 1], dtype=torch.long)
        ),
        num_nodes=4,
        graph_connectivity=graph_connectivity,
        topological_order=(
            torch.arange(4, dtype=torch.long) if complete_dag else None
        ),
        complete_dag_materialized=not complete_dag,
    )
    return DensePromptPool(
        pool=SimpleNamespace(value="train_support"),
        line_graph=line_graph,
        dense_features=torch.arange(
            batch_size * num_positions * 4,
            dtype=torch.float32,
        ).reshape(batch_size, num_positions, 4, 1),
        node_labels=torch.zeros(4, 1),
        original_edge_index=torch.empty(2, 0, dtype=torch.long),
        position_mask=position_mask.to(dtype=torch.bool),
        clean_inputs=torch.empty(batch_size, 0),
        corrupt_inputs=torch.empty(batch_size, 0),
    )


def _dagformer_submodule_dir() -> Path:
    return (
        get_repo_root()
        / "submodules"
        / "dagformer"
        / "Node_classification_citation"
    ).resolve()


def _sys_modules_under(directory: Path) -> set[str]:
    return {
        name
        for name, module in list(sys.modules.items())
        if module is not None and _module_resolves_under(module, directory)
    }


def test_load_dagformer_class_is_cached() -> None:
    first = _load_dagformer_class()
    second = _load_dagformer_class()

    assert first is second


def test_using_dagformer_backend_leaves_no_syspath_or_sysmodules_leak() -> None:
    # Acceptance regression for the leaked DAGformer import glue, staged
    # explicitly: (1) the scoped class import alone leaves nothing behind,
    # (2) constructing and running a real backend afterward works even though
    # the DAGformer modules are absent from sys.modules (construction
    # re-registers them only inside its own window), and (3) a second
    # construction works and still leaves nothing behind. At every stage the
    # submodule directory must be off sys.path and none of its generically
    # named modules (utils.py, gnn_layers.py, ...) may sit in sys.modules where
    # they would shadow a later top-level ``import utils`` / ``import gnn_layers``.
    module_dir = _dagformer_submodule_dir()

    _load_dagformer_class()
    assert str(module_dir) not in sys.path
    assert _sys_modules_under(module_dir) == set()

    prompt_pool = _demo_prompt_pool()
    input_dim = int(prompt_pool.dense_features.shape[-1])
    config = DAGformerConfig(
        hidden_channels=8,
        out_channels=1,
        num_layers=1,
        num_heads=2,
        dropout=0.0,
        nb_random_features=4,
        use_gumbel=False,
        use_edge_loss=False,
    )
    first = DAGformerLineGraphClassifier(input_dim=input_dim, config=config)
    first.forward_prompt_pool(prompt_pool)

    assert str(module_dir) not in sys.path
    leaked = _sys_modules_under(module_dir)
    assert leaked == set(), f"DAGformer modules left in sys.modules: {sorted(leaked)}"

    second = DAGformerLineGraphClassifier(input_dim=input_dim, config=config)
    second.forward_prompt_pool(prompt_pool)

    assert str(module_dir) not in sys.path
    assert _sys_modules_under(module_dir) == set()
    for generic_name in ("utils", "gnn_layers", "dataset", "eval", "logger", "nodeformer"):
        module = sys.modules.get(generic_name)
        if module is not None:
            assert not _module_resolves_under(module, module_dir)


def test_quadratic_production_forward_is_bit_identical_across_tau_values() -> None:
    prompt_pool = _demo_prompt_pool()
    input_dim = int(prompt_pool.dense_features.shape[-1])
    model = DAGformerLineGraphClassifier(
        input_dim=input_dim,
        config=DAGformerConfig(
            hidden_channels=8,
            out_channels=1,
            num_layers=1,
            num_heads=2,
            dropout=0.0,
            use_bn=False,
            use_gumbel=False,
            use_edge_loss=False,
        ),
    ).eval()
    adjs = build_dagformer_adjs(
        prompt_pool.line_graph.edge_index,
        num_nodes=prompt_pool.line_graph.num_nodes,
    )
    base_features = torch.randn(prompt_pool.line_graph.num_nodes, input_dim)
    quarter_features = base_features.clone().requires_grad_()
    unit_features = base_features.clone().requires_grad_()

    quarter_output = model.model(quarter_features, adjs, tau=0.25, sat=0)
    unit_output = model.model(unit_features, adjs, tau=1.0, sat=0)
    quarter_gradient = torch.autograd.grad(quarter_output.sum(), quarter_features)[0]
    unit_gradient = torch.autograd.grad(unit_output.sum(), unit_features)[0]

    assert torch.equal(quarter_output, unit_output)
    assert torch.equal(quarter_gradient, unit_gradient)


def test_dagformer_import_isolation_restores_sys_path_and_sys_modules(tmp_path) -> None:
    # Mirror DAGformer's shape: a top-level module that imports a sibling through
    # a top-level absolute import. The isolation context must let that import
    # resolve while active, then remove the directory from sys.path and drop both
    # modules from sys.modules so neither shadows a later top-level import.
    package_dir = tmp_path / "isolation_probe_pkg"
    package_dir.mkdir()
    (package_dir / "isolation_probe_leaf.py").write_text("VALUE = 41\n")
    (package_dir / "isolation_probe_root.py").write_text(
        "from isolation_probe_leaf import VALUE\nRESULT = VALUE + 1\n"
    )

    assert "isolation_probe_root" not in sys.modules
    assert "isolation_probe_leaf" not in sys.modules
    assert str(package_dir) not in sys.path

    try:
        with _dagformer_import_isolation(package_dir):
            import isolation_probe_root  # type: ignore

            # The internal absolute import resolves while the context is active.
            assert isolation_probe_root.RESULT == 42
            assert str(package_dir) in sys.path
            assert "isolation_probe_root" in sys.modules
            assert "isolation_probe_leaf" in sys.modules

        # After the context: nothing from the tree leaks.
        assert str(package_dir) not in sys.path
        assert "isolation_probe_root" not in sys.modules
        assert "isolation_probe_leaf" not in sys.modules
        # References are kept alive, so the imported module still works.
        assert isolation_probe_root.RESULT == 42
    finally:
        _ISOLATED_DAGFORMER_MODULES.pop("isolation_probe_root", None)
        _ISOLATED_DAGFORMER_MODULES.pop("isolation_probe_leaf", None)
        sys.modules.pop("isolation_probe_root", None)
        sys.modules.pop("isolation_probe_leaf", None)


def test_dagformer_import_isolation_preserves_preexisting_same_named_module(
    tmp_path,
) -> None:
    # Cleanup must only remove the modules the scoped import itself added. A
    # same-named module cached by other code before the scoped import must be
    # left untouched.
    sentinel = ModuleType("isolation_probe_solo")
    sentinel.MARKER = "preexisting"
    sys.modules["isolation_probe_solo"] = sentinel
    package_dir = tmp_path / "isolation_probe_pkg2"
    package_dir.mkdir()
    (package_dir / "isolation_probe_added.py").write_text("Y = 5\n")

    try:
        with _dagformer_import_isolation(package_dir):
            import isolation_probe_added  # type: ignore

            assert isolation_probe_added.Y == 5

        assert "isolation_probe_added" not in sys.modules
        assert sys.modules.get("isolation_probe_solo") is sentinel
    finally:
        _ISOLATED_DAGFORMER_MODULES.pop("isolation_probe_added", None)
        sys.modules.pop("isolation_probe_added", None)
        sys.modules.pop("isolation_probe_solo", None)


def test_dagformer_import_isolation_cleans_namespace_packages(tmp_path) -> None:
    # Namespace packages have no __file__, so the cleanup filter must attribute
    # them to the isolated tree through their spec's submodule search locations.
    package_dir = tmp_path / "isolation_probe_pkg3"
    nested_dir = package_dir / "isolation_probe_ns"
    nested_dir.mkdir(parents=True)
    (nested_dir / "inner.py").write_text("W = 3\n")

    try:
        with _dagformer_import_isolation(package_dir):
            import isolation_probe_ns.inner  # type: ignore

            assert isolation_probe_ns.inner.W == 3
            assert getattr(sys.modules["isolation_probe_ns"], "__file__", None) is None

        assert "isolation_probe_ns" not in sys.modules
        assert "isolation_probe_ns.inner" not in sys.modules
        assert str(package_dir) not in sys.path
    finally:
        for name in ("isolation_probe_ns", "isolation_probe_ns.inner"):
            _ISOLATED_DAGFORMER_MODULES.pop(name, None)
            sys.modules.pop(name, None)


def test_dagformer_modules_registered_window_is_scoped_and_restores_displaced() -> None:
    # The construction window must expose the retained modules only while it is
    # active: afterward it removes exactly the entries it added and puts back
    # any same-named module it displaced.
    retained_free = ModuleType("registration_probe_free")
    retained_clash = ModuleType("registration_probe_clash")
    displaced = ModuleType("registration_probe_clash")
    displaced.MARKER = "displaced"
    _ISOLATED_DAGFORMER_MODULES["registration_probe_free"] = retained_free
    _ISOLATED_DAGFORMER_MODULES["registration_probe_clash"] = retained_clash
    sys.modules["registration_probe_clash"] = displaced

    try:
        with _dagformer_modules_registered():
            assert sys.modules.get("registration_probe_free") is retained_free
            assert sys.modules.get("registration_probe_clash") is retained_clash

        assert "registration_probe_free" not in sys.modules
        assert sys.modules.get("registration_probe_clash") is displaced
    finally:
        for name in ("registration_probe_free", "registration_probe_clash"):
            _ISOLATED_DAGFORMER_MODULES.pop(name, None)
            sys.modules.pop(name, None)


def test_dagformer_modules_registered_window_restores_after_exception() -> None:
    retained = ModuleType("registration_probe_exc")
    _ISOLATED_DAGFORMER_MODULES["registration_probe_exc"] = retained

    try:
        with pytest.raises(RuntimeError, match="registration probe"):
            with _dagformer_modules_registered():
                assert sys.modules.get("registration_probe_exc") is retained
                raise RuntimeError("registration probe")

        assert "registration_probe_exc" not in sys.modules
    finally:
        _ISOLATED_DAGFORMER_MODULES.pop("registration_probe_exc", None)
        sys.modules.pop("registration_probe_exc", None)


def test_dagformer_modules_registered_window_keeps_already_registered_module() -> None:
    # If a retained module is already registered under its own name, the window
    # adds nothing for that name and therefore must not remove it afterward.
    retained = ModuleType("registration_probe_kept")
    _ISOLATED_DAGFORMER_MODULES["registration_probe_kept"] = retained
    sys.modules["registration_probe_kept"] = retained

    try:
        with _dagformer_modules_registered():
            assert sys.modules.get("registration_probe_kept") is retained

        assert sys.modules.get("registration_probe_kept") is retained
    finally:
        _ISOLATED_DAGFORMER_MODULES.pop("registration_probe_kept", None)
        sys.modules.pop("registration_probe_kept", None)


def test_build_dagformer_adjs_adds_self_loops() -> None:
    edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)

    adjs = build_dagformer_adjs(edge_index, num_nodes=3)

    assert len(adjs) == 2
    assert adjs[1].shape[1] == 2
    assert adjs[0].shape[1] == 5


def test_dagformer_line_graph_classifier_runs_forward() -> None:
    prompt_pool = _demo_prompt_pool()
    model = DAGformerLineGraphClassifier(
        input_dim=int(prompt_pool.dense_features.shape[-1]),
        config=DAGformerConfig(
            hidden_channels=8,
            out_channels=1,
            num_layers=1,
            num_heads=2,
            dropout=0.0,
            nb_random_features=4,
            use_gumbel=False,
            use_edge_loss=False,
        ),
    )

    logits, edge_losses = model.forward_prompt_pool(prompt_pool)

    assert logits.shape == (3, 1)
    assert edge_losses == []


@pytest.mark.parametrize(
    "graph_connectivity",
    [
        GRAPH_CONNECTIVITY_OBSERVED,
        GRAPH_CONNECTIVITY_NO_EDGES,
        GRAPH_CONNECTIVITY_COMPLETE_DAG,
    ],
)
def test_factorized_line_dagformer_runs_all_candidate_a_masks(
    graph_connectivity: str,
) -> None:
    prompt_pool = _demo_prompt_pool()
    if graph_connectivity == GRAPH_CONNECTIVITY_OBSERVED:
        line_graph = prompt_pool.line_graph
    elif graph_connectivity == GRAPH_CONNECTIVITY_NO_EDGES:
        line_graph = DirectedLineGraph(
            edge_index=torch.empty((2, 0), dtype=torch.long),
            pivot_node_index=torch.empty((0,), dtype=torch.long),
            num_nodes=3,
            graph_connectivity=graph_connectivity,
        )
    else:
        line_graph = DirectedLineGraph(
            edge_index=torch.empty((2, 0), dtype=torch.long),
            pivot_node_index=torch.empty((0,), dtype=torch.long),
            num_nodes=3,
            graph_connectivity=graph_connectivity,
            topological_order=torch.arange(3, dtype=torch.long),
            complete_dag_materialized=False,
        )
    prompt_pool = replace(prompt_pool, line_graph=line_graph)
    model = DAGformerLineGraphClassifier(
        input_dim=int(prompt_pool.dense_features.shape[-1]),
        config=_candidate_a_dagformer_config(
            hidden_channels=8,
            out_channels=1,
            num_layers=1,
            num_heads=2,
            dropout=0.0,
        ),
    )
    logits, edge_losses = model.forward_prompt_pool(prompt_pool)
    assert logits.shape == (3, 1)
    assert edge_losses == []
    assert torch.isfinite(logits).all()


def test_dagformer_line_graph_classifier_matches_model_device() -> None:
    prompt_pool = _demo_prompt_pool()
    model = DAGformerLineGraphClassifier(
        input_dim=int(prompt_pool.dense_features.shape[-1]),
        config=DAGformerConfig(
            hidden_channels=8,
            out_channels=1,
            num_layers=1,
            num_heads=2,
            dropout=0.0,
            nb_random_features=4,
            use_gumbel=False,
            use_edge_loss=False,
        ),
    )
    if torch.cuda.is_available():
        model = model.to("cuda")

    logits, _ = model.forward_prompt_pool(prompt_pool)

    assert logits.device == next(model.parameters()).device


def test_line_graph_slice_direct_path_preserves_parameter_gradients_without_input_grads() -> None:
    classifier = DAGformerLineGraphClassifier.__new__(DAGformerLineGraphClassifier)
    classifier.config = DAGformerConfig(hidden_channels=3, use_edge_loss=False)
    proj = nn.Linear(2, 3)

    def _encode_graph_slice(features, _edge_index):
        return proj(features), []

    classifier._encode_graph_slice = _encode_graph_slice
    node_features = torch.randn(4, 2)
    edge_index = torch.empty(2, 0, dtype=torch.long)

    hidden, edge_losses = classifier._encode_graph_slice_for_prompt_pool(
        node_features,
        edge_index,
    )
    hidden.square().sum().backward()

    assert edge_losses == []
    assert proj.weight.grad is not None


def test_dagformer_line_graph_classifier_processes_each_valid_slice_before_pooling() -> None:
    class _RecordingClassifier(DAGformerLineGraphClassifier):
        def __init__(self) -> None:
            super().__init__(
                input_dim=4,
                config=DAGformerConfig(
                    hidden_channels=4,
                    out_channels=1,
                    num_layers=1,
                    num_heads=2,
                    dropout=0.0,
                    nb_random_features=4,
                    use_gumbel=False,
                    use_edge_loss=False,
                ),
            )
            self.recorded_slices: list[torch.Tensor] = []

        def _encode_graph_slice(self, node_features: torch.Tensor, edge_index: torch.Tensor):
            del edge_index
            self.recorded_slices.append(node_features.detach().clone())
            return node_features, []

    prompt_pool = _demo_prompt_pool()
    prompt_pool = DensePromptPool(
        pool=prompt_pool.pool,
        line_graph=prompt_pool.line_graph,
        dense_features=prompt_pool.dense_features.unsqueeze(1).repeat(1, 2, 1, 1),
        node_labels=prompt_pool.node_labels,
        original_edge_index=prompt_pool.original_edge_index,
        position_mask=torch.tensor([[1, 0], [1, 1]], dtype=torch.bool),
        clean_inputs=prompt_pool.clean_inputs,
        corrupt_inputs=prompt_pool.corrupt_inputs,
    )
    model = _RecordingClassifier()

    logits, edge_losses = model.forward_prompt_pool(prompt_pool)

    assert logits.shape == (3, 1)
    assert edge_losses == []
    assert len(model.recorded_slices) == 1
    recorded_contexts = model.recorded_slices[0].reshape(
        3,
        prompt_pool.dense_features.shape[2],
        prompt_pool.dense_features.shape[3],
    )
    torch.testing.assert_close(recorded_contexts[0], prompt_pool.dense_features[0, 0])
    torch.testing.assert_close(recorded_contexts[1], prompt_pool.dense_features[1, 0])
    torch.testing.assert_close(recorded_contexts[2], prompt_pool.dense_features[1, 1])


def test_structural_slice_direct_path_preserves_parameter_gradients_without_input_grads() -> None:
    classifier = StructuralHeterographDAGformerClassifier.__new__(
        StructuralHeterographDAGformerClassifier
    )
    classifier.backbone = SimpleNamespace(
        config=DAGformerConfig(hidden_channels=3, use_edge_loss=False)
    )
    node_proj = nn.Linear(2, 3)
    edge_proj = nn.Linear(5, 3)

    def _encode_structural_graph_slice(_structural_graph, node_features, edge_features):
        return node_proj(node_features) + edge_proj(edge_features), []

    classifier._encode_structural_graph_slice = _encode_structural_graph_slice
    structural_graph = object()
    node_features = torch.randn(4, 2)
    edge_features = torch.randn(4, 5)

    hidden, edge_losses = classifier._encode_structural_graph_slice_for_prompt_pool(
        structural_graph,
        node_features,
        edge_features,
    )
    hidden.square().sum().backward()

    assert edge_losses == []
    assert node_proj.weight.grad is not None
    assert edge_proj.weight.grad is not None


def test_structural_heterograph_dagformer_classifier_runs_forward() -> None:
    raw_graph = _demo_raw_graph()
    structural_graph = build_structural_heterograph(raw_graph)
    node_features = torch.tensor(
        [[
            [[1.0, 0.0, 0.5, 0.0], [0.0, 1.0, 0.5, 0.0], [0.2, 0.2, 1.0, 0.0]],
            [[0.8, 0.1, 0.5, 0.0], [0.1, 0.9, 0.5, 0.0], [0.2, 0.3, 1.0, 0.0]],
        ]],
        dtype=torch.float32,
    )
    edge_features = torch.tensor(
        [[
            [[0.5, 0.0, 1.0, 0.0], [0.0, 0.5, 1.0, 0.0]],
            [[0.4, 0.1, 1.0, 0.0], [0.1, 0.4, 1.0, 0.0]],
        ]],
        dtype=torch.float32,
    )
    model = StructuralHeterographDAGformerClassifier(
        input_dim=4,
        config=DAGformerConfig(
            hidden_channels=8,
            out_channels=1,
            num_layers=1,
            num_heads=2,
            dropout=0.0,
            nb_random_features=4,
            use_gumbel=False,
            use_edge_loss=False,
        ),
        num_pre_relation_layers=1,
        num_post_relation_layers=1,
    )

    logits, edge_losses = model.forward_structural_heterograph_prompt_features(
        structural_graph=structural_graph,
        node_features=node_features,
        edge_features=edge_features,
        position_mask=torch.tensor([[True, True]], dtype=torch.bool),
    )

    assert logits.shape == (raw_graph.num_edges, 1)
    assert edge_losses == []


@pytest.mark.parametrize(
    "graph_connectivity",
    [
        GRAPH_CONNECTIVITY_OBSERVED,
        GRAPH_CONNECTIVITY_NO_EDGES,
        GRAPH_CONNECTIVITY_COMPLETE_DAG,
    ],
)
def test_factorized_structural_dagformer_runs_all_candidate_a_masks(
    graph_connectivity: str,
) -> None:
    raw_graph = _demo_raw_graph()
    structural_graph = build_structural_heterograph(
        raw_graph,
        graph_connectivity=graph_connectivity,
        materialize_complete_dag=False,
    )
    node_features = torch.randn(1, 1, raw_graph.num_nodes, 4)
    edge_features = torch.randn(1, 1, raw_graph.num_edges, 4)
    model = StructuralHeterographDAGformerClassifier(
        input_dim=4,
        config=_candidate_a_dagformer_config(
            hidden_channels=8,
            out_channels=1,
            num_layers=1,
            num_heads=2,
            dropout=0.0,
        ),
        num_pre_relation_layers=1,
        num_post_relation_layers=1,
    )
    logits, edge_losses = model.forward_structural_heterograph_prompt_features(
        structural_graph=structural_graph,
        node_features=node_features,
        edge_features=edge_features,
        position_mask=torch.tensor([[True]], dtype=torch.bool),
    )
    assert logits.shape == (raw_graph.num_edges, 1)
    assert edge_losses == []
    assert torch.isfinite(logits).all()


def test_factorized_structural_complete_dag_eval_cap_preserves_output_and_order(
) -> None:
    torch.manual_seed(17)
    raw_graph = _demo_raw_graph()
    structural_graph = build_structural_heterograph(
        raw_graph,
        graph_connectivity=GRAPH_CONNECTIVITY_COMPLETE_DAG,
        materialize_complete_dag=False,
    )
    node_features = torch.randn(2, 3, raw_graph.num_nodes, 4)
    edge_features = torch.randn(2, 3, raw_graph.num_edges, 4)
    flat_node_features = node_features.reshape(6, raw_graph.num_nodes, 4)
    for context_index in range(6):
        flat_node_features[context_index, 0, 0] = float(context_index)
    position_mask = torch.tensor(
        [[True, False, True], [True, True, True]],
        dtype=torch.bool,
    )
    reference = StructuralHeterographDAGformerClassifier(
        input_dim=4,
        config=_candidate_a_dagformer_config(
            hidden_channels=8,
            out_channels=1,
            num_layers=1,
            num_heads=2,
            dropout=0.0,
            max_context_edges_per_batch=1_000_000,
            complete_dag_eval_contexts_per_batch=0,
            tau=1.0,
        ),
        num_pre_relation_layers=1,
        num_post_relation_layers=1,
    )
    capped = StructuralHeterographDAGformerClassifier(
        input_dim=4,
        config=replace(
            reference.backbone.config,
            complete_dag_eval_contexts_per_batch=2,
        ),
        num_pre_relation_layers=1,
        num_post_relation_layers=1,
    )
    capped.load_state_dict(reference.state_dict())
    reference.eval()
    capped.eval()
    observed_context_order: list[int] = []
    encode_context_batch = capped.encode_structural_prompt_pool_context_batch

    def record_context_batch(
        graph: StructuralHeterograph,
        node_chunk: torch.Tensor,
        edge_chunk: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        observed_context_order.extend(
            int(value)
            for value in node_chunk[:, 0, 0].detach().cpu().tolist()
        )
        return encode_context_batch(graph, node_chunk, edge_chunk)

    capped.encode_structural_prompt_pool_context_batch = record_context_batch
    with torch.no_grad():
        reference_logits, reference_losses = (
            reference.forward_structural_heterograph_prompt_features(
                structural_graph=structural_graph,
                node_features=node_features,
                edge_features=edge_features,
                position_mask=position_mask,
            )
        )
        capped_logits, capped_losses = (
            capped.forward_structural_heterograph_prompt_features(
                structural_graph=structural_graph,
                node_features=node_features,
                edge_features=edge_features,
                position_mask=position_mask,
            )
        )

    assert reference_losses == capped_losses == []
    assert observed_context_order == [0, 2, 3, 4, 5]
    torch.testing.assert_close(
        capped_logits,
        reference_logits,
        rtol=0.0,
        atol=torch.finfo(capped_logits.dtype).eps,
    )


def test_structural_heterograph_dagformer_classifier_uses_node_type_ids() -> None:
    torch.manual_seed(0)
    raw_graph = _demo_raw_graph()
    structural_graph = build_structural_heterograph(raw_graph)
    altered_graph = replace(
        structural_graph,
        node_type_ids=torch.tensor([0, 0, 0, 9, 9], dtype=torch.long),
    )
    node_features = torch.ones((raw_graph.num_nodes, 4), dtype=torch.float32)
    edge_features = torch.ones((raw_graph.num_edges, 4), dtype=torch.float32)
    model = StructuralHeterographDAGformerClassifier(
        input_dim=4,
        config=DAGformerConfig(
            hidden_channels=8,
            out_channels=1,
            num_layers=1,
            num_heads=2,
            dropout=0.0,
            nb_random_features=4,
            use_gumbel=False,
            use_edge_loss=False,
        ),
        num_pre_relation_layers=1,
        num_post_relation_layers=1,
    )
    with torch.no_grad():
        model.node_type_embedding.weight.zero_()
        model.node_type_embedding.weight[0].copy_(
            torch.tensor([0.25, 0.0, -0.25, 0.5], dtype=torch.float32)
        )
        model.node_type_embedding.weight[9].copy_(
            torch.tensor([1.5, 0.5, -0.5, 0.0], dtype=torch.float32)
        )

    base_initialized = model._initialize_graph_slice(
        structural_graph,
        node_features=node_features,
        edge_features=edge_features,
    )
    altered_initialized = model._initialize_graph_slice(
        altered_graph,
        node_features=node_features,
        edge_features=edge_features,
    )

    assert not torch.allclose(base_initialized, altered_initialized)


def test_structural_heterograph_dagformer_classifier_logits_depend_on_relation_types() -> None:
    raw_graph = _demo_raw_graph()
    structural_graph = build_structural_heterograph(raw_graph)
    altered_graph = replace(
        structural_graph,
        message_passing_relation_type=structural_graph.message_passing_relation_type.roll(1),
    )
    node_features = torch.tensor(
        [[
            [[1.0, 0.0, 0.5, 0.0], [0.0, 1.0, 0.5, 0.0], [0.2, 0.2, 1.0, 0.0]],
            [[0.8, 0.1, 0.5, 0.0], [0.1, 0.9, 0.5, 0.0], [0.2, 0.3, 1.0, 0.0]],
        ]],
        dtype=torch.float32,
    )
    edge_features = torch.tensor(
        [[
            [[0.5, 0.0, 1.0, 0.0], [0.0, 0.5, 1.0, 0.0]],
            [[0.4, 0.1, 1.0, 0.0], [0.1, 0.4, 1.0, 0.0]],
        ]],
        dtype=torch.float32,
    )
    model = StructuralHeterographDAGformerClassifier(
        input_dim=4,
        config=DAGformerConfig(
            hidden_channels=4,
            out_channels=1,
            num_layers=1,
            num_heads=2,
            dropout=0.0,
            nb_random_features=4,
            use_gumbel=False,
            use_edge_loss=False,
        ),
        num_pre_relation_layers=1,
        num_post_relation_layers=0,
    )

    with torch.no_grad():
        model.node_type_embedding.weight.zero_()
        model.input_norm = torch.nn.Identity()
        relation_layer = model.pre_relation_layers[0]
        relation_layer.message_norm = torch.nn.Identity()
        relation_layer.feedforward_norm = torch.nn.Identity()
        relation_layer.feedforward = torch.nn.Identity()
        relation_layer.self_projection.weight.zero_()
        relation_layer.self_projection.bias.zero_()
        for relation_id, projection in enumerate(relation_layer.source_projections):
            projection.weight.zero_()
            projection.weight.add_(torch.eye(4) * float(relation_id + 1))
            projection.bias.zero_()
        for relation_id, projection in enumerate(relation_layer.target_projections):
            projection.weight.zero_()
            projection.weight.add_(torch.eye(4) * float((relation_id + 1) * 10))
            projection.bias.zero_()
        model.original_node_refinement = torch.nn.Identity()
        model.edge_node_refinement = torch.nn.Identity()
        model.output_head.weight.fill_(1.0)
        model.output_head.bias.zero_()

    def _identity_backbone(node_slice: torch.Tensor, edge_index: torch.Tensor):
        del edge_index
        return node_slice, []

    model.backbone._encode_graph_slice = _identity_backbone  # type: ignore[method-assign]

    base_logits, _ = model.forward_structural_heterograph_prompt_features(
        structural_graph=structural_graph,
        node_features=node_features,
        edge_features=edge_features,
        position_mask=torch.tensor([[True, True]], dtype=torch.bool),
    )
    altered_logits, _ = model.forward_structural_heterograph_prompt_features(
        structural_graph=altered_graph,
        node_features=node_features,
        edge_features=edge_features,
        position_mask=torch.tensor([[True, True]], dtype=torch.bool),
    )

    assert base_logits.shape == altered_logits.shape == (raw_graph.num_edges, 1)
    assert not torch.allclose(base_logits, altered_logits)


def test_structural_relation_message_passing_reaches_original_nodes_through_reverse_incidence() -> None:
    structural_graph = build_structural_heterograph(_demo_raw_graph())
    layer = HeterographRelationMessagePassingLayer(hidden_dim=4, num_relations=3)
    layer.message_norm = torch.nn.Identity()
    layer.feedforward_norm = torch.nn.Identity()
    layer.feedforward = torch.nn.Linear(4, 4)
    with torch.no_grad():
        layer.self_projection.weight.zero_()
        layer.self_projection.bias.zero_()
        layer.feedforward.weight.zero_()
        layer.feedforward.bias.zero_()
        for projection in layer.source_projections:
            projection.weight.zero_()
            projection.bias.zero_()
        for projection in layer.target_projections:
            projection.weight.zero_()
            projection.bias.zero_()
        layer.source_projections[0].weight.copy_(torch.eye(4))
        layer.source_projections[1].weight.copy_(torch.eye(4))

    hidden_states = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )

    updated = layer(
        hidden_states,
        structural_graph.message_passing_edge_index,
        structural_graph.message_passing_relation_type,
    )

    torch.testing.assert_close(updated[0], torch.tensor([1.0, 0.0, 0.0, 0.0]))
    torch.testing.assert_close(updated[1], torch.tensor([0.5, 0.5, 0.0, 0.0]))
    torch.testing.assert_close(updated[2], torch.tensor([0.0, 1.0, 0.0, 0.0]))


def test_dagformer_skips_unused_edge_attention_without_edge_loss() -> None:
    classifier = DAGformerLineGraphClassifier(
        input_dim=2,
        config=DAGformerConfig(
            hidden_channels=4,
            out_channels=1,
            num_layers=1,
            num_heads=2,
            use_bn=False,
            use_edge_loss=False,
        ),
    )
    conv = classifier.model.convs[0]
    assert getattr(conv, "_mi_skips_unused_edge_attention", False)

    def _unexpected_kernel_call(*_args, **_kwargs):
        raise AssertionError("edge-attention kernel should be skipped")

    conv.kernel_transformation = _unexpected_kernel_call
    hidden, edge_losses = classifier._encode_graph_slice(
        torch.randn(3, 2),
        torch.tensor([[0, 1], [1, 2]], dtype=torch.long),
    )

    assert hidden.shape == (3, 4)
    assert edge_losses == []


def test_dagformer_no_edges_forward_returns_finite_logits() -> None:
    classifier = DAGformerLineGraphClassifier(
        input_dim=2,
        config=DAGformerConfig(
            hidden_channels=4,
            out_channels=1,
            num_layers=1,
            num_heads=2,
            use_bn=False,
            use_gumbel=False,
            use_edge_loss=False,
        ),
    )

    logits, edge_losses = classifier(
        torch.randn(3, 2),
        torch.empty((2, 0), dtype=torch.long),
    )

    assert tuple(logits.shape) == (3, 1)
    assert edge_losses == []
    assert torch.isfinite(logits).all()


@pytest.mark.xfail(
    raises=Exception,
    strict=True,
    reason="upstream NodeFormerConv squeezes away the N=1 node axis with edge loss enabled",
)
def test_dagformer_no_edges_edge_loss_n1_currently_breaks() -> None:
    classifier = DAGformerLineGraphClassifier(
        input_dim=2,
        config=DAGformerConfig(
            hidden_channels=4,
            out_channels=1,
            num_layers=1,
            num_heads=2,
            use_bn=False,
            use_gumbel=False,
            use_edge_loss=True,
        ),
    )

    classifier._encode_graph_slice(
        torch.randn(1, 2),
        torch.empty((2, 0), dtype=torch.long),
    )


def test_dagformer_no_edges_sat_n1_training_returns_finite_outputs() -> None:
    classifier = DAGformerLineGraphClassifier(
        input_dim=2,
        config=DAGformerConfig(
            hidden_channels=4,
            out_channels=1,
            num_layers=1,
            num_heads=2,
            use_bn=False,
            use_gumbel=False,
            use_edge_loss=False,
            sat=1,
        ),
    )
    classifier.train()
    node_features = torch.randn(1, 2)
    edge_index = torch.empty((2, 0), dtype=torch.long)

    hidden_states, edge_losses = classifier._encode_graph_slice(
        node_features,
        edge_index,
    )
    logits, forward_edge_losses = classifier(node_features, edge_index)

    assert hidden_states.shape == (1, 4)
    assert edge_losses == []
    assert torch.isfinite(hidden_states).all()
    assert logits.shape == (1, 1)
    assert forward_edge_losses == []
    assert torch.isfinite(logits).all()


def test_line_graph_prompt_pool_batches_contexts_as_disconnected_union() -> None:
    classifier = DAGformerLineGraphClassifier.__new__(DAGformerLineGraphClassifier)
    nn.Module.__init__(classifier)
    classifier.config = DAGformerConfig(hidden_channels=2, out_channels=1, use_edge_loss=False)
    classifier.model = nn.Linear(1, 1)
    classifier.stub_proj = nn.Linear(1, 2, bias=False)
    classifier.component_edge_pipeline = ComponentEdgePromptClassifier(
        hidden_channels=2,
        out_channels=1,
    )
    classifier.component_edge_readout = IdentityComponentEdgeReadout(2)
    calls: list[tuple[torch.Size, torch.Tensor]] = []

    def _encode_graph_slice(features: torch.Tensor, edge_index: torch.Tensor):
        calls.append((features.shape, edge_index.detach().cpu()))
        return classifier.stub_proj(features), []

    classifier._encode_graph_slice = _encode_graph_slice
    line_graph = DirectedLineGraph(
        edge_index=torch.tensor([[0, 1], [1, 2]], dtype=torch.long),
        pivot_node_index=torch.tensor([0, 1], dtype=torch.long),
        num_nodes=4,
    )
    prompt_pool = DensePromptPool(
        pool=SimpleNamespace(value="train_support"),
        line_graph=line_graph,
        dense_features=torch.arange(2 * 3 * 4, dtype=torch.float32).reshape(2, 3, 4, 1),
        node_labels=torch.zeros(4, 1),
        original_edge_index=torch.empty(2, 0, dtype=torch.long),
        position_mask=torch.tensor(
            [
                [True, False, True],
                [False, True, True],
            ]
        ),
        clean_inputs=torch.empty(2, 0),
        corrupt_inputs=torch.empty(2, 0),
    )

    logits, edge_losses = classifier.forward_prompt_pool(prompt_pool)
    calls_after_forward = list(calls)
    logits.sum().backward()

    assert logits.shape == (4, 1)
    assert edge_losses == []
    assert classifier.stub_proj.weight.grad is not None
    assert len(calls_after_forward) == 1
    shape, edge_index = calls_after_forward[0]
    assert shape == torch.Size([16, 1])
    assert edge_index.tolist() == [
        [0, 1, 4, 5, 8, 9, 12, 13],
        [1, 2, 5, 6, 9, 10, 13, 14],
    ]


@pytest.mark.parametrize("reduce", ["mean", "sum"])
def test_line_graph_prompt_pool_streamed_eval_matches_full_4d_pooling(
    reduce: str,
) -> None:
    prompt_pool = _line_graph_prompt_pool_4d(
        torch.tensor(
            [
                [True, False, True],
                [False, False, False],
                [True, True, True],
            ]
        )
    )
    reference = _stub_line_graph_classifier(max_context_edges_per_batch=0)
    streamed_calls: list[tuple[torch.Size, torch.Tensor]] = []
    streamed = _stub_line_graph_classifier(
        max_context_edges_per_batch=12,
        calls=streamed_calls,
    )
    streamed.load_state_dict(reference.state_dict())
    reference.train()
    streamed.eval()

    with torch.no_grad():
        reference_logits, reference_edge_losses = reference.forward_prompt_pool(
            prompt_pool,
            reduce=reduce,
        )
        streamed_logits, streamed_edge_losses = streamed.forward_prompt_pool(
            prompt_pool,
            reduce=reduce,
        )

    assert reference_edge_losses == []
    assert streamed_edge_losses == []
    torch.testing.assert_close(streamed_logits, reference_logits)
    assert [shape for shape, _edge_index in streamed_calls] == [
        torch.Size([8, 1]),
        torch.Size([8, 1]),
        torch.Size([4, 1]),
    ]
    assert streamed_calls[0][1].tolist() == [[0, 1, 4, 5], [1, 2, 5, 6]]
    assert streamed_calls[1][1].tolist() == [[0, 1, 4, 5], [1, 2, 5, 6]]
    assert streamed_calls[2][1].tolist() == [[0, 1], [1, 2]]


def test_complete_dag_eval_cap_is_factorized_topology_specific_and_training_neutral() -> None:
    edge_index = torch.empty((2, 0), dtype=torch.long)
    classifier = _stub_line_graph_classifier(
        max_context_edges_per_batch=1_000_000,
        complete_dag_eval_contexts_per_batch=2,
        attention_backend="factorized",
    )
    classifier.eval()

    with torch.no_grad():
        assert classifier.prompt_pool_context_chunk_size(
            num_contexts=5,
            num_nodes=4,
            edge_index=edge_index,
            graph_connectivity=GRAPH_CONNECTIVITY_COMPLETE_DAG,
        ) == 2
        assert classifier.prompt_pool_context_chunk_size(
            num_contexts=5,
            num_nodes=4,
            edge_index=edge_index,
            graph_connectivity=GRAPH_CONNECTIVITY_OBSERVED,
        ) == 5

    classifier.train()
    assert classifier.prompt_pool_context_chunk_size(
        num_contexts=5,
        num_nodes=4,
        edge_index=edge_index,
        graph_connectivity=GRAPH_CONNECTIVITY_COMPLETE_DAG,
    ) == 5

    quadratic = _stub_line_graph_classifier(
        max_context_edges_per_batch=1_000_000,
        complete_dag_eval_contexts_per_batch=2,
    )
    quadratic.eval()
    with torch.no_grad():
        assert quadratic.prompt_pool_context_chunk_size(
            num_contexts=5,
            num_nodes=4,
            edge_index=edge_index,
            graph_connectivity=GRAPH_CONNECTIVITY_COMPLETE_DAG,
        ) == 5


@pytest.mark.parametrize("reduce", ["mean", "sum"])
def test_complete_dag_eval_cap_preserves_exact_output_and_context_order(
    reduce: str,
) -> None:
    position_mask = torch.tensor(
        [
            [True, True, True],
            [True, False, True],
        ]
    )
    prompt_pool = _line_graph_prompt_pool_4d(
        position_mask,
        graph_connectivity=GRAPH_CONNECTIVITY_COMPLETE_DAG,
    )
    reference = _stub_line_graph_classifier(
        max_context_edges_per_batch=1_000_000,
        attention_backend="factorized",
    )
    encoded_features: list[torch.Tensor] = []
    chunked = _stub_line_graph_classifier(
        max_context_edges_per_batch=1_000_000,
        complete_dag_eval_contexts_per_batch=2,
        attention_backend="factorized",
        encoded_features=encoded_features,
    )
    chunked.load_state_dict(reference.state_dict())
    reference.eval()
    chunked.eval()

    with torch.no_grad():
        reference_logits, reference_losses = reference.forward_prompt_pool(
            prompt_pool,
            reduce=reduce,
        )
        chunked_logits, chunked_losses = chunked.forward_prompt_pool(
            prompt_pool,
            reduce=reduce,
        )

    assert reference_losses == []
    assert chunked_losses == []
    assert torch.equal(chunked_logits, reference_logits)
    assert [int(features.shape[0] // 4) for features in encoded_features] == [2, 2, 1]
    encoded_contexts = torch.cat(
        [features.reshape(-1, 4, 1) for features in encoded_features],
        dim=0,
    )
    flat_contexts = prompt_pool.dense_features.reshape(-1, 4, 1)
    expected_indices = position_mask.reshape(-1).nonzero(as_tuple=False).flatten()
    assert torch.equal(
        encoded_contexts,
        flat_contexts.index_select(0, expected_indices),
    )


def test_line_graph_prompt_pool_chunked_training_matches_full_batch_gradients() -> None:
    prompt_pool = _line_graph_prompt_pool_4d(
        torch.tensor(
            [
                [True, False, True],
                [False, False, False],
                [True, True, True],
            ]
        )
    )
    reference = _stub_line_graph_classifier(max_context_edges_per_batch=0)
    chunked = _stub_line_graph_classifier(max_context_edges_per_batch=12)
    chunked.load_state_dict(reference.state_dict())
    reference.train()
    chunked.train()

    reference_logits, reference_losses = reference.forward_prompt_pool(prompt_pool)
    chunked_logits, chunked_losses = chunked.forward_prompt_pool(prompt_pool)
    reference_logits.square().sum().backward()
    chunked_logits.square().sum().backward()

    assert reference_losses == []
    assert chunked_losses == []
    torch.testing.assert_close(chunked_logits, reference_logits)
    reference_parameters = dict(reference.named_parameters())
    for name, parameter in chunked.named_parameters():
        torch.testing.assert_close(parameter.grad, reference_parameters[name].grad)


def test_line_graph_prompt_pool_streamed_eval_handles_empty_position_mask() -> None:
    prompt_pool = _line_graph_prompt_pool_4d(torch.zeros(2, 3, dtype=torch.bool))
    reference = _stub_line_graph_classifier(max_context_edges_per_batch=0)
    streamed_calls: list[tuple[torch.Size, torch.Tensor]] = []
    streamed = _stub_line_graph_classifier(
        max_context_edges_per_batch=12,
        calls=streamed_calls,
    )
    streamed.load_state_dict(reference.state_dict())
    reference.train()
    streamed.eval()

    with torch.no_grad():
        reference_logits, reference_edge_losses = reference.forward_prompt_pool(prompt_pool)
        streamed_logits, streamed_edge_losses = streamed.forward_prompt_pool(prompt_pool)

    assert reference_edge_losses == []
    assert streamed_edge_losses == []
    torch.testing.assert_close(streamed_logits, reference_logits)
    assert streamed_calls == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_line_graph_prompt_pool_streamed_eval_moves_cpu_prompt_pool_in_chunks() -> None:
    prompt_pool = _line_graph_prompt_pool_4d(
        torch.tensor(
            [
                [True, False, True],
                [False, False, False],
                [True, True, True],
            ]
        )
    )
    streamed_calls: list[tuple[torch.Size, torch.Tensor]] = []
    feature_devices: list[torch.device] = []
    streamed = _stub_line_graph_classifier(
        max_context_edges_per_batch=12,
        calls=streamed_calls,
        feature_devices=feature_devices,
    ).to("cuda")
    streamed.eval()

    with torch.no_grad():
        streamed_logits, streamed_edge_losses = streamed.forward_prompt_pool(prompt_pool)

    assert streamed_edge_losses == []
    assert streamed_logits.device.type == "cuda"
    assert prompt_pool.dense_features.device.type == "cpu"
    assert [shape for shape, _edge_index in streamed_calls] == [
        torch.Size([8, 1]),
        torch.Size([8, 1]),
        torch.Size([4, 1]),
    ]
    assert {device.type for device in feature_devices} == {"cuda"}


def test_line_graph_context_batch_bounds_disconnected_union_edges() -> None:
    classifier = DAGformerLineGraphClassifier.__new__(DAGformerLineGraphClassifier)
    nn.Module.__init__(classifier)
    classifier.config = DAGformerConfig(
        hidden_channels=2,
        out_channels=1,
        use_edge_loss=False,
        dropout=0.0,
        use_bn=False,
        use_gumbel=False,
        max_context_edges_per_batch=12,
    )
    classifier.model = nn.Linear(1, 1)
    classifier.stub_proj = nn.Linear(1, 2, bias=False)
    calls: list[tuple[torch.Size, torch.Tensor]] = []

    def _encode_graph_slice_for_prompt_pool(
        features: torch.Tensor,
        edge_index: torch.Tensor,
    ):
        calls.append((features.shape, edge_index.detach().cpu()))
        return classifier.stub_proj(features), []

    classifier._encode_graph_slice_for_prompt_pool = _encode_graph_slice_for_prompt_pool
    edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)

    hidden, edge_losses = classifier._encode_graph_context_batch(
        torch.arange(5 * 4, dtype=torch.float32).reshape(5, 4, 1),
        edge_index,
    )

    assert hidden.shape == (5, 4, 2)
    assert edge_losses == []
    assert [shape for shape, _edge_index in calls] == [
        torch.Size([8, 1]),
        torch.Size([8, 1]),
        torch.Size([4, 1]),
    ]
    assert calls[0][1].tolist() == [[0, 1, 4, 5], [1, 2, 5, 6]]
    assert calls[2][1].tolist() == [[0, 1], [1, 2]]


def test_line_graph_context_batch_chunks_complete_dag_edge_scaling() -> None:
    classifier = DAGformerLineGraphClassifier.__new__(DAGformerLineGraphClassifier)
    nn.Module.__init__(classifier)
    classifier.config = DAGformerConfig(
        hidden_channels=2,
        out_channels=1,
        use_edge_loss=False,
        dropout=0.0,
        use_bn=False,
        use_gumbel=False,
        max_context_edges_per_batch=50,
    )
    classifier.model = nn.Linear(1, 1)
    classifier.stub_proj = nn.Linear(1, 2, bias=False)
    calls: list[tuple[torch.Size, torch.Tensor]] = []

    def _encode_graph_slice_for_prompt_pool(features: torch.Tensor, edge_index: torch.Tensor):
        calls.append((features.shape, edge_index.detach().cpu()))
        return classifier.stub_proj(features), []

    classifier._encode_graph_slice_for_prompt_pool = _encode_graph_slice_for_prompt_pool
    edge_index = complete_dag_edge_index_from_order(tuple(range(10)))

    hidden, edge_losses = classifier._encode_graph_context_batch(
        torch.arange(4 * 10, dtype=torch.float32).reshape(4, 10, 1),
        edge_index,
    )

    assert hidden.shape == (4, 10, 2)
    assert edge_losses == []
    assert int(edge_index.shape[1]) == 45
    assert [shape for shape, _edge_index in calls] == [torch.Size([10, 1])] * 4
    assert [int(call_edges.shape[1]) for _shape, call_edges in calls] == [45] * 4
    assert all(int(call_edges.max().item()) == 9 for _shape, call_edges in calls)


@pytest.mark.parametrize("use_gumbel", [False, True])
def test_line_graph_layernorm_and_gumbel_flags_do_not_force_full_context_batch(
    use_gumbel: bool,
) -> None:
    classifier = DAGformerLineGraphClassifier.__new__(DAGformerLineGraphClassifier)
    nn.Module.__init__(classifier)
    classifier.config = DAGformerConfig(
        hidden_channels=2,
        out_channels=1,
        use_edge_loss=False,
        dropout=0.0,
        use_bn=True,
        use_gumbel=use_gumbel,
        max_context_edges_per_batch=12,
    )
    classifier.model = nn.Linear(1, 1)
    classifier.stub_proj = nn.Linear(1, 2, bias=False)
    calls: list[tuple[torch.Size, torch.Tensor]] = []

    def _encode_graph_slice_for_prompt_pool(features: torch.Tensor, edge_index: torch.Tensor):
        calls.append((features.shape, edge_index.detach().cpu()))
        return classifier.stub_proj(features), []

    classifier._encode_graph_slice_for_prompt_pool = _encode_graph_slice_for_prompt_pool
    edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)

    hidden, edge_losses = classifier._encode_graph_context_batch(
        torch.arange(5 * 4, dtype=torch.float32).reshape(5, 4, 1),
        edge_index,
    )

    assert hidden.shape == (5, 4, 2)
    assert edge_losses == []
    assert [shape for shape, _edge_index in calls] == [
        torch.Size([8, 1]),
        torch.Size([8, 1]),
        torch.Size([4, 1]),
    ]


def test_line_graph_context_microbatching_rejects_nonseparable_training_config() -> None:
    classifier = DAGformerLineGraphClassifier.__new__(DAGformerLineGraphClassifier)
    nn.Module.__init__(classifier)
    classifier.config = DAGformerConfig(
        hidden_channels=2,
        out_channels=1,
        use_edge_loss=False,
        max_context_edges_per_batch=12,
    )
    classifier.model = nn.Linear(1, 1)
    edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)

    with pytest.raises(ValueError, match="context microbatching would change"):
        classifier._encode_graph_context_batch(
            torch.arange(5 * 4, dtype=torch.float32).reshape(5, 4, 1),
            edge_index,
        )


def test_structural_prompt_pool_batches_contexts_as_disconnected_union() -> None:
    backbone = DAGformerLineGraphClassifier.__new__(DAGformerLineGraphClassifier)
    nn.Module.__init__(backbone)
    backbone.config = DAGformerConfig(hidden_channels=2, out_channels=1, use_edge_loss=False)
    backbone.model = nn.Linear(1, 1)
    backbone.stub_proj = nn.Linear(1, 2, bias=False)
    backbone.component_edge_pipeline = ComponentEdgePromptClassifier(
        hidden_channels=2,
        out_channels=1,
    )
    backbone.component_edge_readout = IdentityComponentEdgeReadout(2)
    calls: list[tuple[torch.Size, torch.Tensor]] = []

    def _encode_graph_slice(features: torch.Tensor, edge_index: torch.Tensor):
        calls.append((features.shape, edge_index.detach().cpu()))
        return backbone.stub_proj(features), []

    backbone._encode_graph_slice = _encode_graph_slice
    classifier = StructuralHeterographDAGformerClassifier.__new__(
        StructuralHeterographDAGformerClassifier
    )
    nn.Module.__init__(classifier)
    classifier.backbone = backbone
    classifier.use_node_type_embedding = False
    classifier.node_type_embedding = None
    classifier.input_norm = nn.Identity()
    classifier.pre_relation_layers = nn.ModuleList()
    classifier.post_relation_layers = nn.ModuleList()
    classifier.original_node_refinement = _ZeroModule()
    classifier.edge_node_refinement = _ZeroModule()
    classifier.component_edge_readout = IndexedComponentEdgeReadout(2)
    structural_graph = StructuralHeterograph(
        edge_index=torch.tensor([[0, 1, 2], [2, 3, 4]], dtype=torch.long),
        relation_type=torch.tensor([0, 1, 2], dtype=torch.long),
        message_passing_edge_index=torch.tensor([[0, 2], [2, 4]], dtype=torch.long),
        message_passing_relation_type=torch.tensor([0, 2], dtype=torch.long),
        node_type_ids=torch.zeros(5, dtype=torch.long),
        num_nodes=5,
        num_original_nodes=2,
        num_edge_nodes=3,
        original_node_indices=torch.tensor([0, 1], dtype=torch.long),
        edge_node_indices=torch.tensor([2, 3, 4], dtype=torch.long),
    )

    logits, edge_losses = classifier.forward_structural_heterograph_prompt_features(
        structural_graph=structural_graph,
        node_features=torch.arange(2 * 2 * 2, dtype=torch.float32).reshape(2, 2, 2, 1),
        edge_features=torch.arange(2 * 2 * 3, dtype=torch.float32).reshape(2, 2, 3, 1),
        position_mask=torch.tensor(
            [
                [True, False],
                [True, True],
            ]
        ),
    )
    calls_after_forward = list(calls)
    logits.sum().backward()

    assert logits.shape == (3, 1)
    assert edge_losses == []
    assert backbone.stub_proj.weight.grad is not None
    assert len(calls_after_forward) == 1
    shape, edge_index = calls_after_forward[0]
    assert shape == torch.Size([15, 1])
    assert edge_index.tolist() == [
        [0, 1, 2, 5, 6, 7, 10, 11, 12],
        [2, 3, 4, 7, 8, 9, 12, 13, 14],
    ]


@pytest.mark.parametrize(
    ("reduce", "expected"),
    [
        ("mean", [[7.0], [14.5]]),
        ("sum", [[28.0], [58.0]]),
    ],
)
def test_structural_prompt_pool_deepsets_pooling_matches_nested_oracle(
    reduce: str,
    expected: list[list[float]],
) -> None:
    backbone = _PublicPromptPoolBackbone(hidden_channels=1)
    assert not hasattr(backbone, "_prompt_pool_reducer")
    assert not hasattr(backbone, "position_pool")
    assert not hasattr(backbone, "support_pool")
    assert not hasattr(backbone, "model")
    classifier = StructuralHeterographDAGformerClassifier.__new__(
        StructuralHeterographDAGformerClassifier
    )
    nn.Module.__init__(classifier)
    classifier.backbone = backbone
    classifier.component_edge_readout = IndexedComponentEdgeReadout(1)
    structural_graph = StructuralHeterograph(
        edge_index=torch.empty((2, 0), dtype=torch.long),
        relation_type=torch.empty(0, dtype=torch.long),
        message_passing_edge_index=torch.empty((2, 0), dtype=torch.long),
        message_passing_relation_type=torch.empty(0, dtype=torch.long),
        node_type_ids=torch.zeros(3, dtype=torch.long),
        num_nodes=3,
        num_original_nodes=1,
        num_edge_nodes=2,
        original_node_indices=torch.tensor([0], dtype=torch.long),
        edge_node_indices=torch.tensor([1, 2], dtype=torch.long),
    )
    position_mask = torch.tensor(
        [
            [True, False, True],
            [False, False, False],
            [True, True, False],
        ]
    )
    node_features = torch.zeros(3, 3, 1, 1)
    edge_features = torch.tensor(
        [
            [
                [[10.0], [2.0]],
                [[999.0], [999.0]],
                [[14.0], [6.0]],
            ],
            [
                [[1000.0], [1000.0]],
                [[2000.0], [2000.0]],
                [[3000.0], [3000.0]],
            ],
            [
                [[0.0], [20.0]],
                [[4.0], [30.0]],
                [[999.0], [999.0]],
            ],
        ]
    )
    encoded_edge_features: list[torch.Tensor] = []

    def _encode_structural_graph_context_batch(
        _structural_graph: StructuralHeterograph,
        valid_node_features: torch.Tensor,
        valid_edge_features: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        encoded_edge_features.append(valid_edge_features.detach().clone())
        original_hidden = torch.zeros(
            valid_node_features.shape[0],
            1,
            1,
            dtype=valid_edge_features.dtype,
            device=valid_edge_features.device,
        )
        return torch.cat((original_hidden, valid_edge_features), dim=1), []

    classifier._encode_structural_graph_context_batch = _encode_structural_graph_context_batch

    logits, edge_losses = classifier.forward_structural_heterograph_prompt_features(
        structural_graph=structural_graph,
        node_features=node_features,
        edge_features=edge_features,
        position_mask=position_mask,
        reduce=reduce,
    )

    assert edge_losses == []
    torch.testing.assert_close(logits, torch.tensor(expected))
    torch.testing.assert_close(
        encoded_edge_features[0],
        edge_features[position_mask],
    )


def test_structural_prompt_pool_streamed_eval_matches_materialized_pooling() -> None:
    backbone = _PublicPromptPoolBackbone(hidden_channels=1)
    assert not hasattr(backbone, "_prompt_pool_reducer")
    assert not hasattr(backbone, "position_pool")
    assert not hasattr(backbone, "support_pool")
    assert not hasattr(backbone, "model")
    classifier = StructuralHeterographDAGformerClassifier.__new__(
        StructuralHeterographDAGformerClassifier
    )
    nn.Module.__init__(classifier)
    classifier.backbone = backbone
    classifier.component_edge_readout = IndexedComponentEdgeReadout(1)
    structural_graph = StructuralHeterograph(
        edge_index=torch.empty((2, 0), dtype=torch.long),
        relation_type=torch.empty(0, dtype=torch.long),
        message_passing_edge_index=torch.empty((2, 0), dtype=torch.long),
        message_passing_relation_type=torch.empty(0, dtype=torch.long),
        node_type_ids=torch.zeros(3, dtype=torch.long),
        num_nodes=3,
        num_original_nodes=1,
        num_edge_nodes=2,
        original_node_indices=torch.tensor([0], dtype=torch.long),
        edge_node_indices=torch.tensor([1, 2], dtype=torch.long),
    )
    position_mask = torch.tensor(
        [
            [True, False, True],
            [False, False, False],
            [True, True, False],
        ]
    )
    node_features = torch.zeros(3, 3, 1, 1)
    edge_features = torch.tensor(
        [
            [
                [[10.0], [2.0]],
                [[999.0], [999.0]],
                [[14.0], [6.0]],
            ],
            [
                [[1000.0], [1000.0]],
                [[2000.0], [2000.0]],
                [[3000.0], [3000.0]],
            ],
            [
                [[0.0], [20.0]],
                [[4.0], [30.0]],
                [[999.0], [999.0]],
            ],
        ]
    )
    encoded_context_counts: list[int] = []

    def _encode_structural_graph_context_batch(
        _structural_graph: StructuralHeterograph,
        valid_node_features: torch.Tensor,
        valid_edge_features: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        encoded_context_counts.append(int(valid_edge_features.shape[0]))
        original_hidden = torch.zeros(
            valid_node_features.shape[0],
            1,
            1,
            dtype=valid_edge_features.dtype,
            device=valid_edge_features.device,
        )
        return torch.cat((original_hidden, valid_edge_features), dim=1), []

    classifier._encode_structural_graph_context_batch = _encode_structural_graph_context_batch
    classifier._eval_context_chunk_size = lambda **_kwargs: 2

    classifier.train()
    reference_logits, reference_losses = classifier.forward_structural_heterograph_prompt_features(
        structural_graph=structural_graph,
        node_features=node_features,
        edge_features=edge_features,
        position_mask=position_mask,
        reduce="mean",
    )
    classifier.eval()
    with torch.no_grad():
        streamed_logits, streamed_losses = classifier.forward_structural_heterograph_prompt_features(
            structural_graph=structural_graph,
            node_features=node_features,
            edge_features=edge_features,
            position_mask=position_mask,
            reduce="mean",
        )

    assert reference_losses == []
    assert streamed_losses == []
    torch.testing.assert_close(streamed_logits, reference_logits)
    assert encoded_context_counts == [4, 2, 2]


def test_structural_prompt_pool_chunked_training_matches_full_batch_gradients() -> None:
    def _classifier(max_context_edges_per_batch: int) -> StructuralHeterographDAGformerClassifier:
        backbone = DAGformerLineGraphClassifier.__new__(DAGformerLineGraphClassifier)
        nn.Module.__init__(backbone)
        backbone.config = DAGformerConfig(
            hidden_channels=2,
            out_channels=1,
            use_edge_loss=False,
            dropout=0.0,
            use_bn=True,
            use_gumbel=True,
            max_context_edges_per_batch=max_context_edges_per_batch,
        )
        backbone.model = nn.Linear(1, 1)
        backbone.stub_proj = nn.Linear(1, 2, bias=False)
        backbone.component_edge_pipeline = ComponentEdgePromptClassifier(
            hidden_channels=2,
            out_channels=1,
        )
        backbone.component_edge_readout = IdentityComponentEdgeReadout(2)

        def _encode_graph_slice_for_prompt_pool(
            features: torch.Tensor,
            edge_index: torch.Tensor,
        ):
            del edge_index
            return backbone.stub_proj(features), []

        backbone._encode_graph_slice_for_prompt_pool = _encode_graph_slice_for_prompt_pool
        classifier = StructuralHeterographDAGformerClassifier.__new__(
            StructuralHeterographDAGformerClassifier
        )
        nn.Module.__init__(classifier)
        classifier.backbone = backbone
        classifier.use_node_type_embedding = False
        classifier.node_type_embedding = None
        classifier.input_norm = nn.Identity()
        classifier.pre_relation_layers = nn.ModuleList()
        classifier.post_relation_layers = nn.ModuleList()
        classifier.original_node_refinement = _ZeroModule()
        classifier.edge_node_refinement = _ZeroModule()
        classifier.component_edge_readout = IndexedComponentEdgeReadout(2)
        return classifier

    structural_graph = StructuralHeterograph(
        edge_index=torch.tensor([[0, 1, 2], [2, 3, 4]], dtype=torch.long),
        relation_type=torch.tensor([0, 1, 2], dtype=torch.long),
        message_passing_edge_index=torch.tensor([[0, 2], [2, 4]], dtype=torch.long),
        message_passing_relation_type=torch.tensor([0, 2], dtype=torch.long),
        node_type_ids=torch.zeros(5, dtype=torch.long),
        num_nodes=5,
        num_original_nodes=2,
        num_edge_nodes=3,
        original_node_indices=torch.tensor([0, 1], dtype=torch.long),
        edge_node_indices=torch.tensor([2, 3, 4], dtype=torch.long),
    )
    node_features = torch.arange(3 * 2 * 2, dtype=torch.float32).reshape(3, 2, 2, 1)
    edge_features = torch.arange(3 * 2 * 3, dtype=torch.float32).reshape(3, 2, 3, 1)
    position_mask = torch.tensor(
        [
            [True, False],
            [True, True],
            [False, True],
        ]
    )
    reference = _classifier(max_context_edges_per_batch=0)
    chunked = _classifier(max_context_edges_per_batch=16)
    chunked.load_state_dict(reference.state_dict())
    reference.train()
    chunked.train()

    reference_logits, reference_losses = reference.forward_structural_heterograph_prompt_features(
        structural_graph=structural_graph,
        node_features=node_features,
        edge_features=edge_features,
        position_mask=position_mask,
    )
    chunked_logits, chunked_losses = chunked.forward_structural_heterograph_prompt_features(
        structural_graph=structural_graph,
        node_features=node_features,
        edge_features=edge_features,
        position_mask=position_mask,
    )
    reference_logits.square().sum().backward()
    chunked_logits.square().sum().backward()

    assert reference_losses == []
    assert chunked_losses == []
    torch.testing.assert_close(chunked_logits, reference_logits)
    reference_parameters = dict(reference.named_parameters())
    for name, parameter in chunked.named_parameters():
        torch.testing.assert_close(parameter.grad, reference_parameters[name].grad)


def test_structural_complete_dag_eval_uses_same_authenticated_context_cap() -> None:
    backbone = DAGformerLineGraphClassifier.__new__(DAGformerLineGraphClassifier)
    nn.Module.__init__(backbone)
    backbone.config = _candidate_a_dagformer_config(
        hidden_channels=2,
        out_channels=1,
        dropout=0.0,
        use_bn=False,
        max_context_edges_per_batch=1_000_000,
        complete_dag_eval_contexts_per_batch=2,
        tau=1.0,
    )
    classifier = StructuralHeterographDAGformerClassifier.__new__(
        StructuralHeterographDAGformerClassifier
    )
    nn.Module.__init__(classifier)
    classifier.backbone = backbone
    structural_graph = StructuralHeterograph(
        edge_index=torch.empty((2, 0), dtype=torch.long),
        relation_type=torch.empty(0, dtype=torch.long),
        message_passing_edge_index=torch.empty((2, 0), dtype=torch.long),
        message_passing_relation_type=torch.empty(0, dtype=torch.long),
        node_type_ids=torch.zeros(5, dtype=torch.long),
        num_nodes=5,
        num_original_nodes=2,
        num_edge_nodes=3,
        original_node_indices=torch.tensor([0, 1], dtype=torch.long),
        edge_node_indices=torch.tensor([2, 3, 4], dtype=torch.long),
        graph_connectivity=GRAPH_CONNECTIVITY_COMPLETE_DAG,
        topological_order=torch.arange(5, dtype=torch.long),
        complete_dag_materialized=False,
    )
    classifier.eval()

    with torch.no_grad():
        assert classifier.prompt_pool_context_chunk_size(
            num_contexts=5,
            structural_graph=structural_graph,
        ) == 2

    classifier.train()
    assert classifier.prompt_pool_context_chunk_size(
        num_contexts=5,
        structural_graph=structural_graph,
    ) == 5


def test_structural_context_batch_bounds_disconnected_union_edges() -> None:
    backbone = DAGformerLineGraphClassifier.__new__(DAGformerLineGraphClassifier)
    nn.Module.__init__(backbone)
    backbone.config = DAGformerConfig(
        hidden_channels=2,
        out_channels=1,
        use_edge_loss=False,
        dropout=0.0,
        use_bn=False,
        use_gumbel=False,
        max_context_edges_per_batch=16,
    )
    backbone.model = nn.Linear(1, 1)
    backbone.stub_proj = nn.Linear(1, 2, bias=False)
    calls: list[tuple[torch.Size, torch.Tensor]] = []

    def _encode_graph_slice_for_prompt_pool(features: torch.Tensor, edge_index: torch.Tensor):
        calls.append((features.shape, edge_index.detach().cpu()))
        return backbone.stub_proj(features), []

    backbone._encode_graph_slice_for_prompt_pool = _encode_graph_slice_for_prompt_pool
    classifier = StructuralHeterographDAGformerClassifier.__new__(
        StructuralHeterographDAGformerClassifier
    )
    nn.Module.__init__(classifier)
    classifier.backbone = backbone
    classifier.use_node_type_embedding = False
    classifier.node_type_embedding = None
    classifier.input_norm = nn.Identity()
    classifier.pre_relation_layers = nn.ModuleList()
    classifier.post_relation_layers = nn.ModuleList()
    classifier.original_node_refinement = _ZeroModule()
    classifier.edge_node_refinement = _ZeroModule()
    classifier.component_edge_readout = IndexedComponentEdgeReadout(2)
    structural_graph = StructuralHeterograph(
        edge_index=torch.tensor([[0, 1, 2], [2, 3, 4]], dtype=torch.long),
        relation_type=torch.tensor([0, 1, 2], dtype=torch.long),
        message_passing_edge_index=torch.tensor([[0, 2], [2, 4]], dtype=torch.long),
        message_passing_relation_type=torch.tensor([0, 2], dtype=torch.long),
        node_type_ids=torch.zeros(5, dtype=torch.long),
        num_nodes=5,
        num_original_nodes=2,
        num_edge_nodes=3,
        original_node_indices=torch.tensor([0, 1], dtype=torch.long),
        edge_node_indices=torch.tensor([2, 3, 4], dtype=torch.long),
    )

    hidden, edge_losses = classifier._encode_structural_graph_context_batch(
        structural_graph,
        node_features=torch.arange(3 * 2 * 1, dtype=torch.float32).reshape(3, 2, 1),
        edge_features=torch.arange(3 * 3 * 1, dtype=torch.float32).reshape(3, 3, 1),
    )

    assert hidden.shape == (3, 5, 2)
    assert edge_losses == []
    assert [shape for shape, _edge_index in calls] == [
        torch.Size([10, 1]),
        torch.Size([5, 1]),
    ]
    assert calls[0][1].tolist() == [[0, 1, 2, 5, 6, 7], [2, 3, 4, 7, 8, 9]]
    assert calls[1][1].tolist() == [[0, 1, 2], [2, 3, 4]]


@pytest.mark.parametrize("use_gumbel", [False, True])
def test_structural_layernorm_and_gumbel_flags_do_not_force_full_context_batch(
    use_gumbel: bool,
) -> None:
    backbone = DAGformerLineGraphClassifier.__new__(DAGformerLineGraphClassifier)
    nn.Module.__init__(backbone)
    backbone.config = DAGformerConfig(
        hidden_channels=2,
        out_channels=1,
        use_edge_loss=False,
        dropout=0.0,
        use_bn=True,
        use_gumbel=use_gumbel,
        max_context_edges_per_batch=16,
    )
    backbone.model = nn.Linear(1, 1)
    backbone.stub_proj = nn.Linear(1, 2, bias=False)
    calls: list[tuple[torch.Size, torch.Tensor]] = []

    def _encode_graph_slice_for_prompt_pool(features: torch.Tensor, edge_index: torch.Tensor):
        calls.append((features.shape, edge_index.detach().cpu()))
        return backbone.stub_proj(features), []

    backbone._encode_graph_slice_for_prompt_pool = _encode_graph_slice_for_prompt_pool
    classifier = StructuralHeterographDAGformerClassifier.__new__(
        StructuralHeterographDAGformerClassifier
    )
    nn.Module.__init__(classifier)
    classifier.backbone = backbone
    classifier.use_node_type_embedding = False
    classifier.node_type_embedding = None
    classifier.input_norm = nn.Identity()
    classifier.pre_relation_layers = nn.ModuleList()
    classifier.post_relation_layers = nn.ModuleList()
    classifier.original_node_refinement = _ZeroModule()
    classifier.edge_node_refinement = _ZeroModule()
    classifier.component_edge_readout = IndexedComponentEdgeReadout(2)
    structural_graph = StructuralHeterograph(
        edge_index=torch.tensor([[0, 1, 2], [2, 3, 4]], dtype=torch.long),
        relation_type=torch.tensor([0, 1, 2], dtype=torch.long),
        message_passing_edge_index=torch.tensor([[0, 2], [2, 4]], dtype=torch.long),
        message_passing_relation_type=torch.tensor([0, 2], dtype=torch.long),
        node_type_ids=torch.zeros(5, dtype=torch.long),
        num_nodes=5,
        num_original_nodes=2,
        num_edge_nodes=3,
        original_node_indices=torch.tensor([0, 1], dtype=torch.long),
        edge_node_indices=torch.tensor([2, 3, 4], dtype=torch.long),
    )

    hidden, edge_losses = classifier._encode_structural_graph_context_batch(
        structural_graph,
        node_features=torch.arange(3 * 2 * 1, dtype=torch.float32).reshape(3, 2, 1),
        edge_features=torch.arange(3 * 3 * 1, dtype=torch.float32).reshape(3, 3, 1),
    )

    assert hidden.shape == (3, 5, 2)
    assert edge_losses == []
    assert [shape for shape, _edge_index in calls] == [
        torch.Size([10, 1]),
        torch.Size([5, 1]),
    ]


def test_structural_context_microbatching_rejects_nonseparable_training_config() -> None:
    backbone = DAGformerLineGraphClassifier.__new__(DAGformerLineGraphClassifier)
    nn.Module.__init__(backbone)
    backbone.config = DAGformerConfig(
        hidden_channels=2,
        out_channels=1,
        use_edge_loss=False,
        max_context_edges_per_batch=16,
    )
    backbone.model = nn.Linear(1, 1)
    classifier = StructuralHeterographDAGformerClassifier.__new__(
        StructuralHeterographDAGformerClassifier
    )
    nn.Module.__init__(classifier)
    classifier.backbone = backbone
    structural_graph = StructuralHeterograph(
        edge_index=torch.tensor([[0, 1, 2], [2, 3, 4]], dtype=torch.long),
        relation_type=torch.tensor([0, 1, 2], dtype=torch.long),
        message_passing_edge_index=torch.tensor([[0, 2], [2, 4]], dtype=torch.long),
        message_passing_relation_type=torch.tensor([0, 2], dtype=torch.long),
        node_type_ids=torch.zeros(5, dtype=torch.long),
        num_nodes=5,
        num_original_nodes=2,
        num_edge_nodes=3,
        original_node_indices=torch.tensor([0, 1], dtype=torch.long),
        edge_node_indices=torch.tensor([2, 3, 4], dtype=torch.long),
    )

    with pytest.raises(ValueError, match="context microbatching would change"):
        classifier._encode_structural_graph_context_batch(
            structural_graph,
            node_features=torch.arange(3 * 2 * 1, dtype=torch.float32).reshape(3, 2, 1),
            edge_features=torch.arange(3 * 3 * 1, dtype=torch.float32).reshape(3, 3, 1),
        )
