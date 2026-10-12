import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch import nn

from mi.graphs.connectivity_controls import (
    GRAPH_CONNECTIVITY_FULLY_CONNECTED,
    GRAPH_CONNECTIVITY_NO_EDGES,
    GRAPH_CONNECTIVITY_OBSERVED,
    fully_connected_edge_index,
)
from mi.graphs.line_graph import build_directed_line_graph
from mi.graphs.raw_graph_artifact import RawGraphArtifact, RawGraphEdgeRecord
from mi.importance.learned.backends import dagformer_adapter
from mi.importance.learned.backends.dagformer_adapter import (
    _ISOLATED_DAGFORMER_MODULES,
    ComponentGraphDAGformerClassifier,
    DAGformerConfig,
    DAGformerLineGraphClassifier,
    _dagformer_import_isolation,
    _dagformer_modules_registered,
    _load_dagformer_class,
    _module_resolves_under,
    build_dagformer_adjs,
    build_dagformer_dagpe,
)
from mi.importance.learned.component_edge_pipeline import (
    ComponentEdgePromptClassifier,
    IdentityComponentEdgeReadout,
)
from mi.importance.learned.prompt_pooling import DeepSetsPool, PromptPoolDeepSetsReducer
from mi.utils.paths import get_repo_root


class _ZeroModule(nn.Module):
    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(values)


def _identity_deepsets_pool(feature_dim: int) -> DeepSetsPool:
    pool = DeepSetsPool(feature_dim)
    with torch.no_grad():
        pool.phi.weight.copy_(torch.eye(feature_dim))
        pool.phi.bias.zero_()
        pool.rho.weight.copy_(torch.eye(feature_dim))
        pool.rho.bias.zero_()
    return pool


class _PublicPromptPoolBackbone:
    __slots__ = ("__device", "__reducer", "component_edge_pipeline", "config")

    def __init__(self, *, hidden_channels: int = 1) -> None:
        self.config = DAGformerConfig(
            hidden_channels=hidden_channels,
            out_channels=1,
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


def _line_fixture_raw_graph(*, include_isolated_edge: bool = False) -> RawGraphArtifact:
    edge_pairs = [(0, 1), (1, 2), (2, 3)]
    if include_isolated_edge:
        edge_pairs.append((4, 5))
    edge_index = torch.tensor(edge_pairs, dtype=torch.long).transpose(0, 1)
    node_count = 6 if include_isolated_edge else 4
    return RawGraphArtifact(
        edge_index=edge_index,
        ground_truth_mask=torch.tensor(
            [float(index % 2 == 0) for index in range(len(edge_pairs))]
        ),
        node_names=tuple(f"n{index}" for index in range(node_count)),
        edge_records=tuple(
            RawGraphEdgeRecord(
                edge_idx=index,
                src_idx=source,
                dst_idx=destination,
                src_name=f"n{source}",
                dst_name=f"n{destination}",
                src_module_name=f"n{source}",
                dst_module_name=f"n{destination}",
                src_head_idx=None,
                dst_head_idx=None,
                write_matrix=torch.eye(2),
                read_matrix=torch.eye(2),
            )
            for index, (source, destination) in enumerate(edge_pairs)
        ),
        num_nodes=node_count,
        num_edges=len(edge_pairs),
    )


def _demo_prompt_pool() -> SimpleNamespace:
    raw_graph = _line_fixture_raw_graph()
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
    return SimpleNamespace(
        raw_graph=raw_graph,
        graph_connectivity=GRAPH_CONNECTIVITY_OBSERVED,
        context_features=dense_features,
        position_mask=torch.ones(2, 1, dtype=torch.bool),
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
                write_matrix=torch.tensor(
                    [[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32
                ),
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
                write_matrix=torch.tensor(
                    [[0.5, 0.0], [0.0, 0.5]], dtype=torch.float32
                ),
                read_matrix=torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32),
            ),
        ),
        num_nodes=3,
        num_edges=2,
    )


def _stub_line_graph_classifier(
    *,
    max_context_edges_per_batch: int = 0,
    fully_connected_eval_contexts_per_batch: int = 0,
    calls: list[tuple[torch.Size, torch.Tensor]] | None = None,
    feature_devices: list[torch.device] | None = None,
    encoded_features: list[torch.Tensor] | None = None,
) -> DAGformerLineGraphClassifier:
    classifier = DAGformerLineGraphClassifier.__new__(DAGformerLineGraphClassifier)
    nn.Module.__init__(classifier)
    config_kwargs = {
        "hidden_channels": 2,
        "out_channels": 1,
        "dropout": 0.0,
        "use_bn": False,
        "max_context_edges_per_batch": max_context_edges_per_batch,
        "fully_connected_eval_contexts_per_batch": (
            fully_connected_eval_contexts_per_batch
        ),
    }
    classifier.config = DAGformerConfig(**config_kwargs)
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
        **options: object,
    ):
        del options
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
) -> SimpleNamespace:
    batch_size, num_positions = map(int, position_mask.shape)
    raw_graph = _line_fixture_raw_graph(include_isolated_edge=True)
    return SimpleNamespace(
        raw_graph=raw_graph,
        graph_connectivity=graph_connectivity,
        context_features=torch.arange(
            batch_size * num_positions * 4, dtype=torch.float32
        ).reshape(batch_size, num_positions, 4, 1),
        position_mask=position_mask.to(dtype=torch.bool),
    )


def _dagformer_submodule_dir() -> Path:
    return (get_repo_root() / "submodules" / "dagformer" / "self-citation").resolve()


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


def test_using_dagformer_backend_leaves_no_syspath_or_sysmodules_leak(
    run_line_context_pool,
) -> None:
    module_dir = _dagformer_submodule_dir()

    _load_dagformer_class()
    assert str(module_dir) not in sys.path
    assert _sys_modules_under(module_dir) == set()

    prompt_pool = _demo_prompt_pool()
    input_dim = int(prompt_pool.context_features.shape[-1])
    config = DAGformerConfig(
        hidden_channels=8,
        out_channels=1,
        num_layers=1,
        num_heads=2,
        dropout=0.0,
    )
    first = DAGformerLineGraphClassifier(input_dim=input_dim, config=config)
    run_line_context_pool(first, prompt_pool)

    assert str(module_dir) not in sys.path
    leaked = _sys_modules_under(module_dir)
    assert leaked == set(), f"DAGformer modules left in sys.modules: {sorted(leaked)}"

    second = DAGformerLineGraphClassifier(input_dim=input_dim, config=config)
    run_line_context_pool(second, prompt_pool)

    assert str(module_dir) not in sys.path
    assert _sys_modules_under(module_dir) == set()
    for generic_name in (
        "utils",
        "gnn_layers",
        "dataset",
        "eval",
        "logger",
        "nodeformer",
    ):
        module = sys.modules.get(generic_name)
        if module is not None:
            assert not _module_resolves_under(module, module_dir)


def test_quadratic_production_uses_official_total_width_multihead_attention() -> None:
    prompt_pool = _demo_prompt_pool()
    input_dim = int(prompt_pool.context_features.shape[-1])
    model = DAGformerLineGraphClassifier(
        input_dim=input_dim,
        config=DAGformerConfig(
            hidden_channels=8,
            out_channels=1,
            num_layers=1,
            num_heads=2,
            dropout=0.0,
            use_bn=False,
        ),
    ).eval()
    line_graph = build_directed_line_graph(
        prompt_pool.raw_graph,
        graph_connectivity=prompt_pool.graph_connectivity,
    )
    base_features = torch.randn(line_graph.num_nodes, input_dim)
    hidden, edge_losses = model._encode_graph_slice(
        base_features,
        line_graph.edge_index,
    )
    attention = model.model.encoder.layers[0].self_attn

    assert type(model.model).__name__ == "GraphTransformer"
    assert type(model.model).__module__ == "dag_transformer.models"
    assert attention.embed_dim == 8
    assert attention.num_heads == 2
    assert attention.to_qk.in_features == 8
    assert attention.to_qk.out_features == 16
    assert attention.to_v.in_features == attention.to_v.out_features == 8
    assert attention.scale == pytest.approx(4**-0.5)
    assert attention.batch_first is False
    assert model.model.encoder.use_nested_tensor is False
    assert hidden.shape == (line_graph.num_nodes, 8)
    assert edge_losses == []


def test_dagformer_import_isolation_restores_sys_path_and_sys_modules(tmp_path) -> None:
    # Reproduce DAGformer's absolute sibling imports.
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

        # After the context exits, no module from the directory stays in sys.modules.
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


def test_dagformer_import_isolation_preserves_preexisting_unrelated_module(
    tmp_path,
) -> None:
    # A cached module whose name no file in the directory provides must stay
    # in sys.modules.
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


def test_load_dagformer_class_displaces_and_restores_real_import_collisions() -> None:
    module_dir = _dagformer_submodule_dir()
    sentinels = {
        "dag_transformer": ModuleType("dag_transformer"),
        "gps_layer": ModuleType("gps_layer"),
    }
    missing = object()
    previous = {name: sys.modules.get(name, missing) for name in sentinels}
    _load_dagformer_class.cache_clear()
    sys.modules.update(sentinels)

    try:
        graph_transformer = _load_dagformer_class()

        assert sys.modules.get("dag_transformer") is sentinels["dag_transformer"]
        assert sys.modules.get("gps_layer") is sentinels["gps_layer"]
        defining_module = _ISOLATED_DAGFORMER_MODULES[graph_transformer.__module__]
        pinned_gps_layer = _ISOLATED_DAGFORMER_MODULES["gps_layer"]
        assert _module_resolves_under(defining_module, module_dir)
        assert _module_resolves_under(pinned_gps_layer, module_dir)
        assert pinned_gps_layer is not sentinels["gps_layer"]
    finally:
        _load_dagformer_class.cache_clear()
        for name, prior in previous.items():
            if prior is missing:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prior


def test_load_dagformer_class_reuses_retained_modules_after_cache_clear() -> None:
    names = ("dag_transformer", "gps_layer")
    missing = object()
    previous = {name: sys.modules.get(name, missing) for name in names}
    _load_dagformer_class.cache_clear()

    try:
        first = _load_dagformer_class()
        _load_dagformer_class.cache_clear()
        second = _load_dagformer_class()

        assert second is first
        for name, prior in previous.items():
            if prior is missing:
                assert name not in sys.modules
            else:
                assert sys.modules.get(name) is prior
    finally:
        _load_dagformer_class.cache_clear()


def test_dagformer_import_isolation_cleans_namespace_packages(tmp_path) -> None:
    # Namespace packages have no __file__, so the cleanup must match them to the
    # directory through the submodule search locations of their spec.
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
    # Restore displaced modules after construction.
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
    # If a saved DAGformer module is already in sys.modules under its own name,
    # the context adds nothing for that name and must not remove it on exit.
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


def test_observed_dagformer_adjs_use_published_closure_and_symmetrization() -> None:
    edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)

    adjs = build_dagformer_adjs(edge_index, num_nodes=3)

    assert len(adjs) == 2
    assert set(map(tuple, adjs[0].transpose(0, 1).tolist())) == {
        (0, 1),
        (1, 2),
    }
    assert set(map(tuple, adjs[1].transpose(0, 1).tolist())) == {
        (0, 1),
        (1, 0),
        (0, 2),
        (2, 0),
        (1, 2),
        (2, 1),
    }


def test_observed_dagformer_adjs_do_not_connect_independent_branches() -> None:
    edge_index = torch.tensor([[0, 0], [1, 2]], dtype=torch.long)

    attention_edges = build_dagformer_adjs(edge_index, num_nodes=3)[1]

    assert set(map(tuple, attention_edges.transpose(0, 1).tolist())) == {
        (0, 1),
        (1, 0),
        (0, 2),
        (2, 0),
    }


def test_fully_connected_dagformer_adjs_are_literal_unmasked_self_attention() -> None:
    # An observed edge must not change the attention edges of the
    # fully_connected control.

    edge_index = torch.tensor([[0], [1]], dtype=torch.long)

    adjs = build_dagformer_adjs(
        edge_index,
        num_nodes=3,
        graph_connectivity=GRAPH_CONNECTIVITY_FULLY_CONNECTED,
    )

    expected = set(
        map(
            tuple,
            fully_connected_edge_index(
                3,
                include_self_loops=True,
            )
            .transpose(0, 1)
            .tolist(),
        )
    )
    assert adjs[0].shape == (2, 0)
    assert set(map(tuple, adjs[1].transpose(0, 1).tolist())) == expected


def test_no_edge_dagformer_attention_mask_is_empty() -> None:
    adjs = build_dagformer_adjs(
        torch.empty((2, 0), dtype=torch.long),
        num_nodes=3,
        graph_connectivity=GRAPH_CONNECTIVITY_NO_EDGES,
    )

    assert adjs[0].shape == (2, 0)
    assert adjs[1].shape == (2, 0)


def test_observed_dagformer_dagpe_uses_directed_depth_before_closure() -> None:
    edge_index = torch.tensor(
        [[0, 0, 1, 2], [1, 2, 3, 3]],
        dtype=torch.long,
    )

    depths = build_dagformer_dagpe(edge_index, num_nodes=4)
    attention_edges = build_dagformer_adjs(edge_index, num_nodes=4)[1]

    assert torch.equal(depths, torch.tensor([0, 1, 1, 2], dtype=torch.long))
    assert (0, 3) in set(map(tuple, attention_edges.transpose(0, 1).tolist()))


def test_observed_edge_free_dagpe_preserves_pinned_node_order_special_case() -> None:
    depths = build_dagformer_dagpe(
        torch.empty((2, 0), dtype=torch.long),
        num_nodes=4,
    )

    assert torch.equal(depths, torch.arange(4, dtype=torch.long))


@pytest.mark.parametrize(
    "graph_connectivity",
    [GRAPH_CONNECTIVITY_NO_EDGES, GRAPH_CONNECTIVITY_FULLY_CONNECTED],
)
def test_graph_agnostic_dagformer_controls_receive_no_dagpe(
    graph_connectivity: str,
) -> None:
    observed_edge = torch.tensor([[0], [1]], dtype=torch.long)

    assert (
        build_dagformer_dagpe(
            observed_edge,
            num_nodes=3,
            graph_connectivity=graph_connectivity,
        )
        is None
    )


def test_dagformer_line_graph_classifier_runs_forward(
    run_line_context_pool,
) -> None:
    prompt_pool = _demo_prompt_pool()
    model = DAGformerLineGraphClassifier(
        input_dim=int(prompt_pool.context_features.shape[-1]),
        config=DAGformerConfig(
            hidden_channels=8,
            out_channels=1,
            num_layers=1,
            num_heads=2,
            dropout=0.0,
        ),
    )

    logits, edge_losses = run_line_context_pool(model, prompt_pool)

    assert logits.shape == (3, 1)
    assert edge_losses == []


def test_dagformer_line_graph_classifier_matches_model_device(
    run_line_context_pool,
) -> None:
    prompt_pool = _demo_prompt_pool()
    model = DAGformerLineGraphClassifier(
        input_dim=int(prompt_pool.context_features.shape[-1]),
        config=DAGformerConfig(
            hidden_channels=8,
            out_channels=1,
            num_layers=1,
            num_heads=2,
            dropout=0.0,
        ),
    )
    if torch.cuda.is_available():
        model = model.to("cuda")

    logits, _ = run_line_context_pool(model, prompt_pool)

    assert logits.device == next(model.parameters()).device


def test_line_graph_slice_direct_path_preserves_parameter_gradients_without_input_grads() -> (
    None
):
    classifier = DAGformerLineGraphClassifier.__new__(DAGformerLineGraphClassifier)
    classifier.config = DAGformerConfig(hidden_channels=3)
    proj = nn.Linear(2, 3)

    def _encode_graph_slice(features, _edge_index, **_options):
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


def test_dagformer_line_graph_classifier_processes_each_valid_slice_before_pooling(
    run_line_context_pool,
) -> None:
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
                ),
            )
            self.recorded_slices: list[torch.Tensor] = []

        def _encode_graph_slice(
            self,
            node_features: torch.Tensor,
            edge_index: torch.Tensor,
            **_options,
        ):
            del edge_index
            self.recorded_slices.append(node_features.detach().clone())
            return node_features, []

    prompt_pool = _demo_prompt_pool()
    prompt_pool = SimpleNamespace(
        raw_graph=prompt_pool.raw_graph,
        graph_connectivity=prompt_pool.graph_connectivity,
        context_features=prompt_pool.context_features.unsqueeze(1).repeat(1, 2, 1, 1),
        position_mask=torch.tensor([[1, 0], [1, 1]], dtype=torch.bool),
    )
    model = _RecordingClassifier()

    logits, edge_losses = run_line_context_pool(model, prompt_pool)

    assert logits.shape == (3, 1)
    assert edge_losses == []
    assert len(model.recorded_slices) == 1
    recorded_contexts = model.recorded_slices[0].reshape(
        3,
        prompt_pool.context_features.shape[2],
        prompt_pool.context_features.shape[3],
    )
    torch.testing.assert_close(recorded_contexts[0], prompt_pool.context_features[0, 0])
    torch.testing.assert_close(recorded_contexts[1], prompt_pool.context_features[1, 0])
    torch.testing.assert_close(recorded_contexts[2], prompt_pool.context_features[1, 1])


def test_dagformer_runs_pinned_graph_transformer_attention() -> None:
    classifier = DAGformerLineGraphClassifier(
        input_dim=2,
        config=DAGformerConfig(
            hidden_channels=4,
            out_channels=1,
            num_layers=1,
            num_heads=2,
            use_bn=False,
        ),
    )
    attention = classifier.model.encoder.layers[0].self_attn
    hidden, edge_losses = classifier._encode_graph_slice(
        torch.randn(3, 2),
        torch.tensor([[0, 1], [1, 2]], dtype=torch.long),
    )

    assert type(attention).__name__ == "Attention"
    assert type(attention).__module__ == "dag_transformer.layers"
    assert hidden.shape == (3, 4)
    assert edge_losses == []


def test_dagformer_no_edges_forward_uses_empty_attention_and_no_dagpe(
    run_line_context_pool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prompt_pool = _demo_prompt_pool()
    prompt_pool.graph_connectivity = GRAPH_CONNECTIVITY_NO_EDGES
    classifier = DAGformerLineGraphClassifier(
        input_dim=int(prompt_pool.context_features.shape[-1]),
        config=DAGformerConfig(
            hidden_channels=4,
            out_channels=1,
            num_layers=1,
            num_heads=2,
            use_bn=True,
        ),
    )
    assert all(
        isinstance(layer.norm1, nn.BatchNorm1d)
        and isinstance(layer.norm2, nn.BatchNorm1d)
        for layer in classifier.model.encoder.layers
    )
    calls: list[tuple[tuple[int, int], tuple[int, int], torch.Tensor | None]] = []
    original_forward = dagformer_adapter._run_official_graph_transformer

    def _recording_forward(
        model: nn.Module,
        node_features: torch.Tensor,
        adjs: list[torch.Tensor],
        *,
        dagpe_depths: torch.Tensor | None,
    ) -> torch.Tensor:
        calls.append((tuple(adjs[0].shape), tuple(adjs[1].shape), dagpe_depths))
        return original_forward(
            model,
            node_features,
            adjs,
            dagpe_depths=dagpe_depths,
        )

    monkeypatch.setattr(
        dagformer_adapter,
        "_run_official_graph_transformer",
        _recording_forward,
    )

    logits, edge_losses = run_line_context_pool(classifier, prompt_pool)

    assert tuple(logits.shape) == (3, 1)
    assert edge_losses == []
    assert torch.isfinite(logits).all()
    assert calls
    assert all(model_shape == (2, 0) for model_shape, _, _ in calls)
    assert all(attention_shape == (2, 0) for _, attention_shape, _ in calls)
    assert all(dagpe_depths is None for _, _, dagpe_depths in calls)


def test_line_graph_prompt_pool_batches_contexts_as_disconnected_union(
    run_line_context_pool,
) -> None:
    classifier = DAGformerLineGraphClassifier.__new__(DAGformerLineGraphClassifier)
    nn.Module.__init__(classifier)
    classifier.config = DAGformerConfig(hidden_channels=2, out_channels=1)
    classifier.model = nn.Linear(1, 1)
    classifier.stub_proj = nn.Linear(1, 2, bias=False)
    classifier.component_edge_pipeline = ComponentEdgePromptClassifier(
        hidden_channels=2,
        out_channels=1,
    )
    classifier.component_edge_readout = IdentityComponentEdgeReadout(2)
    calls: list[tuple[torch.Size, torch.Tensor]] = []

    def _encode_graph_slice(
        features: torch.Tensor,
        edge_index: torch.Tensor,
        **_options,
    ):
        calls.append((features.shape, edge_index.detach().cpu()))
        return classifier.stub_proj(features), []

    classifier._encode_graph_slice = _encode_graph_slice
    raw_graph = _line_fixture_raw_graph(include_isolated_edge=True)
    prompt_pool = SimpleNamespace(
        raw_graph=raw_graph,
        graph_connectivity=GRAPH_CONNECTIVITY_OBSERVED,
        context_features=torch.arange(2 * 3 * 4, dtype=torch.float32).reshape(
            2, 3, 4, 1
        ),
        position_mask=torch.tensor([[True, False, True], [False, True, True]]),
    )

    logits, edge_losses = run_line_context_pool(classifier, prompt_pool)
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
    run_line_context_pool,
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
        reference_logits, reference_edge_losses = run_line_context_pool(
            reference, prompt_pool, reduce=reduce
        )
        streamed_logits, streamed_edge_losses = run_line_context_pool(
            streamed, prompt_pool, reduce=reduce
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


def test_fully_connected_eval_cap_is_topology_specific_and_training_neutral() -> None:
    edge_index = torch.empty((2, 0), dtype=torch.long)
    classifier = _stub_line_graph_classifier(
        max_context_edges_per_batch=1_000_000,
        fully_connected_eval_contexts_per_batch=2,
    )
    classifier.eval()

    with torch.no_grad():
        assert (
            classifier.prompt_pool_context_chunk_size(
                num_contexts=5,
                num_nodes=4,
                edge_index=edge_index,
                graph_connectivity=GRAPH_CONNECTIVITY_FULLY_CONNECTED,
            )
            == 2
        )
        assert (
            classifier.prompt_pool_context_chunk_size(
                num_contexts=5,
                num_nodes=4,
                edge_index=edge_index,
                graph_connectivity=GRAPH_CONNECTIVITY_OBSERVED,
            )
            == 5
        )

    classifier.train()
    assert (
        classifier.prompt_pool_context_chunk_size(
            num_contexts=5,
            num_nodes=4,
            edge_index=edge_index,
            graph_connectivity=GRAPH_CONNECTIVITY_FULLY_CONNECTED,
        )
        == 5
    )


@pytest.mark.parametrize("reduce", ["mean", "sum"])
def test_fully_connected_eval_cap_preserves_exact_output_and_context_order(
    run_line_context_pool,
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
        graph_connectivity=GRAPH_CONNECTIVITY_FULLY_CONNECTED,
    )
    reference = _stub_line_graph_classifier(
        max_context_edges_per_batch=1_000_000,
    )
    encoded_features: list[torch.Tensor] = []
    chunked = _stub_line_graph_classifier(
        max_context_edges_per_batch=1_000_000,
        fully_connected_eval_contexts_per_batch=2,
        encoded_features=encoded_features,
    )
    chunked.load_state_dict(reference.state_dict())
    reference.eval()
    chunked.eval()

    with torch.no_grad():
        reference_logits, reference_losses = run_line_context_pool(
            reference, prompt_pool, reduce=reduce
        )
        chunked_logits, chunked_losses = run_line_context_pool(
            chunked, prompt_pool, reduce=reduce
        )

    assert reference_losses == []
    assert chunked_losses == []
    assert torch.equal(chunked_logits, reference_logits)
    assert [int(features.shape[0] // 4) for features in encoded_features] == [2, 2, 1]
    encoded_contexts = torch.cat(
        [features.reshape(-1, 4, 1) for features in encoded_features],
        dim=0,
    )
    flat_contexts = prompt_pool.context_features.reshape(-1, 4, 1)
    expected_indices = position_mask.reshape(-1).nonzero(as_tuple=False).flatten()
    assert torch.equal(
        encoded_contexts,
        flat_contexts.index_select(0, expected_indices),
    )


def test_line_graph_prompt_pool_chunked_training_matches_full_batch_gradients(
    run_line_context_pool,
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
    chunked = _stub_line_graph_classifier(max_context_edges_per_batch=12)
    chunked.load_state_dict(reference.state_dict())
    reference.train()
    chunked.train()

    reference_logits, reference_losses = run_line_context_pool(reference, prompt_pool)
    chunked_logits, chunked_losses = run_line_context_pool(chunked, prompt_pool)
    reference_logits.square().sum().backward()
    chunked_logits.square().sum().backward()

    assert reference_losses == []
    assert chunked_losses == []
    torch.testing.assert_close(chunked_logits, reference_logits)
    reference_parameters = dict(reference.named_parameters())
    for name, parameter in chunked.named_parameters():
        torch.testing.assert_close(parameter.grad, reference_parameters[name].grad)


def test_line_graph_prompt_pool_streamed_eval_handles_empty_position_mask(
    run_line_context_pool,
) -> None:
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
        reference_logits, reference_edge_losses = run_line_context_pool(
            reference, prompt_pool
        )
        streamed_logits, streamed_edge_losses = run_line_context_pool(
            streamed, prompt_pool
        )

    assert reference_edge_losses == []
    assert streamed_edge_losses == []
    torch.testing.assert_close(streamed_logits, reference_logits)
    assert streamed_calls == []


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_line_graph_prompt_pool_streamed_eval_moves_cpu_prompt_pool_in_chunks(
    run_line_context_pool,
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
    streamed_calls: list[tuple[torch.Size, torch.Tensor]] = []
    feature_devices: list[torch.device] = []
    streamed = _stub_line_graph_classifier(
        max_context_edges_per_batch=12,
        calls=streamed_calls,
        feature_devices=feature_devices,
    ).to("cuda")
    streamed.eval()

    with torch.no_grad():
        streamed_logits, streamed_edge_losses = run_line_context_pool(
            streamed, prompt_pool
        )

    assert streamed_edge_losses == []
    assert streamed_logits.device.type == "cuda"
    assert prompt_pool.context_features.device.type == "cpu"
    assert [shape for shape, _edge_index in streamed_calls] == [
        torch.Size([8, 1]),
        torch.Size([8, 1]),
        torch.Size([4, 1]),
    ]
    assert {device.type for device in feature_devices} == {"cuda"}


def _recording_context_classifier(edge_budget: int):
    classifier = DAGformerLineGraphClassifier.__new__(DAGformerLineGraphClassifier)
    nn.Module.__init__(classifier)
    classifier.config = DAGformerConfig(
        hidden_channels=2,
        out_channels=1,
        dropout=0.0,
        use_bn=False,
        max_context_edges_per_batch=edge_budget,
    )
    classifier.model = nn.Linear(1, 1)
    classifier.stub_proj = nn.Linear(1, 2, bias=False)
    calls: list[tuple[torch.Size, torch.Tensor]] = []

    def _encode_graph_slice_for_prompt_pool(
        features: torch.Tensor,
        edge_index: torch.Tensor,
        **options: object,
    ):
        del options
        calls.append((features.shape, edge_index.detach().cpu()))
        return classifier.stub_proj(features), []

    classifier._encode_graph_slice_for_prompt_pool = _encode_graph_slice_for_prompt_pool
    return classifier, calls


def test_line_graph_context_batch_bounds_disconnected_union_edges() -> None:
    classifier, calls = _recording_context_classifier(12)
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


def test_line_graph_context_batch_chunks_fully_connected_edge_scaling() -> None:
    classifier, calls = _recording_context_classifier(50)
    edge_index = fully_connected_edge_index(10, include_self_loops=False)

    hidden, edge_losses = classifier._encode_graph_context_batch(
        torch.arange(4 * 10, dtype=torch.float32).reshape(4, 10, 1),
        edge_index,
        graph_connectivity=GRAPH_CONNECTIVITY_FULLY_CONNECTED,
    )

    assert hidden.shape == (4, 10, 2)
    assert edge_losses == []
    assert int(edge_index.shape[1]) == 90
    assert [shape for shape, _edge_index in calls] == [torch.Size([10, 1])] * 4
    assert [int(call_edges.shape[1]) for _shape, call_edges in calls] == [90] * 4
    assert all(int(call_edges.max().item()) == 9 for _shape, call_edges in calls)


def test_line_graph_context_microbatching_rejects_nonseparable_training_config() -> (
    None
):
    classifier = DAGformerLineGraphClassifier.__new__(DAGformerLineGraphClassifier)
    nn.Module.__init__(classifier)
    classifier.config = DAGformerConfig(
        hidden_channels=2,
        out_channels=1,
        max_context_edges_per_batch=12,
    )
    classifier.model = nn.Linear(1, 1)
    edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)

    with pytest.raises(ValueError, match="contexts into batches would change"):
        classifier._encode_graph_context_batch(
            torch.arange(5 * 4, dtype=torch.float32).reshape(5, 4, 1),
            edge_index,
        )


def _small_component_dagformer() -> ComponentGraphDAGformerClassifier:
    return ComponentGraphDAGformerClassifier(
        input_dim=3,
        config=DAGformerConfig(
            hidden_channels=8,
            out_channels=1,
            num_layers=2,
            num_heads=2,
            dropout=0.0,
            use_bn=False,
        ),
    )
