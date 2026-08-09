"""Authenticated access to the safe official MIB evaluation functions."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import inspect
from pathlib import Path
from types import ModuleType
from typing import Any, Callable


MIB_FORK_COMMIT = "c18eb530f6443769405de309ea73e675d0826742"
MIB_UPSTREAM_COMMIT = "b759df34433c9e31043ba9e02908ce0bf20e894f"
MIB_EAP_COMMIT = "7af394a5662de8b23ad6154716a0cd3993d447a3"
MIB_EVALUATION_BLOB = "b362915dca795175f6a92a0fd73c13476ee89a99"
MIB_UPSTREAM_EVALUATION_BLOB = "a3e057e6b647a75dff9bf40a7d6e56069e8b3499"
MIB_UPSTREAM_RUN_EVALUATION_BLOB = "3a80db481fc8209ac9b30fa48fd841d331f88bf0"
MIB_UPSTREAM_PRINT_RESULTS_BLOB = "7d74b091d064f59e7a5d2e68021f19ccac2b7ee1"
MIB_CIRCUIT_LOADING_BLOB = "440e3365d5ea5707638b082102efbc26532cd36a"
MIB_DATASET_BLOB = "51fc3f75170aa36a3198018b851ff15c482e90a2"
MIB_METRICS_BLOB = "2a80222be896707aa55774abc5e89a04ff52f9f2"
MIB_UPSTREAM_METRICS_BLOB = "89afbdd8e909389dbd63d818c5d6627437127e9c"
MIB_UTILS_BLOB = "561f05cd0fa66f2e2ad093d8e9ada61f4352a710"
MIB_UPSTREAM_UTILS_BLOB = "eba7e96c3452a7fda9898dbca9ef360f22f259f1"
MIB_EAP_EVALUATE_BLOB = "a0a9f2bd358617e69082e4c83ab1a0278b82f266"
MIB_EAP_GRAPH_BLOB = "b1e27af9a83605f2d7e60a9c9b22f183d92705fa"
MIB_EAP_UTILS_BLOB = "47092e1e6862dccd82b6a316248837e2d5bc292b"
MIB_OFFICIAL_PERCENTAGES = (
    0.001,
    0.002,
    0.005,
    0.01,
    0.02,
    0.05,
    0.1,
    0.2,
    0.5,
    1,
)


@dataclass(frozen=True)
class OfficialMIBAPI:
    """The authenticated safe subset of the pinned MIB package."""

    evaluate_area_under_curve: Callable[..., Any]
    evaluate_area_under_roc: Callable[..., Any]
    load_graph_from_json: Callable[[str], Any]
    source_identity: dict[str, str]


def official_mib_source_identity() -> dict[str, str]:
    """Return the path-free identity of every audited official MIB source."""
    return {
        "identity_schema_version": "1",
        "mib_fork_commit": MIB_FORK_COMMIT,
        "mib_upstream_commit": MIB_UPSTREAM_COMMIT,
        "mib_eap_commit": MIB_EAP_COMMIT,
        "evaluation_git_blob": MIB_EVALUATION_BLOB,
        "mib_upstream_evaluation_git_blob": MIB_UPSTREAM_EVALUATION_BLOB,
        "mib_upstream_run_evaluation_git_blob": MIB_UPSTREAM_RUN_EVALUATION_BLOB,
        "mib_upstream_print_results_git_blob": MIB_UPSTREAM_PRINT_RESULTS_BLOB,
        "circuit_loading_git_blob": MIB_CIRCUIT_LOADING_BLOB,
        "dataset_git_blob": MIB_DATASET_BLOB,
        "metrics_git_blob": MIB_METRICS_BLOB,
        "mib_upstream_metrics_git_blob": MIB_UPSTREAM_METRICS_BLOB,
        "utils_git_blob": MIB_UTILS_BLOB,
        "mib_upstream_utils_git_blob": MIB_UPSTREAM_UTILS_BLOB,
        "eap_evaluate_git_blob": MIB_EAP_EVALUATE_BLOB,
        "eap_graph_git_blob": MIB_EAP_GRAPH_BLOB,
        "eap_utils_git_blob": MIB_EAP_UTILS_BLOB,
    }


def _git_blob_sha1(path: Path) -> str:
    """Return the Git text-blob identity independent of checkout line endings."""
    payload = path.read_bytes()
    if b"\0" in payload:
        raise RuntimeError(f"Official MIB Python source is not a text file: {path}.")
    payload = payload.replace(b"\r\n", b"\n")
    header = f"blob {len(payload)}\0".encode("ascii")
    return hashlib.sha1(header + payload, usedforsecurity=False).hexdigest()


def _module_source_path(module: ModuleType) -> Path:
    raw_path = getattr(module, "__file__", None)
    if not isinstance(raw_path, str) or not raw_path:
        raise RuntimeError(
            f"Official MIB module {module.__name__!r} has no source file."
        )
    path = Path(raw_path)
    if path.suffix in {".pyc", ".pyo"}:
        path = Path(inspect.getsourcefile(module) or "")
    if not path.is_file():
        raise RuntimeError(
            f"Official MIB module {module.__name__!r} source is unavailable at {path}."
        )
    return path.resolve()


def _require_module_blob(
    module: ModuleType,
    *,
    expected_blob: str,
) -> tuple[Path, str]:
    path = _module_source_path(module)
    observed_blob = _git_blob_sha1(path)
    if observed_blob != expected_blob:
        raise RuntimeError(
            f"Official MIB module {module.__name__!r} has Git blob "
            f"{observed_blob}, expected {expected_blob} from pinned fork "
            f"{MIB_FORK_COMMIT}."
        )
    return path, observed_blob


def _require_official_signatures(evaluation_module: ModuleType) -> None:
    curve = getattr(evaluation_module, "evaluate_area_under_curve", None)
    roc = getattr(evaluation_module, "evaluate_area_under_roc", None)
    if not callable(curve) or not callable(roc):
        raise RuntimeError("Pinned MIB evaluation functions are unavailable.")
    curve_parameters = inspect.signature(curve).parameters
    percentages = curve_parameters.get("percentages")
    absolute = curve_parameters.get("absolute")
    if (
        percentages is None
        or tuple(percentages.default) != MIB_OFFICIAL_PERCENTAGES
        or absolute is None
        or absolute.default is not True
    ):
        raise RuntimeError(
            "Pinned MIB evaluate_area_under_curve defaults do not match the "
            "audited upstream evaluation contract."
        )
    roc_parameters = inspect.signature(roc).parameters
    if tuple(roc_parameters) != ("reference", "hypothesis", "by_node"):
        raise RuntimeError(
            "Pinned MIB evaluate_area_under_roc signature does not match the "
            "audited upstream evaluation contract."
        )


def _require_graph_contract(
    circuit_loading_module: ModuleType,
    eap_graph_module: ModuleType,
) -> None:
    loader = getattr(circuit_loading_module, "load_graph_from_json", None)
    if (
        not callable(loader)
        or tuple(inspect.signature(loader).parameters) != ("json_path",)
    ):
        raise RuntimeError(
            "Pinned MIB graph-loader signature does not match the audited "
            "upstream evaluation contract."
        )
    graph_class = getattr(eap_graph_module, "Graph", None)
    apply_greedy = getattr(graph_class, "apply_greedy", None)
    if not callable(apply_greedy):
        raise RuntimeError("Pinned MIB Graph.apply_greedy() is unavailable.")
    parameters = inspect.signature(apply_greedy).parameters
    if (
        tuple(parameters)
        != ("self", "n_edges", "absolute", "reset", "prune")
        or parameters["absolute"].default is not True
        or parameters["reset"].default is not True
        or parameters["prune"].default is not True
    ):
        raise RuntimeError(
            "Pinned MIB greedy edge-ranking defaults do not match the audited "
            "absolute-score AUROC contract."
        )


def load_official_mib_api() -> OfficialMIBAPI:
    """Load and authenticate only the fork functions that match upstream MIB."""
    from MIB_circuit_track import circuit_loading, evaluation
    from eap import evaluate as eap_evaluate_module
    from eap import graph as eap_graph_module
    from eap import utils as eap_utils_module

    _require_module_blob(
        evaluation,
        expected_blob=MIB_EVALUATION_BLOB,
    )
    _require_module_blob(
        circuit_loading,
        expected_blob=MIB_CIRCUIT_LOADING_BLOB,
    )
    _require_module_blob(
        eap_graph_module,
        expected_blob=MIB_EAP_GRAPH_BLOB,
    )
    _require_module_blob(
        eap_evaluate_module,
        expected_blob=MIB_EAP_EVALUATE_BLOB,
    )
    _require_module_blob(
        eap_utils_module,
        expected_blob=MIB_EAP_UTILS_BLOB,
    )
    _require_official_signatures(evaluation)
    _require_graph_contract(circuit_loading, eap_graph_module)
    return OfficialMIBAPI(
        evaluate_area_under_curve=evaluation.evaluate_area_under_curve,
        evaluate_area_under_roc=evaluation.evaluate_area_under_roc,
        load_graph_from_json=circuit_loading.load_graph_from_json,
        source_identity=official_mib_source_identity(),
    )


def load_official_mib_dataset_class() -> type[Any]:
    """Return the authenticated dataset class used by upstream evaluation."""
    from MIB_circuit_track import dataset

    _require_module_blob(dataset, expected_blob=MIB_DATASET_BLOB)
    dataset_class = getattr(dataset, "HFEAPDataset", None)
    if not isinstance(dataset_class, type):
        raise RuntimeError("Pinned MIB HFEAPDataset class is unavailable.")
    return dataset_class


def load_official_mib_metric_factory() -> Callable[..., Any]:
    """Return the authenticated fork metric factory audited against upstream."""
    from MIB_circuit_track import metrics

    _require_module_blob(metrics, expected_blob=MIB_METRICS_BLOB)
    metric_factory = getattr(metrics, "get_metric", None)
    if not callable(metric_factory):
        raise RuntimeError("Pinned MIB get_metric function is unavailable.")
    return metric_factory


__all__ = [
    "MIB_CIRCUIT_LOADING_BLOB",
    "MIB_DATASET_BLOB",
    "MIB_EAP_COMMIT",
    "MIB_EAP_EVALUATE_BLOB",
    "MIB_EAP_GRAPH_BLOB",
    "MIB_EAP_UTILS_BLOB",
    "MIB_EVALUATION_BLOB",
    "MIB_FORK_COMMIT",
    "MIB_METRICS_BLOB",
    "MIB_OFFICIAL_PERCENTAGES",
    "MIB_UPSTREAM_COMMIT",
    "MIB_UPSTREAM_EVALUATION_BLOB",
    "MIB_UPSTREAM_METRICS_BLOB",
    "MIB_UPSTREAM_PRINT_RESULTS_BLOB",
    "MIB_UPSTREAM_RUN_EVALUATION_BLOB",
    "MIB_UPSTREAM_UTILS_BLOB",
    "MIB_UTILS_BLOB",
    "OfficialMIBAPI",
    "load_official_mib_api",
    "load_official_mib_dataset_class",
    "load_official_mib_metric_factory",
    "official_mib_source_identity",
]
