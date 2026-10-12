"""Constants that describe InterpBench baseline methods and their results."""

from __future__ import annotations

from collections.abc import Mapping

OFFICIAL_RUNNER_ENTRYPOINT = "run_using_model_loader"
OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC = "official_interpbench_promoted_edge_auroc"
OFFICIAL_INTERPBENCH_CASE_SCHEMA_VERSION = 2
OFFICIAL_INTERPBENCH_MODEL_SOURCE = "staged_interpbench_case_files"
OFFICIAL_BASELINE_METHOD_LABELS: Mapping[str, str] = {
    "eap": "EAP",
    "eap_ig": "EAP-IG",
    "acdc": "ACDC",
    "subnetwork_probing_nodewise": "Subnetwork Probing (nodewise)",
    "subnetwork_probing_edgewise": "Subnetwork Probing (edgewise)",
}
OFFICIAL_BASELINE_REPORTED_VARIANTS: Mapping[str, str] = {
    "eap": "eap",
    "eap_ig": "eap_ig",
    "acdc": "acdc",
    "subnetwork_probing_nodewise": "nodewise",
    "subnetwork_probing_edgewise": "edgewise",
}
SUPPORTED_OFFICIAL_BASELINE_METHODS = tuple(OFFICIAL_BASELINE_METHOD_LABELS)
