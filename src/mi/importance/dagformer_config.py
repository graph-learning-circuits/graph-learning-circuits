"""Check saved DAGformer configurations for unsupported options."""

from __future__ import annotations

from collections.abc import Mapping

from mi.importance.modular_pipeline import GRAPH_LEARNING_DAGFORMER

DAGFORMER_REMOVED_CONFIG_FIELDS: frozenset[str] = frozenset(
    {
        "attention_backend",
        "complete_dag_eval_contexts_per_batch",
        "dagformer_attention_backend",
        "dagformer_numerical_stabilizer",
        "dagformer_projection_seed",
        "dagformer_random_feature_rank",
        "dagformer_tau",
        "factorized_numerical_stabilizer",
        "factorized_projection_seed",
        "log_study_projection_manifest_sha256",
        "nb_gumbel_sample",
        "nb_random_features",
        "rb_order",
        "rb_trans",
        "sat",
        "tau",
        "use_act",
        "use_edge_loss",
        "use_gumbel",
        "use_jk",
        "use_residual",
    }
)


def require_no_removed_dagformer_config_fields(
    config: Mapping[str, object],
    *,
    backend: object,
    surface: str,
) -> None:
    """Raise ValueError if a DAGformer configuration contains an unsupported option.

    The function checks ``config`` and the nested configurations stored under
    ``config``, ``resolved_hparams``, ``hpo_selection.config``,
    ``selected_hpo_row.config``, and ``selected_config``. Configurations of other
    backends pass unchecked.
    """
    if backend != GRAPH_LEARNING_DAGFORMER:
        return
    carriers: list[tuple[str, Mapping[str, object]]] = [("", config)]
    for path in (
        ("config",),
        ("resolved_hparams",),
        ("hpo_selection", "config"),
        ("selected_hpo_row", "config"),
        ("selected_config",),
    ):
        value: object = config
        for field in path:
            if not isinstance(value, Mapping):
                break
            value = value.get(field)
        if isinstance(value, Mapping):
            carriers.append((".".join(path), value))
    contamination = sorted(
        (f"{location}.{field}" if location else field)
        for location, carrier in carriers
        for field in DAGFORMER_REMOVED_CONFIG_FIELDS.intersection(carrier)
    )
    if contamination:
        raise ValueError(
            f"{surface} contains unsupported DAGformer options: {contamination}."
        )
