"""Run InterpBench baseline methods with the settings from the InterpBench release."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

from mi.evaluation.interpbench_runtime_contract import (
    SUPPORTED_OFFICIAL_BASELINE_METHODS as OFFICIAL_METHOD_IDS,
)

PUBLISHED_EAP_IG_STEPS = 10
PUBLISHED_SP_EPOCHS = 3000
SCORE_VECTOR_OUTPUT_KIND = "complete_raw_edge_score_vector"
THRESHOLDED_CIRCUIT_OUTPUT_KIND = "official_thresholded_circuit"


class BaselineProductionError(ValueError):
    """Raised for an unknown baseline method or an invalid baseline result."""


@dataclass(frozen=True)
class OfficialReleaseBaselineSettings:
    """Default settings from the InterpBench release."""

    data_size: int = 1000
    seed: int = 1234
    sp_learning_rate: float = 0.01
    acdc_threshold: float = 0.025
    sp_regularization: float = 1.0

    def to_dict(self) -> dict[str, object]:
        """Return the settings as a JSON-compatible dictionary."""
        return asdict(self)


OFFICIAL_RELEASE_BASELINE_SETTINGS = OfficialReleaseBaselineSettings()


def official_baseline_settings(
    method_id: str,
    *,
    seed: int | None = None,
    threshold: float | None = None,
    sp_regularization: float | None = None,
    release_settings: OfficialReleaseBaselineSettings = OFFICIAL_RELEASE_BASELINE_SETTINGS,
) -> dict[str, object]:
    """Return the InterpBench release settings for one method.

    Arguments that are not None replace the release values.
    If ``threshold`` is None, EAP and EAP-IG return a score for every edge
    and ACDC uses the release threshold.
    """
    if method_id not in OFFICIAL_METHOD_IDS:
        raise BaselineProductionError(f"Unknown baseline method {method_id!r}.")
    if threshold is None and method_id == "acdc":
        threshold = release_settings.acdc_threshold
    return {
        "data_size": int(release_settings.data_size),
        "seed": int(release_settings.seed if seed is None else seed),
        "threshold": None if threshold is None else float(threshold),
        "integrated_grad_steps": (
            PUBLISHED_EAP_IG_STEPS if method_id == "eap_ig" else None
        ),
        "sp_epochs": PUBLISHED_SP_EPOCHS,
        "sp_learning_rate": float(release_settings.sp_learning_rate),
        "sp_regularization": float(
            release_settings.sp_regularization
            if sp_regularization is None
            else sp_regularization
        ),
    }


def run_official_baseline_cell(
    *,
    case_id: str,
    method_id: str,
    settings: Mapping[str, object],
    output_dir: str | Path,
    device: str = "cuda:0",
) -> dict[str, object]:
    """Run one baseline method on one case and seed.

    For EAP and EAP-IG without a threshold, the function writes the edge scores to
    ``scores.json`` and also returns the scores and the raw graph.
    Otherwise, the function returns InterpBench's evaluation of the circuit.
    The reported runtime excludes data preparation and evaluation.
    """
    resolved_case_id = str(case_id)
    resolved_method_id = str(method_id)
    if resolved_method_id not in OFFICIAL_METHOD_IDS:
        raise BaselineProductionError(
            f"Unknown baseline method {resolved_method_id!r}."
        )

    from mi.data.interpbench_case_adapter import load_interpbench_benchmark_case
    from mi.evaluation.official_interpbench_baselines import (
        OfficialInterpBenchAttributionResult,
        OfficialInterpBenchBaselineConfig,
        OfficialInterpBenchBaselineResult,
        run_official_interpbench_baseline,
    )
    from mi.evaluation.official_interpbench_evaluation import (
        ordered_raw_edge_identities,
    )
    from mi.file_io import atomic_write_json

    output = Path(output_dir).expanduser().resolve()
    threshold = settings.get("threshold")
    integrated_grad_steps = settings.get("integrated_grad_steps")
    result = run_official_interpbench_baseline(
        case=load_interpbench_benchmark_case(resolved_case_id),
        config=OfficialInterpBenchBaselineConfig(
            method_id=resolved_method_id,
            output_root=output,
            device=device,
            data_size=int(settings["data_size"]),
            seed=int(settings["seed"]),
            threshold=None if threshold is None else float(threshold),
            integrated_grad_steps=(
                None if integrated_grad_steps is None else int(integrated_grad_steps)
            ),
            sp_epochs=int(settings["sp_epochs"]),
            sp_learning_rate=float(settings["sp_learning_rate"]),
            sp_regularization=float(settings["sp_regularization"]),
            clean_data_seed=(
                None
                if settings.get("clean_data_seed") is None
                else int(settings["clean_data_seed"])
            ),
            corrupted_data_seed=(
                None
                if settings.get("corrupted_data_seed") is None
                else int(settings["corrupted_data_seed"])
            ),
        ),
    )
    if (
        not isinstance(
            result,
            (OfficialInterpBenchAttributionResult, OfficialInterpBenchBaselineResult),
        )
        or result.method_runtime_seconds is None
    ):
        raise BaselineProductionError(
            "The baseline result does not report the method runtime."
        )
    cell = {
        "runtime_seconds": float(result.method_runtime_seconds),
        "sampling": dict(result.sampling),
        "settings": dict(settings),
    }
    if isinstance(result, OfficialInterpBenchAttributionResult):
        score_path = output / "scores.json"
        if score_path.exists() or score_path.is_symlink():
            raise BaselineProductionError("The score file already exists.")
        atomic_write_json(
            score_path,
            {
                "case_id": resolved_case_id,
                "method_id": resolved_method_id,
                "seed": int(settings["seed"]),
                "score_semantics": "signed_attribution",
                "scores": result.scores.detach().cpu().tolist(),
                "ordered_edge_identities": list(
                    ordered_raw_edge_identities(result.raw_graph)
                ),
                "producer": {
                    "official_runner": result.to_dict()["official_runner"],
                    "settings": dict(settings),
                    "sampling": dict(result.sampling),
                },
            },
            allow_nan=False,
        )
        cell.update(
            method_output_kind=SCORE_VECTOR_OUTPUT_KIND,
            raw_graph=result.raw_graph,
            scores=result.scores,
        )
    else:
        cell.update(
            method_output_kind=THRESHOLDED_CIRCUIT_OUTPUT_KIND,
            official_evaluation=result.official_evaluation,
        )
    return cell
