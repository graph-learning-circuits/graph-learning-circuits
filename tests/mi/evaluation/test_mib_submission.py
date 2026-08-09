from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

from mi.file_io import sha256_file
from mi.evaluation.mib_submission import (
    MIBArtifactEvaluationContext,
    build_mib_artifact_evaluation_contexts,
    build_mib_importances_payload,
    load_mib_importances_json,
    mib_importances_output_path,
    write_mib_importances_json,
)


class _NamedEdge:
    def __init__(self, name: str) -> None:
        self.name = name


def _graph_and_template(
    monkeypatch: pytest.MonkeyPatch,
    *,
    local_names: tuple[str, ...] = ("q", "k", "v"),
    template_names: tuple[str, ...] = ("q", "k", "v"),
):
    monkeypatch.setattr(
        "mi.evaluation.mib_methods.autocircuit_edge_to_mib_name",
        lambda edge: edge.name,
    )
    graph_data = SimpleNamespace(
        edge_to_idx={
            _NamedEdge(name): index
            for index, name in enumerate(local_names)
        }
    )
    template = SimpleNamespace(
        cfg={
            "n_layers": 2,
            "n_heads": 2,
            "parallel_attn_mlp": False,
            "d_model": 8,
        },
        nodes={
            "input": SimpleNamespace(),
            "logits": SimpleNamespace(),
        },
        edges={
            name: SimpleNamespace()
            for name in template_names
        },
    )
    return graph_data, template


def test_importances_round_trip_preserves_complete_signed_qkv_scores(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph_data, template = _graph_and_template(
        monkeypatch,
        local_names=("v", "q", "k"),
        template_names=("q", "k", "v"),
    )
    scores = torch.tensor([3.5, -1.25, 0.0], dtype=torch.float64)
    path = tmp_path / "importances.json"

    artifact = write_mib_importances_json(
        path,
        scores,
        graph_data=graph_data,
        eap_graph=template,
    )
    reloaded = load_mib_importances_json(
        path,
        graph_data=graph_data,
        eap_graph=template,
        dtype=torch.float64,
    )
    payload = json.loads(path.read_text(encoding="utf-8"))

    assert artifact.path == path
    assert artifact.sha256 == sha256_file(path)
    assert artifact.num_edges == 3
    assert torch.equal(reloaded, scores)
    assert payload["edges"]["v"]["score"] == 3.5
    assert payload["edges"]["q"]["score"] == -1.25
    assert payload["edges"]["k"]["score"] == 0.0
    assert all(
        edge_payload["in_graph"] is False
        for edge_payload in payload["edges"].values()
    )


@pytest.mark.parametrize(
    "scores",
    [
        torch.tensor([[1.0, 2.0]]),
        torch.tensor([1.0, float("nan"), 3.0]),
        torch.tensor([1.0, float("inf"), 3.0]),
    ],
)
def test_importances_rejects_invalid_score_vectors(
    scores: torch.Tensor,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph_data, template = _graph_and_template(monkeypatch)

    with pytest.raises(ValueError):
        build_mib_importances_payload(
            scores,
            graph_data=graph_data,
            eap_graph=template,
        )


def test_importances_rejects_partial_edge_coverage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph_data, template = _graph_and_template(
        monkeypatch,
        local_names=("q", "k"),
        template_names=("q", "k", "v"),
    )

    with pytest.raises(ValueError, match="complete edge coverage"):
        build_mib_importances_payload(
            torch.tensor([1.0, 2.0]),
            graph_data=graph_data,
            eap_graph=template,
        )


def test_importances_rejects_duplicate_canonical_edge_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph_data, template = _graph_and_template(
        monkeypatch,
        local_names=("q", "q", "v"),
    )

    with pytest.raises(ValueError, match="not one-to-one"):
        build_mib_importances_payload(
            torch.tensor([1.0, 2.0, 3.0]),
            graph_data=graph_data,
            eap_graph=template,
        )


def test_importances_rejects_nonexact_local_indices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph_data, template = _graph_and_template(monkeypatch)
    first_edge = next(iter(graph_data.edge_to_idx))
    graph_data.edge_to_idx[first_edge] = 0.0

    with pytest.raises(ValueError, match="indices must be exact integers"):
        build_mib_importances_payload(
            torch.tensor([1.0, 2.0, 3.0]),
            graph_data=graph_data,
            eap_graph=template,
        )


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (
            lambda payload: payload["edges"].pop("v"),
            "field 'edges' has keys",
        ),
        (
            lambda payload: payload["edges"]["q"].update(score=True),
            "non-numeric score",
        ),
        (
            lambda payload: payload["edges"]["q"].update(in_graph=True),
            "must record in_graph=false",
        ),
        (
            lambda payload: payload["cfg"].update(n_layers=0),
            "n_layers must be a positive integer",
        ),
    ],
)
def test_importances_reload_rejects_artifact_drift(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    mutation,
    message: str,
) -> None:
    graph_data, template = _graph_and_template(monkeypatch)
    path = tmp_path / "importances.json"
    payload = build_mib_importances_payload(
        torch.tensor([1.0, 2.0, 3.0]),
        graph_data=graph_data,
        eap_graph=template,
    )
    mutation(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_mib_importances_json(
            path,
            graph_data=graph_data,
            eap_graph=template,
        )


def test_writer_preserves_existing_destination_when_round_trip_fails(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph_data, template = _graph_and_template(monkeypatch)
    path = tmp_path / "importances.json"
    path.write_text("preserve", encoding="utf-8")
    monkeypatch.setattr(
        "mi.evaluation.mib_submission.load_mib_importances_json",
        lambda *_args, **_kwargs: torch.zeros(3),
    )

    with pytest.raises(RuntimeError, match="round-trip changed"):
        write_mib_importances_json(
            path,
            torch.tensor([1.0, 2.0, 3.0]),
            graph_data=graph_data,
            eap_graph=template,
        )

    assert path.read_text(encoding="utf-8") == "preserve"
    assert list(tmp_path.glob("*.candidate")) == []


def test_importances_output_path_is_task_and_test_scoped(tmp_path) -> None:
    evaluation_path = tmp_path / "evaluation.json"

    assert mib_importances_output_path(
        evaluation_path,
        "test",
        task_id="gpt2_ioi",
    ) == (
        tmp_path
        / "evaluation"
        / "gpt2_ioi"
        / "test"
        / "importances.json"
    )
    with pytest.raises(ValueError, match="exactly --splits=test"):
        mib_importances_output_path(evaluation_path, "val")
    with pytest.raises(ValueError, match="Unsafe MIB task ID"):
        mib_importances_output_path(
            evaluation_path,
            "test",
            task_id="../escape",
        )


def test_artifact_is_frozen_before_official_evaluation_failure(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph_data, template = _graph_and_template(monkeypatch)
    observed: dict[str, object] = {}

    def _evaluate(path):
        observed["path"] = path
        observed["exists"] = path.is_file()
        raise RuntimeError("official evaluator failed")

    delegate = SimpleNamespace(
        case_id="gpt2_ioi",
        graph_data=graph_data,
        eap_graph=template,
        evaluate_importances_json=_evaluate,
    )
    context = MIBArtifactEvaluationContext(
        delegate,
        evaluation_path=tmp_path / "evaluation.json",
        split="test",
    )

    with pytest.raises(RuntimeError, match="official evaluator failed"):
        context.evaluate_edge_scores(torch.tensor([1.0, 2.0, 3.0]))

    assert context.artifact is not None
    assert observed == {
        "path": context.artifact.path,
        "exists": True,
    }
    assert context.artifact.path.is_file()


def test_frozen_artifact_rejects_pre_evaluation_mutation(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph_data, template = _graph_and_template(monkeypatch)

    def _write_and_mutate(*args, **kwargs):
        artifact = write_mib_importances_json(*args, **kwargs)
        artifact.path.write_text(
            artifact.path.read_text(encoding="utf-8") + "\n",
            encoding="utf-8",
        )
        return artifact

    monkeypatch.setattr(
        "mi.evaluation.mib_submission.write_mib_importances_json",
        _write_and_mutate,
    )
    delegate = SimpleNamespace(
        case_id="gpt2_ioi",
        graph_data=graph_data,
        eap_graph=template,
        evaluate_importances_json=lambda _path: pytest.fail(
            "official evaluation must not start"
        ),
    )
    context = MIBArtifactEvaluationContext(
        delegate,
        evaluation_path=tmp_path / "evaluation.json",
        split="test",
    )

    with pytest.raises(RuntimeError, match="changed before official evaluation"):
        context.evaluate_edge_scores(torch.tensor([1.0, 2.0, 3.0]))


def test_frozen_artifact_cannot_change_during_official_evaluation(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph_data, template = _graph_and_template(monkeypatch)

    def _evaluate(path):
        path.write_text(
            path.read_text(encoding="utf-8") + "\n",
            encoding="utf-8",
        )
        return {"cpr": 0.5, "cmd": 0.2}

    delegate = SimpleNamespace(
        case_id="gpt2_ioi",
        graph_data=graph_data,
        eap_graph=template,
        evaluate_importances_json=_evaluate,
    )
    context = MIBArtifactEvaluationContext(
        delegate,
        evaluation_path=tmp_path / "evaluation.json",
        split="test",
    )

    with pytest.raises(RuntimeError, match="changed during official evaluation"):
        context.evaluate_edge_scores(torch.tensor([1.0, 2.0, 3.0]))


def test_artifact_context_is_one_shot(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph_data, template = _graph_and_template(monkeypatch)
    delegate = SimpleNamespace(
        case_id="gpt2_ioi",
        graph_data=graph_data,
        eap_graph=template,
        evaluate_importances_json=lambda _path: {"cpr": 0.5, "cmd": 0.2},
    )
    context = MIBArtifactEvaluationContext(
        delegate,
        evaluation_path=tmp_path / "evaluation.json",
        split="test",
    )

    assert context.evaluate_edge_scores(
        torch.tensor([1.0, 2.0, 3.0])
    ) == {"cpr": 0.5, "cmd": 0.2}
    with pytest.raises(RuntimeError, match="already been frozen"):
        context.evaluate_edge_scores(torch.tensor([3.0, 2.0, 1.0]))


def test_context_builder_accepts_only_one_public_test_context(tmp_path) -> None:
    delegate = SimpleNamespace(case_id="gpt2_ioi")

    contexts = build_mib_artifact_evaluation_contexts(
        {"test": delegate},
        evaluation_path=tmp_path / "evaluation.json",
    )

    assert list(contexts) == ["test"]
    assert contexts["test"].delegate is delegate
    with pytest.raises(ValueError, match="exactly --splits=test"):
        build_mib_artifact_evaluation_contexts(
            {"val": delegate},
            evaluation_path=tmp_path / "evaluation.json",
        )
