from __future__ import annotations

from dataclasses import dataclass

import pytest
from tracr.rasp import rasp

import mi.data.interpbench_behavior_distance as behavior_distance
from mi.data.interpbench_behavior_distance import (
    build_behavior_distance_report,
    normalize_rasp_program,
)
from mi.data.interpbench_case_adapter import load_interpbench_benchmark_case


def test_cases_8_and_24_normalize_to_parametric_identity() -> None:
    case_8 = load_interpbench_benchmark_case("8", bind_published_model=False)
    case_24 = load_interpbench_benchmark_case("24", bind_published_model=False)
    normalization_8 = normalize_rasp_program(
        case_8.get_program(), token_vocabulary=tuple(case_8.get_vocab())
    )
    normalization_24 = normalize_rasp_program(
        case_24.get_program(), token_vocabulary=tuple(case_24.get_vocab())
    )
    assert normalization_8.status == normalization_24.status == "PROVEN"
    assert normalization_8.alphabet_parametric
    assert normalization_24.alphabet_parametric
    assert normalization_8.signature == normalization_24.signature == "tokens"
    assert "Map(identity, x) -> x" in normalization_8.proof_trace
    assert "Select(indices, indices, EQ) -> Diagonal" in normalization_24.proof_trace
    assert (
        "Aggregate(Diagonal, ParametricTokens) -> ParametricTokens"
        in normalization_24.proof_trace
    )


def test_diagonal_integer_aggregate_is_not_certified_as_typed_identity() -> None:
    program = rasp.Aggregate(
        rasp.Select(rasp.indices, rasp.indices, rasp.Comparison.EQ),
        rasp.tokens,
    )
    normalization = normalize_rasp_program(program, token_vocabulary=(0, 1))
    assert normalization.status == "UNKNOWN"
    assert "Aggregate[singleton token-type side condition not proved]" in (
        normalization.unsupported_nodes
    )


@pytest.mark.parametrize(
    ("case_id", "sample"),
    [
        ("8", [0, 4, 9, 4]),
        ("24", ["a", "c", "a", "b"]),
    ],
)
def test_identity_rewrites_agree_with_pinned_evaluator(
    case_id: str,
    sample: list[object],
) -> None:
    case = load_interpbench_benchmark_case(case_id, bind_published_model=False)
    assert list(case.get_correct_output_for_input(sample)) == sample


@dataclass
class _FakeCase:
    name: str
    program: rasp.SOp
    vocab: set[object]
    evaluator: object
    causal: bool = True

    def get_name(self) -> str:
        return self.name

    def get_program(self) -> rasp.SOp:
        return self.program

    def get_vocab(self) -> set[object]:
        return self.vocab

    def get_min_seq_len(self) -> int:
        return 2

    def get_max_seq_len(self) -> int:
        return 5

    def supports_causal_masking(self) -> bool:
        return self.causal

    def get_correct_output_for_input(self, values):
        return self.evaluator(values)


def _pair(report, left: str, right: str):
    pair_id = "|".join(sorted((left, right)))
    return report.pairs[pair_id]


def test_total_distance_covers_every_pair_and_reserves_zero_for_proof(
    monkeypatch,
) -> None:
    identity_a = _FakeCase(
        "a",
        rasp.Map(lambda value: value, rasp.tokens),
        {"x", "y"},
        lambda values: list(values),
    )
    identity_b = _FakeCase(
        "b",
        rasp.Aggregate(
            rasp.Select(rasp.indices, rasp.indices, rasp.Comparison.EQ),
            rasp.tokens,
        ),
        {"p", "q", "r", "s", "t"},
        lambda values: list(values),
    )
    numeric_a = _FakeCase(
        "c",
        rasp.Map(lambda value: value + 0, rasp.tokens),
        {0, 10},
        lambda values: list(values),
    )
    numeric_b = _FakeCase(
        "d",
        rasp.Map(lambda value: 0 + value, rasp.tokens),
        {0, 10},
        lambda values: list(values),
    )
    cases = {case.name: case for case in (identity_a, identity_b, numeric_a, numeric_b)}
    monkeypatch.setattr(
        behavior_distance,
        "load_interpbench_benchmark_case",
        lambda case_id, bind_published_model=False: cases[case_id],
    )

    report = build_behavior_distance_report(
        list(cases),
        seed=17,
        sample_size=64,
        stability_prefix_size=32,
        family_wise_alpha=0.05,
    )
    assert len(report.pairs) == len(report.prefix_pairs) == 6
    alpha_pair = _pair(report, "a", "b")
    assert alpha_pair.certified_zero
    assert alpha_pair.distance == 0.0
    numeric_pair = _pair(report, "c", "d")
    assert numeric_pair.method == "empirical"
    assert numeric_pair.observed_mean_loss == 0.0
    assert numeric_pair.distance == pytest.approx(1.0 / 65.0)
    assert numeric_pair.zero_observation_upper is not None
    assert _pair(report, "a", "c").distance == 1.0
    numeric_stratum = report.cases["c"].stratum
    assert report.stratum_numeric_scale[numeric_stratum] == 10.0


def test_error_outputs_are_tagged_and_never_create_zero(monkeypatch) -> None:
    good = _FakeCase(
        "1",
        rasp.Map(lambda value: value + 1, rasp.tokens),
        {0, 1},
        lambda values: [value + 1 for value in values],
    )
    bad = _FakeCase(
        "2",
        rasp.Map(lambda value: value + 2, rasp.tokens),
        {0, 1},
        lambda _values: (_ for _ in ()).throw(RuntimeError("probe failure")),
    )
    cases = {"1": good, "2": bad}
    monkeypatch.setattr(
        behavior_distance,
        "load_interpbench_benchmark_case",
        lambda case_id, bind_published_model=False: cases[case_id],
    )
    report = build_behavior_distance_report(
        ["1", "2"],
        seed=9,
        sample_size=16,
        stability_prefix_size=8,
        family_wise_alpha=0.05,
    )
    assert report.cases["2"].evaluation_error_count == 16
    pair = report.pairs["1|2"]
    assert not pair.certified_zero
    assert pair.distance == 1.0
