"""Measure distances between the behavior of RASP programs.

``mi.data.interpbench_program_analysis`` uses the distances to find groups of related cases and to assign cases to folds.
The module groups cases into strata by input type and causal masking, and it evaluates all cases in a stratum on the same 8,192 sampled inputs.
Each input length is drawn uniformly from the valid input lengths of all cases in the stratum.
For programs that provably return their input tokens unchanged, the inputs are restricted growth strings that encode which positions hold equal tokens.
Other inputs draw each token uniformly from the union of the vocabularies in the stratum.
Out-of-domain inputs, ``None`` outputs, and evaluation errors receive distinct tags, and an evaluation error has the maximum loss of 1.
Cases in different strata have distance 1.
Two cases have distance 0 only when their programs are proven equivalent, and distances estimated from ``n`` samples are at least ``1 / (n + 1)``.
"""

from __future__ import annotations

import dis
import hashlib
import json
import math
import numbers
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from tracr.rasp import rasp

from mi.data.interpbench import case_sort_key
from mi.data.interpbench_case_adapter import load_interpbench_benchmark_case

BEHAVIOR_DISTANCE_PROTOCOL_VERSION = 1
BEHAVIOR_DISTANCE_SAMPLE_SIZE = 8192
BEHAVIOR_DISTANCE_STABILITY_PREFIX_SIZE = 4096
BEHAVIOR_DISTANCE_FAMILY_WISE_ALPHA = 0.05

_TAG_PAD = np.uint8(0)
_TAG_INPUT_CLASS = np.uint8(1)
_TAG_BOOL = np.uint8(2)
_TAG_INT = np.uint8(3)
_TAG_FLOAT = np.uint8(4)
_TAG_STRING = np.uint8(5)
_TAG_NONE = np.uint8(6)
_TAG_OUT_OF_DOMAIN = np.uint8(7)
_TAG_ERROR = np.uint8(8)


class BehaviorProofValidationError(RuntimeError):
    """Raised when the outputs of a program contradict its proven normal form."""


@dataclass(frozen=True)
class SemanticNormalization:
    """Normal form of a RASP program and the rewrite rules applied to reach it."""

    status: Literal["PROVEN", "UNKNOWN"]
    signature: str | None
    alphabet_parametric: bool
    proof_trace: tuple[str, ...]
    unsupported_nodes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "signature": self.signature,
            "alphabet_parametric": self.alphabet_parametric,
            "proof_trace": list(self.proof_trace),
            "unsupported_nodes": list(self.unsupported_nodes),
        }


@dataclass(frozen=True)
class BehaviorCaseVector:
    """Tagged outputs of one case on the sampled inputs, with the metadata needed to reproduce them."""

    case_id: str
    stratum: str
    normalization: SemanticNormalization
    certified_zero_signature: str | None
    declared_vocab_size: int
    declared_vocab_types: tuple[str, ...]
    raw_min_length: int
    raw_max_length: int
    causal: bool
    sample_count: int
    sample_bank_sha256: str
    vector_sha256: str
    out_of_domain_count: int
    evaluation_error_count: int
    tags: np.ndarray = field(repr=False, compare=False)
    values: np.ndarray = field(repr=False, compare=False)

    def to_dict(self) -> dict[str, object]:
        return {
            "case_id": self.case_id,
            "stratum": self.stratum,
            "normalization": self.normalization.to_dict(),
            "certified_zero_signature": self.certified_zero_signature,
            "declared_vocab_size": self.declared_vocab_size,
            "declared_vocab_types": list(self.declared_vocab_types),
            "raw_min_length": self.raw_min_length,
            "raw_max_length": self.raw_max_length,
            "causal": self.causal,
            "sample_count": self.sample_count,
            "sample_bank_sha256": self.sample_bank_sha256,
            "vector_sha256": self.vector_sha256,
            "out_of_domain_count": self.out_of_domain_count,
            "evaluation_error_count": self.evaluation_error_count,
        }


@dataclass(frozen=True)
class BehaviorPairDistance:
    """Distance between two cases, with Hoeffding bounds when it is estimated from samples."""

    left_case_id: str
    right_case_id: str
    method: Literal["certified_zero", "exact_cross_stratum", "empirical"]
    distance: float
    similarity: float
    certified_zero: bool
    sample_count: int
    observed_mean_loss: float | None
    observed_disagreement_count: int | None
    observed_disagreement_rate: float | None
    family_wise_alpha: float | None
    empirical_pair_count: int
    hoeffding_one_sided_width: float | None
    mean_loss_lower_one_sided: float | None
    mean_loss_upper_one_sided: float | None
    zero_observation_upper: float | None

    @property
    def pair_id(self) -> str:
        return f"{self.left_case_id}|{self.right_case_id}"

    def to_dict(self) -> dict[str, object]:
        return {
            "left_case_id": self.left_case_id,
            "right_case_id": self.right_case_id,
            "method": self.method,
            "distance": self.distance,
            "similarity": self.similarity,
            "certified_zero": self.certified_zero,
            "sample_count": self.sample_count,
            "observed_mean_loss": self.observed_mean_loss,
            "observed_disagreement_count": self.observed_disagreement_count,
            "observed_disagreement_rate": self.observed_disagreement_rate,
            "family_wise_alpha": self.family_wise_alpha,
            "empirical_pair_count": self.empirical_pair_count,
            "hoeffding_one_sided_width": self.hoeffding_one_sided_width,
            "mean_loss_lower_one_sided": self.mean_loss_lower_one_sided,
            "mean_loss_upper_one_sided": self.mean_loss_upper_one_sided,
            "zero_observation_upper": self.zero_observation_upper,
        }


@dataclass(frozen=True)
class BehaviorDistanceReport:
    """Tagged outputs of every case and the distances between all unordered pairs of cases."""

    version: int
    seed: int
    sample_size: int
    stability_prefix_size: int
    family_wise_alpha: float
    empirical_pair_count: int
    stratum_sample_sha256: dict[str, str]
    stratum_numeric_scale: dict[str, float]
    cases: dict[str, BehaviorCaseVector]
    pairs: dict[str, BehaviorPairDistance]
    prefix_pairs: dict[str, BehaviorPairDistance]

    def to_dict(self) -> dict[str, object]:
        return {
            "version": self.version,
            "seed": self.seed,
            "sample_size": self.sample_size,
            "stability_prefix_size": self.stability_prefix_size,
            "family_wise_alpha": self.family_wise_alpha,
            "empirical_pair_count": self.empirical_pair_count,
            "stratum_sample_sha256": dict(self.stratum_sample_sha256),
            "stratum_numeric_scale": dict(self.stratum_numeric_scale),
            "cases": {
                case_id: vector.to_dict()
                for case_id, vector in sorted(self.cases.items(), key=_case_item_key)
            },
            "pairs": {pair_id: pair.to_dict() for pair_id, pair in self.pairs.items()},
            "prefix_pairs": {
                pair_id: pair.to_dict() for pair_id, pair in self.prefix_pairs.items()
            },
        }


@dataclass(frozen=True)
class _ProofTerm:
    signature: str | None
    alphabet_parametric: bool
    trace: tuple[str, ...]
    unsupported: tuple[str, ...] = ()


@dataclass(frozen=True)
class _AlphaAtom:
    equality_class: int


def _case_item_key(item: tuple[str, object]) -> tuple[int, int | str]:
    return case_sort_key(item[0])


def _callable_is_identity(function: Any) -> bool:
    """Return whether the bytecode of ``function`` only returns its single argument."""
    code = getattr(function, "__code__", None)
    if code is None or code.co_argcount != 1 or code.co_kwonlyargcount != 0:
        return False
    if code.co_freevars or code.co_names:
        return False
    instructions = [
        instruction
        for instruction in dis.get_instructions(function)
        if instruction.opname not in {"CACHE", "COPY_FREE_VARS", "NOP", "RESUME"}
    ]
    return (
        len(instructions) == 2
        and instructions[0].opname == "LOAD_FAST"
        and instructions[0].argval == code.co_varnames[0]
        and instructions[1].opname == "RETURN_VALUE"
    )


def _normalize_rasp_expr(
    expr: Any,
    memo: dict[int, _ProofTerm],
    *,
    singleton_aggregate_preserves_tokens: bool,
) -> _ProofTerm:
    cached = memo.get(id(expr))
    if cached is not None:
        return cached

    if isinstance(expr, rasp.TokensType):
        result = _ProofTerm("tokens", True, ("tokens -> ParametricTokens",))
    elif isinstance(expr, rasp.IndicesType):
        result = _ProofTerm("indices", False, ("indices -> Indices",))
    elif isinstance(expr, rasp.LengthType):
        result = _ProofTerm("length", False, ("length -> Length",))
    elif isinstance(expr, rasp.Full):
        value = _typed_scalar_payload(expr.fill)
        result = _ProofTerm(
            f"full:{json.dumps(value, sort_keys=True, separators=(',', ':'))}",
            False,
            ("Full(c) -> Constant(c)",),
        )
    elif isinstance(expr, rasp.Map):
        inner = _normalize_rasp_expr(
            expr.inner,
            memo,
            singleton_aggregate_preserves_tokens=singleton_aggregate_preserves_tokens,
        )
        if inner.signature is not None and _callable_is_identity(expr.f):
            result = _ProofTerm(
                inner.signature,
                inner.alphabet_parametric,
                (*inner.trace, "Map(identity, x) -> x"),
                inner.unsupported,
            )
        else:
            result = _ProofTerm(
                None,
                False,
                inner.trace,
                (*inner.unsupported, "Map[unsupported callable]"),
            )
    elif isinstance(expr, rasp.Select):
        keys = _normalize_rasp_expr(
            expr.keys,
            memo,
            singleton_aggregate_preserves_tokens=singleton_aggregate_preserves_tokens,
        )
        queries = _normalize_rasp_expr(
            expr.queries,
            memo,
            singleton_aggregate_preserves_tokens=singleton_aggregate_preserves_tokens,
        )
        if (
            keys.signature == "indices"
            and queries.signature == "indices"
            and expr.predicate is rasp.Comparison.EQ
        ):
            result = _ProofTerm(
                "diagonal_selector",
                True,
                (
                    *keys.trace,
                    *queries.trace,
                    "Select(indices, indices, EQ) -> Diagonal",
                ),
            )
        else:
            result = _ProofTerm(
                None,
                False,
                (*keys.trace, *queries.trace),
                (*keys.unsupported, *queries.unsupported, "Select[unsupported]"),
            )
    elif isinstance(expr, rasp.Aggregate):
        selector = _normalize_rasp_expr(
            expr.selector,
            memo,
            singleton_aggregate_preserves_tokens=singleton_aggregate_preserves_tokens,
        )
        sop = _normalize_rasp_expr(
            expr.sop,
            memo,
            singleton_aggregate_preserves_tokens=singleton_aggregate_preserves_tokens,
        )
        if (
            selector.signature == "diagonal_selector"
            and sop.alphabet_parametric
            and singleton_aggregate_preserves_tokens
        ):
            result = _ProofTerm(
                sop.signature,
                True,
                (
                    *selector.trace,
                    *sop.trace,
                    "Aggregate(Diagonal, ParametricTokens) -> ParametricTokens",
                ),
                (*selector.unsupported, *sop.unsupported),
            )
        else:
            side_condition = (
                ()
                if singleton_aggregate_preserves_tokens
                else ("Aggregate[singleton token-type side condition not proved]",)
            )
            result = _ProofTerm(
                None,
                False,
                (*selector.trace, *sop.trace),
                (
                    *selector.unsupported,
                    *sop.unsupported,
                    *side_condition,
                    "Aggregate[unsupported]",
                ),
            )
    elif isinstance(expr, rasp.SelectorWidth):
        selector = _normalize_rasp_expr(
            expr.selector,
            memo,
            singleton_aggregate_preserves_tokens=singleton_aggregate_preserves_tokens,
        )
        if selector.signature == "diagonal_selector":
            result = _ProofTerm(
                "full:int:1",
                False,
                (*selector.trace, "SelectorWidth(Diagonal) -> Constant(1)"),
            )
        else:
            result = _ProofTerm(
                None,
                False,
                selector.trace,
                (*selector.unsupported, "SelectorWidth[unsupported]"),
            )
    else:
        result = _ProofTerm(
            None,
            False,
            (),
            (type(expr).__name__,),
        )
    memo[id(expr)] = result
    return result


def normalize_rasp_program(
    program: rasp.SOp,
    *,
    token_vocabulary: Sequence[object] | None = None,
) -> SemanticNormalization:
    """Rewrite a RASP program into a normal form with proven rewrite rules.

    The status is ``"UNKNOWN"`` when the program contains an expression that no rule covers.
    """
    singleton_aggregate_preserves_tokens = bool(token_vocabulary) and all(
        not isinstance(value, (bool, numbers.Integral)) for value in token_vocabulary
    )
    term = _normalize_rasp_expr(
        program,
        {},
        singleton_aggregate_preserves_tokens=singleton_aggregate_preserves_tokens,
    )
    unsupported = tuple(sorted(set(term.unsupported)))
    status: Literal["PROVEN", "UNKNOWN"] = (
        "PROVEN" if term.signature is not None and not unsupported else "UNKNOWN"
    )
    return SemanticNormalization(
        status=status,
        signature=term.signature if status == "PROVEN" else None,
        alphabet_parametric=bool(status == "PROVEN" and term.alphabet_parametric),
        proof_trace=term.trace,
        unsupported_nodes=unsupported,
    )


def _typed_scalar_payload(value: object) -> dict[str, object]:
    if value is None:
        return {"type": "none", "value": None}
    if isinstance(value, bool):
        return {"type": "bool", "value": value}
    if isinstance(value, numbers.Integral):
        return {"type": "int", "value": int(value)}
    if isinstance(value, numbers.Real):
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError(f"Expected a finite scalar, got {value!r}.")
        return {"type": "float", "value": numeric.hex()}
    if isinstance(value, str):
        return {"type": "string", "value": value}
    raise TypeError(f"Unsupported scalar {value!r}.")


def _typed_token_key(value: object) -> tuple[str, str]:
    payload = _typed_scalar_payload(value)
    return str(payload["type"]), json.dumps(payload["value"], sort_keys=True)


def _typed_value_code(value: object) -> int:
    payload = json.dumps(
        _typed_scalar_payload(value), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    # A 48-bit digest fits exactly in float64.
    return int.from_bytes(hashlib.sha256(payload).digest()[:6], "big")


def _case_semantic_stratum(case: Any, normalization: SemanticNormalization) -> str:
    causal = bool(case.supports_causal_masking())
    if normalization.alphabet_parametric:
        kind = "alphabet_parametric"
    else:
        vocab = tuple(case.get_vocab())
        if vocab and all(
            isinstance(value, numbers.Real) and not isinstance(value, bool)
            for value in vocab
        ):
            kind = "numeric"
        elif vocab and all(isinstance(value, str) for value in vocab):
            kind = "concrete_string"
        else:
            type_names = sorted(
                {
                    f"{type(value).__module__}.{type(value).__qualname__}"
                    for value in vocab
                }
            )
            kind = (
                "concrete_"
                + hashlib.sha256("\n".join(type_names).encode("utf-8")).hexdigest()[:12]
            )
    return f"{kind}:causal={str(causal).lower()}"


def _sample_seed(seed: int, stratum: str) -> int:
    digest = hashlib.sha256(f"{seed}\0{stratum}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def _sample_equality_pattern(length: int, rng: random.Random) -> tuple[int, ...]:
    pattern = [0]
    maximum = 0
    for _ in range(1, length):
        value = rng.randrange(maximum + 2)
        pattern.append(value)
        maximum = max(maximum, value)
    return tuple(pattern)


def _sample_bank(
    *,
    stratum: str,
    cases: Sequence[Any],
    sample_size: int,
    seed: int,
) -> tuple[tuple[object, ...], ...]:
    rng = random.Random(_sample_seed(seed, stratum))
    lengths = sorted(
        {
            length
            for case in cases
            for length in range(case.get_min_seq_len() - 1, case.get_max_seq_len())
        }
    )
    if not lengths:
        raise ValueError(f"Stratum {stratum!r} has no valid input lengths.")
    if stratum.startswith("alphabet_parametric:"):
        return tuple(
            _sample_equality_pattern(rng.choice(lengths), rng)
            for _ in range(sample_size)
        )
    domain_by_key: dict[tuple[str, str], object] = {}
    for case in cases:
        for value in case.get_vocab():
            domain_by_key.setdefault(_typed_token_key(value), value)
    domain = [domain_by_key[key] for key in sorted(domain_by_key)]
    if not domain:
        raise ValueError(f"Stratum {stratum!r} has an empty vocabulary.")
    return tuple(
        tuple(rng.choice(domain) for _ in range(rng.choice(lengths)))
        for _ in range(sample_size)
    )


def _sample_bank_sha256(samples: Sequence[Sequence[object]]) -> str:
    payload = [[_typed_scalar_payload(value) for value in sample] for sample in samples]
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _strict_vocab_contains(vocab_keys: set[tuple[str, str]], value: object) -> bool:
    try:
        return _typed_token_key(value) in vocab_keys
    except (TypeError, ValueError):
        return False


def _set_tagged_scalar(
    tags: np.ndarray,
    values: np.ndarray,
    row: int,
    column: int,
    value: object,
    *,
    alpha_input: Sequence[_AlphaAtom] | None,
) -> None:
    if value is None:
        tags[row, column] = _TAG_NONE
        return
    if alpha_input is not None:
        for atom in alpha_input:
            if value is atom or (type(value) is type(atom) and value == atom):
                tags[row, column] = _TAG_INPUT_CLASS
                values[row, column] = float(atom.equality_class)
                return
        raise BehaviorProofValidationError(
            f"Output {value!r} is not a copy of an input token."
        )
    if isinstance(value, (bool, np.bool_)):
        tags[row, column] = _TAG_BOOL
        values[row, column] = float(bool(value))
    elif isinstance(value, numbers.Integral):
        tags[row, column] = _TAG_INT
        values[row, column] = float(int(value))
    elif isinstance(value, numbers.Real):
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError(f"Non-finite program output {value!r}.")
        tags[row, column] = _TAG_FLOAT
        values[row, column] = numeric
    elif isinstance(value, str):
        tags[row, column] = _TAG_STRING
        values[row, column] = _typed_value_code(value)
    else:
        raise TypeError(f"Unsupported program output {value!r}.")


def _build_case_vector(
    *,
    case: Any,
    stratum: str,
    normalization: SemanticNormalization,
    samples: Sequence[Sequence[object]],
    sample_bank_sha256: str,
) -> BehaviorCaseVector:
    case_id = str(case.get_name())
    raw_min_length = int(case.get_min_seq_len()) - 1
    raw_max_length = int(case.get_max_seq_len()) - 1
    max_length = max(len(sample) for sample in samples)
    tags = np.full((len(samples), max_length), _TAG_PAD, dtype=np.uint8)
    values = np.zeros((len(samples), max_length), dtype=np.float64)
    vocab = tuple(case.get_vocab())
    vocab_keys = {_typed_token_key(value) for value in vocab}
    out_of_domain_count = 0
    evaluation_error_count = 0

    for row, sample in enumerate(samples):
        alpha_input: tuple[_AlphaAtom, ...] | None = None
        if stratum.startswith("alphabet_parametric:"):
            alpha_input = tuple(_AlphaAtom(int(value)) for value in sample)
            raw_input: list[object] = list(alpha_input)
            in_domain = raw_min_length <= len(raw_input) <= raw_max_length
        else:
            raw_input = list(sample)
            in_domain = raw_min_length <= len(raw_input) <= raw_max_length and all(
                _strict_vocab_contains(vocab_keys, value) for value in raw_input
            )
        if not in_domain:
            tags[row, : len(raw_input)] = _TAG_OUT_OF_DOMAIN
            out_of_domain_count += 1
            continue
        try:
            raw_output = list(case.get_correct_output_for_input(raw_input))
            if len(raw_output) != len(raw_input):
                raise ValueError(
                    f"Program returned {len(raw_output)} values for {len(raw_input)} inputs."
                )
            for column, value in enumerate(raw_output):
                _set_tagged_scalar(
                    tags,
                    values,
                    row,
                    column,
                    value,
                    alpha_input=alpha_input,
                )
            if normalization.alphabet_parametric:
                expected = np.asarray(sample, dtype=np.float64)
                if not (
                    np.all(tags[row, : len(sample)] == _TAG_INPUT_CLASS)
                    and np.array_equal(values[row, : len(sample)], expected)
                ):
                    raise BehaviorProofValidationError(
                        f"Outputs of case {case_id} contradict its proven normal form."
                    )
        except BehaviorProofValidationError:
            raise
        except Exception:
            tags[row, : len(raw_input)] = _TAG_ERROR
            values[row, : len(raw_input)] = 0.0
            evaluation_error_count += 1

    vector_hash = hashlib.sha256()
    vector_hash.update(tags.tobytes(order="C"))
    vector_hash.update(values.tobytes(order="C"))
    vocab_types = tuple(
        sorted(
            {f"{type(value).__module__}.{type(value).__qualname__}" for value in vocab}
        )
    )
    certified_signature = None
    if normalization.alphabet_parametric and normalization.signature is not None:
        certified_signature = (
            f"{normalization.signature}|raw_lengths={raw_min_length}:{raw_max_length}"
            f"|causal={str(bool(case.supports_causal_masking())).lower()}"
        )
    return BehaviorCaseVector(
        case_id=case_id,
        stratum=stratum,
        normalization=normalization,
        certified_zero_signature=certified_signature,
        declared_vocab_size=len(vocab),
        declared_vocab_types=vocab_types,
        raw_min_length=raw_min_length,
        raw_max_length=raw_max_length,
        causal=bool(case.supports_causal_masking()),
        sample_count=len(samples),
        sample_bank_sha256=sample_bank_sha256,
        vector_sha256=vector_hash.hexdigest(),
        out_of_domain_count=out_of_domain_count,
        evaluation_error_count=evaluation_error_count,
        tags=tags,
        values=values,
    )


def _declared_numeric_scale(cases: Sequence[Any]) -> float:
    """Return the range of the numeric vocabulary values of the cases, with a minimum of 1."""
    values = [
        float(value)
        for case in cases
        for value in case.get_vocab()
        if isinstance(value, numbers.Real) and not isinstance(value, bool)
    ]
    if not values:
        return 1.0
    if any(not math.isfinite(value) for value in values):
        raise ValueError("Expected finite vocabulary values in a numeric stratum.")
    return max(1.0, max(values) - min(values))


def _empirical_distance(
    left: BehaviorCaseVector,
    right: BehaviorCaseVector,
    *,
    sample_count: int,
    numeric_scale: float,
) -> tuple[float, int]:
    left_tags = left.tags[:sample_count]
    right_tags = right.tags[:sample_count]
    left_values = left.values[:sample_count]
    right_values = right.values[:sample_count]
    active = (left_tags != _TAG_PAD) | (right_tags != _TAG_PAD)
    losses = np.ones(left_tags.shape, dtype=np.float64)
    same_tag = left_tags == right_tags
    exact_zero_tags = (
        (left_tags == _TAG_NONE)
        | (left_tags == _TAG_OUT_OF_DOMAIN)
        | (left_tags == _TAG_PAD)
    )
    losses[same_tag & exact_zero_tags] = 0.0
    coded_tags = (
        (left_tags == _TAG_INPUT_CLASS)
        | (left_tags == _TAG_BOOL)
        | (left_tags == _TAG_STRING)
    )
    losses[same_tag & coded_tags & (left_values == right_values)] = 0.0
    for numeric_tag in (_TAG_INT, _TAG_FLOAT):
        mask = same_tag & (left_tags == numeric_tag)
        losses[mask] = np.minimum(
            1.0,
            np.abs(left_values[mask] - right_values[mask]) / numeric_scale,
        )
    losses[(left_tags == _TAG_ERROR) | (right_tags == _TAG_ERROR)] = 1.0
    active_counts = np.maximum(1, active.sum(axis=1))
    sample_losses = (losses * active).sum(axis=1) / active_counts
    return float(sample_losses.mean()), int(np.count_nonzero(sample_losses > 0.0))


def _pair_distance_records(
    vectors: Mapping[str, BehaviorCaseVector],
    *,
    sample_count: int,
    family_wise_alpha: float,
    numeric_scale_by_stratum: Mapping[str, float],
) -> tuple[dict[str, BehaviorPairDistance], int]:
    ordered = [vectors[case_id] for case_id in sorted(vectors, key=case_sort_key)]
    empirical_pair_count = sum(
        1
        for left_index, left in enumerate(ordered)
        for right in ordered[left_index + 1 :]
        if left.stratum == right.stratum
        and not (
            left.certified_zero_signature is not None
            and left.certified_zero_signature == right.certified_zero_signature
        )
    )
    width = (
        math.sqrt(
            math.log(empirical_pair_count / family_wise_alpha) / (2.0 * sample_count)
        )
        if empirical_pair_count
        else 0.0
    )
    records: dict[str, BehaviorPairDistance] = {}
    for left_index, left in enumerate(ordered):
        for right in ordered[left_index + 1 :]:
            if (
                left.certified_zero_signature is not None
                and left.certified_zero_signature == right.certified_zero_signature
            ):
                record = BehaviorPairDistance(
                    left.case_id,
                    right.case_id,
                    "certified_zero",
                    0.0,
                    1.0,
                    True,
                    0,
                    0.0,
                    0,
                    0.0,
                    None,
                    empirical_pair_count,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                )
            elif left.stratum != right.stratum:
                record = BehaviorPairDistance(
                    left.case_id,
                    right.case_id,
                    "exact_cross_stratum",
                    1.0,
                    0.0,
                    False,
                    0,
                    None,
                    None,
                    None,
                    None,
                    empirical_pair_count,
                    None,
                    1.0,
                    1.0,
                    None,
                )
            else:
                observed_mean, disagreement_count = _empirical_distance(
                    left,
                    right,
                    sample_count=sample_count,
                    numeric_scale=float(numeric_scale_by_stratum[left.stratum]),
                )
                floor = 1.0 / (sample_count + 1.0)
                distance = floor + (1.0 - floor) * observed_mean
                zero_upper = (
                    1.0
                    - math.exp(
                        math.log(family_wise_alpha / empirical_pair_count)
                        / sample_count
                    )
                    if disagreement_count == 0 and empirical_pair_count
                    else None
                )
                record = BehaviorPairDistance(
                    left.case_id,
                    right.case_id,
                    "empirical",
                    distance,
                    1.0 - distance,
                    False,
                    sample_count,
                    observed_mean,
                    disagreement_count,
                    disagreement_count / sample_count,
                    family_wise_alpha,
                    empirical_pair_count,
                    width,
                    max(0.0, observed_mean - width),
                    min(1.0, observed_mean + width),
                    zero_upper,
                )
            records[record.pair_id] = record
    return records, empirical_pair_count


def build_behavior_distance_report(
    case_ids: Sequence[str],
    *,
    seed: int,
    sample_size: int = BEHAVIOR_DISTANCE_SAMPLE_SIZE,
    stability_prefix_size: int = BEHAVIOR_DISTANCE_STABILITY_PREFIX_SIZE,
    family_wise_alpha: float = BEHAVIOR_DISTANCE_FAMILY_WISE_ALPHA,
) -> BehaviorDistanceReport:
    """Evaluate each case on its sampled inputs and compute the distance between every unordered pair of cases.

    The report also holds the distances computed from the first ``stability_prefix_size`` samples.
    """
    ordered_case_ids = tuple(
        sorted({str(case_id) for case_id in case_ids}, key=case_sort_key)
    )
    if len(ordered_case_ids) < 2:
        raise ValueError("Behavior distance requires at least two unique cases.")
    if sample_size <= 0 or not 0 < stability_prefix_size < sample_size:
        raise ValueError("Expected 0 < stability_prefix_size < sample_size.")
    if not 0.0 < family_wise_alpha < 1.0:
        raise ValueError("family_wise_alpha must lie strictly between zero and one.")

    cases = {
        case_id: load_interpbench_benchmark_case(
            case_id,
            bind_published_model=False,
        )
        for case_id in ordered_case_ids
    }
    normalizations = {
        case_id: normalize_rasp_program(
            case.get_program(),
            token_vocabulary=tuple(case.get_vocab()),
        )
        for case_id, case in cases.items()
    }
    strata: dict[str, list[Any]] = {}
    for case_id, case in cases.items():
        stratum = _case_semantic_stratum(case, normalizations[case_id])
        strata.setdefault(stratum, []).append(case)

    samples_by_stratum = {
        stratum: _sample_bank(
            stratum=stratum,
            cases=stratum_cases,
            sample_size=sample_size,
            seed=seed,
        )
        for stratum, stratum_cases in sorted(strata.items())
    }
    sample_hashes = {
        stratum: _sample_bank_sha256(samples)
        for stratum, samples in samples_by_stratum.items()
    }
    numeric_scales = {
        stratum: _declared_numeric_scale(stratum_cases)
        for stratum, stratum_cases in sorted(strata.items())
    }
    vectors: dict[str, BehaviorCaseVector] = {}
    for case_id, case in cases.items():
        stratum = _case_semantic_stratum(case, normalizations[case_id])
        vectors[case_id] = _build_case_vector(
            case=case,
            stratum=stratum,
            normalization=normalizations[case_id],
            samples=samples_by_stratum[stratum],
            sample_bank_sha256=sample_hashes[stratum],
        )

    pairs, empirical_pair_count = _pair_distance_records(
        vectors,
        sample_count=sample_size,
        family_wise_alpha=family_wise_alpha,
        numeric_scale_by_stratum=numeric_scales,
    )
    prefix_pairs, prefix_empirical_pair_count = _pair_distance_records(
        vectors,
        sample_count=stability_prefix_size,
        family_wise_alpha=family_wise_alpha,
        numeric_scale_by_stratum=numeric_scales,
    )
    if prefix_empirical_pair_count != empirical_pair_count:
        raise AssertionError(
            "The number of case pairs with estimated distances differs between the full "
            "sample and its prefix."
        )
    expected_pair_count = len(ordered_case_ids) * (len(ordered_case_ids) - 1) // 2
    if len(pairs) != expected_pair_count or len(prefix_pairs) != expected_pair_count:
        raise AssertionError(
            "Behavior distance did not cover every unordered case pair."
        )
    return BehaviorDistanceReport(
        version=BEHAVIOR_DISTANCE_PROTOCOL_VERSION,
        seed=int(seed),
        sample_size=int(sample_size),
        stability_prefix_size=int(stability_prefix_size),
        family_wise_alpha=float(family_wise_alpha),
        empirical_pair_count=empirical_pair_count,
        stratum_sample_sha256=sample_hashes,
        stratum_numeric_scale=numeric_scales,
        cases=vectors,
        pairs=pairs,
        prefix_pairs=prefix_pairs,
    )
