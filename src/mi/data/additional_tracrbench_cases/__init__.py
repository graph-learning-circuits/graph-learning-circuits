"""AdditionalTracrBench task definitions and InterpBench case loading."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mi.data.additional_tracrbench_cases.base import AdditionalTracrBenchCase


@dataclass(frozen=True)
class CaseSpec:
    program_name: str
    description: str
    vocab_size: int = 100
    letter_vocab: bool = False
    max_seq_len: int = 6
    causal: bool = True


ADDITIONAL_TRACRBENCH_CASES: dict[str, CaseSpec] = {
    "132": CaseSpec(
        "make_alternate_elements", "Alternate elements with their indices."
    ),
    "133": CaseSpec(
        "make_average_first_last",
        "Set every element to the average of the first and last elements.",
        vocab_size=10,
        max_seq_len=10,
    ),
    "135": CaseSpec(
        "make_check_descending",
        "Check whether the sequence is in descending order.",
        vocab_size=10,
        max_seq_len=10,
    ),
    "136": CaseSpec(
        "make_check_divisibility", "Check whether each element is divisible by three."
    ),
    "138": CaseSpec(
        "make_check_last_two_equal",
        "Check whether the last two sequence elements are equal.",
    ),
    "141": CaseSpec(
        "make_check_power_of_n", "Check whether each element is a power of two."
    ),
    "143": CaseSpec("make_count_frequency", "Replace each element with its frequency."),
    "144": CaseSpec(
        "make_count_prime_factors",
        "Replace each element with its number of prime factors.",
    ),
    "147": CaseSpec(
        "make_element_second",
        "Replace each element with the second sequence element.",
        vocab_size=10,
        max_seq_len=10,
    ),
    "148": CaseSpec(
        "make_first_element",
        "Replace each element with the first sequence element.",
        vocab_size=10,
        max_seq_len=10,
    ),
    "150": CaseSpec("make_histogram", "Replace each element with its histogram count."),
    "151": CaseSpec("make_increment_by_index", "Increment each element by its index."),
    "153": CaseSpec(
        "make_interleave_reverse",
        "Interleave elements with their reverse order at odd indices.",
        vocab_size=5,
        letter_vocab=True,
        causal=False,
    ),
    "154": CaseSpec(
        "make_mask_sequence",
        "Keep index one and replace every other element with zero.",
    ),
    "155": CaseSpec("make_negation", "Negate each sequence element."),
    "157": CaseSpec(
        "make_pairwise_max",
        "Take the maximum of each element and its predecessor.",
        vocab_size=10,
        max_seq_len=10,
    ),
    "161": CaseSpec(
        "make_product_with_next",
        "Multiply each element by its successor.",
        vocab_size=10,
        max_seq_len=10,
    ),
    "162": CaseSpec("make_rank", "Rank each element by value."),
    "163": CaseSpec(
        "make_reflect", "Reflect each element into the range from two through seven."
    ),
    "164": CaseSpec(
        "make_remove_duplicates",
        "Replace every occurrence of a duplicated value with zero.",
    ),
    "165": CaseSpec(
        "make_rotate_left",
        "Rotate the sequence left by one position.",
        vocab_size=10,
        max_seq_len=10,
    ),
    "169": CaseSpec(
        "make_sum_digits", "Replace each integer with the sum of its digits."
    ),
    "172": CaseSpec(
        "make_sum_with_next",
        "Add each element to its successor.",
        vocab_size=10,
        max_seq_len=10,
    ),
    "173": CaseSpec(
        "make_swap_elements",
        "Swap the elements at indices zero and one.",
        vocab_size=10,
        max_seq_len=10,
    ),
    "174": CaseSpec(
        "make_swap_first_last",
        "Swap the first and last sequence elements.",
        vocab_size=5,
        letter_vocab=True,
    ),
    "175": CaseSpec(
        "make_swap_min_max",
        "Swap every occurrence of the minimum and maximum values.",
        vocab_size=10,
        max_seq_len=10,
    ),
    "176": CaseSpec(
        "make_swap_odd_index",
        "Swap each odd-indexed element with its successor.",
        vocab_size=10,
        max_seq_len=10,
    ),
    "178": CaseSpec(
        "make_wrap", "Wrap each element into the range from two through seven."
    ),
    "179": CaseSpec(
        "make_zero_even_indices", "Replace elements at even indices with zero."
    ),
    "180": CaseSpec(
        "make_test_at_least_two_equal", "Check whether at least two elements are equal."
    ),
}


def load_additional_tracrbench_case(case_id: str) -> AdditionalTracrBenchCase:
    """Build an InterpBench case from its task definition."""
    from mi.data.additional_tracrbench_cases.base import (
        AdditionalTracrBenchCase,
        _DescendingSequenceCase,
    )

    resolved_case_id = str(case_id)
    try:
        specification = ADDITIONAL_TRACRBENCH_CASES[resolved_case_id]
    except KeyError as exc:
        raise FileNotFoundError(
            f"{resolved_case_id!r} is not an AdditionalTracrBench case ID."
        ) from exc
    case_type = (
        _DescendingSequenceCase
        if resolved_case_id == "135"
        else AdditionalTracrBenchCase
    )
    return case_type(resolved_case_id, specification)
