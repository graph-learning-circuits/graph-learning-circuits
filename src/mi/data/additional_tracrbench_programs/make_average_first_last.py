from tracr.rasp import rasp


def make_average_first_last() -> rasp.SOp:
    first_elem_selector = rasp.Select(
        rasp.indices, rasp.indices, lambda x, y: x == 0
    ).named("first_elem_selector")
    first_elem = rasp.Aggregate(first_elem_selector, rasp.tokens, default=None).named(
        "first_elem"
    )

    reverser = rasp.SequenceMap(
        lambda x, y: y - x - 1,
        rasp.indices,
        rasp.SelectorWidth(
            rasp.Select(rasp.indices, rasp.indices, rasp.Comparison.TRUE)
        ),
    )
    reverse_selector = rasp.Select(reverser, rasp.indices, rasp.Comparison.EQ)
    reversed_sequence = rasp.Aggregate(reverse_selector, rasp.tokens).named(
        "reversed_sequence"
    )
    last_elem = rasp.Aggregate(
        first_elem_selector, reversed_sequence, default=None
    ).named("last_elem")

    average_first_last = rasp.SequenceMap(
        lambda x, y: (x + y) / 2.0, first_elem, last_elem
    ).named("average_first_last")

    return average_first_last
