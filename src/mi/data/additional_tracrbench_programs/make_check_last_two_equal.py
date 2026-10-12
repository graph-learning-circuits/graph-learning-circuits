from tracr.rasp import rasp


def make_check_last_two_equal() -> rasp.SOp:
    length = rasp.SelectorWidth(
        rasp.Select(rasp.tokens, rasp.tokens, rasp.Comparison.TRUE)
    ).named("length")

    # Clamp indices to prevent an empty aggregation.
    last_idx = rasp.Map(lambda l: max(l - 1, 0), length).named("last_idx")
    second_last_idx = rasp.Map(lambda l: max(l - 2, 0), length).named("second_last_idx")

    last_elt = rasp.Aggregate(
        rasp.Select(rasp.indices, last_idx, rasp.Comparison.EQ), rasp.tokens
    ).named("last_elt")

    second_last_elt = rasp.Aggregate(
        rasp.Select(rasp.indices, second_last_idx, rasp.Comparison.EQ), rasp.tokens
    ).named("second_last_elt")

    # Sequences shorter than two tokens return zero.
    has_two = rasp.Map(lambda l: 1 if l >= 2 else 0, length).named("has_two")

    eq = rasp.SequenceMap(
        lambda x, y: 1 if x == y else 0, last_elt, second_last_elt
    ).named("eq")
    return rasp.SequenceMap(lambda e, h: int(e * h), eq, has_two).named(
        "check_last_two_equal"
    )
