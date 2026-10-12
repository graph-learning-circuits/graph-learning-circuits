from tracr.rasp import rasp


def make_remove_duplicates() -> rasp.SOp:
    eq_selector = rasp.Select(rasp.tokens, rasp.tokens, rasp.Comparison.EQ).named(
        "eq_selector"
    )

    eq_count = rasp.SelectorWidth(eq_selector).named("eq_count")

    index = rasp.Map(lambda x: x + 1, rasp.indices).named("index")
    adjusted_count = rasp.SequenceMap(
        lambda count, idx: count if count <= idx else 0, eq_count, index
    ).named("adjusted_count")

    first_or_zero = rasp.Map(lambda x: 1 if x == 1 else 0, adjusted_count).named(
        "first_or_zero"
    )

    remove_duplicates = rasp.SequenceMap(
        lambda original, flag: original if flag == 1 else 0, rasp.tokens, first_or_zero
    ).named("remove_duplicates")

    return remove_duplicates
