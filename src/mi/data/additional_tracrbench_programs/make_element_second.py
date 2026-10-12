from tracr.rasp import rasp


def make_element_second() -> rasp.SOp:
    second_element_selector = rasp.Select(
        rasp.indices,
        rasp.Map(lambda x: 1, rasp.indices),
        rasp.Comparison.EQ,
    ).named("second_element_selector")

    second_element_sequence = rasp.Aggregate(
        second_element_selector,
        rasp.tokens,
    ).named("second_element_sequence")

    return second_element_sequence
