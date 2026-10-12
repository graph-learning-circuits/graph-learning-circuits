from tracr.rasp import rasp


def make_zero_even_indices() -> rasp.SOp:
    indices = rasp.Map(lambda x: x, rasp.indices).named("indices")

    even_odd_marker = rasp.Map(lambda x: 0 if x % 2 == 0 else -1, indices).named(
        "even_odd_marker"
    )

    final_sequence = rasp.SequenceMap(
        lambda elem, marker: elem if marker == -1 else 0, rasp.tokens, even_odd_marker
    ).named("final_sequence")

    return final_sequence
