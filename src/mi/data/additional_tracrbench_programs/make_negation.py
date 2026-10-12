from tracr.rasp import rasp


def make_negation() -> rasp.SOp:
    """Negate each token in the sequence."""
    negation_function = lambda x: -x

    negated_sequence = rasp.Map(negation_function, rasp.tokens).named(
        "negated_sequence"
    )

    return negated_sequence
