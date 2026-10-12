from tracr.rasp import rasp


def make_increment_by_index() -> rasp.SOp:
    incremented_sequence = rasp.SequenceMap(
        lambda x, y: x + y, rasp.tokens, rasp.indices
    ).named("incremented_sequence")

    return incremented_sequence
