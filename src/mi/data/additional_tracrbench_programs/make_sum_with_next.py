from tracr.rasp import rasp


def make_sum_with_next() -> rasp.SOp:
    def shift_by_one() -> rasp.SOp:
        len = rasp.SelectorWidth(
            rasp.Select(rasp.indices, rasp.indices, rasp.Comparison.TRUE)
        )
        shifted_selector = rasp.Select(
            rasp.indices,
            rasp.SequenceMap(lambda x, y: x if x < y - 1 else x - 1, rasp.indices, len),
            lambda x, y: x - 1 == y,
        )
        return rasp.Aggregate(shifted_selector, rasp.tokens)

    shifted_sequence = shift_by_one()
    sum_with_next = rasp.SequenceMap(
        lambda x, y: x + y if y != 0 else x, rasp.tokens, shifted_sequence
    )

    return sum_with_next
