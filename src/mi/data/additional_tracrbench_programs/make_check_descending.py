from tracr.rasp import rasp


def make_check_descending():
    shifter = rasp.Select(
        rasp.indices, rasp.indices, lambda x, y: x == y - 1 or (x == 0 and y == 0)
    )
    shifted = rasp.Aggregate(shifter, rasp.tokens)
    checks = rasp.SequenceMap(lambda x, y: 1 if x >= y else 0, shifted, rasp.tokens)
    zero_selector = rasp.Select(
        checks, rasp.Map(lambda x: 0, rasp.indices), rasp.Comparison.EQ
    )
    return rasp.Map(lambda x: 0 if x > 0 else 1, rasp.SelectorWidth(zero_selector))
