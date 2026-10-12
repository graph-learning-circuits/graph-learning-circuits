from tracr.rasp import rasp


def make_test_at_least_two_equal() -> rasp.SOp:
    equal_selector = rasp.Select(rasp.tokens, rasp.tokens, lambda x, y: x == y)
    checks = rasp.SelectorWidth(equal_selector)
    greater_than_2 = rasp.Select(
        checks, rasp.Map(lambda x: 2, rasp.indices), rasp.Comparison.GEQ
    )
    return rasp.Map(lambda x: 1 if x > 0 else 0, rasp.SelectorWidth(greater_than_2))
