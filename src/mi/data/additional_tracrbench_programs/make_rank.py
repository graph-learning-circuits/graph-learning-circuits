from tracr.rasp import rasp


def make_rank() -> rasp.SOp:
    less_than_selector = rasp.Select(
        rasp.tokens, rasp.tokens, rasp.Comparison.LT
    ).named("less_than_selector")

    smaller_count = rasp.SelectorWidth(less_than_selector).named("smaller_count")

    rank = rasp.Map(lambda x: x + 1, smaller_count).named("rank")

    return rank
