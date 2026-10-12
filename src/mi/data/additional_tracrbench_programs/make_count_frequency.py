from tracr.rasp import rasp


def make_count_frequency() -> rasp.SOp:
    equality_selector = rasp.Select(rasp.tokens, rasp.tokens, rasp.Comparison.EQ).named(
        "equality_selector"
    )

    frequency_count = rasp.SelectorWidth(equality_selector).named("frequency_count")

    return frequency_count
