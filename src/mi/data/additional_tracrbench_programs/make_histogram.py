from tracr.rasp import rasp


def make_histogram() -> rasp.SOp:
    """Return each token's frequency in the sequence."""
    equal_selector = rasp.Select(rasp.tokens, rasp.tokens, rasp.Comparison.EQ).named(
        "equal_selector"
    )

    histogram_count = rasp.SelectorWidth(equal_selector).named("histogram_count")

    return histogram_count
