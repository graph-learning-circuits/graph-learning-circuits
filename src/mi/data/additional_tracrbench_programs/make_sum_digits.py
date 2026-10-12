from tracr.rasp import rasp


def make_sum_digits() -> rasp.SOp:
    tens_place = rasp.Map(lambda x: x // 10, rasp.tokens).named("tens_place")
    ones_place = rasp.Map(lambda x: x % 10, rasp.tokens).named("ones_place")
    sum_digits = rasp.SequenceMap(lambda x, y: x + y, tens_place, ones_place).named(
        "sum_digits"
    )

    return sum_digits
