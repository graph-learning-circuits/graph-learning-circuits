from tracr.rasp import rasp


def pow_of_n(n: int, x: int) -> int:
    # TracrBench counts 1 as n^0.
    if x == 1:
        return 1
    if x < 1 or n <= 1:
        return 0

    while x % n == 0:
        x //= n
    return 1 if x == 1 else 0


def make_check_power_of_n(n: int = 2) -> rasp.SOp:
    return rasp.Map(lambda x: pow_of_n(n, x), rasp.tokens).named(f"check_power_of_{n}")
