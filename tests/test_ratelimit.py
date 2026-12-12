from filing_extract.ratelimit import TokenBucket


class FakeTime:
    def __init__(self):
        self.now = 0.0

    def clock(self):
        return self.now

    def sleep(self, s):
        self.now += s


def _stamps(rate, capacity, n, idle_first=0.0):
    t = FakeTime()
    bucket = TokenBucket(rate, capacity, clock=t.clock, sleep=t.sleep)
    t.now += idle_first
    stamps = []
    for _ in range(n):
        bucket.acquire()
        stamps.append(t.now)
    return stamps


def _max_in_any_second(stamps):
    # Half-open windows [s, s + 1) starting at each request.
    return max(sum(1 for u in stamps if s <= u < s + 1 - 1e-9) for s in stamps)


def test_default_bucket_never_exceeds_the_rate_in_any_second():
    stamps = _stamps(rate=10, capacity=1, n=100, idle_first=5.0)
    assert _max_in_any_second(stamps) <= 10
    assert stamps[-1] - stamps[0] >= 9.9 - 1e-9  # 100 requests at 10 a second take 9.9 s


def test_a_big_bucket_after_idling_bursts_past_the_rate():
    # Why capacity defaults to 1: capacity 10 at rate 10 lets 19 requests into one second.
    stamps = _stamps(rate=10, capacity=10, n=30, idle_first=5.0)
    assert _max_in_any_second(stamps) == 19


def test_reports_how_long_it_waited():
    t = FakeTime()
    bucket = TokenBucket(4, clock=t.clock, sleep=t.sleep)
    assert bucket.acquire() == 0
    assert abs(bucket.acquire() - 0.25) < 1e-9
