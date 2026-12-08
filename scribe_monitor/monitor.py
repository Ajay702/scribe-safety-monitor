"""The monitoring statistics a deploying CSO needs to put in a DCB0160 monitoring plan.

- sample_size: how many notes to audit to know the error rate to within ±margin.
- wilson: an honest interval for a rate from a small audit.
- Bernoulli CUSUM: watches the weekly audit for a sustained rise (e.g. after a silent supplier model update) and
  alarms sooner than a plain monthly percentage would, at a false-alarm rate chosen up front.
- simulate: replays weeks of audits using the checker's REAL verdicts on clean and errored notes, so the
  detection time includes the checker's own misses and false flags.
"""
import math, random

Z = 1.959964


def wilson(k, n, z=Z):
    if n == 0: return (0.0, 1.0)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def sample_size(p, margin, z=Z):
    return math.ceil(z * z * p * (1 - p) / (margin * margin))


class Cusum:
    """Bernoulli CUSUM for a shift in the flag rate from p0 (in control) to p1 (the rise we must catch)."""
    def __init__(self, p0, p1, h):
        self.a = math.log(p1 / p0); self.b = math.log((1 - p1) / (1 - p0)); self.h = h; self.s = 0.0

    def add(self, flagged):
        self.s = max(0.0, self.s + (self.a if flagged else self.b))
        return self.s > self.h


def simulate(flag_clean, flag_err, *, per_week, q0, q1, change_week, weeks, h, p0, p1, runs=2000, seed=11):
    """flag_clean / flag_err: the checker's actual flag (True/False) on each evaluated clean / errored note.
    q0 -> q1: share of scribe notes carrying an error before / after the supplier update at change_week.
    Returns false-alarm share (alarm before the change) and the weeks-to-detect distribution after it."""
    rnd = random.Random(seed)
    false_alarm, delays = 0, []
    for _ in range(runs):
        c = Cusum(p0, p1, h); fired = None
        for w in range(weeks):
            q = q0 if w < change_week else q1
            for _ in range(per_week):
                f = rnd.choice(flag_err) if rnd.random() < q else rnd.choice(flag_clean)
                if c.add(f): fired = w; break
            if fired is not None: break
        if fired is None: continue
        if fired < change_week: false_alarm += 1
        else: delays.append(fired - change_week + 1)
    delays.sort()
    pct = lambda q: delays[min(len(delays) - 1, int(q * len(delays)))] if delays else None
    return {"false_alarm": false_alarm / runs, "detected": len(delays) / runs,
            "weeks_median": pct(0.5), "weeks_p90": pct(0.9)}


def tune_h(flag_clean, flag_err, *, per_week, q0, p0, p1, weeks_in_control=52, target=0.05, seed=3):
    """Smallest threshold h whose chance of a false alarm within a year of normal running is <= target."""
    for h in [x / 4 for x in range(4, 60)]:
        r = simulate(flag_clean, flag_err, per_week=per_week, q0=q0, q1=q0, change_week=weeks_in_control,
                     weeks=weeks_in_control, h=h, p0=p0, p1=p1, runs=600, seed=seed)
        if r["false_alarm"] <= target: return h
    return 15.0


def weekly_stream(flag_clean, flag_err, *, per_week, q0, q1, change_week, weeks, seed=5):
    """One illustrative run for the chart: weekly flag counts and the CUSUM value at each week's end."""
    rnd = random.Random(seed); out = []
    for w in range(weeks):
        q = q0 if w < change_week else q1
        out.append(sum(rnd.choice(flag_err) if rnd.random() < q else rnd.choice(flag_clean) for _ in range(per_week)))
    return out
