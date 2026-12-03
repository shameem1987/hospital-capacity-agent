"""Synthetic hospital bed-flow simulator (hourly). SYNTHETIC OPERATIONAL DATA ONLY: no patient-level clinical content, no real data.

Units: general ward and ICU. Emergency admissions follow hour-of-day and day-of-week patterns with occasional surge episodes;
electives are scheduled in advance (so the schedule is KNOWN to planners). Length of stay is log-normal. When a patient becomes
medically ready, discharge happens only in a daytime window with some probability per hour (the realistic source of 'waiting' patients).
ICU patients transfer to the ward with probability 0.7."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

WARD, ICU = "ward", "icu"
CAP = {WARD: 100, ICU: 16}
HOUR_FAC = [0.5, 0.4, 0.35, 0.3, 0.3, 0.4, 0.6, 0.9, 1.2, 1.4, 1.5, 1.5, 1.5, 1.4, 1.4, 1.4, 1.5, 1.6, 1.6, 1.5, 1.3, 1.0, 0.8, 0.6]
DOW_FAC = [1.1, 1.0, 1.0, 1.0, 1.05, 0.9, 0.95]
BASE = {WARD: 0.50, ICU: 0.115}                  # mean emergency admissions per hour before the hour/day factors
ELECTIVE_PER_WEEKDAY = 5
LOS_MU = {WARD: math.log(3.2 * 24), ICU: math.log(2.5 * 24)}      # hours
LOS_SIGMA = {WARD: 0.75, ICU: 0.8}
DISCH_WINDOW = range(10, 17)
DISCH_P = {"weekday": 0.35, "weekend": 0.18}
TRANSFER_P = 0.7


def is_weekend(h: int) -> bool:
    return (h // 24) % 7 >= 5


def disch_p(h: int) -> float:
    return DISCH_P["weekend" if is_weekend(h) else "weekday"] if (h % 24) in DISCH_WINDOW else 0.0


def poisson(rng: random.Random, lam: float) -> int:
    if lam > 30:
        return max(0, int(round(rng.gauss(lam, math.sqrt(lam)))))
    l, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= l:
            return k
        k += 1


@dataclass
class Patient:
    unit: str
    admit: int
    ready_at: float
    ready_since: int | None = None


@dataclass
class Log:
    occupancy: dict = field(default_factory=lambda: {WARD: [], ICU: []})
    arrivals: dict = field(default_factory=lambda: {WARD: [], ICU: []})          # EMERGENCY arrivals per hour (what a forecaster must predict)
    los_hours: dict = field(default_factory=lambda: {WARD: [], ICU: []})         # completed time-to-ready
    window_ready: dict = field(default_factory=lambda: {"weekday": 0, "weekend": 0})
    window_disch: dict = field(default_factory=lambda: {"weekday": 0, "weekend": 0})
    snapshots: dict = field(default_factory=dict)                                # hour -> census + known elective schedule


def elective_schedule(rng: random.Random, days: int) -> dict[int, int]:
    sched: dict[int, int] = {}
    for d in range(days):
        if d % 7 < 5:
            for _ in range(ELECTIVE_PER_WEEKDAY):
                h = d * 24 + rng.randint(7, 11)
                sched[h] = sched.get(h, 0) + 1
    return sched


def run(seed: int, days: int = 200, snapshot_hours: tuple = (), surge: bool = True) -> Log:
    rng = random.Random(f"hosp-{seed}")
    surge_rng = random.Random(f"surge-{seed}")
    sched = elective_schedule(random.Random(f"elec-{seed}"), days + 5)
    surges, d = [], 14
    while surge and d < days:                                    # surge episodes: +35% emergency demand for 5 to 10 days
        d += surge_rng.randint(20, 45)
        surges.append((d * 24, (d + surge_rng.randint(5, 10)) * 24))
    inpatients: list[Patient] = []
    log = Log()
    for _ in range(int(CAP[WARD] * 0.8)):                         # warm start so day 0 is not empty
        inpatients.append(Patient(WARD, 0, rng.uniform(1, 150)))
    for _ in range(int(CAP[ICU] * 0.75)):
        inpatients.append(Patient(ICU, 0, rng.uniform(1, 80)))
    for h in range(days * 24):
        if h in snapshot_hours:
            log.snapshots[h] = {"census": [(p.unit, h - p.admit, p.ready_since is not None, (h - p.ready_since) if p.ready_since is not None else 0) for p in inpatients],
                                "electives": {k: v for k, v in sched.items() if h <= k < h + 96}}
        sf = 1.35 if any(a <= h < b for a, b in surges) else 1.0
        for unit in (WARD, ICU):
            n = poisson(rng, BASE[unit] * HOUR_FAC[h % 24] * DOW_FAC[(h // 24) % 7] * sf)
            log.arrivals[unit].append(n)
            for _ in range(n):
                inpatients.append(Patient(unit, h, h + rng.lognormvariate(LOS_MU[unit], LOS_SIGMA[unit])))
        for _ in range(sched.get(h, 0)):
            inpatients.append(Patient(WARD, h, h + rng.lognormvariate(LOS_MU[WARD] - 0.2, LOS_SIGMA[WARD])))
        keep, transfers = [], []
        wk = "weekend" if is_weekend(h) else "weekday"
        for p in inpatients:
            if p.ready_since is None and h >= p.ready_at:
                p.ready_since = h
                log.los_hours[p.unit].append(h - p.admit)
            if p.ready_since is not None and (h % 24) in DISCH_WINDOW:
                log.window_ready[wk] += 1
                if rng.random() < disch_p(h):
                    log.window_disch[wk] += 1
                    if p.unit == ICU and rng.random() < TRANSFER_P:
                        transfers.append(Patient(WARD, h, h + rng.lognormvariate(LOS_MU[WARD] - 0.4, LOS_SIGMA[WARD])))
                    continue
            keep.append(p)
        inpatients = keep + transfers
        for unit in (WARD, ICU):
            log.occupancy[unit].append(sum(1 for p in inpatients if p.unit == unit))
    return log
