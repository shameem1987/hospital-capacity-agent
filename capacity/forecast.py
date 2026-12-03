"""Monte Carlo occupancy forecast from the current census. Parameters are FITTED from a training period only; nothing is read from the simulator."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

from .sim import DISCH_WINDOW, ICU, TRANSFER_P, WARD, Log, poisson

DEFAULT_LEVERS: dict = {}


@dataclass
class Model:
    rate: dict            # unit -> [168] mean emergency arrivals per hour by (day of week, hour)
    mu: dict
    sigma: dict
    p_weekday: float
    p_weekend: float
    cap: dict


def fit(train: Log, cap: dict) -> Model:
    n_h = len(train.arrivals[WARD])
    rate = {}
    for u in (WARD, ICU):
        sums, cnts = [0.0] * 168, [0] * 168
        for h, n in enumerate(train.arrivals[u]):
            b = ((h // 24) % 7) * 24 + h % 24
            sums[b] += n; cnts[b] += 1
        overall = sum(train.arrivals[u]) / max(n_h, 1)
        rate[u] = [(s / c) if c else overall for s, c in zip(sums, cnts)]
    mu, sigma = {}, {}
    for u in (WARD, ICU):
        logs = [math.log(max(x, 1.0)) for x in train.los_hours[u]]
        m = sum(logs) / len(logs)
        mu[u], sigma[u] = m, math.sqrt(sum((x - m) ** 2 for x in logs) / max(len(logs) - 1, 1))
    pwd = train.window_disch["weekday"] / max(train.window_ready["weekday"], 1)
    pwe = train.window_disch["weekend"] / max(train.window_ready["weekend"], 1)
    return Model(rate, mu, sigma, pwd, pwe, cap)


def level_factor(model: Model, unit: str, recent: list[int], h0: int, days: int = 7) -> float:
    """Recent demand vs the model's expectation for the same hours: adapts to surges. Clipped so one noisy week cannot dominate."""
    hrs = range(max(0, h0 - 24 * days), h0)
    exp = sum(model.rate[unit][((h // 24) % 7) * 24 + h % 24] for h in hrs)
    return min(1.6, max(0.7, sum(recent[h] for h in hrs) / exp)) if exp > 0 else 1.0


def _trunc_lognormal(rng, mu, sigma, floor_h):
    for _ in range(30):
        x = rng.lognormvariate(mu, sigma)
        if x > floor_h:
            return x
    return floor_h + rng.expovariate(1 / 12)


def _discharge_hour(rng, h0, ready_rel, horizon, p_wd, p_we, window):
    k = max(0, math.ceil(ready_rel))
    while k < horizon:
        h = h0 + k
        if (h % 24) in window and rng.random() < (p_we if (h // 24) % 7 >= 5 else p_wd):
            return k
        k += 1
    return None


def forecast(model: Model, snap: dict, h0: int, horizon: int = 72, n: int = 300, seed: int = 0, levers: dict | None = None,
             level: dict | None = None) -> dict:
    """Returns {unit: [n][horizon] occupancy paths}. Occupancy index j = end of hour h0+j (matches the simulator's log)."""
    L = levers or {}
    window = range(L["window"][0], L["window"][1]) if "window" in L else DISCH_WINDOW
    cap_extra = L.get("surge_beds", 0)
    out = {WARD: [], ICU: []}
    electives = {h: c for h, c in snap["electives"].items() if h0 <= h < h0 + horizon}
    if L.get("defer_electives_hours"):
        electives = {h: c for h, c in electives.items() if h >= h0 + L["defer_electives_hours"]}
    base_seed = seed * 1_000_003
    for s in range(n):
        occ = {WARD: [0] * horizon, ICU: [0] * horizon}

        def stream(code: int, idx: int) -> random.Random:
            """One independent, reproducible random stream per patient/arrival: a lever that removes or moves one patient
            cannot shift anyone else's random draws (common random numbers), so lever effects are measured, not noise."""
            return random.Random(((base_seed + s) * 10_007 + code) * 1_000_003 + idx)

        def place(unit: str, start: int, ready_rel: float, rng):
            """Patient present from hour `start` until discharge; ICU discharges may transfer to the ward."""
            k = _discharge_hour(rng, h0, ready_rel, horizon, model.p_weekday, model.p_weekend, window)
            end = horizon if k is None else k
            for j in range(max(start, 0), end):
                occ[unit][j] += 1
            if unit == ICU and k is not None and rng.random() < TRANSFER_P:
                place(WARD, k, k + rng.lognormvariate(model.mu[WARD] - 0.4, model.sigma[WARD]), rng)

        for i, (unit, elapsed, ready, ready_for) in enumerate(snap["census"]):
            rng = stream(1, i)
            if ready:
                if L.get("expedite_ready"):                           # clinician-flagged ready patients leave without waiting for the window
                    if unit == ICU and rng.random() < TRANSFER_P:
                        place(WARD, 0, rng.lognormvariate(model.mu[WARD] - 0.4, model.sigma[WARD]), rng)
                    continue
                place(unit, 0, -ready_for, rng)
            else:
                total = _trunc_lognormal(rng, model.mu[unit], model.sigma[unit], elapsed)
                place(unit, 0, total - elapsed, rng)
        for k in range(horizon):
            h = h0 + k
            for ui, unit in enumerate((WARD, ICU)):
                lam = model.rate[unit][((h // 24) % 7) * 24 + h % 24] * (level or {}).get(unit, 1.0)
                for j in range(poisson(stream(4, ui * 1000 + k), lam)):
                    rng = stream(2, ui * 1_000_000 + k * 100 + j)
                    place(unit, k, k + rng.lognormvariate(model.mu[unit], model.sigma[unit]), rng)
            for j in range(electives.get(h, 0)):
                rng = stream(3, h * 10 + j)
                place(WARD, k, k + rng.lognormvariate(model.mu[WARD], model.sigma[WARD]), rng)
        for u in (WARD, ICU):
            out[u].append(occ[u])
    out["cap_extra"] = cap_extra
    return out


def quantile(xs: list[float], q: float) -> float:
    v = sorted(xs)
    k = (len(v) - 1) * q
    lo = int(k)
    return v[lo] + (v[min(lo + 1, len(v) - 1)] - v[lo]) * (k - lo)


def summarize(paths: dict, cap: dict, window: int = 48) -> dict:
    res = {}
    for u in (WARD, ICU):
        P = paths[u]
        c = cap[u] + paths.get("cap_extra", 0)
        n = len(P)
        res[u] = {
            "p10": [quantile([p[j] for p in P], 0.1) for j in range(len(P[0]))],
            "p50": [quantile([p[j] for p in P], 0.5) for j in range(len(P[0]))],
            "p90": [quantile([p[j] for p in P], 0.9) for j in range(len(P[0]))],
            "p_breach": sum(1 for p in P if max(p[:window]) >= c) / n,
            "expected_hours_at_or_over_cap": sum(sum(1 for x in p[:window] if x >= c) for p in P) / n,
            "capacity": c,
        }
    return res
