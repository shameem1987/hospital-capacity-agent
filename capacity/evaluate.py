"""Held-out evaluation: parameters fitted on days 0-90 only, forecasts issued from days 100+, scored against what actually happened."""
from __future__ import annotations

from statistics import mean

from . import forecast as fc
from . import sim

HORIZONS = (24, 48, 72)


def origins(n: int, start_day: int = 100, spacing: int = 141) -> list[int]:
    return [start_day * 24 + i * spacing for i in range(n)]


def run(seeds: list[int], n_origins: int = 12, n: int = 200, train_days: int = 90) -> dict:
    org = origins(n_origins)
    total_days = org[-1] // 24 + 5
    agg = {u: {"err": {m: {h: [] for h in HORIZONS} for m in ("agent", "persistence", "seasonal naive")}, "cover": [], "p": [], "truth": [], "rule": [], "n": 0} for u in (sim.WARD, sim.ICU)}
    for seed in seeds:
        model = fc.fit(sim.run(seed, days=train_days), sim.CAP)
        full = sim.run(seed, days=total_days, snapshot_hours=tuple(org))
        for h0 in org:
            level = {u: fc.level_factor(model, u, full.arrivals[u], h0) for u in (sim.WARD, sim.ICU)}
            summ = fc.summarize(fc.forecast(model, full.snapshots[h0], h0, 72, n, seed=h0, level=level), sim.CAP)
            for u in (sim.WARD, sim.ICU):
                a = agg[u]; truth = full.occupancy[u][h0:h0 + 72]
                now, seas = full.occupancy[u][h0 - 1], full.occupancy[u][h0 - 168:h0 - 168 + 72]
                for hz in HORIZONS:
                    j = hz - 1
                    a["err"]["agent"][hz].append(abs(summ[u]["p50"][j] - truth[j]))
                    a["err"]["persistence"][hz].append(abs(now - truth[j]))
                    a["err"]["seasonal naive"][hz].append(abs(seas[j] - truth[j]))
                a["cover"] += [summ[u]["p10"][j] <= truth[j] <= summ[u]["p90"][j] for j in range(72)]
                a["p"].append(summ[u]["p_breach"]); a["truth"].append(max(truth[:48]) >= sim.CAP[u]); a["rule"].append(now >= 0.9 * sim.CAP[u]); a["n"] += 1
    out = {}
    for u, a in agg.items():
        p, y = a["p"], a["truth"]
        base_rate = sum(y) / len(y)
        brier = mean((pi - yi) ** 2 for pi, yi in zip(p, y))
        clim = mean((base_rate - yi) ** 2 for yi in y)

        def pr(flags):
            tp = sum(f and t for f, t in zip(flags, y)); fp = sum(f and not t for f, t in zip(flags, y)); fn = sum((not f) and t for f, t in zip(flags, y))
            return {"precision": round(tp / max(tp + fp, 1), 3), "recall": round(tp / max(tp + fn, 1), 3), "alerts": sum(flags)}
        out[u] = {"forecasts": a["n"], "breach_rate_48h": round(base_rate, 3),
                  "mae": {m: {hz: round(mean(v), 2) for hz, v in d.items()} for m, d in a["err"].items()},
                  "interval80_coverage": round(sum(a["cover"]) / len(a["cover"]), 3),
                  "brier": round(brier, 4), "brier_climatology": round(clim, 4),
                  "alert_p>=0.3": pr([x >= 0.3 for x in p]), "alert_p>=0.5": pr([x >= 0.5 for x in p]), "alert_rule_now>=90%_of_capacity": pr(a["rule"])}
    return out
