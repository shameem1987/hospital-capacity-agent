"""python -m capacity.cli demo | evaluate | approve"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import forecast as fc
from . import sim
from .agent import assess
from .evaluate import run as run_eval


def _demo(a) -> int:
    train = sim.run(a.seed, days=90)
    model = fc.fit(train, sim.CAP)
    # find the first origin after day 100 where a breach is plausible (otherwise the demo would show nothing)
    cand = [100 * 24 + i * 12 for i in range(0, 160)]
    full = sim.run(a.seed, days=125, snapshot_hours=tuple(cand))
    best = None
    for h0 in cand:
        level = {u: fc.level_factor(model, u, full.arrivals[u], h0) for u in (sim.WARD, sim.ICU)}
        plans = assess(model, full.snapshots[h0], h0, level, sim.CAP, n=150, seed=h0)
        if any(p.alert for p in plans.values()):
            best = (h0, plans, level)
            break
    if best is None:
        print("No capacity alert in the scanned period for this seed; try another --seed.")
        return 0
    h0, plans, level = best
    day, hod = divmod(h0, 24)
    print(f"Forecast issued at day {day}, {hod:02d}:00. Occupancy now: ward {full.occupancy['ward'][h0 - 1]}/{sim.CAP['ward']}, ICU {full.occupancy['icu'][h0 - 1]}/{sim.CAP['icu']}.\n")
    out = []
    for u, p in plans.items():
        b = p.baseline
        print(f"{u.upper()}: P(at or over capacity within 48h) = {b['p_breach']:.0%}; expected hours over capacity {b['expected_hours_at_or_over_cap']:.1f}; "
              f"median in 24/48/72h: {b['p50'][23]:.0f} / {b['p50'][47]:.0f} / {b['p50'][71]:.0f} (80% range at 48h: {b['p10'][47]:.0f} to {b['p90'][47]:.0f})")
        truth = full.occupancy[u][h0:h0 + 72]
        print(f"   what actually happened: {truth[23]} / {truth[47]} / {truth[71]} (peak in 48h: {max(truth[:48])})")
        if p.alert:
            for s in p.steps:
                print(f"   + {s['lever']:28} -> P(breach) {s['p_breach_after']:.0%}")
            for pr in p.proposals:
                print(f"   PROPOSAL {pr.id} [{pr.risk}{', approval required' if pr.requires_approval else ''}] {pr.rationale}")
                out.append(pr.__dict__)
            if p.note:
                print("   ESCALATE:", p.note)
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "proposals.json").write_text(json.dumps(out, indent=2))
        print(f"\nWrote {Path(a.out) / 'proposals.json'}; nothing is applied until a manager approves.")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="capacity", description="Hospital bed-capacity forecasting and levers (SYNTHETIC DATA, decision support only)")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo"); d.add_argument("--seed", type=int, default=2); d.add_argument("--out")
    e = sub.add_parser("evaluate"); e.add_argument("--seeds", type=int, default=8); e.add_argument("--seed-start", type=int, default=11)
    for name in ("approve", "reject"):
        s = sub.add_parser(name); s.add_argument("proposal_id"); s.add_argument("--out", default="out"); s.add_argument("--by", default="manager")
    a = p.parse_args(argv)
    if a.cmd == "demo":
        return _demo(a)
    if a.cmd == "evaluate":
        res = run_eval(list(range(a.seed_start, a.seed_start + a.seeds)))
        for u, v in res.items():
            print(f"\n{u.upper()}: {v['forecasts']} forecasts, real breach within 48h in {v['breach_rate_48h']:.0%} of them")
            print(f"  {'MAE (beds)':22} {'24h':>6} {'48h':>6} {'72h':>6}")
            for m, dct in v["mae"].items():
                print(f"  {m:22} {dct[24]:>6} {dct[48]:>6} {dct[72]:>6}")
            print(f"  80% interval covers {v['interval80_coverage']:.0%} of outcomes | Brier {v['brier']} vs {v['brier_climatology']} for always predicting the base rate")
            for k in ("alert_p>=0.3", "alert_p>=0.5", "alert_rule_now>=90%_of_capacity"):
                print(f"  {k:34} {v[k]}")
        return 0
    path = Path(a.out) / "proposals.json"
    props = json.loads(path.read_text())
    prop = next((x for x in props if x["id"] == a.proposal_id), None)
    if not prop or prop["status"] != "proposed":
        print("no such pending proposal")
        return 1
    prop["status"] = "approved" if a.cmd == "approve" else "rejected"
    prop["decided_by"] = a.by
    path.write_text(json.dumps(props, indent=2))
    print(f"{a.proposal_id} -> {prop['status']} (by {a.by}). Acting on it is the responsible manager's separate, human step.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
