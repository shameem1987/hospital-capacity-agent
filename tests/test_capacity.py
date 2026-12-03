import json
import random

from capacity import forecast as fc
from capacity import sim
from capacity.agent import LEVERS, assess
from capacity.cli import main
from capacity.evaluate import run as run_eval

CAP = sim.CAP


# ---- simulator ----------------------------------------------------------------------------------------------
def test_simulator_is_deterministic_and_prefix_consistent():
    a, b = sim.run(1, days=40), sim.run(1, days=40)
    assert a.occupancy == b.occupancy and a.arrivals == b.arrivals
    short = sim.run(1, days=30)
    assert short.occupancy["ward"] == sim.run(1, days=45).occupancy["ward"][:30 * 24]          # a training run is exactly the prefix of the full run


def test_regime_is_busy_but_not_permanently_overloaded():
    for seed in (1, 2):
        lg = sim.run(seed, days=120)
        for u in ("ward", "icu"):
            occ = lg.occupancy[u][24 * 14:]
            assert min(occ) >= 0 and 0.6 * CAP[u] < sum(occ) / len(occ) < 0.97 * CAP[u]


def test_discharge_process_is_windowed_and_slower_on_weekends():
    assert all(sim.disch_p(h) == 0 for h in range(0, 24) if h not in sim.DISCH_WINDOW)
    wd = next(h for h in range(24 * 7) if not sim.is_weekend(h) and (h % 24) == 12)
    we = next(h for h in range(24 * 7) if sim.is_weekend(h) and (h % 24) == 12)
    assert sim.disch_p(wd) > sim.disch_p(we) > 0


def test_elective_schedule_is_weekday_only_and_complete():
    s = sim.elective_schedule(random.Random(1), 14)
    assert sum(s.values()) == 10 * sim.ELECTIVE_PER_WEEKDAY
    assert all(((h // 24) % 7) < 5 and 7 <= h % 24 <= 11 for h in s)


def test_snapshots_contain_census_and_known_electives():
    lg = sim.run(1, days=12, snapshot_hours=(240,))
    snap = lg.snapshots[240]
    assert len(snap["census"]) == lg.occupancy["ward"][239] + lg.occupancy["icu"][239]
    assert all(240 <= h < 336 for h in snap["electives"])


# ---- fitting ---------------------------------------------------------------------------------------------------
def test_fit_recovers_the_hidden_process_reasonably():
    m = fc.fit(sim.run(4, days=90), CAP)
    assert abs(m.p_weekday - sim.DISCH_P["weekday"]) < 0.04 and abs(m.p_weekend - sim.DISCH_P["weekend"]) < 0.04
    assert abs(m.mu["ward"] - sim.LOS_MU["ward"]) < 0.3 and abs(m.sigma["ward"] - sim.LOS_SIGMA["ward"]) < 0.15
    assert all(r >= 0 for u in m.rate.values() for r in u) and len(m.rate["ward"]) == 168


def test_level_factor_is_clipped():
    m = fc.fit(sim.run(4, days=60), CAP)
    assert fc.level_factor(m, "ward", [100] * 10000, 5000) == 1.6 and fc.level_factor(m, "ward", [0] * 10000, 5000) == 0.7


# ---- forecasting ----------------------------------------------------------------------------------------------------
H0 = 24 * 100
_train = sim.run(3, days=90)
MODEL = fc.fit(_train, CAP)
_full = sim.run(3, days=110, snapshot_hours=(H0, H0 + 48, H0 + 96))
SNAP = _full.snapshots[H0]


def test_forecast_is_deterministic_shaped_and_integer_valued():
    a = fc.forecast(MODEL, SNAP, H0, 72, 40, seed=5)
    b = fc.forecast(MODEL, SNAP, H0, 72, 40, seed=5)
    assert a == b and len(a["ward"]) == 40 and len(a["ward"][0]) == 72
    assert all(isinstance(x, int) and x >= 0 for p in a["icu"] for x in p)
    assert fc.forecast(MODEL, SNAP, H0, 72, 40, seed=6) != a


def test_quantiles_are_ordered_and_start_near_the_current_census():
    s = fc.summarize(fc.forecast(MODEL, SNAP, H0, 72, 100, seed=1), CAP)
    for u in ("ward", "icu"):
        assert all(lo <= mid <= hi for lo, mid, hi in zip(s[u]["p10"], s[u]["p50"], s[u]["p90"]))
        now = _full.occupancy[u][H0 - 1]
        assert abs(s[u]["p50"][0] - now) <= max(6, 0.15 * now)                    # the first hour is anchored on the real census


def test_levers_never_increase_breach_probability_common_random_numbers():
    """Regression: with a shared random stream, removing one patient shifted every later draw and a lever appeared to make things worse."""
    for h0 in (H0, H0 + 48, H0 + 96):
        snap = _full.snapshots[h0]
        base = fc.summarize(fc.forecast(MODEL, snap, h0, 72, 80, seed=h0), CAP)
        for lev in ({"expedite_ready": True}, {"window": (8, 20)}, {"expedite_ready": True, "window": (8, 20)}):
            res = fc.summarize(fc.forecast(MODEL, snap, h0, 72, 80, seed=h0, levers=lev), CAP)
            for u in ("ward", "icu"):
                assert res[u]["p_breach"] <= base[u]["p_breach"] + 1e-9, (h0, lev, u)


def test_electives_deferral_only_touches_the_ward_and_surge_beds_raise_capacity():
    base = fc.summarize(fc.forecast(MODEL, SNAP, H0, 72, 80, seed=2), CAP)
    defer = fc.summarize(fc.forecast(MODEL, SNAP, H0, 72, 80, seed=2, levers={"defer_electives_hours": 48}), CAP)
    assert defer["icu"]["p50"] == base["icu"]["p50"] and defer["ward"]["p50"][30] <= base["ward"]["p50"][30]
    big = fc.summarize(fc.forecast(MODEL, SNAP, H0, 72, 80, seed=2, levers={"surge_beds": 30}), CAP)
    assert big["ward"]["capacity"] == CAP["ward"] + 30 and big["ward"]["p_breach"] <= base["ward"]["p_breach"]


# ---- agent -----------------------------------------------------------------------------------------------------------------
def test_no_alert_means_no_proposals():
    plans = assess(MODEL, SNAP, H0, {"ward": 1.0, "icu": 1.0}, {"ward": 10_000, "icu": 10_000}, n=40)
    assert not any(p.alert or p.proposals for p in plans.values())


def test_proposals_are_gated_ordered_and_never_automatic():
    tight = {"ward": 85, "icu": 12}                                              # tight enough that an alert fires, loose enough that levers can still help
    plans = assess(MODEL, _full.snapshots[H0 + 96], H0 + 96, {"ward": 1.1, "icu": 1.1}, tight, n=80)
    props = [p for pl in plans.values() for p in pl.proposals]
    assert props and all(p.status == "proposed" for p in props)
    for p in props:
        assert p.requires_approval == (p.risk != "low") and p.effect["p_breach_after"] < p.effect["p_breach_before"]
    order = [l[0] for l in LEVERS]
    for pl in plans.values():
        names = [p.lever for p in pl.proposals]
        assert names == sorted(names, key=order.index)                            # least disruptive first
    assert next(l for l in LEVERS if l[0] == "expedite_ready_discharges")[2] == "low"


def test_escalates_when_levers_cannot_close_the_gap():
    plans = assess(MODEL, SNAP, H0, {"ward": 1.6, "icu": 1.6}, {"ward": 55, "icu": 6}, n=60)
    pl = plans["ward"]
    assert pl.alert and not pl.sufficient and "Escalate" in pl.note


# ---- held-out evaluation floors -------------------------------------------------------------------------------------------------
def test_forecast_beats_baselines_and_is_roughly_calibrated():
    r = run_eval([21, 22], n_origins=8, n=80)["ward"]
    assert r["mae"]["agent"][48] < r["mae"]["persistence"][48] and r["mae"]["agent"][72] < r["mae"]["seasonal naive"][72]
    assert r["brier"] < r["brier_climatology"] and 0.6 <= r["interval80_coverage"] <= 0.97


# ---- cli ------------------------------------------------------------------------------------------------------------------------------
def test_cli_demo_and_approval_flow(tmp_path):
    assert main(["demo", "--seed", "2", "--out", str(tmp_path)]) == 0
    props = json.loads((tmp_path / "proposals.json").read_text())
    assert props and all(p["status"] == "proposed" for p in props)
    pid = props[0]["id"]
    assert main(["approve", pid, "--out", str(tmp_path), "--by", "bed.manager"]) == 0
    assert main(["approve", pid, "--out", str(tmp_path)]) == 1                       # cannot decide twice
    assert json.loads((tmp_path / "proposals.json").read_text())[0]["decided_by"] == "bed.manager"
