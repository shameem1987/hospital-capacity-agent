"""Capacity agent: detect likely bed shortfalls, test operational levers by simulation, propose the least disruptive sufficient plan.

SAFETY BOUNDARY: operational planning only. The agent never judges a patient's clinical readiness: 'expedite' applies only to patients
ALREADY flagged ready for discharge by clinicians in the source data. Every proposal needs human approval from the responsible manager."""
from __future__ import annotations

from dataclasses import dataclass, field

from . import forecast as fc
from .sim import ICU, WARD

# ordered from least to most disruptive
LEVERS = [
    ("expedite_ready_discharges", {"expedite_ready": True}, "low",
     "Discharge patients already flagged medically ready without waiting for the daytime discharge window (transport, paperwork, pharmacy)."),
    ("widen_discharge_window", {"window": (8, 20)}, "medium", "Run discharge processing from 08:00 to 20:00 instead of 10:00 to 17:00."),
    ("defer_electives_48h", {"defer_electives_hours": 48}, "high", "Postpone scheduled elective admissions for the next 48 hours."),
]


@dataclass
class Proposal:
    id: str
    unit: str
    lever: str
    params: dict
    effect: dict
    risk: str
    requires_approval: bool
    rationale: str
    status: str = "proposed"


@dataclass
class Plan:
    unit: str
    baseline: dict
    alert: bool
    steps: list = field(default_factory=list)       # cumulative effect of each lever in order
    proposals: list = field(default_factory=list)
    sufficient: bool = True
    note: str = ""


def assess(model, snap, h0, level, cap, n: int = 300, seed: int = 0, alert_p: float = 0.30, target_p: float = 0.15) -> dict[str, Plan]:
    base_paths = fc.forecast(model, snap, h0, 72, n, seed=seed, level=level)
    base = fc.summarize(base_paths, cap)
    plans: dict[str, Plan] = {}
    n_ready = sum(1 for p in snap["census"] if p[2])
    for unit in (WARD, ICU):
        b = base[unit]
        plan = Plan(unit, b, b["p_breach"] >= alert_p)
        plans[unit] = plan
        if not plan.alert:
            continue
        applied: dict = {}
        prev = b["p_breach"]
        k = 0
        for name, params, risk, why in LEVERS:
            applied = {**applied, **params}
            res = fc.summarize(fc.forecast(model, snap, h0, 72, n, seed=seed, level=level, levers=applied), cap)[unit]
            gain = prev - res["p_breach"]
            plan.steps.append({"lever": name, "p_breach_after": round(res["p_breach"], 3), "gain": round(gain, 3),
                               "hours_over_cap_after": round(res["expected_hours_at_or_over_cap"], 1)})
            if gain > 0.02:                          # only propose levers that measurably help
                k += 1
                extra = f" {n_ready} patients are currently flagged ready." if name == "expedite_ready_discharges" else ""
                plan.proposals.append(Proposal(f"{unit[0].upper()}{k}", unit, name, params, {"p_breach_before": round(prev, 3), "p_breach_after": round(res["p_breach"], 3)},
                                               risk, risk != "low", f"{why}{extra} Reduces breach probability {prev:.0%} to {res['p_breach']:.0%}."))
                prev = res["p_breach"]
            if prev <= target_p:
                break
        if prev > target_p:
            plan.sufficient = False
            plan.note = (f"Even with every modelled lever the 48-hour breach probability stays at {prev:.0%}. Escalate to capacity management: "
                         "options outside this agent's scope include inter-facility transfers, diversion and staffing for surge beds.")
    return plans
