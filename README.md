# hospital-capacity-agent

> **Synthetic data and operational decision support only. Not a clinical tool.** This project forecasts *bed occupancy* from a simulated hospital's bed-flow data. It contains no patient-level clinical content and never judges a patient's readiness, diagnosis or treatment. Its one discharge-related lever applies **only to patients that clinicians have already flagged as medically ready**, and every proposal needs approval from the responsible manager. Real deployment would need governance, privacy review, local validation and clinical-safety sign-off.

**Forecast ward and ICU occupancy 72 hours ahead with honest uncertainty, warn when a shortfall is likely, test operational levers by simulation, and propose the least disruptive plan that works, or say plainly when none does.**

```
census + known elective schedule + fitted flow model -> 300 Monte Carlo futures -> P(at or over capacity within 48h)
   -> alert? -> test levers in order of disruption (common random numbers) -> propose only levers that measurably help
   -> still above target? -> ESCALATE to capacity management
```

## See it work
```bash
python -m capacity.cli demo --seed 5
```
```
Forecast issued at day 107, 12:00. Occupancy now: ward 90/100, ICU 8/16.
WARD: P(at or over capacity within 48h) = 40%; expected hours over capacity 1.6; median in 24/48/72h: 90 / 86 / 84 (80% range at 48h: 77 to 94)
   what actually happened: 90 / 88 / 85 (peak in 48h: 96)
   + expedite_ready_discharges    -> P(breach) 37%
   + widen_discharge_window       -> P(breach) 5%
   PROPOSAL W1 [low] Discharge patients already flagged medically ready without waiting for the daytime discharge window ... 5 patients are currently flagged ready. Reduces breach probability 40% to 37%.
   PROPOSAL W2 [medium, approval required] Run discharge processing from 08:00 to 20:00 instead of 10:00 to 17:00. Reduces breach probability 37% to 5%.
```
The demo also prints what actually happened afterwards, so you can judge the forecast.

## How it works
- **A synthetic hospital** (`sim.py`): emergency admissions with hour-of-day and weekday patterns and surge episodes; scheduled electives (known in advance); log-normal length of stay; daytime-window discharge with a per-hour probability, which creates "ready but waiting" patients; ICU-to-ward transfers.
- **A forecaster fitted from data only** (`forecast.py`): arrival rates by hour-of-week, length-of-stay and discharge-window probabilities estimated from a **training period (days 0 to 90)**; a surge adjustment from the last 7 days; each current patient's remaining stay sampled conditional on time already spent.
- **An agent** (`agent.py`): alerts when P(breach within 48h) is at least 30%, then evaluates levers cumulatively in order of disruption (expedite flagged-ready discharges, widen the discharge window, defer electives) and proposes only levers whose measured gain exceeds 2 points, stopping once the probability falls below 15%.

## Measured results (held out)
`python -m capacity.cli evaluate`: 8 hospitals, 12 forecast origins each (96 forecasts per unit), issued after day 100 using only data and parameters from before it, scored against what actually happened.

| Ward | 24 h | 48 h | 72 h |
|---|---|---|---|
| Mean absolute error, **agent** (beds) | **4.1** | **5.9** | **7.9** |
| Persistence (assume nothing changes) | 4.9 | 7.6 | 9.8 |
| Seasonal naive (same hour last week) | 11.5 | 11.1 | 10.8 |

ICU error: 1.8 / 2.3 / 2.8 beds versus persistence 2.0 / 2.6 / 3.1.

| Calibration and alerts (breach in the next 48 h occurred in about a third of windows) | Ward | ICU |
|---|---|---|
| Nominal 80% interval actually contains the outcome | **80%** | 84% |
| Brier score of P(breach), vs always predicting the base rate | **0.080** vs 0.215 | **0.113** vs 0.226 |
| Alert at P >= 30%: precision / recall | 77% / 90% | 68% / 79% |
| Simple rule "alert if occupancy already >= 90%": precision / recall | 75% / 80% | 95% / 55% |

### Read it critically
- **The forecasting gain is real but moderate:** about 17 to 22% lower error than persistence on the ward, 8 to 12% on the ICU. Probabilities are well calibrated.
- **The alert gain over a simple rule is modest.** On the ward it finds more real breaches at similar precision. On the ICU the simple rule is more precise but misses about half. The probabilistic forecast's main extra value is *how likely and how large* the shortfall is, and an earlier warning.
- **The simulator is friendly.** The forecaster models the same structure that generated the data (log-normal stays, windowed discharge, known electives). Real hospitals have case-mix shifts, outbreaks, staffing constraints, bed cleaning times and data-quality problems. Expect worse performance, and validate locally before trusting any number here.
- Stays that have not finished by the end of training are censored, which slightly biases the fitted stay length (visible in tests: 4.2 vs 4.3 true log-mean).

### A bug this evaluation exposed
Early demos showed a lever *raising* the breach probability (32% to 35%). Cause: all patients shared one random stream, so removing one patient shifted every later draw and the comparison was noise. Each patient and arrival now has its own random stream (common random numbers), and a test confirms no lever can increase breach probability across origins.

## Safety design
- **Operational only.** No clinical inference; `expedite` is limited to clinician-flagged ready patients.
- **Every proposal is a proposal** (`status: proposed`); only the lowest-disruption lever is low risk, the rest require approval. Approval is recorded with the approver's name.
- **Escalation is explicit:** if modelled levers cannot bring the risk down, the agent says so and names options outside its scope (transfers, diversion, surge staffing).
- Synthetic data throughout; the repository contains no real patient information and should never be used with any.

## Limits
Two units only (ward, ICU); no ED, theatres, staffing, isolation rooms or bed-cleaning delays; a single discharge-window policy; transfers simplified. Levers' effects are model-based estimates, not guarantees.

## Tests
`python -m pytest -q`: 16 tests covering simulator determinism and prefix consistency, parameter recovery, forecast shape and quantile ordering, lever monotonicity (the bug above), proposal gating and ordering, escalation, held-out forecast accuracy and calibration floors, and the CLI approval flow.
