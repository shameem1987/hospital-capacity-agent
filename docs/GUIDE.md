# Guide

**Scope:** synthetic data and operational decision support only. Never connect this to real patient data without governance, privacy review and clinical-safety sign-off.

## 1. Run it
```powershell
git clone https://github.com/shameem1987/hospital-capacity-agent.git
cd hospital-capacity-agent
python -m capacity.cli demo --seed 5 --out out
python -m capacity.cli evaluate --seeds 8
```
Python 3.10+, no dependencies. The evaluation takes about a minute.

## 2. Read the demo
Each unit shows the probability of reaching capacity within 48 hours, the expected hours over capacity, and the median and 80% range at 24, 48 and 72 hours. Then, for units that alert, each lever's cumulative effect and the proposals. "What actually happened" is the simulated truth, so you can judge the forecast.

## 3. Approve or reject a proposal
```powershell
python -m capacity.cli approve I1 --out out --by "bed.manager"
python -m capacity.cli reject  I2 --out out --by "bed.manager"
```
This only records the decision. Acting on it is a separate, human step in your own systems.

## 4. Adapt it to your own data (with the right approvals)
Replace `sim.py` with a loader that produces the same objects: hourly emergency arrivals by unit, completed time-to-ready per unit, window discharge counts (ready and discharged, weekday and weekend), hourly occupancy, a census snapshot `(unit, hours since admission, ready flag, hours ready)` and the known elective schedule. Keep `forecast.py` and `agent.py`. Fit on a period before the origins you evaluate on, and always run `evaluate`-style scoring on your own history first.

## 5. Tune
`alert_p` and `target_p` in `agent.assess` set when to alert and when to stop adding levers. Add levers in `agent.LEVERS` (ordered by disruption) and implement them in `forecast.forecast`. Keep common random numbers so lever effects stay measurable.

## Troubleshooting
| Symptom | Cause |
|---|---|
| Probability is 100% and no lever helps | The unit is already at capacity at hour 0. Levers cannot create beds instantly |
| A lever shows no effect | It does not apply to that unit (for example electives are ward only) or there is nothing for it to act on |
| Forecast too narrow or too wide | Check calibration with `evaluate`; refit on a longer or more recent training period |
