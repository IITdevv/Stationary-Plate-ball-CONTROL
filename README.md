# MMAE 543 Final Project: Ball-and-Plate Control (PID, LQR, LQI)

A ball rolls on a plate tilted by two servos. A camera measures only the ball position.
The project linearizes the model, checks controllability and observability, and compares
three controllers on the same nonlinear simulation:

- PID by pole placement (baseline)
- LQR with Bryson weights
- LQI (LQR with an integral state)

All three use the same Luenberger observer for the ball velocity. The simulation includes
servo lag (40 ms), 50 Hz sampling, a 15 deg tilt limit and 1 mm camera noise.

## Run

```bash
pip install -r requirements.txt
python ball_plate_project.py     # all tests, figures and numbers (about 15 s)
python roa.py                    # region of attraction (about 6 min; --plot redraws)
python extras.py                 # circle tracking, mismatch, estimation error, singular values
python animate.py                # live animation of the three controllers
python animate.py --save         # same animation saved as ball_plate_demo.gif
```

## Files

| File | Content |
|---|---|
| `ball_plate_project.py` | model, analysis, controller design, simulation, frequency analysis |
| `roa.py` | region of attraction grid for PID, LQR and LQI |
| `extras.py` | circle tracking with feedforward, parameter mismatch, estimation error and observer sweep, singular values |
| `animate.py` | animation (top view and side view) for PID, LQI and LQR |
| `results.txt` | all printed numbers: ranks, gains, poles, metrics, margins |
| `figures/` | report figures |
| `numbers.tex`, `tab_margin.tex` | numbers and table used by `report.tex` |
| `report.tex`, `report.pdf` | IEEE report |

Build the report with `tectonic report.tex` after running the script, so the report uses the latest numbers.

## Script sections

1. Parameters
2. Linear model of one axis, controllability and observability
3. Design: PID, LQR, LQI and observer
4. Nonlinear simulation (RK4, servo, sampling, noise, disturbance)
5. Frequency analysis: loop gain, phase margin, sensitivity
6. Tests, figures and outputs

The parameters are nominal design values, not measurements from hardware.
