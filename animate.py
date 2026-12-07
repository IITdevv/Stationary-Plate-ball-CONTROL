"""Live demo: the ball on the plate with PID, LQI and LQR (both axes, nonlinear plant).

Run:   python animate.py          (opens a window)
       python animate.py --save   (writes ball_plate_demo.gif instead)
Uses the same gains and simulation as ball_plate_project.py.
"""
import sys

import matplotlib
if "--save" in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from ball_plate_project import GAINS, simulate

names = ("PID", "LQI", "LQR")
color = {"PID": "#d62728", "LQI": "#2ca02c", "LQR": "#1f77b4"}
runs = {nm: simulate(GAINS[nm], x0=0.04, y0=-0.03, T=5.0) for nm in names}

frame_step = 40                     # one frame every 40 ms of simulated time (25 frames per second)
half = 0.06                         # half width of the drawn plate [m]
ball_r = 0.006                      # drawn ball radius [m]

fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), gridspec_kw={"height_ratios": [3, 1.2]})
drawn = {}
for j, nm in enumerate(names):
    top, side = axes[0, j], axes[1, j]
    top.set(xlim=(-half, half), ylim=(-half, half), aspect="equal", xticks=[], yticks=[], title=nm)
    top.add_patch(plt.Rectangle((-half, -half), 2 * half, 2 * half, fc="#eeeeee", ec="k"))
    top.plot(0, 0, "k+", ms=10)
    trail, = top.plot([], [], color=color[nm], lw=1)
    ball, = top.plot([], [], "o", color=color[nm], ms=12, mec="k")
    clock = top.text(-0.055, 0.05, "")
    side.set(xlim=(-half, half), ylim=(-0.02, 0.025), aspect="equal", xticks=[], yticks=[],
             title="side view, x axis")
    plate, = side.plot([], [], "k", lw=2.5)
    side_ball = plt.Circle((0, 0), ball_r, fc=color[nm], ec="k")
    side.add_patch(side_ball)
    drawn[nm] = (trail, ball, clock, plate, side_ball)


def update(i):
    for nm in names:
        r = runs[nm]
        trail, ball, clock, plate, side_ball = drawn[nm]
        x, y, alpha = r["x"][i], r["y"][i], r["alpha"][i]
        trail.set_data(r["x"][:i + 1], r["y"][:i + 1])
        ball.set_data([x], [y])
        clock.set_text(f"t = {r['t'][i]:.2f} s")
        # positive alpha rolls the ball toward +x, so the plate is lower at +x
        plate.set_data([-half, half], [half * np.tan(alpha), -half * np.tan(alpha)])
        side_ball.center = (x + ball_r * np.sin(alpha), -x * np.tan(alpha) + ball_r * np.cos(alpha))
    return []


frames = range(0, len(runs["PID"]["t"]), frame_step)
anim = FuncAnimation(fig, update, frames=frames, interval=40, repeat=True)
fig.tight_layout()
if "--save" in sys.argv:
    anim.save("ball_plate_demo.gif", writer=PillowWriter(fps=25))
else:
    plt.show()
