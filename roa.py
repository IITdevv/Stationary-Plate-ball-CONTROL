"""Region of attraction of the closed loop (same method as HW4 bonus).

Run:  python roa.py          (about 5-10 min, uses all CPU cores)
Writes: results_roa.txt, figures/roa.png

Grid of initial ball position x0 and velocity v0 (where and how fast the ball arrives).
Full nonlinear two-axis plant, 40 ms servo with rate and 15 deg tilt limits, 50 Hz observer-based
controller, noise off. The observer starts with v_hat = 0 (the arrival speed is unknown).
  caught (shaded): ball within 2 mm of the center for the last 1 s of 6 s
  lost (x):        ball leaves the plate (|x| or |y| > 150 mm)
Axis run: the ball starts on the x axis. Diagonal run: same distance and speed along the 45 deg line
(both axes move together), to check whether the nonlinear coupling shrinks the region.
"""
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import ball_plate_project as bp

HERE = Path(__file__).resolve().parent
HALF_PLATE = 0.15
N = 31
X0 = np.linspace(-0.15, 0.15, N)
V0 = np.linspace(-1.0, 1.0, N)
T_END, BAND, LAST = 6.0, 0.002, 1.0


def run(args):
    """Return 1 = caught, 0 = not settled (on the plate), -1 = lost off the plate."""
    name, d0, s0, diag = args
    g = bp.GAINS[name]
    c = 1 / np.sqrt(2) if diag else 1.0
    s = np.array([c * d0, c * s0, 0.0, (c * d0 if diag else 0.0), (c * s0 if diag else 0.0), 0.0])
    xh = [np.array([s[0], 0.0]), np.array([s[3], 0.0])]
    z, cmd = [0.0, 0.0], [0.0, 0.0]
    steps = round(bp.Ts / bp.dt)
    dist = []
    for n in range(round(T_END / bp.Ts)):
        meas = [s[0], s[3]]
        for i in range(2):
            if n > 0:
                pred = bp.Ad @ xh[i] + bp.Bd * cmd[i]
                xh[i] = pred + bp.M * (meas[i] - pred[0])
            u = -(g["Ki"] * z[i] + g["Kp"] * xh[i][0] + g["Kd"] * xh[i][1])
            if not (abs(u) > bp.tilt_limit and np.sign(u) == -np.sign(meas[i])):
                z[i] += bp.Ts * meas[i]
            cmd[i] = float(np.clip(u, -bp.tilt_limit, bp.tilt_limit))
        for _ in range(steps):
            s = bp.rk4_step(s, cmd, 0.0)
        if abs(s[0]) > HALF_PLATE or abs(s[3]) > HALF_PLATE:
            return -1
        dist.append(np.hypot(s[0], s[3]))
    last = np.array(dist[-round(LAST / bp.Ts):])
    return 1 if np.all(last < BAND) else 0


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = ("PID", "LQR", "LQI")
    if len(__import__("sys").argv) > 1 and __import__("sys").argv[1] == "--plot":
        res = np.load(HERE / "results_roa.npy")
    else:
        res = None
    jobs = [(nm, d, v, dg) for dg in (False, True) for nm in names for v in V0 for d in X0]
    if res is None:
        with Pool() as pool:
            res = np.array(pool.map(run, jobs, chunksize=8)).reshape(2, 3, N, N)
    np.save(HERE / "results_roa.npy", res)
    out = ["Region of attraction, grid %dx%d, x0 in [-150,150] mm, v0 in [-1,1] m/s" % (N, N)]
    for k, dg in enumerate(("axis", "diagonal")):
        for j, nm in enumerate(names):
            r = res[k, j]
            out.append(f"{dg:8s} {nm}: caught {np.mean(r == 1)*100:5.1f}%  lost {np.mean(r == -1)*100:5.1f}%  "
                       f"max catchable speed at x0=0: {np.max(np.abs(V0[r[:, N // 2] == 1])):.2f} m/s")
    for j, nm in enumerate(names):
        out.append(f"{nm}: points that differ between axis and diagonal: {int(np.sum(res[0, j] != res[1, j]))} of {N*N}")
    (HERE / "results_roa.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out))

    plt.rcParams.update({"font.size": 11, "figure.dpi": 220})
    fig, ax = plt.subplots(figsize=(9.6, 4.2))
    Xg, Vg = np.meshgrid(1e3 * X0, V0)
    ax.contourf(Xg, Vg, (res[0, 1] == 1).astype(float), levels=[0.5, 1.5], colors=["#dbe6f3"])
    styles = {"PID": ("#1f77b4", "-"), "LQR": ("#ff7f0e", "-."), "LQI": ("#2ca02c", ":")}
    for j, nm in enumerate(names):
        c, ls = styles[nm]
        ax.contour(Xg, Vg, (res[0, j] == 1).astype(float), levels=[0.5], colors=[c], linestyles=[ls], linewidths=2.2)
        ax.plot([], [], color=c, ls=ls, lw=2.2, label=f"{nm}: {np.mean(res[0, j] == 1)*100:.0f}% caught")
    a_max = bp.k * np.sin(bp.tilt_limit)
    xs = np.linspace(-0.15, 0.15, 200)
    ax.plot(1e3 * xs, np.sqrt(2 * a_max * (HALF_PLATE - xs)), "k--", lw=1.3, label="physical limit (15° braking)")
    ax.plot(1e3 * xs, -np.sqrt(2 * a_max * (HALF_PLATE + xs)), "k--", lw=1.3)
    ax.set(xlabel="start position x$_0$ [mm]", ylabel="start speed v$_0$ [m/s]", xlim=(-150, 150), ylim=(-1.0, 1.0))
    ax.text(0, 0, "caught", ha="center", va="center", fontsize=12, color="#3a5a80")
    ax.text(95, 0.8, "rolls off", ha="center", fontsize=11, color="#555")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=9.5, frameon=False)
    fig.tight_layout()
    fig.savefig(HERE / "figures" / "roa.png")

if __name__ == "__main__":
    main()
