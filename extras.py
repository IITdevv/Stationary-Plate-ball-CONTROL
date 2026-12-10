"""Extra studies for the rubric: MIMO singular values, parameter mismatch, estimation error, circle tracking.

Run:  python extras.py
Writes: results_extras.txt, figures/fig_sigma.png, figures/fig_esterr.png, figures/fig_circle.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import ball_plate_project as bp

HERE = Path(__file__).resolve().parent
NAMES = ("PID", "LQR", "LQI")
COL = {"PID": "#1f77b4", "LQR": "#ff7f0e", "LQI": "#2ca02c"}
out = []


# ------------------------------------------------------------ 1. singular values of the 2x2 S and T
def sigma_study():
    w = np.logspace(-1, 2.5, 600)
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4), sharex=True)
    out.append("1. Singular values of the 2x2 S and T (loop broken at the plant inputs, servo and observer included)")
    for nm in NAMES:
        Lw = bp.loop_gain(bp.GAINS[nm], w, bp.tau)          # one axis; the 2x2 loop is diag(L, L)
        sS = np.zeros((len(w), 2)); sT = np.zeros((len(w), 2))
        for i, l in enumerate(Lw):
            L2 = np.diag([l, l])
            S = np.linalg.inv(np.eye(2) + L2)
            T = L2 @ S
            sS[i] = np.linalg.svd(S, compute_uv=False)
            sT[i] = np.linalg.svd(T, compute_uv=False)
        for a, sv, lab in ((axs[0], sS, "S"), (axs[1], sT, "T")):
            a.semilogx(w, 20 * np.log10(sv[:, 0]), color=COL[nm], lw=1.8, label=f"{nm} $\\sigma_{{max}}$")
            a.semilogx(w, 20 * np.log10(sv[:, 1]), color=COL[nm], lw=1.0, ls="--", label=f"{nm} $\\sigma_{{min}}$")
        out.append(f"   {nm}: peak sigma_max(S) = {sS[:, 0].max():.2f}, peak sigma_max(T) = {sT[:, 0].max():.2f}, "
                   f"max |sigma_max - sigma_min| = {np.max(np.abs(sS[:, 0] - sS[:, 1])):.1e}")
    axs[0].set(title="Sensitivity S", xlabel="frequency [rad/s]", ylabel="singular value [dB]")
    axs[1].set(title="Complementary sensitivity T", xlabel="frequency [rad/s]")
    for a in axs:
        a.axhline(0, color="k", lw=0.6); a.grid(alpha=0.3, which="both")
    axs[1].legend(fontsize=7, ncol=2, loc="lower left")
    fig.tight_layout(); fig.savefig(HERE / "figures" / "fig_sigma.png", dpi=200); plt.close(fig)


# ------------------------------------------------------------ 2. parameter mismatch
def mismatch_study():
    cases = [("nominal (solid ball)", 5 / 7), ("hollow ball, gamma = 3/5", 3 / 5),
             ("k - 20%", 0.8 * 5 / 7), ("k + 20%", 1.2 * 5 / 7)]
    g0 = bp.gamma
    out.append("2. Parameter mismatch (controller and observer keep the nominal k = 7.0); 40 mm start, noise off; "
               "offset = final x under 0.5 m/s^2 disturbance")
    for lab, gam in cases:
        bp.gamma = gam
        row = []
        for nm in NAMES:
            r = bp.simulate(bp.GAINS[nm], x0=0.04, T=8.0)
            m = bp.metrics(r, 0.04)
            rd = bp.simulate(bp.GAINS[nm], x0=0.0, T=15.0, disturbance=lambda t: 0.5)
            row.append(f"{nm} {m['settle']:.2f} s / {m['over']:.0f}% / {1e3*rd['x'][-1]:.1f} mm")
        out.append(f"   {lab:26s} " + "   ".join(row))
    bp.gamma = g0


# ------------------------------------------------------------ 3. estimation error
def esterr_study():
    """Rubric 5: estimation error norm, and how the observer speed affects the closed loop (LQR loop)."""
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.5))
    out.append("3. Estimation: ||x - xhat|| (SI units, x in m and v in m/s) from a 40 mm wrong start; then observer-speed sweep")
    for noise in (False, True):
        r = bp.simulate(bp.GAINS["LQR"], x0=0.04, T=3.0, xhat0=[0.0, 0.0], noise=noise, seed=1)
        ts = r["ts"]
        e = np.hypot(np.interp(ts, r["t"], r["x"]) - r["xhat"][:, 0], np.interp(ts, r["t"], r["vx"]) - r["xhat"][:, 1])
        lab = "1 mm camera noise" if noise else "no noise"
        kw = dict(lw=0.9, color="#d62728") if noise else dict(lw=1.8, color="#4c78a8")
        axs[0].semilogy(ts, np.maximum(e, 1e-6), label=lab, **kw)
        out.append(f"   {lab}: ||e|| from {e[0]:.3f} to mean {np.mean(e[ts > 2]):.4f} over the last 1 s")
    axs[0].set(xlabel="time [s]", ylabel="||x - x̂||", ylim=(1e-5, 1), title="(a) estimation error, poles -10 ± 10j")
    axs[0].grid(alpha=0.3, which="both"); axs[0].legend(fontsize=8)
    w = np.logspace(-2, 3, 20000)
    orig = (bp.L, bp.Ad, bp.Bd, bp.M)
    sigs = np.array([3, 5, 10, 20, 40]); ST, JIT = [], []
    for sg in sigs:
        bp.L, bp.Ad, bp.Bd, bp.M = bp.design_observer(np.array([-sg + sg * 1j, -sg - sg * 1j]))
        m = bp.metrics(bp.simulate(bp.GAINS["LQR"], x0=0.04, T=8), 0.04)
        rn = bp.simulate(bp.GAINS["LQR"], x0=0.0, T=8, noise=True, seed=3)
        jit = np.degrees(np.std(rn["cmd"][rn["ts"] > 2]))
        pm = bp.phase_margin(bp.loop_gain(bp.GAINS["LQR"], w, bp.tau), w)[0]
        ST.append(m["settle"]); JIT.append(jit)
        out.append(f"   poles -{sg} ± {sg}j: settling {m['settle']:.2f} s, overshoot {m['over']:.0f}%, "
                   f"tilt jitter {jit:.2f} deg, phase margin {pm:.1f} deg")
    bp.L, bp.Ad, bp.Bd, bp.M = orig
    a = axs[1]
    a.plot(sigs, ST, "o-", color="#4c78a8", lw=1.8, label="settling time")
    a.set(xscale="log", xlabel="observer pole speed σ (poles -σ ± σj)", ylabel="settling time [s]", ylim=(0, 2.2),
          title="(b) observer speed vs closed loop (LQR)")
    a.set_xticks(sigs); a.set_xticklabels([str(s) for s in sigs])
    a2 = a.twinx()
    a2.plot(sigs, JIT, "s--", color="#d62728", lw=1.6, label="tilt jitter from noise")
    a2.set(ylabel="tilt jitter [deg]", ylim=(0, 2.8))
    a.axvline(10, color="k", lw=0.8, ls=":"); a.text(10.6, 1.75, "chosen", fontsize=9)
    h1, l1 = a.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, fontsize=8, loc="lower left", bbox_to_anchor=(0.0, 0.1))
    a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(HERE / "figures" / "fig_esterr.png", dpi=200); plt.close(fig)


# ------------------------------------------------------------ 4. circle tracking
R0, PERIOD, T_END = 0.05, 6.0, 18.0
WC = 2 * np.pi / PERIOD


def ref(t):
    return np.array([R0 * np.cos(WC * t), R0 * np.sin(WC * t)]), np.array([-R0 * WC * np.sin(WC * t), R0 * WC * np.cos(WC * t)])


def track(name, noise=True, seed=0, ff=False):
    gn = bp.GAINS[name]
    rng = np.random.default_rng(seed)
    s = np.array([R0, 0.0, 0.0, 0.0, 0.0, 0.0])
    xh = [np.array([R0, 0.0]), np.array([0.0, 0.0])]
    z, cmd = [0.0, 0.0], [0.0, 0.0]
    T, X, Y, RX, RY = [], [], [], [], []
    for n in range(round(T_END / bp.Ts)):
        t = n * bp.Ts
        rp, rv = ref(t)
        meas = [s[0], s[3]]
        if noise:
            meas = [m + 1e-3 * rng.standard_normal() for m in meas]
        for i in range(2):
            if n > 0:
                pred = bp.Ad @ xh[i] + bp.Bd * cmd[i]
                xh[i] = pred + bp.M * (meas[i] - pred[0])
            u = -(gn["Ki"] * z[i] + gn["Kp"] * (xh[i][0] - rp[i]) + gn["Kd"] * (xh[i][1] - rv[i]))
            if ff:                                  # feedforward: the tilt the reference needs, sin(a) = r_ddot/(gamma g)
                u += np.arcsin(-WC**2 * rp[i] / (bp.gamma * bp.g))
            if not (abs(u) > bp.tilt_limit and np.sign(u) == -np.sign(meas[i] - rp[i])):
                z[i] += bp.Ts * (meas[i] - rp[i])
            cmd[i] = float(np.clip(u, -bp.tilt_limit, bp.tilt_limit))
        for _ in range(round(bp.Ts / bp.dt)):
            s = bp.rk4_step(s, cmd, 0.0)
        T.append(t + bp.Ts); X.append(s[0]); Y.append(s[3])
        rp2, _ = ref(t + bp.Ts); RX.append(rp2[0]); RY.append(rp2[1])
    return np.array(T), np.array(X), np.array(Y), np.array(RX), np.array(RY)


def circle_study():
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.8), gridspec_kw={"width_ratios": [1, 1.6]})
    out.append(f"4. Circle tracking: radius {R0*1e3:.0f} mm, period {PERIOD:.0f} s, both axes, 1 mm noise; "
               "feedback on (x - r, v - r_dot); FF = feedforward tilt from the model, sin(alpha_ff) = r_ddot/(gamma g)")
    th = np.linspace(0, 2 * np.pi, 200)
    axs[0].plot(1e3 * R0 * np.cos(th), 1e3 * R0 * np.sin(th), "k--", lw=1, label="reference")
    runs = [("PID", False, "PID", "#1f77b4", "-"), ("LQR", False, "LQR", "#ff7f0e", ":"),
            ("LQR", True, "LQR + FF", "#ff7f0e", "-"), ("LQI", True, "LQI + FF", "#2ca02c", "-")]
    for nm, ff, lab, c, ls in runs:
        T, X, Y, RX, RY = track(nm, ff=ff)
        err = np.hypot(X - RX, Y - RY)
        last = T > T_END - PERIOD
        out.append(f"   {lab:9s}: RMS error over last lap {1e3*np.sqrt(np.mean(err[last]**2)):.2f} mm, "
                   f"mean radius {1e3*np.mean(np.hypot(X, Y)[last]):.1f} mm")
        axs[0].plot(1e3 * X[last], 1e3 * Y[last], color=c, ls=ls, lw=1.3, label=lab)
        axs[1].plot(T, 1e3 * err, color=c, ls=ls, lw=1.1, label=lab)
    for nm in ("PID", "LQI"):
        T, X, Y, RX, RY = track(nm, ff=True)
        err = np.hypot(X - RX, Y - RY); last = T > T_END - PERIOD
        out.append(f"   (check) {nm} + FF: RMS {1e3*np.sqrt(np.mean(err[last]**2)):.2f} mm")
        if nm == "LQI":
            T, X, Y, RX, RY = track(nm, ff=False)
            err = np.hypot(X - RX, Y - RY)
            out.append(f"   (check) LQI no FF: RMS {1e3*np.sqrt(np.mean(err[last]**2)):.2f} mm")
    axs[0].set(xlabel="x [mm]", ylabel="y [mm]", aspect="equal", title="last lap")
    axs[0].legend(fontsize=6.5, loc="center")
    axs[1].set(xlabel="time [s]", ylabel="tracking error [mm]", title="distance from the moving reference")
    axs[1].grid(alpha=0.3); axs[1].legend(fontsize=8, ncol=2)
    fig.tight_layout(); fig.savefig(HERE / "figures" / "fig_circle.png", dpi=200); plt.close(fig)

if __name__ == "__main__":
    import sys
    if "--est" in sys.argv:
        esterr_study(); print("\n".join(out)); raise SystemExit
    if "--circle" in sys.argv:
        circle_study(); print("\n".join(out)); raise SystemExit
    sigma_study(); mismatch_study(); esterr_study(); circle_study()
    (HERE / "results_extras.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out))
