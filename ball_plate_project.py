"""MMAE 543 final project: ball-and-plate, PID vs LQR/LQI with a Luenberger observer.

Run:  python ball_plate_project.py
Writes: results.txt, figures/*.png, numbers.tex and tab_margin.tex (numbers and table used by report.tex).

Sections
  1. Parameters
  2. Linear model and analysis (eigenvalues, controllability, observability)
  3. Controller design (PID by pole placement, LQR, LQI) and observer design
  4. Simulation of the nonlinear plant with servo, 50 Hz controller and observer
  5. Frequency-domain analysis (loop gain, margins)
  6. Tests, figures and outputs (main)
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import block_diag, solve_continuous_are
from scipy.signal import place_poles

HERE = Path(__file__).resolve().parent

# =============================================================== 1. Parameters
g = 9.81                       # gravity [m/s^2]
gamma = 5 / 7                  # rolling factor of a solid ball, 1 / (1 + I/(m r^2))
k = gamma * g                  # input gain: x'' = k * alpha  [m/s^2 per rad]
tau = 0.04                     # servo time constant [s]
rate_limit = 8.0               # servo rate limit [rad/s]
tilt_limit = np.deg2rad(15)    # plate tilt limit [rad]
Ts = 0.02                      # camera and controller period [s] (50 Hz)
dt = 0.001                     # simulation step for the plant [s]
noise_std = 0.001              # camera noise standard deviation [m]

# =============================================================== 2. Linear model of one axis
# state [x, v], input alpha, output x:   x' = v,  v' = k alpha
A = np.array([[0.0, 1.0],
              [0.0, 0.0]])
B = np.array([[0.0],
              [k]])
C = np.array([[1.0, 0.0]])


def ctrb(A, B):
    """Controllability matrix [B, AB, A^2 B, ...]."""
    n = A.shape[0]
    return np.hstack([np.linalg.matrix_power(A, i) @ B for i in range(n)])


def obsv(A, C):
    """Observability matrix [C; CA; CA^2; ...]."""
    n = A.shape[0]
    return np.vstack([C @ np.linalg.matrix_power(A, i) for i in range(n)])


# =============================================================== 3. Controller and observer design
def design_pid(wn=3.0, zeta=0.8, p=3.0):
    """Match s^3 + k Kd s^2 + k Kp s + k Ki  with  (s + p)(s^2 + 2 zeta wn s + wn^2)."""
    Kd = (p + 2 * zeta * wn) / k
    Kp = (wn**2 + 2 * zeta * wn * p) / k
    Ki = p * wn**2 / k
    return {"Ki": Ki, "Kp": Kp, "Kd": Kd}


# Bryson's rule: weight = 1 / (largest acceptable value)^2
x_max, v_max, alpha_max, z_max = 0.03, 0.15, 0.10, 0.05
Q = np.diag([1 / x_max**2, 1 / v_max**2])
R = np.array([[1 / alpha_max**2]])


def design_lqr():
    """Solve A'P + PA - P B R^-1 B' P + Q = 0 and K = R^-1 B' P.  No integral state (Ki = 0)."""
    P = solve_continuous_are(A, B, Q, R)
    K = np.linalg.solve(R, B.T @ P)
    return {"Ki": 0.0, "Kp": K[0, 0], "Kd": K[0, 1]}, P


# augmented model with the integral state z' = x, state [z, x, v]
Aa = np.array([[0.0, 1.0, 0.0],
               [0.0, 0.0, 1.0],
               [0.0, 0.0, 0.0]])
Ba = np.array([[0.0],
               [0.0],
               [k]])


def design_lqi():
    """LQR on the augmented model (Aa, Ba) with an extra weight 1/z_max^2 on z."""
    Qa = block_diag(1 / z_max**2, Q)
    P = solve_continuous_are(Aa, Ba, Qa, R)
    K = np.linalg.solve(R, Ba.T @ P)          # [Ki, Kp, Kd]
    return {"Ki": K[0, 0], "Kp": K[0, 1], "Kd": K[0, 2]}


def design_observer(poles):
    """Continuous gain L for A - LC, and the discrete version used in the 50 Hz simulation."""
    L = place_poles(A.T, C.T, poles).gain_matrix.T
    # exact zero-order-hold model (A^2 = 0, so e^(A Ts) = I + A Ts)
    Ad = np.array([[1.0, Ts],
                   [0.0, 1.0]])
    Bd = k * np.array([Ts**2 / 2, Ts])
    # predict-correct observer: error_k = (I - M C) Ad error_(k-1).
    # With Ld = Ad M this is Ad - Ld C, so place its poles at z = exp(p Ts) and take M = Ad^-1 Ld.
    Ld = place_poles(Ad.T, C.T, np.exp(poles * Ts)).gain_matrix.T
    M = np.linalg.solve(Ad, Ld).ravel()
    return L, Ad, Bd, M


PID = design_pid()
LQR, P_lqr = design_lqr()
LQI = design_lqi()
GAINS = {"PID": PID, "LQI": LQI, "LQR": LQR}
OBS_POLES = np.array([-10 + 10j, -10 - 10j])
L, Ad, Bd, M = design_observer(OBS_POLES)


def closed_loop_poles(gains):
    """Poles of the ideal linear loop with full state (z included only if Ki is not zero)."""
    K = np.array([[gains["Ki"], gains["Kp"], gains["Kd"]]])
    if gains["Ki"] == 0:
        return np.linalg.eigvals(A - B @ K[:, 1:])
    return np.linalg.eigvals(Aa - Ba @ K)


# =============================================================== 4. Simulation
def plant_derivative(s, cmd, a_c):
    """Nonlinear plant, both axes.  s = [x, vx, alpha, y, vy, beta], cmd = [alpha_cmd, beta_cmd].
    a_c is a horizontal acceleration of the plate base (disturbance on the x axis)."""
    x, vx, alpha, y, vy, beta = s
    alpha_cmd = np.clip(cmd[0], -tilt_limit, tilt_limit)
    beta_cmd = np.clip(cmd[1], -tilt_limit, tilt_limit)
    alpha_rate = np.clip((alpha_cmd - alpha) / tau, -rate_limit, rate_limit)     # servo lag
    beta_rate = np.clip((beta_cmd - beta) / tau, -rate_limit, rate_limit)
    ax = gamma * (g * np.sin(alpha) - a_c * np.cos(alpha))
    ay = gamma * g * np.cos(alpha) * np.sin(beta)
    return np.array([vx, ax, alpha_rate, vy, ay, beta_rate])


def rk4_step(s, cmd, a_c):
    k1 = plant_derivative(s, cmd, a_c)
    k2 = plant_derivative(s + dt / 2 * k1, cmd, a_c)
    k3 = plant_derivative(s + dt / 2 * k2, cmd, a_c)
    k4 = plant_derivative(s + dt * k3, cmd, a_c)
    return s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def simulate(gains, x0=0.0, y0=0.0, T=6.0, disturbance=lambda t: 0.0, noise=False, seed=0, xhat0=None):
    """Every Ts: read camera, update observer, compute tilt command (same law on both axes).
    Between samples the command is held and the plant is integrated with RK4 at dt.
    Control law: alpha = -(Ki z + Kp xhat + Kd vhat),  z = sum of Ts * measured position."""
    rng = np.random.default_rng(seed)
    n_samples = round(T / Ts)
    steps = round(Ts / dt)
    s = np.array([x0, 0.0, 0.0, y0, 0.0, 0.0])
    xhat = [np.zeros(2), np.zeros(2)]
    z = [0.0, 0.0]
    cmd = [0.0, 0.0]
    fine = [np.concatenate([[0.0], s])]                 # rows: t, x, vx, alpha, y, vy, beta
    t_s, cmd_log, xhat_log = [], [], []

    for n in range(n_samples):
        t = n * Ts
        meas = [s[0], s[3]]
        if noise:
            meas = [m + noise_std * rng.standard_normal() for m in meas]
        for i in range(2):                              # i = 0: x axis, i = 1: y axis
            # observer: predict with the model, correct with the camera
            if n == 0:
                pred = np.array(xhat0, float) if (xhat0 is not None and i == 0) else np.array([meas[i], 0.0])
            else:
                pred = Ad @ xhat[i] + Bd * cmd[i]
            xhat[i] = pred + M * (meas[i] - pred[0])
            # control law
            u = -(gains["Ki"] * z[i] + gains["Kp"] * xhat[i][0] + gains["Kd"] * xhat[i][1])
            # integrator, frozen while the tilt is saturated (anti-windup)
            if not (abs(u) > tilt_limit and np.sign(u) == -np.sign(meas[i])):
                z[i] += Ts * meas[i]
            cmd[i] = float(np.clip(u, -tilt_limit, tilt_limit))
        t_s.append(t); cmd_log.append(list(cmd)); xhat_log.append(xhat[0].copy())
        for j in range(steps):
            s = rk4_step(s, cmd, disturbance(t + j * dt))
            fine.append(np.concatenate([[t + (j + 1) * dt], s]))

    fine = np.array(fine)
    return {"t": fine[:, 0], "x": fine[:, 1], "vx": fine[:, 2], "alpha": fine[:, 3],
            "y": fine[:, 4], "beta": fine[:, 6],
            "ts": np.array(t_s), "cmd": np.array(cmd_log)[:, 0], "cmd_y": np.array(cmd_log)[:, 1],
            "xhat": np.array(xhat_log)}


def metrics(r, x0):
    """Settling time (2 % band), overshoot, peak tilt command, IAE and control effort."""
    t, x = r["t"], r["x"]
    outside = np.where(np.abs(x) > 0.02 * abs(x0))[0]
    return {"settle": t[outside[-1]],
            "over": 100 * max(0.0, -np.min(x)) / x0,
            "peak": np.rad2deg(np.max(np.abs(r["cmd"]))),
            "iae": np.trapezoid(np.abs(x), t),
            "effort": np.sum(r["cmd"] ** 2) * Ts}


# =============================================================== 5. Frequency-domain analysis
def controller_matrices(gains):
    """Observer-based controller from y to u (continuous time).
    States q = [z, xhat, vhat]:  z' = y,  xhat' = (A - LC - B K) xhat - B Ki z + L y,  u = -[Ki Kp Kd] q.
    For LQR (Ki = 0) the z state is dropped."""
    Ki, Kp, Kd = gains["Ki"], gains["Kp"], gains["Kd"]
    Kx = np.array([[Kp, Kd]])
    Ac = np.zeros((3, 3))
    Ac[1:, 0] = -B[:, 0] * Ki
    Ac[1:, 1:] = A - L @ C - B @ Kx
    Bc = np.array([[1.0], [L[0, 0]], [L[1, 0]]])
    Cc = np.array([[Ki, Kp, Kd]])
    if Ki == 0:
        return Ac[1:, 1:], Bc[1:], Cc[:, 1:]
    return Ac, Bc, Cc


def loop_gain(gains, w, tau_servo):
    """L(jw) = C(jw) P(jw), loop broken at the plant input.  P(s) = k / (s^2 (tau s + 1))."""
    Ac, Bc, Cc = controller_matrices(gains)
    I = np.eye(len(Ac))
    C_jw = np.array([(Cc @ np.linalg.solve(1j * wi * I - Ac, Bc)).item() for wi in w])
    s = 1j * w
    P_jw = k / (s**2 * (tau_servo * s + 1))
    return C_jw * P_jw


def phase_margin(Lw, w):
    """Phase margin at the last 0 dB crossing; delay margin = PM / crossover frequency."""
    mag = np.abs(Lw)
    i = np.where(np.diff(np.sign(mag - 1)) != 0)[0][-1]
    f = (1 - mag[i]) / (mag[i + 1] - mag[i])                       # linear interpolation
    wc = w[i] + f * (w[i + 1] - w[i])
    phase = np.angle(-Lw, deg=True)                                # phase of L plus 180 deg
    pm = phase[i] + f * (phase[i + 1] - phase[i])
    return pm, wc, np.deg2rad(pm) / wc


def stable_with_servo(gains, tau_servo):
    """Eigenvalues of plant (with servo) + observer-based controller."""
    Ap = np.array([[0, 1, 0], [0, 0, k], [0, 0, -1 / tau_servo]])  # state [x, v, alpha]
    Bp = np.array([[0], [0], [1 / tau_servo]])
    Cp = np.array([[1.0, 0, 0]])
    Ac, Bc, Cc = controller_matrices(gains)
    Acl = np.block([[Ap, -Bp @ Cc],
                    [Bc @ Cp, Ac]])
    return np.max(np.linalg.eigvals(Acl).real) < 0


# =============================================================== 6. Tests, figures and outputs
def main():
    matplotlib.use("Agg")
    plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.3,
                         "legend.fontsize": 7, "lines.linewidth": 1.2, "figure.dpi": 150})
    (HERE / "figures").mkdir(exist_ok=True)
    names = ("PID", "LQI", "LQR")
    color = {"PID": "#d62728", "LQI": "#2ca02c", "LQR": "#1f77b4"}
    log, num = [], {}

    def say(text=""):
        print(text)
        log.append(text)

    def save_number(name, value, fmt):
        num[name] = fmt.format(value)

    # ---- analysis
    say("== Linearization error of sin(a) ~ a ==")
    for deg in (5, 10, 15):
        a = np.deg2rad(deg)
        say(f"  {deg:2d} deg: error {100 * (a - np.sin(a)) / np.sin(a):.2f} %")
    A4, B4, C4 = block_diag(A, A), block_diag(B, B), block_diag(C, C)
    say("\n== Analysis ==")
    say(f"  eigenvalues of A: {np.linalg.eigvals(A)}")
    say(f"  one axis: rank ctrb = {np.linalg.matrix_rank(ctrb(A, B))}, rank obsv = {np.linalg.matrix_rank(obsv(A, C))}")
    say(f"  two axes: rank ctrb = {np.linalg.matrix_rank(ctrb(A4, B4))}, rank obsv = {np.linalg.matrix_rank(obsv(A4, C4))} (n = 4)")
    say(f"  with integrator: rank ctrb(Aa, Ba) = {np.linalg.matrix_rank(ctrb(Aa, Ba))} (n = 3)")
    save_number("kgain", k, "{:.3f}")
    save_number("rankC", np.linalg.matrix_rank(ctrb(A4, B4)), "{:d}")
    save_number("rankO", np.linalg.matrix_rank(obsv(A4, C4)), "{:d}")

    # ---- design
    say("\n== Design ==")
    for nm in names:
        G = GAINS[nm]
        say(f"  {nm}: Ki = {G['Ki']:.4f}, Kp = {G['Kp']:.4f}, Kd = {G['Kd']:.4f}, poles {np.round(closed_loop_poles(G), 3)}")
        for key in ("Ki", "Kp", "Kd"):
            save_number(nm + key, G[key], "{:.3f}")
    c = k**2 / R[0, 0]
    p12 = np.sqrt(Q[0, 0] / c)
    p22 = np.sqrt((Q[1, 1] + 2 * p12) / c)
    say(f"  Riccati by hand: p12 = {p12:.4f}, p22 = {p22:.4f};  solver: {P_lqr[0, 1]:.4f}, {P_lqr[1, 1]:.4f}")
    say(f"  observer L = {L.ravel().round(2)}, poles of A - LC: {np.round(np.linalg.eigvals(A - L @ C), 2)}")
    K_lqr = np.array([[LQR["Kp"], LQR["Kd"]]])
    sep = np.block([[A - B @ K_lqr, B @ K_lqr], [np.zeros((2, 2)), A - L @ C]])
    say(f"  separation check, eig([A-BK, BK; 0, A-LC]) = {np.round(np.sort_complex(np.linalg.eigvals(sep)), 3)}")
    save_number("Lone", L[0, 0], "{:.0f}")
    save_number("Ltwo", L[1, 0], "{:.0f}")

    # ---- regulation from 40 mm
    x0 = 0.04
    say("\n== Regulation from x0 = 40 mm (nonlinear plant, servo, 50 Hz) ==")
    reg = {}
    for nm in names:
        reg[nm] = simulate(GAINS[nm], x0=x0)
        m = metrics(reg[nm], x0)
        say(f"  {nm}: settle {m['settle']:.2f} s, overshoot {m['over']:.1f} %, peak tilt cmd {m['peak']:.1f} deg, "
            f"IAE {1e3 * m['iae']:.1f} mm s, effort {1e3 * m['effort']:.2f} mrad^2 s")
        for key, fmt in (("settle", "{:.2f}"), ("over", "{:.1f}"), ("peak", "{:.1f}"),
                         ("iae", "{:.4f}"), ("effort", "{:.5f}")):
            save_number(nm + key, m[key], fmt)

    # ---- camera noise (5 random seeds, after the transient)
    noisy = {}
    for nm in names:
        pos_rms, tilt_rms = [], []
        for seed in range(5):
            r = simulate(GAINS[nm], x0=x0, T=8.0, noise=True, seed=seed)
            noisy.setdefault(nm, r)
            pos_rms.append(1e3 * np.sqrt(np.mean(r["x"][r["t"] > 4] ** 2)))
            tilt_rms.append(np.rad2deg(np.sqrt(np.mean(r["cmd"][r["ts"] > 4] ** 2))))
        say(f"  {nm} with 1 mm noise: position RMS {np.mean(pos_rms):.2f} mm, tilt RMS {np.mean(tilt_rms):.2f} deg")
        save_number(nm + "nx", np.mean(pos_rms), "{:.2f}")
        save_number(nm + "na", np.mean(tilt_rms), "{:.2f}")

    # ---- observer started with a wrong estimate (10 mm, 20 mm/s)
    good = simulate(LQI, x0=x0)
    bad = simulate(LQI, x0=x0, xhat0=[x0 + 0.010, 0.020])
    every = round(Ts / dt)
    pos_err = bad["x"][::every][:len(bad["ts"])] - bad["xhat"][:, 0]
    vel_err = bad["vx"][::every][:len(bad["ts"])] - bad["xhat"][:, 1]
    t_conv = bad["ts"][np.where(np.abs(pos_err) > 1e-4)[0][-1]]
    s_good, s_bad = metrics(good, x0)["settle"], metrics(bad, x0)["settle"]
    say(f"  wrong initial estimate: |position error| < 0.1 mm after {t_conv:.2f} s; LQI settle {s_good:.2f} -> {s_bad:.2f} s")
    save_number("estsettle", t_conv, "{:.2f}")
    save_number("goodsettle", s_good, "{:.2f}")
    save_number("badsettle", s_bad, "{:.2f}")

    # ---- constant disturbance from t = 2 s
    a_c = 0.5
    say(f"\n== Constant base acceleration a_c = {a_c} m/s^2 from t = 2 s ==")
    dist = {}
    for nm in names:
        dist[nm] = r = simulate(GAINS[nm], T=14.0, disturbance=lambda t: a_c if t >= 2.0 else 0.0)
        say(f"  {nm}: peak |x| {1e3 * np.max(np.abs(r['x'])):.1f} mm, final x {1e3 * r['x'][-1]:+.2f} mm, "
            f"final tilt {np.rad2deg(r['cmd'][-1]):.2f} deg")
        save_number(nm + "dpk", 1e3 * np.max(np.abs(r["x"])), "{:.1f}")
        save_number(nm + "dfin", abs(1e3 * r["x"][-1]), "{:.1f}")
    x_ss = a_c / (g * LQR["Kp"])
    say(f"  tilt needed: atan(a_c/g) = {np.rad2deg(np.arctan(a_c / g)):.2f} deg; LQR full-state offset a_c/(g Kp) = {1e3 * x_ss:.1f} mm")
    save_number("tiltneed", np.rad2deg(np.arctan(a_c / g)), "{:.2f}")
    save_number("LQRpredsf", 1e3 * x_ss, "{:.1f}")

    # ---- both axes together
    say("\n== Both axes from (x, y) = (40, -30) mm ==")
    two = {}
    for nm in ("PID", "LQI"):
        two[nm] = r = simulate(GAINS[nm], x0=0.04, y0=-0.03, T=5.0)
        dist_center = np.hypot(r["x"], r["y"])
        t_in = r["t"][np.where(dist_center > 1e-3)[0][-1]]
        say(f"  {nm}: within 1 mm of center after {t_in:.2f} s")
        save_number(nm + "twos", t_in, "{:.2f}")

    # ---- frequency domain and servo-lag robustness
    w = np.logspace(-1, 2, 4000)
    say("\n== Margins vs servo time constant (continuous-time loop, observer included) ==")
    rows = []
    for tau_servo in (0.02, 0.04, 0.08, 0.12, 0.16):
        row = f"{1e3 * tau_servo:.0f}"
        for nm in names:
            pm, wc, dm = phase_margin(loop_gain(GAINS[nm], w, tau_servo), w)
            row += f" & {pm:.1f} & {1e3 * dm:.0f}"
            say(f"  tau {1e3 * tau_servo:3.0f} ms {nm}: PM {pm:5.1f} deg, wc {wc:.2f} rad/s, "
                f"DM {1e3 * dm:4.0f} ms, stable {stable_with_servo(GAINS[nm], tau_servo)}")
        rows.append(row + r" \\")
    (HERE / "tab_margin.tex").write_text(
        "\\begin{tabular}{rcccccc}\n\\toprule\n$\\tau$ [ms] & \\multicolumn{2}{c}{PID} & "
        "\\multicolumn{2}{c}{LQI} & \\multicolumn{2}{c}{LQR}\\\\\n & PM & DM & PM & DM & PM & DM\\\\\n"
        "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    for nm in names:
        Lw = loop_gain(GAINS[nm], w, tau)
        save_number(nm + "PM", phase_margin(Lw, w)[0], "{:.1f}")
        save_number(nm + "Speak", np.max(np.abs(1 / (1 + Lw))), "{:.2f}")
    say("  peak |S| at tau = 40 ms: " + ", ".join(f"{nm} {num[nm + 'Speak']}" for nm in names))

    # ---- figures
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    groups = [(np.array([0j, 0j]), "x", "k", "open loop"),
              (np.linalg.eigvals(A - L @ C), "s", "0.5", "observer"),
              (closed_loop_poles(PID), "o", color["PID"], "PID"),
              (closed_loop_poles(LQI), "^", color["LQI"], "LQI"),
              (closed_loop_poles(LQR), "D", color["LQR"], "LQR")]
    for poles, marker, col, label in groups:
        ax.plot(poles.real, poles.imag, marker, color=col, mfc=col if marker == "x" else "none",
                ms=7, ls="none", label=label)
    ax.axvline(0, color="k", lw=0.6)
    ax.set(xlabel="Re [1/s]", ylabel="Im [1/s]", xlim=(-12, 1.5), ylim=(-12, 12))
    ax.legend(loc="upper right", fontsize=6)
    fig.tight_layout(); fig.savefig(HERE / "figures/fig_poles.png"); plt.close(fig)

    fig, ax = plt.subplots(2, 2, figsize=(7.2, 4.2), sharex="col")
    for nm in names:
        ax[0, 0].plot(reg[nm]["t"], 1e3 * reg[nm]["x"], color=color[nm], label=nm)
        ax[1, 0].plot(reg[nm]["ts"], np.rad2deg(reg[nm]["cmd"]), color=color[nm])
        ax[0, 1].plot(noisy[nm]["t"], 1e3 * noisy[nm]["x"], color=color[nm], lw=0.8)
        ax[1, 1].plot(noisy[nm]["ts"], np.rad2deg(noisy[nm]["cmd"]), color=color[nm], lw=0.8)
    ax[0, 0].set(title="No noise", ylabel="x [mm]")
    ax[1, 0].set(ylabel="tilt command [deg]", xlabel="t [s]", xlim=(0, 6))
    ax[0, 1].set(title="1 mm camera noise", ylabel="x [mm]")
    ax[1, 1].set(ylabel="tilt command [deg]", xlabel="t [s]", xlim=(0, 8))
    ax[0, 0].legend()
    fig.tight_layout(); fig.savefig(HERE / "figures/fig_regulation.png"); plt.close(fig)

    fig, ax = plt.subplots(2, 1, figsize=(3.5, 3.6), sharex=True)
    for nm in names:
        ax[0].plot(dist[nm]["t"], 1e3 * dist[nm]["x"], color=color[nm], label=nm)
        ax[1].plot(dist[nm]["ts"], np.rad2deg(dist[nm]["cmd"]), color=color[nm])
    for a_ in ax:
        a_.axvline(2, color="0.5", ls=":")
    ax[0].set(ylabel="x [mm]"); ax[0].legend()
    ax[1].set(ylabel="tilt command [deg]", xlabel="t [s]")
    fig.tight_layout(); fig.savefig(HERE / "figures/fig_disturbance.png"); plt.close(fig)

    fig, ax = plt.subplots(2, 1, figsize=(3.5, 3.4))
    ax[0].plot(bad["ts"], 1e3 * pos_err, label="position error [mm]")
    ax[0].plot(bad["ts"], 1e3 * vel_err, label="velocity error [mm/s]")
    ax[0].set(xlim=(0, 1.5), xlabel="t [s]", title="Estimation error"); ax[0].legend()
    ax[1].plot(good["t"], 1e3 * good["x"], color=color["LQI"], label="correct initial estimate")
    ax[1].plot(bad["t"], 1e3 * bad["x"], "k--", label="wrong initial estimate")
    ax[1].set(xlim=(0, 3), xlabel="t [s]", ylabel="x [mm]", title="LQI response"); ax[1].legend()
    fig.tight_layout(); fig.savefig(HERE / "figures/fig_estimator.png"); plt.close(fig)

    fig, ax = plt.subplots(3, 1, figsize=(3.6, 6.6), sharex=True)
    for nm in names:
        Lw = loop_gain(GAINS[nm], w, tau)
        phase = np.unwrap(np.angle(Lw))
        if phase[0] > 0:                                  # show the phase between -360 and 0 deg
            phase -= 2 * np.pi * np.ceil(phase[0] / (2 * np.pi))
        ax[0].semilogx(w, 20 * np.log10(np.abs(Lw)), color=color[nm], label=nm)
        ax[1].semilogx(w, np.rad2deg(phase), color=color[nm], lw={"PID": 2.2, "LQI": 1.5, "LQR": 0.8}[nm])
        ax[2].semilogx(w, 20 * np.log10(np.abs(1 / (1 + Lw))), color=color[nm])
        ax[2].semilogx(w, 20 * np.log10(np.abs(Lw / (1 + Lw))), color=color[nm], ls="--", lw=0.9)
    ax[0].axhline(0, color="k", lw=0.6)
    ax[0].set(ylabel="|L| [dB]", ylim=(-60, 80))
    ax[1].axhline(-180, color="k", lw=0.6)
    ax[1].set(ylabel="phase of L [deg]", ylim=(-300, -90))
    ax[2].set(xlabel="$\\omega$ [rad/s]", ylabel="|S| solid, |T| dashed [dB]", ylim=(-60, 15))
    ax[0].legend()
    for a_ in ax:
        a_.grid(which="both", alpha=0.3)
    fig.tight_layout(); fig.savefig(HERE / "figures/fig_frequency.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.5, 2.9))
    for nm in ("PID", "LQI"):
        ax.plot(1e3 * two[nm]["x"], 1e3 * two[nm]["y"], color=color[nm], label=nm)
    ax.plot(40, -30, "ko", ms=4)
    ax.plot(0, 0, "k*", ms=8)
    ax.set(xlabel="x [mm]", ylabel="y [mm]"); ax.legend(); ax.axis("equal")
    fig.tight_layout(); fig.savefig(HERE / "figures/fig_twoaxis.png"); plt.close(fig)

    # ---- outputs for the report
    (HERE / "numbers.tex").write_text("".join(f"\\newcommand{{\\{key}}}{{{val}}}\n" for key, val in num.items()))
    (HERE / "results.txt").write_text("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
