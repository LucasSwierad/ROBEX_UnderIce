"""Plots of SA65 clock drift from the model in csac_clock.py.

Run:  python plot_drift.py            (saves PNGs to plots/ and shows them)
      python plot_drift.py --no-show  (just saves)
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

from csac_clock import SOUND_SPEED, SA65Clock, adev, theory_adev, water_temp

OUT_DIR = "plots"
HOURS = 48 # trip length; overridden by --days
DT = 10.0    # seconds per step; overridden by --dt. Coarse steps are fine because step() is exact for any dt


def simulate(clock, hours=None, dt=None, temp_fn=None):
    """Run one clock and return (time in hours, time error in seconds)."""
    hours = HOURS if hours is None else hours
    dt = DT if dt is None else dt
    n = int(hours * 3600 / dt)
    t = np.arange(1, n + 1) * dt
    x = np.empty(n)
    for i in range(n):
        temp = None if temp_fn is None else temp_fn(t[i])
        x[i] = clock.step(dt, temp)
    return t / 3600, x


def plot_time_error(n_clocks=10):
    """Fig 1: time error of several clocks after a sync, at constant temperature."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for seed in range(n_clocks):
        clock = SA65Clock(seed=seed)
        clock.sync()
        t, x = simulate(clock)
        ax.plot(t, x * 1e6, lw=1, alpha=0.8)
    ax.axhline(0, color="k", lw=0.5)
    ax.set(xlabel="Hours since sync", ylabel="Time error x (µs)",
           title=f"Time error of {n_clocks} simulated SA65 clocks (constant 25 °C)")
    ax.grid(alpha=0.3)
    return fig


def plot_noise_only(n_clocks=10):
    """Fig 2: same, but with y0, aging and temperature removed, so only q1/q2 noise is left."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for seed in range(n_clocks):
        clock = SA65Clock(seed=seed, y0=0.0, aging_per_month=0.0, temp_coeff=0.0)
        clock.sync()
        t, x = simulate(clock)
        ax.plot(t, x * 1e9, lw=1, alpha=0.8)
    ax.set(xlabel="Hours since sync", ylabel="Time error x (ns)",
           title="Random part only (q1 + q2 noise, no offset/aging/temperature)")
    ax.grid(alpha=0.3)
    return fig


def plot_range_error(n_pairs=100):
    """Fig 3: OWTT range error between two clocks, median and 95th percentile."""
    errors = []
    for seed in range(n_pairs):
        a, b = SA65Clock(seed=2 * seed), SA65Clock(seed=2 * seed + 1)
        a.sync(), b.sync()
        t, xa = simulate(a)
        _, xb = simulate(b)
        errors.append(np.abs(xb - xa) * SOUND_SPEED)
    errors = np.array(errors)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.fill_between(t, 0, np.percentile(errors, 95, axis=0), alpha=0.25, label="95th percentile")
    ax.plot(t, np.median(errors, axis=0), lw=2, label="Median")
    ax.set(xlabel="Hours since sync", ylabel="|Range error| (m)",
           title=f"OWTT range error from clock drift ({n_pairs} random clock pairs)")
    ax.legend()
    ax.grid(alpha=0.3)
    return fig


def plot_allan():
    """Fig 4: Allan deviation, simulated vs theory vs datasheet."""
    clock = SA65Clock(seed=1, y0=0.0, aging_per_month=0.0, temp_coeff=0.0)
    tau0, n = 1.0, 400_000
    x = np.array([clock.step(tau0) for _ in range(n)])
    taus = np.unique(np.logspace(0, np.log10(n / 4), 30).astype(int))
    sim = [adev(x, tau0, m) for m in taus]

    tt = np.logspace(0, 6, 200)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.loglog(taus * tau0, sim, "o", label="Simulated")
    ax.loglog(tt, theory_adev(clock.q1, clock.q2, tt), lw=2, label="Theory (q1 + q2)")
    ax.loglog(tt, np.sqrt(clock.q1 / tt), "--", lw=1, label="q1 term only")
    ax.loglog(tt, np.sqrt(clock.q2 * tt / 3), ":", lw=1, label="q2 term only")
    ax.loglog([1, 10, 100, 1000], [3e-10, 1e-10, 3e-11, 1e-11], "k^", ms=9, label="Datasheet")
    ax.set(xlabel="Averaging time τ (s)", ylabel="Allan deviation σ_y(τ)",
           title="Allan deviation: model vs datasheet")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    return fig


def plot_temperature(hours=None, dive_at=1.0, depth=100.0):
    """Fig 5: sync on deck at 25 °C, dive at `dive_at` hours, compare with/without temperature."""
    hours = HOURS if hours is None else hours
    def temp_fn(t_s):
        return 25.0 if t_s < dive_at * 3600 else water_temp(depth)

    results = {}
    for label, coeffs in [("With temperature", (None, None)), ("No temperature", (0.0, 0.0))]:
        a = SA65Clock(seed=10, temp_coeff=coeffs[0])
        b = SA65Clock(seed=11, temp_coeff=coeffs[1])
        a.sync(), b.sync()
        t, xa = simulate(a, hours, temp_fn=temp_fn)
        _, xb = simulate(b, hours, temp_fn=temp_fn)
        results[label] = (t, (xb - xa) * SOUND_SPEED)

    # Clock temperature (with lag) for the top panel
    c = SA65Clock(seed=10)
    t_clock, temp_clock = [], []
    for i in range(int(hours * 3600 / DT)):
        t_s = (i + 1) * DT
        c.step(DT, temp_fn(t_s))
        t_clock.append(t_s / 3600)
        temp_clock.append(c.temp_clock)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    ax1.plot(t_clock, [temp_fn(h * 3600) for h in t_clock], label="Water")
    ax1.plot(t_clock, temp_clock, label=f"Clock (lag τ = {c.thermal_tau:.0f} s)")
    ax1.set(ylabel="Temperature (°C)", title=f"Synced on deck, dive to {depth:.0f} m at {dive_at} h")
    ax1.legend()
    ax1.grid(alpha=0.3)
    for label, (t, r) in results.items():
        ax2.plot(t, r, lw=2, label=label)
    ax2.set(xlabel="Hours since sync", ylabel="Range error (m)")
    ax2.legend()
    ax2.grid(alpha=0.3)
    return fig


def plot_error_budget(seed=3):
    """Fig 6: one clock pair's range error split into its sources.
    Every clock is built with the same seed (so identical y0, aging and noise draws), then
    the other sources are switched off on the object. The coloured lines add up to the black one."""
    off = {"y0": 0.0, "aging": 0.0, "q1": 1e-60, "q2": 0.0}   # q1 tiny, not 0, to avoid divide-by-zero
    sources = {
        "Initial offset y0": ["aging", "q1", "q2"],
        "Aging": ["y0", "q1", "q2"],
        "Noise (q1 + q2)": ["y0", "aging"],
        "All combined": [],
    }

    def make(s, disabled):
        c = SA65Clock(seed=s)
        for name in disabled:
            setattr(c, name, off[name])
        return c

    fig, ax = plt.subplots(figsize=(8, 5))
    for label, disabled in sources.items():
        a, b = make(2 * seed, disabled), make(2 * seed + 1, disabled)
        t, xa = simulate(a)
        _, xb = simulate(b)
        style = dict(lw=2.5, color="k") if label == "All combined" else dict(lw=1.5)
        ax.plot(t / 24, (xb - xa) * SOUND_SPEED, label=label, **style)
    ax.axhline(0, color="k", lw=0.5)
    ax.set(xlabel="Days since sync", ylabel="Range error (m)",
           title="Where the range error comes from (one clock pair, no resync)")
    ax.legend()
    ax.grid(alpha=0.3)
    return fig


def main():
    global HOURS, DT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-show", action="store_true", help="save PNGs without opening windows")
    parser.add_argument("--days", type=float, default=2.0, help="trip length in days (default 2)")
    parser.add_argument("--dt", type=float, default=None,
                        help="seconds per step (default: picks one so each run is ~20k steps)")
    args = parser.parse_args()

    HOURS = args.days * 24
    # step() is exact for any dt, so long trips can use big steps without losing accuracy.
    DT = args.dt if args.dt else max(10.0, round(HOURS * 3600 / 20_000, -1))
    print(f"Trip: {args.days:g} days, step dt = {DT:g} s")

    out_dir = os.path.join(OUT_DIR, f"{args.days:g}_days")   # one folder per trip length
    os.makedirs(out_dir, exist_ok=True)
    figures = {
        "6_error_budget": plot_error_budget,
        "1_time_error": plot_time_error,
        "2_noise_only": plot_noise_only,
        "3_range_error": plot_range_error,
        "4_allan_deviation": plot_allan,
        "5_temperature": plot_temperature,
    }
    for name, make in figures.items():
        print(f"Making {name}...")
        fig = make()
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"{name}.png"), dpi=150)
    print(f"Saved to {out_dir}/")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
