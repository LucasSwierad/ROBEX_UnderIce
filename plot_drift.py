"""Plots of SA65 clock drift from the model in csac_clock.py.

Run:  python plot_drift.py            (saves PNGs to plots/ and shows them)
      python plot_drift.py --no-show  (just saves)
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

from agent_clocks import PerfectClock
from csac_clock import AGING_MODELS, CLOCK_PROFILES, SOUND_SPEED, SA65Clock, adev, theory_adev, water_temp

OUT_DIR = "plots"
HOURS = 48 # trip length; overridden by --days
DT = 10.0    # seconds per step; overridden by --dt. Coarse steps are fine because step() is exact for any dt
PROFILE = "typical"  # noise profile (q1 and q2 from the same source); overridden by --profile
AGING = "good"  # aging rate distribution (see AGING_MODELS); overridden by --aging
DAYS_POWERED = None  # days powered before sync; None = fully warmed up; overridden by --days-powered
BUDGET_WATER_TEMP = 0.0  # water temperature (C) in the error budget plot; overridden by --water-temp


def make_clock(**kwargs):
    """Every clock in these plots uses the same noise profile, aging model and warm-up state."""
    kwargs.setdefault("aging_model", AGING)
    kwargs.setdefault("days_powered", DAYS_POWERED)
    return SA65Clock(profile=PROFILE, **kwargs)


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
        clock = make_clock(seed=seed)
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
        clock = make_clock(seed=seed, y0=0.0, aging_per_month=0.0,
                           temp_model="linear", temp_coeff=0.0)
        clock.sync()
        t, x = simulate(clock)
        ax.plot(t, x * 1e9, lw=1, alpha=0.8)
    ax.set(xlabel="Hours since sync", ylabel="Time error x (ns)",
           title="Random part only (q1 + q2 noise, no offset/aging/temperature)")
    ax.grid(alpha=0.3)
    return fig


def plot_range_error(n_clocks=100):
    """Fig 3: OWTT range error of a drifting clock vs a perfect reference clock,
    median and 95th percentile over many random clocks."""
    errors = []
    for seed in range(n_clocks):
        a, b = make_clock(seed=2 * seed), PerfectClock()
        a.sync(), b.sync()
        t, xa = simulate(a)
        _, xb = simulate(b)
        errors.append(np.abs(xb - xa) * SOUND_SPEED)
    errors = np.array(errors)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.fill_between(t, 0, np.percentile(errors, 95, axis=0), alpha=0.25, label="95th percentile")
    ax.plot(t, np.median(errors, axis=0), lw=2, label="Median")
    ax.set(xlabel="Hours since sync", ylabel="|Range error| (m)",
           title=f"OWTT range error vs a perfect clock ({n_clocks} random clocks)")
    ax.legend()
    ax.grid(alpha=0.3)
    return fig


def plot_allan():
    """Fig 4: Allan deviation, simulated vs theory vs datasheet."""
    clock = make_clock(seed=1, y0=0.0, aging_per_month=0.0, temp_model="linear", temp_coeff=0.0)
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
    prof = CLOCK_PROFILES[PROFILE]
    ref_tau, ref_adev = zip(*prof["reference"])
    ax.loglog(ref_tau, ref_adev, "k^", ms=9, label=prof["source"])
    ax.set(xlabel="Averaging time τ (s)", ylabel="Allan deviation σ_y(τ)",
           title=f"Allan deviation: model vs reference ('{PROFILE}' profile)")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    return fig


def plot_temperature(hours=None, dive_at=1.0, depth=100.0,
                     sync_temp=25.0, air_temp=-10.0, temp_model="quadratic"):
    """Fig 5: sync the AUV clock at sync_temp. At dive_at hours, the AUV dives to `depth`.
    The surface beacon has a perfect clock, so its temperature has no effect.
    Both cases use the same seed (same y0, aging, noise and temperature curve); the
    "No temperature" case just zeroes the temperature coefficients on the object."""
    hours = HOURS if hours is None else hours

    def auv_temp(t_s):        # clock A: on deck, then underwater
        return sync_temp if t_s < dive_at * 3600 else water_temp(depth)

    def make(seed, with_temp):
        c = make_clock(seed=seed, temp_ref=sync_temp, temp_model=temp_model)
        if not with_temp:
            c.temp_coeff, c.temp_coeff2 = 0.0, 0.0
        return c

    results = {}
    for label, with_temp in [("With temperature", True), ("No temperature", False)]:
        a, b = make(10, with_temp), PerfectClock()
        a.sync(), b.sync()
        t, xa = simulate(a, hours, temp_fn=auv_temp)
        _, xb = simulate(b, hours)
        results[label] = (t, (xb - xa) * SOUND_SPEED)

    # Lagged AUV clock temperature for the top panel
    a = make(10, True)
    t_h, ta = [], []
    for i in range(int(hours * 3600 / DT)):
        t_s = (i + 1) * DT
        a.step(DT, auv_temp(t_s))
        t_h.append(t_s / 3600)
        ta.append(a.temp_clock)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    ax1.plot(t_h, ta, label=f"AUV clock (water at {depth:.0f} m)")
    ax1.set(ylabel="Clock temperature (°C)",
            title=f"Synced at {sync_temp:.0f} °C, AUV dives at {dive_at} h ({temp_model} model), beacon clock perfect")
    ax1.legend()
    ax1.grid(alpha=0.3)
    for label, (t, r) in results.items():
        ax2.plot(t, r, lw=2, label=label)
    ax2.set(xlabel="Hours since sync", ylabel="Range error (m)")
    ax2.legend()
    ax2.grid(alpha=0.3)
    return fig


def plot_error_budget(seed=3):
    """Fig 6: one clock's range error vs a perfect reference clock, split into its sources.
    Every clock is built with the same seed (so identical y0, aging, temperature curve and noise
    draws), then the other sources are switched off on the object. The clock sits in water at
    BUDGET_WATER_TEMP, so the temperature term shows up. The coloured lines add up to the black one."""
    off = {"y0": 0.0, "aging": 0.0, "q1": 1e-60, "q2": 0.0,   # q1 tiny, not 0, to avoid divide-by-zero
           "temp_coeff": 0.0, "temp_coeff2": 0.0, "warmup_left": 0.0}
    groups = {
        "y0": ["y0"], "aging": ["aging"], "noise": ["q1", "q2"],
        "temp": ["temp_coeff", "temp_coeff2"], "warmup": ["warmup_left"],
    }
    labels = {
        "y0": "Initial offset y0",
        "aging": f"Aging ({AGING}: {make_clock(seed=2 * seed).aging_per_month:+.1e}/month)",
        "noise": "Noise (q1 + q2)",
        "temp": f"Temperature (water at {BUDGET_WATER_TEMP:g} °C)",
        "warmup": f"Warm-up ({DAYS_POWERED:g} days powered)" if DAYS_POWERED is not None else None,
    }
    sources = {labels[k]: [g for g in groups if g != k] for k in groups if labels[k] is not None}
    sources["All combined"] = []

    def make(s, disabled):
        c = make_clock(seed=s)
        for group in disabled:
            for name in groups[group]:
                setattr(c, name, off[name])
        return c

    fig, ax = plt.subplots(figsize=(8, 5))
    for label, disabled in sources.items():
        a, b = make(2 * seed, disabled), PerfectClock()
        t, xa = simulate(a, temp_fn=lambda t_s: BUDGET_WATER_TEMP)
        _, xb = simulate(b)
        style = dict(lw=2.5, color="k") if label == "All combined" else dict(lw=1.5)
        ax.plot(t / 24, (xb - xa) * SOUND_SPEED, label=label, **style)
    ax.axhline(0, color="k", lw=0.5)
    ax.set(xlabel="Days since sync", ylabel="Range error (m)",
           title="Where the range error comes from (one clock vs a perfect clock, no resync)")
    ax.legend()
    ax.grid(alpha=0.3)
    return fig


def plot_temp_curves(n_clocks=10, temp_range=(-40.0, 80.0), temp_spec=3e-10):
    """Fig 7: frequency offset vs temperature for several random clocks (quadratic model),
    with the +-3e-10 datasheet band. Shows the bowl shapes and turnover points."""
    T = np.linspace(*temp_range, 241)
    fig, ax = plt.subplots(figsize=(8, 5))
    for seed in range(n_clocks):
        c = make_clock(seed=seed, temp_range=temp_range, temp_spec=temp_spec)
        dT = T - c.temp_ref
        ax.plot(T, c.temp_coeff * dT + c.temp_coeff2 * dT ** 2, lw=1, alpha=0.8)
    ax.axhspan(-temp_spec, temp_spec, color="k", alpha=0.08, label=f"Datasheet ±{temp_spec:.0e}")
    ax.axvline(make_clock(seed=0).temp_ref, color="k", lw=0.5, ls="--")
    ax.set(xlabel="Clock temperature (°C)", ylabel="Frequency offset Δf/f",
           title=f"Temperature curves of {n_clocks} simulated clocks (quadratic model)")
    ax.legend()
    ax.grid(alpha=0.3)
    return fig


def main():
    global HOURS, DT, PROFILE, AGING, DAYS_POWERED, BUDGET_WATER_TEMP
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=list(CLOCK_PROFILES), default="typical",
                        help="clock noise profile: q1 and q2 both typical, or both worst case")
    parser.add_argument("--aging", choices=list(AGING_MODELS), default="good",
                        help="aging rate distribution: good/poor field units, or the datasheet bound")
    parser.add_argument("--days-powered", type=float, default=None,
                        help="days the clocks were powered before sync (default: fully warmed up)")
    parser.add_argument("--water-temp", type=float, default=0.0,
                        help="water temperature in C for the error budget plot (default 0)")
    parser.add_argument("--no-show", action="store_true", help="save PNGs without opening windows")
    parser.add_argument("--days", type=float, default=2.0, help="trip length in days (default 2)")
    parser.add_argument("--dt", type=float, default=None,
                        help="seconds per step (default: picks one so each run is ~20k steps)")
    args = parser.parse_args()

    PROFILE = args.profile
    AGING = args.aging
    DAYS_POWERED = args.days_powered
    BUDGET_WATER_TEMP = args.water_temp
    HOURS = args.days * 24
    # step() is exact for any dt, so long trips can use big steps without losing accuracy.
    DT = args.dt if args.dt else max(10.0, round(HOURS * 3600 / 20_000, -1))
    print(f"Trip: {args.days:g} days, step dt = {DT:g} s, profile = {PROFILE}, aging = {AGING}, "
          f"days powered = {DAYS_POWERED}")

    # One folder per trip length; non-typical profiles get a suffix so they don't overwrite
    folder = (f"{args.days:g}_days" + ("" if PROFILE == "typical" else f"_{PROFILE}")
              + ("" if AGING == "good" else f"_{AGING}_aging")
              + ("" if DAYS_POWERED is None else f"_{DAYS_POWERED:g}d_powered"))
    out_dir = os.path.join(OUT_DIR, folder)
    os.makedirs(out_dir, exist_ok=True)
    figures = {
        "6_error_budget": plot_error_budget,
        "1_time_error": plot_time_error,
        "2_noise_only": plot_noise_only,
        "3_range_error": plot_range_error,
        "4_allan_deviation": plot_allan,
        "5_temperature": plot_temperature,
        "7_temp_curves": plot_temp_curves,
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
