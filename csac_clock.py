import numpy as np

SECONDS_PER_MONTH = 30 * 86400  #this converts the datasheets aging spec from per month to per second
SOUND_SPEED = 1500.0  #m/s, the speed of sound in water, used to convert time error to range error

SECONDS_PER_DAY = 86400

# Aging rate distributions (fractional frequency change per month). "good" and "poor" draw the
# magnitude log-uniformly between the bounds, with a random sign; "datasheet" draws uniformly
# within +-9e-10, the datasheet bound (the original model, which matches the poor units).
AGING_MODELS = {
    "good": dict(low=8e-12, high=6.2e-11,
                 source="Gardner & Collins 2016: good units, 0.10-0.75 PPB/year"),
    "poor": dict(low=2.2e-10, high=5.5e-10,
                 source="Gardner & Collins 2016: poor units, 2.6-6.6 PPB/year"),
    "datasheet": dict(low=0.0, high=9e-10,
                      source="SA65 datasheet bound, <9e-10/month after 30 days powered"),
}

# Warm-up after power-on. ASSUMPTION: the frequency settles exponentially. Gardner & Collins
# report "significant aging for a few weeks after power up" and early shifts of up to 2.5-4 PPB
# in the first months for 2 of 14 good units, but give no time constant or distribution.
WARMUP_TAU_DAYS = 10.0
WARMUP_AMPLITUDE = (3e-10, 3e-9)  # total frequency change from power-on, log-uniform magnitude


# Noise profiles. Each one takes q1 (from adev_1s) and q2 from the SAME source, so a worst-case
# q1 is never paired with a typical q2. "reference" is the Allan deviation curve each profile should
# match, used by self_check() and the Allan plot.
CLOCK_PROFILES = {
    "typical": dict(
        adev_1s=1e-10,      # q1 = 1e-20 s, from the Fig. 5-1 typical curve at tau = 1 s
        q2=3e-27,           # from the Fig. 5-1 random-walk rise between 1e4 and 1e5 s
        reference=[(1, 1e-10), (10, 3.2e-11), (100, 1e-11), (1e3, 3e-12), (1e4, 3e-12), (1e5, 1e-11)],
        source="Fig. 5-1 typical curve",
    ),
    "worst": dict(
        adev_1s=3e-10,      # q1 = 9e-20 s, datasheet guaranteed maximum at tau = 1 s
        q2=2.7e-26,         # ASSUMPTION: the spec stops at 1000 s, so q2 is the typical value scaled by
                            # (3e-10 / 1e-10)^2 = 9, i.e. 3x worse Allan deviation at long tau too
        reference=[(1, 3e-10), (10, 1e-10), (100, 3e-11), (1000, 1e-11)],
        source="Datasheet spec (q2 scaled, assumption)",
    ),
}


class SA65Clock:
    """Microchip SA65 chip-scale atomic clock (CSAC).

    State is the time error ``x`` (s, positive means the clock is fast) and the random-walk part
    of the frequency error ``y`` (s/s). The deterministic frequency error is the initial offset
    ``y0`` + aging + temperature effect. Any setting left as None is drawn at random from the
    datasheet limits using ``seed``.

    Args:
        seed (:obj:`int`): Random seed; the same seed gives the same clock.
        y0 (:obj:`float`): Initial frequency error at ``temp_ref``. Default: uniform +-5e-11.
        aging_per_month (:obj:`float`): Frequency drift per month. Default: drawn from
            ``aging_model``.
        aging_model (:obj:`str`): Distribution of the drawn aging rate, a key of
            :data:`AGING_MODELS`: ``"good"`` (default), ``"poor"`` or ``"datasheet"``.
        days_powered (:obj:`float`): Days the clock has been powered when the simulation
            starts. None (default) means fully warmed up, with no warm-up term.
        warmup_amplitude (:obj:`float`): Total frequency change of the warm-up from power-on.
            Default: random sign, magnitude log-uniform in :data:`WARMUP_AMPLITUDE`.
        warmup_tau_days (:obj:`float`): Warm-up time constant (days).
        profile (:obj:`str`): Noise profile, a key of :data:`CLOCK_PROFILES`.
        adev_1s (:obj:`float`): Allan deviation at 1 s (sets q1). Overrides the profile.
        q2 (:obj:`float`): Random-walk FM strength (1/s). Overrides the profile.
        sync_sigma (:obj:`float`): Time error left after :meth:`sync` (s), 1 sigma.
        temp_coeff (:obj:`float`): Linear temperature coefficient (1/C), linear model only.
        temp_coeff2 (:obj:`float`): Quadratic temperature coefficient (1/C^2), quadratic model.
        temp_ref (:obj:`float`): Temperature where the temperature effect is zero (C).
        thermal_tau (:obj:`float`): Thermal time constant of the clock (s); 0 means no lag.
        temp_model (:obj:`str`): ``"linear"`` or ``"quadratic"``.
        temp_range (:obj:`tuple`): Operating range (C) the temperature spec applies over.
        temp_turn (:obj:`float`): Turnover temperature of the quadratic curve (C).
        temp_spec (:obj:`float`): Largest frequency offset from temperature over the range.
    """

    def __init__(self, seed=None, y0=None, aging_per_month=None, profile="typical",
                 adev_1s=None, q2=None, sync_sigma=1e-7, temp_coeff=None, temp_coeff2=None,
                 temp_ref=25.0, thermal_tau=600.0, temp_model="quadratic", temp_range=(-40.0, 80.0),
                 temp_turn=None, temp_spec=3e-10, aging_model="good", days_powered=None,
                 warmup_amplitude=None, warmup_tau_days=WARMUP_TAU_DAYS):
        self.rng = np.random.default_rng(seed)
        self.y0 = self.rng.uniform(-5e-11, 5e-11) if y0 is None else y0

        if aging_model not in AGING_MODELS:
            raise ValueError(f"aging_model must be one of {list(AGING_MODELS)}")
        self.aging_model = aging_model
        if aging_per_month is None:
            aging_per_month = self._draw_aging(AGING_MODELS[aging_model])
        self.aging_per_month = aging_per_month
        self.aging = aging_per_month / SECONDS_PER_MONTH  # per second

        if profile not in CLOCK_PROFILES:
            raise ValueError(f"profile must be one of {list(CLOCK_PROFILES)}")
        self.profile = profile
        adev_1s = CLOCK_PROFILES[profile]["adev_1s"] if adev_1s is None else adev_1s
        q2 = CLOCK_PROFILES[profile]["q2"] if q2 is None else q2
        self.adev_1s = adev_1s
        self.q1 = adev_1s ** 2  # white FM (s): gives the 1/sqrt(tau) slope
        self.q2 = q2  # random-walk FM (1/s): gives the sqrt(tau) rise at long tau
        self.sync_sigma = sync_sigma
        self.temp_ref = temp_ref
        self.temp_model = temp_model

        if temp_model == "linear":
            # Largest slope that keeps the offset from temp_ref within +-temp_spec over the range
            k1_max = temp_spec / max(temp_ref - temp_range[0], temp_range[1] - temp_ref)
            self.temp_coeff = self.rng.uniform(-k1_max, k1_max) if temp_coeff is None else temp_coeff
            self.temp_coeff2 = 0.0
        elif temp_model == "quadratic":
            # Random bowl (or upside-down bowl) with its turnover somewhere in the operating range
            t_turn = self.rng.uniform(*temp_range) if temp_turn is None else temp_turn
            k2 = self.rng.uniform(-1.0, 1.0) if temp_coeff2 is None else temp_coeff2
            k1 = -2.0 * k2 * (t_turn - temp_ref)
            if temp_coeff2 is None:
                # Keep the offset from the temp_ref value within +-temp_spec everywhere in the range
                T = np.linspace(*temp_range, 241)
                curve = k1 * (T - temp_ref) + k2 * (T - temp_ref) ** 2
                scale = temp_spec * self.rng.uniform(0.0, 1.0) / np.max(np.abs(curve))
                k1, k2 = k1 * scale, k2 * scale
            self.temp_coeff, self.temp_coeff2 = k1, k2
        else:
            raise ValueError("temp_model must be 'linear' or 'quadratic'")
        self.thermal_tau = thermal_tau

        # Warm-up (drawn last so it doesn't change the other draws). warmup_left is the part of
        # the warm-up frequency change still to come when the simulation starts.
        self.days_powered = days_powered
        self.warmup_tau = warmup_tau_days * SECONDS_PER_DAY
        if days_powered is None:
            self.warmup_amplitude = 0.0
            self.warmup_left = 0.0
        else:
            if warmup_amplitude is None:
                lo, hi = WARMUP_AMPLITUDE
                warmup_amplitude = self._log_uniform(lo, hi)
            self.warmup_amplitude = warmup_amplitude
            self.warmup_left = warmup_amplitude * np.exp(-days_powered / warmup_tau_days)

        self.x = 0.0  # time error (s)
        self.y = 0.0  # random-walk part of the frequency error (s/s)
        self.elapsed = 0.0  # seconds simulated so far, used for aging
        self.temp_clock = temp_ref  # internal clock temperature (C), lags the water

    def _log_uniform(self, low, high):
        """Random sign, magnitude log-uniform in [low, high]. One draw."""
        u = self.rng.uniform(-1.0, 1.0)
        return np.sign(u) * low * (high / low) ** abs(u)

    def _draw_aging(self, model):
        if model["low"] == 0.0:
            return self.rng.uniform(-model["high"], model["high"])
        return self._log_uniform(model["low"], model["high"])

    def _warmup(self, t):
        """Warm-up frequency change at time t (s) since the simulation started."""
        if self.warmup_left == 0.0:
            return 0.0
        return self.warmup_left * -np.expm1(-t / self.warmup_tau)

    def _warmup_integral(self, t0, dt):
        """Time error added by the warm-up between t0 and t0 + dt (exact integral)."""
        if self.warmup_left == 0.0:
            return 0.0
        tau = self.warmup_tau
        return self.warmup_left * (dt + tau * np.exp(-t0 / tau) * np.expm1(-dt / tau))

    @property
    def frequency_error(self):
        """Total frequency error (s/s) right now: offset + aging + warm-up + temperature + noise."""
        dT = self.temp_clock - self.temp_ref
        return (self.y0 + self.aging * self.elapsed + self._warmup(self.elapsed)
                + self.temp_coeff * dT + self.temp_coeff2 * dT ** 2 + self.y)

    def step(self, dt, temp_c=None):
        """Advance the clock by ``dt`` seconds at water temperature ``temp_c`` (C).

        ``temp_c=None`` holds the water at ``temp_ref``. Exact for any ``dt`` as long as the water
        temperature is constant during the step, so one large step (e.g. a day) gives the same
        result as many small ones. ``dt=0`` does nothing. Returns the new time error x.
        """
        if dt < 0:
            raise ValueError(f"dt must be >= 0, got {dt}")
        if dt == 0:
            return self.x

        # Clock temperature relaxes toward the water: T(s) = water + a * exp(-s / tau), so the
        # offset from temp_ref is dT(s) = d + a * exp(-s / tau). Integrate dT and dT^2 exactly
        # over the step instead of holding the end-of-step temperature for the whole step.
        water = self.temp_ref if temp_c is None else temp_c
        d = water - self.temp_ref
        a = self.temp_clock - water
        if self.thermal_tau > 0:
            tau = self.thermal_tau
            i1 = -tau * np.expm1(-dt / tau)  # integral of exp(-s/tau) over [0, dt]
            i2 = -tau / 2 * np.expm1(-2 * dt / tau)  # integral of exp(-2s/tau) over [0, dt]
            decay = np.exp(-dt / tau)
        else:
            i1 = i2 = decay = 0.0  # no lag: the clock is at the water temperature at once
        int_dT = d * dt + a * i1
        int_dT2 = d * d * dt + 2 * d * a * i1 + a * a * i2
        self.temp_clock = water + a * decay

        # Time error from the deterministic frequency error over the step. Aging taken at the
        # middle of the step, which is exact because aging is linear in time.
        x_det = ((self.y0 + self.aging * (self.elapsed + dt / 2)) * dt
                 + self.temp_coeff * int_dT + self.temp_coeff2 * int_dT2)

        # Exact discrete noise for the two-state model (x, y):
        # Q = [[q1 dt + q2 dt^3/3, q2 dt^2/2], [q2 dt^2/2, q2 dt]], sampled via its Cholesky factor
        q11 = self.q1 * dt + self.q2 * dt ** 3 / 3
        q21 = self.q2 * dt ** 2 / 2
        q22 = self.q2 * dt
        n1, n2 = self.rng.standard_normal(2)
        l11 = np.sqrt(q11)
        l21 = q21 / l11 if l11 > 0 else 0.0  # l11 = 0 only with q1 = q2 = 0 (noise turned off)
        l22 = np.sqrt(max(q22 - l21 ** 2, 0.0))

        self.x += x_det + self.y * dt + self._warmup_integral(self.elapsed, dt) + l11 * n1
        self.y += l21 * n1 + l22 * n2
        self.elapsed += dt
        return self.x

    def sync(self):
        """Set x to a small random value, like the real !S command.

        Corrects the time but not the frequency, so the clock keeps drifting afterwards.
        """
        self.x = self.rng.normal(0.0, self.sync_sigma)

    def power_cycle(self):
        """Shift y0 by up to +-5e-10, the datasheet retrace spec."""
        self.y0 += self.rng.uniform(-5e-10, 5e-10)

    def read(self, true_time):
        """Time this clock shows at the given true time (s)."""
        return true_time + self.x


def measured_range(true_range, tx_clock_error, rx_clock_error, c=SOUND_SPEED):
    """Range an OWTT receiver computes: arrival stamp minus send stamp, times sound speed."""
    return c * (true_range / c + rx_clock_error - tx_clock_error)


def adev(x, tau0, m):
    """Overlapping Allan deviation of time error x at averaging time m*tau0.
    Tau0 is the time between samples, and m is how many samples make up the average time. Its the same calculation wed run on real drift tests"""
    d = x[2 * m:] - 2 * x[m:-m] + x[:-2 * m]
    return np.sqrt(np.mean(d ** 2) / (2 * (m * tau0) ** 2))

def theory_adev(q1, q2, tau):
    """sigma_y(tau) for white FM + random-walk FM."""
    return np.sqrt(q1 / tau + q2 * tau / 3)

def fit_q(taus, adevs):
    """Fit q1, q2 to Allan deviation points (datasheet or drift test).
    sigma^2 = q1/tau + q2*tau/3 is linear in q1, q2, so this is weighted least squares."""
    taus, s2 = np.asarray(taus, float), np.asarray(adevs, float) ** 2
    A = np.column_stack([1 / taus, taus / 3]) / s2[:, None]   # relative error weighting
    (q1, q2), *_ = np.linalg.lstsq(A, np.ones_like(taus), rcond=None)
    return q1, q2


def water_temp(depth_m, surface=4.0, deep=-1.0, thermocline=50.0, width=15.0):
    """Simple tanh thermocline. For under-ice, use surface=-1.8, deep=0.5."""
    return deep + (surface - deep) * 0.5 * (1 - np.tanh((depth_m - thermocline) / width))


def self_check():
    """Compare the model with the data sheet."""
    for name, prof in CLOCK_PROFILES.items():
        print(f"Allan deviation, '{name}' profile vs its own reference ({prof['source']})")
        print(f"  q1={prof['adev_1s'] ** 2:.1e} s   q2={prof['q2']:.1e} /s")
        clock = SA65Clock(seed=1, y0=0.0, aging_per_month=0.0, profile=name,
                          temp_model="linear", temp_coeff=0.0)
        x_short = np.array([clock.step(1.0) for _ in range(400_000)])     # tau0 = 1 s
        x_long = np.array([clock.step(10.0) for _ in range(200_000)])     # tau0 = 10 s, ~23 days
        for tau, ref in prof["reference"]:
            sim = adev(x_short, 1.0, int(tau)) if tau <= 1000 else adev(x_long, 10.0, int(tau / 10))
            theory = theory_adev(clock.q1, clock.q2, tau)
            print(f"  tau={tau:>7.0f} s   sim {sim:.2e}   theory {theory:.2e}   reference {ref:.1e}")
        print()

    print("Fit of q1, q2 to the Fig. 5-1 points (should be about 1e-20, 3e-27)")
    q1_fit, q2_fit = fit_q(*zip(*CLOCK_PROFILES["typical"]["reference"]))
    print(f"  q1={q1_fit:.2e} s   q2={q2_fit:.2e} /s")

    print("\nRange error between two clocks after sync, 1000 random pairs")
    print("  hours   median (m)   95th percentile (m)")
    for hours in (1, 6, 12, 24, 48):
        errors = []
        for seed in range(1000):
            a, b = SA65Clock(seed=2 * seed), SA65Clock(seed=2 * seed + 1)
            a.sync(), b.sync()
            a.step(hours * 3600), b.step(hours * 3600)
            errors.append(abs(measured_range(0.0, a.x, b.x)))
        print(f"  {hours:>5}   {np.median(errors):>10.4f}   {np.percentile(errors, 95):>19.4f}")

    print("\nTemperature offset from temp_ref over -40..80 C, 1000 random clocks")
    T = np.linspace(-40.0, 80.0, 241)
    for model in ("linear", "quadratic"):
        worst = 0.0
        for seed in range(1000):
            c = SA65Clock(seed=seed, temp_model=model)
            dT = T - c.temp_ref
            worst = max(worst, np.max(np.abs(c.temp_coeff * dT + c.temp_coeff2 * dT ** 2)))
        print(f"  {model:>9}   max offset={worst:.2e} (<= 3e-10)")


if __name__ == "__main__":
    self_check()