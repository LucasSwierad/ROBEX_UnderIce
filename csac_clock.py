import numpy as np

SECONDS_PER_MONTH = 30 * 86400  #this converts the datasheets aging spec from per month to per second
SOUND_SPEED = 1500.0  #m/s, the speed of sound in water, used to convert time error to range error

class SA65Clock:
    def __init__(self, seed=None, y0=None, aging_per_month=None,
                 adev_1s=1e-10, q2=3e-27, sync_sigma=1e-7, temp_coeff=None, temp_ref=25.0, thermal_tau=600.0):
        # Fixed settings 
        self.rng = np.random.default_rng(seed)  #seed starts the random number generatopr so the same seed gives the same clock
        self.y0 = self.rng.uniform(-5e-11, 5e-11) if y0 is None else y0 #Starting frequency error (how fast the clock runs), 
                                #if we don't set it its drawn at random from a uniform distribution between -5e-11 and 5e-11, which is the datasheet spec for initial frequency error

        if aging_per_month is None:
            aging_per_month = self.rng.uniform(-9e-10, 9e-10)       #how much the frequency error changes per month.
        self.aging = aging_per_month / SECONDS_PER_MONTH        #Convert aging rate to per second
        self.adev_1s = adev_1s             #Noise level set by the datasheets allan deviation of 3e-10 at 1s
        self.sync_sigma = sync_sigma        #Typical leftover error after a sync, set by the datasheet spec of 100ns
        self.temp_coeff = self.rng.uniform(-5e-12, 5e-12) if temp_coeff is None else temp_coeff        #Frequency change per *C
        self.temp_ref = temp_ref            #The temperature 
        self.thermal_tau = thermal_tau      #Thermal time constant
        self.q1 = adev_1s ** 2      # white FM (s): gives the 1/sqrt(tau) slope
        self.q2 = q2                # random-walk FM (1/s): pulled from datasheet

        self.x = 0.0  # Clock time error (seconds) - how far off the clock is from true time (positive means fast)
        self.y = 0.0  # Random Walk part of the frequency error (seconds/second) - how fast the clock is running (positive means fast)
        self.elapsed = 0.0  #Seconds simulated so far, used to calculate aging and temperature error
        self.temp_clock = temp_ref


    def step(self, dt, temp_c=None):
        """Simulate the clock for dt seconds, returning the new time error x. The temperature can be set to a constant value, or left as None to use the reference temperature."""
        water = self.temp_ref if temp_c is None else temp_c
        decay = np.exp(-dt / self.thermal_tau) if self.thermal_tau > 0 else 0.0
        self.temp_clock = water + (self.temp_clock - water) * decay

        #y is the total frequency error, from the starting offset, aging, and temperature. dt/2 uses the aging at the middle of the step which keeps large juumps accurate
        y_det = (self.y0 + self.aging * (self.elapsed + dt / 2)
                 + self.temp_coeff * (self.temp_clock - self.temp_ref))

        # Exact discrete noise for the two-state model (x, y):
        # Q = [[q1 dt + q2 dt^3/3, q2 dt^2/2], [q2 dt^2/2, q2 dt]]
        # Correct even for one giant step like step(24*3600).
        q11 = self.q1 * dt + self.q2 * dt**3 / 3
        q21 = self.q2 * dt**2 / 2
        q22 = self.q2 * dt
        n1, n2 = self.rng.standard_normal(2)
        l11 = np.sqrt(q11)
        l21 = q21 / l11
        l22 = np.sqrt(max(q22 - l21**2, 0.0))
        wx = l11 * n1
        wy = l21 * n1 + l22 * n2

        self.x += (y_det + self.y) * dt + wx
        self.y += wy
        self.elapsed += dt
        return self.x

    def sync(self):
        """Sets x to a small random value like the real !S command. It corrects the time but not the frequency so the clock will continue to drift."""
        self.x = self.rng.normal(0.0, self.sync_sigma)

    def power_cycle(self):
        """Shifts y0 by up to +-5e-10, the datasheets retrace specification."""
        self.y0 += self.rng.uniform(-5e-10, 5e-10)

    def read(self, true_time):
        """What this clock shows at a given true time."""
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
    clock = SA65Clock(seed=1, y0=0.0, aging_per_month=0.0)
    x = np.array([clock.step(1.0) for _ in range(400_000)])
    print("Allan deviation, model vs data sheet")
    for tau, spec in [(1, 3e-10), (10, 1e-10), (100, 3e-11), (1000, 1e-11)]:
        print(f"  tau={tau:>4} s   {adev(x, 1.0, tau):.2e}   spec {spec:.0e}")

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

    print("\nLong-tau Allan deviation (q2 region)")
    clock = SA65Clock(seed=1, y0=0.0, aging_per_month=0.0, temp_coeff=0.0)
    tau0 = 10.0
    x = np.array([clock.step(tau0) for _ in range(200_000)])   # about 23 days
    for tau in (10, 100, 1e3, 1e4, 1e5):
        m = int(tau / tau0)
        print(f"  tau={tau:>7.0f} s   sim {adev(x, tau0, m):.2e}   "
              f"theory {theory_adev(clock.q1, clock.q2, tau):.2e}")

    FIG_5_1 = [(1, 1e-10), (10, 3.2e-11), (100, 1e-11), (1e3, 3e-12), (1e4, 3e-12), (1e5, 1e-11)]
    print(fit_q(*zip(*FIG_5_1)))   # should give roughly (1e-20, 3e-27)


if __name__ == "__main__":
    self_check()