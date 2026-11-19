from csac_clock import SA65Clock, water_temp

class PerfectClock:
    """A reference clock with zero error: always reads true time, never drifts."""
    def __init__(self, temp_ref=25.0):
        self.x = 0.0
        self.y = 0.0
        self.elapsed = 0.0
        self.temp_clock = temp_ref

    @property
    def frequency_error(self):
        return 0.0

    def step(self, dt, temp_c=None):
        self.elapsed += dt
        if temp_c is not None:
            self.temp_clock = temp_c
        return self.x

    def sync(self):
        pass

    def power_cycle(self):
        pass

    def read(self, true_time):
        return true_time


class AgentClocks:
    def __init__(self, names, seed=0, perfect=(), **clock_kwargs):
        """perfect: names of agents whose clock should be a PerfectClock (no drift, no noise)."""
        self.clocks = {}
        for i, name in enumerate(names):
            if name in perfect:
                self.clocks[name] = PerfectClock()
            else:
                self.clocks[name] = SA65Clock(seed=seed + i, **clock_kwargs)


    def sync(self):
        for clock in self.clocks.values():
            clock.sync()

    def read(self, name, true_time):
        return self.clocks[name].read(true_time)

    def depth(self, name):
        return -self.clocks[name].z

    def step(self, dt, state):
        for name, clock in self.clocks.items():
            depth = -(state[name]["LocationSensor"][2])
            temp = water_temp(depth)
            clock.step(dt, temp)

    def advance(self, seconds, temp, chunk=60.0):
        n_chunks = int(seconds // chunk)
        leftover = seconds - n_chunks * chunk
        for clock in self.clocks.values():
            for _ in range(n_chunks):
                clock.step(chunk, temp)
            if leftover > 0:
                clock.step(leftover, temp)

            