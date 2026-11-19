"""Drive auv0 in a lawnmower (boustrophedon) survey while it pings a stationary auv1.

auv0 uses the HoveringAUV PD position controller (control_scheme 1, action =
[x, y, z, roll, pitch, yaw], angles in degrees). Instead of jumping straight to each
waypoint, a setpoint "carrot" slides along the path at --speed m/s, so the vehicle
tracks the lines smoothly. The one-way travel time ranging is the same as owtt_sim.py.
"""
import argparse

import numpy as np
import holoocean

from csac_clock import AGING_MODELS, SOUND_SPEED
from agent_clocks import AgentClocks

TICKS_PER_SEC = 1000
SEND_EVERY_TICKS = 2 * TICKS_PER_SEC


def lawnmower_waypoints(origin, lane_length, lane_spacing, n_lanes, depth):
    """Corners of a lawnmower path. Lanes run along +x and step over along +y."""
    x0, y0 = origin
    pts = []
    for i in range(n_lanes):
        y = y0 + i * lane_spacing
        xs = (x0, x0 + lane_length) if i % 2 == 0 else (x0 + lane_length, x0)
        pts.append((xs[0], y, -depth))
        pts.append((xs[1], y, -depth))
    return np.array(pts, dtype=float)


class PathFollower:
    """Gives the setpoint and heading at a given distance along a waypoint path."""

    def __init__(self, waypoints):
        self.wp = waypoints
        seg = np.diff(waypoints, axis=0)
        self.seg_len = np.linalg.norm(seg, axis=1)
        self.seg_dir = seg / self.seg_len[:, None]
        self.cum = np.concatenate([[0.0], np.cumsum(self.seg_len)])
        self.length = self.cum[-1]

    def at(self, s):
        s = float(np.clip(s, 0.0, self.length))
        i = min(np.searchsorted(self.cum, s, side="right") - 1, len(self.seg_len) - 1)
        pos = self.wp[i] + self.seg_dir[i] * (s - self.cum[i])
        yaw = np.degrees(np.arctan2(self.seg_dir[i][1], self.seg_dir[i][0]))
        return pos, yaw


def agent(name, beacon_id, location):
    return {
        "agent_name": name,
        "agent_type": "HoveringAUV",
        "sensors": [
            {"sensor_type": "AcousticBeaconSensor", "location": [0, 0, 0],
             "configuration": {"id": beacon_id}},
            {"sensor_type": "LocationSensor"},
        ],
        "control_scheme": 1,  # PD controller: [x, y, z, roll, pitch, yaw]
        "location": list(location),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lane-length", type=float, default=50.0, help="length of each survey line (m)")
    parser.add_argument("--lane-spacing", type=float, default=10.0, help="distance between lines (m)")
    parser.add_argument("--lanes", type=int, default=4, help="number of survey lines")
    parser.add_argument("--depth", type=float, default=5.0, help="survey depth (m)")
    parser.add_argument("--speed", type=float, default=1.0, help="speed of the setpoint along the path (m/s)")
    parser.add_argument("--beacon", type=float, nargs=3, default=[-20.0, 0.0, -5.0],
                        help="x y z of the stationary auv1")
    parser.add_argument("--seconds", type=float, default=None,
                        help="simulated seconds to run (default: long enough to finish the path)")
    parser.add_argument("--hours", type=float, default=0.0, help="hours since the clocks were synced")
    parser.add_argument("--temp", type=float, default=25.0, help="clock temperature in C during the --hours fast-forward")
    parser.add_argument("--seed", type=int, default=0, help="random seed for clock simulation")
    parser.add_argument("--perfect", nargs="*", default=["auv1"],
                        help="agents with a perfect (zero-error) clock; pass --perfect with no names to make all clocks drift")
    parser.add_argument("--aging", choices=list(AGING_MODELS), default="good",
                        help="clock aging rate distribution: good/poor field units, or the datasheet bound")
    parser.add_argument("--days-powered", type=float, default=None,
                        help="days the clocks were powered before sync (default: fully warmed up)")
    parser.add_argument("--plot", action="store_true", help="plot the planned and driven path at the end")
    args = parser.parse_args()

    waypoints = lawnmower_waypoints((0.0, 0.0), args.lane_length, args.lane_spacing, args.lanes, args.depth)
    path = PathFollower(waypoints)
    beacon = np.array(args.beacon)
    # Give the vehicle some extra time after the carrot stops to settle on the last waypoint
    seconds = args.seconds if args.seconds is not None else path.length / args.speed + 10.0

    scenario = {
        "name": "owtt_lawnmower",
        "world": "SimpleUnderwater",
        "package_name": "Ocean",
        "main_agent": "auv0",
        "ticks_per_sec": TICKS_PER_SEC,
        "agents": [agent("auv0", 0, waypoints[0]), agent("auv1", 1, beacon)],
    }

    agent_clocks = AgentClocks(["auv0", "auv1"], seed=args.seed, perfect=args.perfect,
                               aging_model=args.aging, days_powered=args.days_powered)
    agent_clocks.sync()
    agent_clocks.advance(args.hours * 3600, args.temp)

    dt = 1.0 / TICKS_PER_SEC
    beacon_cmd = np.array([*beacon, 0.0, 0.0, 0.0])
    track = []

    print(f"Lawnmower path: {args.lanes} lanes x {args.lane_length:g} m, spacing {args.lane_spacing:g} m, "
          f"total {path.length:.1f} m, running {seconds:.0f} s")
    print(" send time (s)    auv0 x (m)  auv0 y (m)    true range (m)    OWTT range (m)    clock error (mm)")

    with holoocean.make(scenario_cfg=scenario) as env:
        env.reset()
        for tick in range(int(seconds * TICKS_PER_SEC)):
            true_time = tick * dt

            setpoint, yaw = path.at(args.speed * true_time)
            env.act("auv0", np.array([*setpoint, 0.0, 0.0, yaw]))
            env.act("auv1", beacon_cmd)

            if tick % SEND_EVERY_TICKS == 0:
                env.send_acoustic_message(0, 1, "MSG_RESPU", (true_time, agent_clocks.read("auv0", true_time)))

            state = env.tick()
            agent_clocks.step(dt, state)
            pos = state["auv0"]["LocationSensor"]
            if tick % 100 == 0:
                track.append(pos.copy())

            received = state["auv1"].get("AcousticBeaconSensor")
            if received is None:
                continue

            (send_time, tx_stamp), true_range = received[2], float(received[5])
            rx_stamp = agent_clocks.read("auv1", send_time + true_range / SOUND_SPEED)
            owtt_range = SOUND_SPEED * (rx_stamp - tx_stamp)
            error_mm = (owtt_range - true_range) * 1000
            print(f"  {send_time:>13.2f}   {pos[0]:>10.2f}  {pos[1]:>10.2f}   {true_range:>14.4f}"
                  f"   {owtt_range:>14.4f}   {error_mm:>10.3f}")

    if args.plot:
        import matplotlib.pyplot as plt
        track = np.array(track)
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.plot(waypoints[:, 0], waypoints[:, 1], "--", color="gray", label="planned path")
        ax.plot(track[:, 0], track[:, 1], label="auv0 driven")
        ax.plot(*beacon[:2], "^", markersize=10, label="auv1 (stationary)")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_aspect("equal")
        ax.legend()
        ax.set_title("Lawnmower survey")
        plt.show()


if __name__ == "__main__":
    main()
