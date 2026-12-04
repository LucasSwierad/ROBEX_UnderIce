"""Torpedo AUV lawnmower survey with OWTT ranging and onboard CSAC clocks.

The vehicle (auv0) is a TorpedoAUV driven by HoloOcean's Fossen dynamics.
- moves forward and steers with its fins
- needs room to turn at the end of each lane and drifts off the line

Control has three layers:
  1. Path planning (survey_path): a basic lawnmower - straight lanes flown in order, joined by
     semicircular U-turns of radius lane_spacing/2 (keep --lane-spacing >= ~50 m; the torpedo
     turns no tighter than ~22 m radius). Depth can change from lane to lane (--depth-step) or
     undulate along the path (--depth-wave).
  2. Guidance (PathFollower): 3-D line-of-sight (LOS) path following. It measures how far the
     vehicle is off the path sideways (y_e) and vertically (z_e) and commands
        heading = path direction - atan(y_e / --lookahead)
        pitch   = path slope     + atan(z_e / --v-lookahead)
     so it follows lanes, arcs and depth changes and steers back when it drifts off.
  3. Autopilot (HoloOcean, torpedo.py): holds the commanded heading and propeller rpm by moving
     the fins. The pitch command goes to the torpedo's inner pitch loop (PitchControl); with
     --vertical depth, HoloOcean's own depth autopilot is used instead.

Clocks use Lucas's ClockSensor (HoloOcean fork, branch clock-sensor). The beacon (auv1)
stands in for the GPS-locked deck/ice-camp transducer, so its clock is perfect. It pings
every --ping seconds; the vehicle stamps arrival with its own CSAC, so the range error is
SOUND_SPEED * (vehicle clock error).

Run:  python torpedo_lawnmower.py                       (watch it in the HoloOcean window)
      python torpedo_lawnmower.py --no-viewport --lanes 6 --lane-length 200 --hours 24
Outputs: plots/lawnmower/path.png, plots/lawnmower/errors.png, plots/lawnmower/*.csv
"""
import argparse
import os
import time

import numpy as np
import holoocean
#Fossen's torpedo physics and autopilot --> goal input is depth, heading and rpm, returns acceleration
from holoocean.fossen_dynamics.fossen_interface import FossenInterface 
from holoocean.fossen_dynamics.helper_functions import HF2FDF, ssa

SOUND_SPEED = 1500.0   # m/s, held constant (lab decision)
OUT_DIR = os.path.join("plots", "lawnmower") #results
START_DEPTH = 280.0    # OpenWater's torpedo examples run at ~280 m, default


#BUILD the planned 3-D path with a point every 1 m: a lead in + straight lanes + semicircle U-turns
#lanes test straight lines, u-turns test rotations (semicircles of radius lane_spacing/2)

#each point on the path --> [x, y, depth] about 1m apart
#vectors [1, 0] creates an arrow that is of n length --> ex. origin + 150*along --> start at origin and move 150m in the along direction
#fraction distances between two points --> a + (b - a) x f --< places points along the line
def survey_path(start_xy, origin, lane_length, lane_spacing, n_lanes, heading_deg,
                depth, depth_step=0.0, wave=(0.0, 100.0), step=1.0):
    #
    
    h = np.radians(heading_deg)
    along = np.array([np.cos(h), np.sin(h)])
    left = np.array([-np.sin(h), np.cos(h)])

    pts, lane_flag = [], []

    def line(a, b, za, zb, on_lane):
        n = max(int(np.ceil(np.linalg.norm(b - a) / step)), 1)
        for k in range(n):
            pts.append([*(a + (b - a) * k / n), za + (zb - za) * k / n])
            lane_flag.append(on_lane)

    lane_depth = [depth + j * depth_step for j in range(n_lanes)]
    line(np.asarray(start_xy, float), origin, depth, depth, False)          # lead-in
    n_lead_in = len(pts)
    radius = lane_spacing / 2
    for j in range(n_lanes):
        forward = j % 2 == 0                                   # alternate lane direction
        a = origin + j * lane_spacing * left + (0.0 if forward else lane_length) * along
        b = origin + j * lane_spacing * left + (lane_length if forward else 0.0) * along
        line(a, b, lane_depth[j], lane_depth[j], True)
        if j + 1 == n_lanes:
            pts.append([*b, lane_depth[j]])
            lane_flag.append(True)
            break
        # Semicircle beyond the lane end, to the start of the next lane (depth ramps across it)
        centre = b + radius * left
        out = along if forward else -along                     # direction of travel
        n = max(int(np.ceil(np.pi * radius / step)), 2)
        for k in range(n):
            phi = np.pi * k / n
            xy = centre - np.cos(phi) * radius * left + np.sin(phi) * radius * out
            pts.append([*xy, lane_depth[j] + (lane_depth[j + 1] - lane_depth[j]) * k / n])
            lane_flag.append(False)

    pts = np.array(pts)
    amp, wavelength = wave
    if amp:
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1))])
        s_wave = np.clip(s - s[n_lead_in], 0.0, None)
        pts[:, 2] += amp * np.sin(2 * np.pi * s_wave / wavelength)
    return pts, np.array(lane_flag)


#3-D LOS steering + lead addition so the torpedo turns 20 m early
class PathFollower:
    """Each update:
      1. finds the closest path point, searching only ahead of the last one so the vehicle
         never jumps to a later lane that happens to be nearby;
      2. measures y_e and z_e;
      3. returns the heading (chi_d) and pitch (gamma_d) commands."""

    # v_lookahead = delta_v --> vertical gain (lookahead) --> HOW HARD IT STEERS BACK
    # v_lead (addition, added to horzantal projection of the torpedo on the line) --> HOW EARLY TO TURN BACK
    # search --> related to the point breakdown of the path
    def __init__(self, points, lookahead=25.0, lead=20.0, v_lookahead=10.0, v_lead=3.0, search=60.0):
        #each point along the line is an array of x, y, and depth (N, 3)
        self.p = np.asarray(points, float)

        seg = np.linalg.norm(np.diff(self.p, axis=0), axis=1)
        self.s = np.concatenate([[0.0], np.cumsum(seg)])        # distance along the path

        # STEP 1 - path angles at every path point (slide: pi_p = atan2(y_i+1 - y_i, x_i+1 - x_i)).
        # d = the small step (dx, dy, d_depth) from one path point to the next.
        d = np.gradient(self.p, axis=0)

        # 2D: pi_h: which way the path heads, seen from above (same as the slide)
        self.tangent = np.arctan2(d[:, 1], d[:, 0])

        # 3D: pi_v: how steeply the path climbs, seen from the side = atan2(rise, horizontal run).
        # rise = -d_depth (depth is + down, so climbing makes depth smaller); + = climbing
        self.elevation = np.arctan2(-d[:, 2], np.hypot(d[:, 0], d[:, 1]))

        # set this for every calculation
        self.length = self.s[-1] #distance traveled along the line per dot --> used to see if finished this path
        self.lookahead, self.lead = lookahead, lead              # Delta_h, lead
        self.v_lookahead, self.v_lead = v_lookahead, v_lead      # Delta_v, lead
        self.search = search
        self.i = 0
        self.done = False

    def ahead(self, dist):
        """Index of the path point `dist` metres beyond the current one."""
        return min(np.searchsorted(self.s, self.s[self.i] + dist), len(self.p) - 1)

    def update(self, pos):
        """pos = (x, y, depth). Returns (heading_deg, pitch_rad, y_e, z_e, path index)."""
        # STEP 2 - closest path point = the foot of the perpendicular in the slide (the little
        # square). 
        # Measuring from there makes the along-track error x_e = 0 so don't need to use the x-offset
        # Both the horizontal and the vertical law use this ONE shared point
        # combines them into a single 3-D path follower.

        hi = np.searchsorted(self.s, self.s[self.i] + self.search)
        window = self.p[self.i:hi + 1]                          # only look ahead, never back
        self.i += int(np.argmin(np.linalg.norm(window - pos, axis=1)))
        #get the path's current 2D and 3D heading
        ph, pv = self.tangent[self.i], self.elevation[self.i]   # pi_h, pi_v at that point

        # STEP 3 - how far off the path is the sub?
        r = pos - self.p[self.i]          # arrow from nearest path dot to the sub --> r[x-offset, y-offset, depth-offset]

        # sideways error y_e (+ = left of path). sin/cos pick "sideways" for the path's direction.
        cross = -np.sin(ph) * r[0] + np.cos(ph) * r[1]

        # along-track error x_e (slide's x_e^p): how far AHEAD of the dot the sub is, seen from above
        x_e = np.cos(ph) * r[0] + np.sin(ph) * r[1]

        # vertical error z_e (+ = below path), side view: ahead x_e and deeper r[2], path tilted pv.
        # On a flat path (pv = 0) this is just depth - path depth.
        vert = np.sin(pv) * x_e + np.cos(pv) * r[2]

        if self.length - self.s[self.i] < 2.0:   # within 2 m of the end -> finished
            self.done = True

        # STEP 4 - horizontal LOS law (the slide's lookahead formula):
        #   chi_d = pi_h - atan(K_p * y_e) = pi_h - atan(y_e / Delta_h)
        #   pi_h term:  "go the way the path goes"
        #   atan term:  angle of the right triangle with sides y_e (how far off) and Delta_h
        #               (how far ahead we aim): "angle back toward the line"
        #   Our addition: pi_h is taken `lead` m ahead so turns start early (vehicle lag).
        heading = np.degrees(self.tangent[self.ahead(self.lead)] - np.arctan2(cross, self.lookahead))
        heading = (heading + 180.0) % 360.0 - 180.0             # autopilot needs -180..180

        # STEP 5 - vertical LOS law: the same triangle stood on its side.
        #   gamma_d = pi_v + atan(z_e / Delta_v)
        #   pi_v term:  "climb/dive as steeply as the path does"
        #   atan term:  "angle back toward the path"; + because below the path (z_e > 0) means
        #               nose UP. Delta_v (10 m) is shorter than Delta_h (25 m) because the
        #               torpedo pitches much faster than it turns.
        #   Our addition: pi_v is taken `v_lead` m ahead.
        pitch = self.elevation[self.ahead(self.v_lead)] + np.arctan2(vert, self.v_lookahead)

        # chi_d goes to the heading autopilot (rudder fins), gamma_d to PitchControl (stern planes)
        return heading, pitch, cross, vert, self.i


class PitchControl:
    """Sends the 3-D LOS pitch command gamma_d straight to the torpedo's inner pitch loop.

    HoloOcean's depthHeadingAutopilot (fossen_dynamics/torpedo.py) only accepts a depth: an outer
    PI loop turns the depth error into a pitch command and an inner PID turns the pitch error into
    stern-plane torque. Here the outer loop is switched off (surge_threshold = inf makes the
    autopilot skip its depth block but still apply self.torque_s to the stern planes), and the
    same inner PID, with the torpedo's own gains, is run on our pitch command:
        torque_s = Kp_theta*(theta_d - theta) - Kd_theta*q + Ki_theta*integral(theta_d - theta) - K_w*w
    Angles in Fossen's frame (NED): theta + = nose up. Nothing in the installed package changes."""

    def __init__(self, vehicle):
        self.v = vehicle
        vehicle.surge_threshold = np.inf
        self.theta_int = 0.0

    def update(self, eta, nu, theta_d, dt):
        # STEP 7 - guidance angle -> fins. gamma_d is where the vehicle should MOVE; the fins
        # control where the nose POINTS (pitch theta). gamma = theta - alpha (angle of attack);
        # alpha is small for this torpedo, so we use theta_d = gamma_d.
        v = self.v
        if nu[0] < 0.6:                       # same as the autopilot: fins do nothing until moving
            return
        theta_d = float(np.clip(theta_d, -v.theta_max, v.theta_max))   # fins limit pitch to +-15 deg
        e = ssa(theta_d - eta[4])             # pitch error; eta[4] = pitch theta (+ = nose up)
        # torpedo's own inner pitch PID: push toward theta_d, damp the pitch rate q = nu[4],
        # integral removes any steady offset
        v.torque_s = v.Kp_theta * e - v.Kd_theta * nu[4] + v.Ki_theta * self.theta_int - v.K_w * nu[2]
        self.theta_int += dt * e


#BUILD THE OPEN WATER WORLD --> torpedo at 280 m depth and fixed transducer w/ a perfect clock
def build_scenario(args, start_xy, start_heading, beacon):
    vehicle = {
        "agent_name": "auv0",
        "agent_type": "TorpedoAUV",
        "sensors": [
            {"sensor_type": "DynamicsSensor", "configuration": {"UseCOM": True, "UseRPY": False}},
            {"sensor_type": "DynamicsSensor", "sensor_name": "DynamicsSensorRPY",
             "configuration": {"UseCOM": True, "UseRPY": True}},
            {"sensor_type": "AcousticBeaconSensor", "configuration": {"id": 0}},
            {"sensor_type": "ClockSensor",
             "configuration": {"seed": args.seed, "profile": args.profile,
                               "aging_model": args.aging, "days_powered": args.days_powered}},
        ],
        "control_scheme": 1,          # custom dynamics: the action is an acceleration from Fossen
        "location": [start_xy[0], start_xy[1], -args.depth],
        "rotation": [0.0, 0.0, start_heading],
        "fossen_model": "torpedo",
        "control_mode": "depthHeadingAutopilot",
    }
    station = {
        "agent_name": "auv1",
        "agent_type": "HoveringAUV",
        "sensors": [
            {"sensor_type": "AcousticBeaconSensor", "configuration": {"id": 1}},
            {"sensor_type": "ClockSensor", "configuration": {"perfect": True}},   # GPS-locked
        ],
        "control_scheme": 1,          # PD position hold: [x, y, z, roll, pitch, yaw]
        "location": list(beacon),
    }
    return {
        "name": "torpedo_lawnmower",
        "world": "OpenWater",
        "package_name": "Ocean",
        "main_agent": "auv0",
        "ticks_per_sec": args.tps,
        "agents": [vehicle, station],
    }


# MAIN LOOP
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("survey")
    g.add_argument("--lanes", type=int, default=4, help="number of survey lanes")
    g.add_argument("--lane-length", type=float, default=150.0, help="lane length (m)")
    g.add_argument("--lane-spacing", type=float, default=50.0,
                   help="distance between lanes (m); U-turn radius is half this, so keep it >= ~50 m")
    g.add_argument("--survey-heading", type=float, default=0.0, help="direction of the lanes (deg)")
    g.add_argument("--depth", type=float, default=START_DEPTH, help="survey depth (m, positive down)")
    g.add_argument("--rpm", type=float, default=1525, help="propeller rpm (1525 is max, ~2.5 m/s)")
    # Defaults tuned offline with HoloOcean's own torpedo dynamics + autopilot (3 x 100 m lanes,
    # 50 and 80 m spacing): lead 20 / lookahead 25 kept lanes within ~1-2 m and turns ~2.5 m.
    g.add_argument("--lookahead", type=float, default=25.0,
                   help="LOS lookahead (m): how hard to steer back onto the path; longer = gentler")
    g.add_argument("--lead", type=float, default=20.0,
                   help="start turns this far early (m) to make up for the autopilot's steering lag")
    g.add_argument("--lead-in", type=float, default=40.0,
                   help="start this far before the first lane so the vehicle is up to speed (m)")
    g = p.add_argument_group("3-D path (depth changes)")
    g.add_argument("--depth-step", type=float, default=0.0,
                   help="each lane is this much deeper than the last (m, negative = shallower); "
                        "the change happens over the U-turn")
    g.add_argument("--depth-wave", type=float, nargs=2, default=[0.0, 100.0], metavar=("AMP", "WAVELENGTH"),
                   help="add AMP*sin(2*pi*s/WAVELENGTH) m of depth along the path, e.g. 3 100")
    g.add_argument("--vertical", choices=["los", "depth"], default="los",
                   help="los: 3-D LOS pitch command to the inner pitch loop (default); "
                        "depth: send the path depth --v-lead m ahead to HoloOcean's depth autopilot")
    g.add_argument("--v-lookahead", type=float, default=10.0,
                   help="vertical LOS lookahead (m): how hard to pitch back onto the path")
    g.add_argument("--v-lead", type=float, default=3.0,
                   help="take the path slope (or, with --vertical depth, the target depth) this far ahead (m)")
    g = p.add_argument_group("ranging and clocks")
    g.add_argument("--beacon", type=float, nargs=3, default=None,
                   help="x y z of the stationary deck/ice-camp transducer (default: 10 m deep, beside the survey)")
    g.add_argument("--ping", type=float, default=2.0, help="seconds between pings")
    g.add_argument("--hours", type=float, default=0.0,
                   help="start the survey this many hours after the vehicle clock was synced")
    g.add_argument("--ff-temp", type=float, default=None,
                   help="water temperature during the --hours fast-forward (C, default: clock reference)")
    g.add_argument("--seed", type=int, default=0, help="vehicle clock random seed")
    g.add_argument("--profile", choices=["typical", "worst"], default="typical", help="clock noise profile")
    g.add_argument("--aging", choices=["good", "poor", "datasheet"], default="good", help="clock aging model")
    g.add_argument("--days-powered", type=float, default=None,
                   help="days the CSAC was powered before sync (adds warm-up drift)")
    g = p.add_argument_group("simulation")
    g.add_argument("--tps", type=int, default=50, help="ticks per second")
    g.add_argument("--max-seconds", type=float, default=None, help="stop after this much simulated time")
    g.add_argument("--no-viewport", action="store_true", help="run without the HoloOcean window (faster)")
    args = p.parse_args()

    # Path: lanes start at the origin; a straight lead-in lets the vehicle reach speed first
    origin = np.array([0.0, 20.0])
    h = np.radians(args.survey_heading)
    start_xy = origin - args.lead_in * np.array([np.cos(h), np.sin(h)])
    path, on_lane = survey_path(start_xy, origin, args.lane_length, args.lane_spacing,
                                args.lanes, args.survey_heading,
                                args.depth, args.depth_step, args.depth_wave)
    beacon = args.beacon or [origin[0] - 20.0, origin[1] - 20.0, -10.0]

    guidance = PathFollower(path, args.lookahead, args.lead, args.v_lookahead, args.v_lead)
    max_seconds = args.max_seconds or 1.5 * guidance.length / 2.0 + 60.0   # generous upper bound
    os.makedirs(OUT_DIR, exist_ok=True)

    scenario = build_scenario(args, start_xy, args.survey_heading, beacon)
    fossen = FossenInterface(["auv0"], scenario)
    pitch_ctrl = PitchControl(fossen.vehicles["auv0"]) if args.vertical == "los" else None
    steepest = np.degrees(np.abs(guidance.elevation).max())
    dt = 1.0 / args.tps
    station_cmd = np.array([*beacon, 0.0, 0.0, 0.0])

    track, pings = [], []
    print(f"Survey: {args.lanes} lanes x {args.lane_length:g} m, spacing {args.lane_spacing:g} m, "
          f"depth {path[:, 2].min():g}-{path[:, 2].max():g} m (steepest {steepest:.1f} deg, "
          f"vertical control: {args.vertical}), path {guidance.length:.0f} m")
    print(f"Expect ~{guidance.length / 2.5:.0f} s of simulated time; the sim runs slower than real time. "
          f"Progress prints every 10 simulated seconds.", flush=True)
    t_wall = time.time()
    with holoocean.make(scenario_cfg=scenario, show_viewport=not args.no_viewport) as env:
        clock = env.agents["auv0"].sensors["ClockSensor"]
        if args.hours > 0:
            clock.fast_forward(args.hours * 3600, args.ff_temp)
        for pt in path[::10]:            # planned path drawn in the 3-D view
            env.draw_point([pt[0], pt[1], -pt[2]], color=[255, 0, 255], thickness=8, lifetime=0)

        state = env.tick()
        ping_every = int(round(args.ping * args.tps))
        tick = 0
        while not guidance.done and state["t"] < max_seconds:
            dyn = state["auv0"]["DynamicsSensorRPY"]
            pos, yaw = dyn[6:9], dyn[17]
            eta, nu = HF2FDF(state["auv0"]["DynamicsSensor"])      # Fossen frame: pitch eta[4], + = nose up

            # COMBINING THE TWO LAWS, every tick:
            #   one closest path point -> y_e and z_e -> chi_d (heading) and gamma_d (pitch)
            # pos[2] is HoloOcean z (+ up), so depth = -pos[2]
            heading_cmd, pitch_cmd, cross, vert, idx = guidance.update(np.array([pos[0], pos[1], -pos[2]]))
            if pitch_ctrl:
                # chi_d -> HoloOcean heading autopilot -> rudder fins (left/right).
                # depth=None: the built-in depth autopilot is off; pitch comes from gamma_d instead
                fossen.set_goal("auv0", None, heading_cmd, args.rpm)
                # gamma_d -> pitch PID -> stern planes (nose up/down)
                pitch_ctrl.update(eta, nu, pitch_cmd, dt)
            else:
                # --vertical depth: skip gamma_d; give HoloOcean's depth autopilot the path depth ahead
                fossen.set_goal("auv0", path[guidance.ahead(args.v_lead), 2], heading_cmd, args.rpm)

            # Fossen's 6-DOF torpedo physics turns all fin + propeller commands into accelerations
            env.act("auv0", fossen.update("auv0", state))
            env.act("auv1", station_cmd)
            if tick % ping_every == 0:
                # Deck clock is perfect, so its stamp is true time
                env.send_acoustic_message(1, 0, "MSG_RESPU", (state["t"], state["auv1"]["ClockSensor"][0]))
            state = env.tick()
            tick += 1

            if tick % (10 * args.tps) == 0:     # progress line every 10 simulated seconds
                done_pct = 100 * guidance.s[guidance.i] / guidance.length
                print(f"  t={state['t']:6.0f} s sim ({time.time() - t_wall:5.0f} s real)  "
                      f"x={pos[0]:7.1f} y={pos[1]:7.1f} depth={-pos[2]:6.1f} m  "
                      f"off-path {cross:+5.1f} m side, {vert:+5.1f} m below  {done_pct:3.0f}% done", flush=True)

            if tick % args.tps == 0:
                clk = state["auv0"]["ClockSensor"]
                track.append([state["t"], *pos, yaw, heading_cmd, cross, float(on_lane[idx]),
                              np.linalg.norm(dyn[3:6]), clk[1], clk[3],
                              path[idx, 2], vert, np.degrees(pitch_cmd), np.degrees(eta[4]), guidance.s[idx]])

            received = state["auv0"].get("AcousticBeaconSensor")
            if received is not None:
                (send_time, tx_stamp), true_range = received[2], float(received[5])
                # Arrival tick is too coarse (1500 m/s / tps), so arrival time comes from the true range
                rx_stamp = clock.read(send_time + true_range / SOUND_SPEED)
                owtt = SOUND_SPEED * (rx_stamp - tx_stamp)
                pings.append([send_time, true_range, owtt, (owtt - true_range) * 1000])

    track, pings = np.array(track), np.array(pings)
    sim_t = track[-1, 0] if len(track) else 0.0
    print(f"Finished: {'all lanes' if guidance.done else 'time limit'} after {sim_t:.0f} s simulated, "
          f"{time.time() - t_wall:.0f} s wall")
    save_results(args, path, beacon, track, pings)


def save_results(args, path, beacon, track, pings):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    np.savetxt(os.path.join(OUT_DIR, "track.csv"), track, delimiter=",", comments="",
               header="t_s,x_m,y_m,z_m,yaw_deg,heading_cmd_deg,cross_track_m,on_lane,speed_mps,"
                      "clock_error_s,clock_temp_c,path_depth_m,vertical_track_m,pitch_cmd_deg,pitch_deg,"
                      "path_s_m")
    if len(pings):
        np.savetxt(os.path.join(OUT_DIR, "pings.csv"), pings, delimiter=",", comments="",
                   header="send_time_s,true_range_m,owtt_range_m,range_error_mm")

    on_lane = track[:, 7] == 1
    xt = np.abs(track[on_lane, 6])
    if len(xt):
        print(f"Cross-track error on lanes: mean {xt.mean():.2f} m, 95% {np.percentile(xt, 95):.2f} m, "
              f"max {xt.max():.2f} m")
        print(f"On lanes: mean speed {track[on_lane, 8].mean():.2f} m/s")
    print(f"Widest miss in turns: {np.abs(track[~on_lane, 6]).max():.2f} m")
    vt = np.abs(track[track[:, 0] > 30, 12])          # skip the first 30 s while it gets up to speed
    if len(vt):
        print(f"Vertical-track (depth) error after 30 s: mean {vt.mean():.2f} m, "
              f"95% {np.percentile(vt, 95):.2f} m, max {vt.max():.2f} m")
    if len(pings):
        print(f"{len(pings)} pings, range error {pings[0, 3]:+.3f} mm at start, {pings[-1, 3]:+.3f} mm at end")

    fig, (ax, axd) = plt.subplots(2, 1, figsize=(8, 10), gridspec_kw={"height_ratios": [3, 1]})
    ax.plot(path[:, 0], path[:, 1], "--", color="gray", label="Planned path")
    ax.plot(track[:, 1], track[:, 2], lw=2, label="Driven path (TorpedoAUV)")
    ax.plot(beacon[0], beacon[1], "k^", ms=10, label="Deck/ice-camp transducer")
    ax.set(xlabel="x (m)", ylabel="y (m)", title="Lawnmower survey: top view")
    ax.set_aspect("equal")
    ax.legend()
    s_path = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    axd.plot(s_path, path[:, 2], "--", color="gray", label="Planned depth")
    axd.plot(track[:, 15], -track[:, 3], lw=2, label="Driven depth")
    axd.set(xlabel="Distance along path (m)", ylabel="Depth (m)", title="Side view (depth along the path)")
    axd.invert_yaxis()
    axd.legend()
    for a in (ax, axd):
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "path.png"), dpi=150)

    fig, axs = plt.subplots(4, 1, figsize=(9, 11), sharex=True)
    axs[0].plot(track[:, 0], track[:, 6], lw=1.5)
    axs[0].fill_between(track[:, 0], *axs[0].get_ylim(), where=~on_lane, color="gray", alpha=0.15,
                        label="Turning / lead-in")
    axs[0].set(ylabel="Cross-track error (m)", title="Path following and ranging")
    axs[0].legend(loc="upper right")
    axs[1].plot(track[:, 0], track[:, 12], lw=1.5)
    axs[1].set(ylabel="Vertical-track error (m)\n(+ = below path)")
    axs[2].plot(track[:, 0], track[:, 11], "--", color="gray", lw=1, label="Planned")
    axs[2].plot(track[:, 0], -track[:, 3], label="Driven")
    axs[2].set(ylabel="Depth (m)")
    axs[2].invert_yaxis()
    axs[2].legend()
    if len(pings):
        axs[3].plot(pings[:, 0], pings[:, 3], ".", ms=4, label="OWTT range error")
    axs[3].plot(track[:, 0], track[:, 9] * SOUND_SPEED * 1000, lw=1, label="1500 m/s x clock error")
    axs[3].set(xlabel="Simulated time (s)", ylabel="Range error (mm)")
    axs[3].legend()
    for a in axs:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "errors.png"), dpi=150)
    print(f"Saved {OUT_DIR}/path.png, errors.png, track.csv, pings.csv")


if __name__ == "__main__":
    main()
