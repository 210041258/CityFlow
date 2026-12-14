# TRAFI - Traffic Flow Simulator (17x17-grid-ready, RL-ready)
import json
import argparse
import os
import sys
from collections import defaultdict
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt


# =========================================================================
# Road-name parsing (handles both 'road_5' and 'road_3_4_1' formats)
# =========================================================================
def parse_road(road_name):
    """
    Returns:
        ('grid', x, y, direction)  for 'road_X_Y_D'  (D in {0,1,2,3})
        ('simple', n)              for 'road_N'
        None                       otherwise
    Directions: 0=E, 1=N, 2=W, 3=S
    """
    if not road_name or '_' not in road_name:
        return None
    parts = road_name.split('_')
    if parts[0] != 'road':
        return None
    try:
        if len(parts) == 2:
            return ('simple', int(parts[1]))
        if len(parts) == 4:
            return ('grid', int(parts[1]), int(parts[2]), int(parts[3]))
    except ValueError:
        return None
    return None


def road_direction(road_name):
    """Return direction in {0,1,2,3} or None."""
    p = parse_road(road_name)
    if not p:
        return None
    if p[0] == 'grid':
        return p[3]
    # simple: even -> EW (0), odd -> NS (1)
    return 0 if p[1] % 2 == 0 else 1


def road_destination_key(road_name):
    """Return intersection key that this road *ends* at, or None."""
    p = parse_road(road_name)
    if not p:
        return None
    if p[0] == 'grid':
        _, x, y, d = p
        dx = {0: 1, 1: 0, 2: -1, 3: 0}[d]
        dy = {0: 0, 1: 1, 2: 0, 3: -1}[d]
        return f"int_{x + dx}_{y + dy}"
    # simple: group pairs
    return f"int_{p[1] // 2}"


def road_origin_key(road_name):
    p = parse_road(road_name)
    if not p:
        return None
    if p[0] == 'grid':
        return f"int_{p[1]}_{p[2]}"
    return f"int_{p[1] // 2}"


# =========================================================================
# Car-Following Models
# =========================================================================
def IDM_acceleration(vehicle, gap, leader_speed):
    v = vehicle["speed"]
    v0 = max(vehicle["max_speed"], 0.1)
    s0 = vehicle.get("minGap", 2.0)
    T = vehicle.get("headwayTime", 1.5)
    a = vehicle["acceleration"]
    b = max(abs(vehicle["deceleration"]), 0.1)

    delta_v = v - leader_speed
    s_star = s0 + max(0.0, v * T + (v * delta_v) / (2.0 * np.sqrt(a * b)))

    if gap is not None and gap > 0 and np.isfinite(gap):
        acc = a * (1.0 - (v / v0) ** 4 - (s_star / gap) ** 2)
    else:
        acc = a * (1.0 - (v / v0) ** 4)
    return float(max(min(acc, a), -b))


def Gipps_acceleration(vehicle, gap, leader_speed):
    v = vehicle["speed"]
    v0 = max(vehicle["max_speed"], 0.1)
    a = vehicle["acceleration"]
    b = max(abs(vehicle["deceleration"]), 0.1)
    rt = 1.0
    term1 = 2.5 * a * rt * (1 - v / v0) * np.sqrt(0.025 + v / v0)

    if gap is None or not np.isfinite(gap) or gap < 0:
        return float(term1)

    leader_dec = 3.0
    disc = (b ** 2 * rt ** 2
            + b * (2.0 * gap - v * rt - leader_speed ** 2 / leader_dec))
    term2 = b * rt + np.sqrt(max(disc, 0.0))
    return float(max(min(term1, term2 - v), -b * 2))


def safe_acceleration(vehicle, leader, gap):
    if leader is None:
        return float(min((vehicle["max_speed"] - vehicle["speed"]) / 2.0,
                         vehicle["acceleration"]))
    safe_dist = vehicle["speed"] + vehicle["length"] * 1.5
    if gap < safe_dist:
        req = (vehicle["speed"] ** 2 - leader["speed"] ** 2) / (2.0 * max(gap, 0.1))
        return float(-min(abs(req), vehicle["deceleration"]))
    return float(vehicle["acceleration"])


# =========================================================================
# Traffic Signal (RL-capable + fixed-cycle fallback)
# =========================================================================
class TrafficSignal:
    """
    Phases:
        0 = EW green  (directions 0 & 2)
        1 = NS green  (directions 1 & 3)

    mode:
        'RL'    – phase is set by apply_action()
        'FIXED' – time-based phase, offset-based green wave
    """
    def __init__(self, min_green=5.0, mode="RL",
                 cycle_time=60.0, green_time=30.0, offset=0.0):
        self.min_green = float(min_green)
        self.mode = mode
        self.cycle_time = float(cycle_time)
        self.green_time = float(green_time)
        self.offset = float(offset % cycle_time) if cycle_time > 0 else 0.0

        self.current_phase = 0
        self.last_switch_time = 0.0
        self.current_time = 0.0
        self.switch_count = 0

    def get_phase(self, direction):
        """direction in {0,1,2,3}. Returns 'green' or 'red'."""
        if direction is None:
            return "green"
        is_ew = direction in (0, 2)

        if self.mode == "RL":
            phase_is_ew = (self.current_phase == 0)
        else:  # FIXED
            t = (self.current_time + self.offset) % self.cycle_time
            phase_is_ew = (t < self.green_time)

        return "green" if (phase_is_ew == is_ew) else "red"

    def update(self, dt):
        self.current_time += dt

    def apply_action(self, action, sim_time):
        """RL interface. Returns True if phase changed."""
        if self.mode != "RL":
            return False
        action = int(action)
        if action not in (0, 1):
            return False
        if sim_time - self.last_switch_time < self.min_green:
            return False
        if action != self.current_phase:
            self.current_phase = action
            self.last_switch_time = sim_time
            self.switch_count += 1
            return True
        return False

    def get_summary(self):
        return {
            "current_phase": self.current_phase,
            "last_switch_time": float(self.last_switch_time),
            "mode": self.mode,
            "min_green": self.min_green,
            "switch_count": self.switch_count,
        }


# =========================================================================
# Road Network container
# =========================================================================
class RoadNetwork:
    def __init__(self, road_length=100.0):
        self.road_length = float(road_length)
        self.roads = defaultdict(list)

    def add_vehicle(self, road_id, vehicle):
        self.roads[road_id].append(vehicle)

    def remove_vehicle(self, road_id, vehicle_id):
        if road_id in self.roads:
            self.roads[road_id] = [v for v in self.roads[road_id]
                                   if v["id"] != vehicle_id]

    def get_vehicles_on_road(self, road_id):
        return sorted(self.roads.get(road_id, []), key=lambda v: v["position"])

    def get_total_vehicles(self):
        return sum(len(vs) for vs in self.roads.values())

    def get_road_density(self, road_id):
        return len(self.roads.get(road_id, [])) / max(self.road_length, 1e-6)


# =========================================================================
# Statistics
# =========================================================================
class TRAFI_Stats:
    def __init__(self):
        self.travel_times = []
        self.average_speeds = []
        self.delays = []
        self.waiting_times = []
        self.fuel_consumption = []
        self.emissions = []
        self.time_series = {
            "speed": [], "density": [], "flow": [],
            "queue_length": [], "total_vehicles": [],
        }
        self.start_time = datetime.now()

    def calculate_fuel_consumption(self, vehicle, dt):
        base = 0.0000556
        speed_f = vehicle["speed"] * 0.0000139
        acc_f = abs(vehicle.get("last_acceleration", 0.0)) * 0.0000278
        fuel = (base + speed_f + acc_f) * dt
        self.fuel_consumption.append(fuel)
        return fuel

    def calculate_emissions(self, vehicle, dt):
        v = vehicle["speed"]
        if v == 0:
            rate = 0.2778
        elif v < 5:
            rate = 1.3889
        elif v < 15:
            rate = 0.8333
        else:
            rate = 0.5556
        emissions = rate * dt
        self.emissions.append(emissions)
        return emissions

    def record_trip(self, vehicle, start_s, end_s, distance):
        tt = max(end_s - start_s, 1e-3)
        self.travel_times.append(tt)
        self.average_speeds.append(distance / tt)
        min_time = distance / max(vehicle["max_speed"], 0.1)
        self.delays.append(max(0.0, tt - min_time))
        self.waiting_times.append(vehicle.get("waiting_time", 0.0))

    def record_time_series(self, step, vehicles, road_network, completed_now):
        running = [v for v in vehicles if v["state"] == "running"]
        if not running:
            self.time_series["speed"].append(0.0)
            self.time_series["total_vehicles"].append(0)
            self.time_series["flow"].append(0.0)
            self.time_series["queue_length"].append(0)
            self.time_series["density"].append(0.0)
            return

        avg_speed = float(np.mean([v["speed"] for v in running]))
        total_v = road_network.get_total_vehicles()
        active_roads = len([r for r in road_network.roads if road_network.roads[r]])

        # Flow: completed trips in this step, converted to veh/h
        flow_per_hour = (completed_now / max(road_network.road_length, 1.0)) * 3600.0 * active_roads
        queue = sum(1 for v in running if v["speed"] < 0.1)
        density = total_v / max(active_roads * road_network.road_length / 1000.0, 1e-6)

        self.time_series["speed"].append(avg_speed)
        self.time_series["total_vehicles"].append(total_v)
        self.time_series["flow"].append(float(flow_per_hour))
        self.time_series["queue_length"].append(int(queue))
        self.time_series["density"].append(float(density))

    def print_summary(self):
        print("\n" + "=" * 70)
        print("TRAFI - TRAFFIC FLOW SIMULATION RESULTS")
        print("=" * 70)
        if not self.travel_times:
            print("⚠️  No trips completed during simulation")
            print("=" * 70)
            return

        print("\n📊 PERFORMANCE")
        print("-" * 40)
        print(f"  Avg travel time : {np.mean(self.travel_times):.2f} s")
        print(f"  Avg speed       : {np.mean(self.average_speeds):.2f} m/s "
              f"({np.mean(self.average_speeds) * 3.6:.1f} km/h)")
        print(f"  Avg delay       : {np.mean(self.delays):.2f} s")
        if self.waiting_times:
            print(f"  Avg waiting     : {np.mean(self.waiting_times):.2f} s")
        print(f"\n📈 THROUGHPUT")
        print("-" * 40)
        print(f"  Trips completed : {len(self.travel_times)}")
        eff = (1 - np.mean(self.delays) / max(np.mean(self.travel_times), 1e-3)) * 100
        print(f"  Efficiency      : {eff:.1f}%")
        if self.fuel_consumption:
            print(f"\n🌱 ENVIRONMENT")
            print("-" * 40)
            print(f"  Total fuel      : {sum(self.fuel_consumption):.3f} L")
            print(f"  Total CO2       : {sum(self.emissions) / 1000:.3f} kg")
        print("=" * 70)


# =========================================================================
# Main Simulator
# =========================================================================
class TRAFI_Simulator:
    def __init__(self, flow_file=None, dt=1.0, total_steps=300,
                 road_length=100.0, car_following_model="IDM",
                 enable_signals=True, signal_mode="RL", min_green=5.0):
        self.dt = float(dt)
        self.total_steps = int(total_steps)
        self.road_length = float(road_length)
        self.car_following_model = car_following_model.upper()
        self.enable_signals = enable_signals
        self.signal_mode = signal_mode
        self.min_green = float(min_green)

        self.vehicles = []
        self.finished_vehicles = []
        self.stats = TRAFI_Stats()
        self.road_network = RoadNetwork(road_length)

        # Load flows (or sample)
        if flow_file and os.path.isfile(flow_file):
            self.flows = self._load_flow_data(flow_file)
        else:
            print(f"⚠️  Flow file '{flow_file}' not found, generating sample data")
            self.flows = self._sample_flows()

        # Auto-derive intersection topology from flow routes
        self.intersections = self._build_intersections()
        print(f"🔗 Auto-detected {len(self.intersections)} intersections "
              f"from {len(self.flows)} flow entries")

        # Build signals
        self.traffic_signals = {}
        if enable_signals:
            self._build_signals()

        # Initialize vehicles
        self._initialize_vehicles()

        print(f"\n🚗 TRAFI Simulator Initialized")
        print(f"   • Vehicles          : {len(self.vehicles)}")
        print(f"   • Time step         : {dt}s × {total_steps} steps = {dt * total_steps:.0f}s")
        print(f"   • Road length       : {road_length} m")
        print(f"   • Car-following     : {self.car_following_model}")
        print(f"   • Signals           : {'ON (' + signal_mode + ')' if enable_signals else 'OFF'}")

    # ---- Flow loading ---------------------------------------------------
    def _load_flow_data(self, path):
        try:
            with open(path) as f:
                data = json.load(f)
            print(f"✅ Loaded {len(data)} flows from {path}")
            return data
        except json.JSONDecodeError as e:
            print(f"❌ Invalid JSON in {path}: {e}")
            return self._sample_flows()

    def _sample_flows(self):
        """Generate a small 5x5 grid sample."""
        flows = []
        vid = 0
        for x in range(5):
            for y in range(5):
                for d in (0, 1):
                    flow = {
                        "vehicle": {
                            "length": 4.5,
                            "maxSpeed": 16.67,
                            "usualPosAcc": 2.0,
                            "usualNegAcc": -4.5,
                        },
                        "route": [f"road_{x}_{y}_{d}"],
                        "startTime": 0,
                        "interval": 4.0,
                    }
                    flows.append(flow)
                    vid += 1
        return flows

    # ---- Topology -------------------------------------------------------
    def _build_intersections(self):
        """int_key -> set of road names whose destination is this intersection."""
        inter = defaultdict(set)
        for flow in self.flows:
            for road in flow.get("route", []):
                key = road_destination_key(road)
                if key:
                    inter[key].add(road)
        return dict(inter)

    def _build_signals(self):
        """Create one signal per intersection, with green-wave offsets."""
        keys = sorted(self.intersections.keys())
        grid_coords = []
        for k in keys:
            parts = k.replace("int_", "").split("_")
            if len(parts) == 2:
                try:
                    grid_coords.append((int(parts[0]), int(parts[1])))
                except ValueError:
                    pass

        cycle = 60.0
        for i, key in enumerate(keys):
            # Green-wave offset based on (x+y) parity when grid coords available
            offset = 0.0
            if len(parts) == 2:
                parts = key.replace("int_", "").split("_")
                try:
                    x, y = int(parts[0]), int(parts[1])
                    offset = ((x + y) % 2) * (cycle / 2.0)
                except (ValueError, IndexError):
                    offset = 0.0
            self.traffic_signals[key] = TrafficSignal(
                min_green=self.min_green,
                mode=self.signal_mode,
                cycle_time=cycle,
                green_time=cycle / 2.0,
                offset=offset,
            )

    # ---- Vehicle initialization -----------------------------------------
    def _initialize_vehicles(self):
        """Create vehicles with proper staggering; respect start_time."""
        road_occupancy = defaultdict(float)  # road -> next free position

        vid = 0
        for flow_idx, flow in enumerate(self.flows):
            tmpl = flow["vehicle"]
            route = flow.get("route", [])
            if not route:
                continue

            start_t = flow.get("startTime", 0)
            interval = flow.get("interval", 4.0)

            # One vehicle per flow entry (the flow file represents a vehicle template)
            road = route[0]
            v_len = tmpl["length"]
            min_gap = tmpl.get("minGap", 2.5)
            slot = road_occupancy[road]
            if slot > self.road_length - v_len:
                slot = 0.0
            pos = slot
            road_occupancy[road] = slot + v_len + min_gap

            vehicle = {
                "id": vid,
                "flow_id": flow_idx,
                "route": list(route),
                "current_road": road,
                "road_idx": 0,
                "position": pos,
                "speed": 0.0,  # will accelerate via IDM
                "max_speed": tmpl["maxSpeed"],
                "acceleration": tmpl["usualPosAcc"],
                "deceleration": abs(tmpl["usualNegAcc"]),
                "length": v_len,
                "minGap": min_gap,
                "headwayTime": tmpl.get("headwayTime", 1.5),
                "start_time": float(start_t),
                "actual_start_time": None,
                "state": "waiting" if start_t > 0 else "running",
                "waiting_time": 0.0,
                "total_distance": 0.0,
                "last_acceleration": 0.0,
                "trajectory": [],
                "completed_step": None,
            }
            if vehicle["state"] == "running":
                vehicle["actual_start_time"] = 0.0
                vehicle["speed"] = 0.1
                self.road_network.add_vehicle(road, vehicle)
            self.vehicles.append(vehicle)
            vid += 1

    # ---- Leader finding -------------------------------------------------
    def _find_leader(self, vehicle):
        road_vehicles = self.road_network.get_vehicles_on_road(vehicle["current_road"])
        if len(road_vehicles) < 2:
            return None, None
        min_gap = float("inf")
        leader = None
        for v in road_vehicles:
            if v["id"] != vehicle["id"] and v["position"] > vehicle["position"]:
                gap = v["position"] - vehicle["position"] - v["length"]
                if gap < min_gap:
                    min_gap = gap
                    leader = v
        return leader, (min_gap if np.isfinite(min_gap) else None)

    # ---- Acceleration selection ----------------------------------------
    def _calculate_acceleration(self, vehicle, leader, gap):
        leader_speed = leader["speed"] if leader else vehicle["max_speed"]
        if self.car_following_model == "IDM":
            acc = IDM_acceleration(vehicle, gap, leader_speed)
        elif self.car_following_model == "GIPPS":
            acc = Gipps_acceleration(vehicle, gap, leader_speed)
        else:
            acc = safe_acceleration(vehicle, leader, gap)
        vehicle["last_acceleration"] = acc
        return acc

    # ---- Per-vehicle update --------------------------------------------
    def _update_vehicle(self, vehicle, step, sim_time):
        # Waiting → running transition (compare *sim_time*, not step)
        if vehicle["state"] == "waiting":
            if sim_time >= vehicle["start_time"]:
                vehicle["state"] = "running"
                vehicle["actual_start_time"] = sim_time
                vehicle["speed"] = 0.1
                self.road_network.add_vehicle(vehicle["current_road"], vehicle)
            else:
                return
        if vehicle["state"] != "running":
            return

        # Direction + destination for signal
        direction = road_direction(vehicle["current_road"])
        dest_key = road_destination_key(vehicle["current_road"])

        signal_state = "green"
        if self.enable_signals and dest_key in self.traffic_signals:
            dist_to_end = self.road_length - vehicle["position"]
            brake = max(abs(vehicle["deceleration"]), 0.1)
            stopping_dist = vehicle["speed"] ** 2 / (2 * brake) + 10.0
            if dist_to_end < max(30.0, stopping_dist):
                signal_state = self.traffic_signals[dest_key].get_phase(direction)

        # Signal-aware driving
        dist_to_end = self.road_length - vehicle["position"]
        if signal_state == "red" and dist_to_end < 25.0:
            vehicle["waiting_time"] += self.dt
            acc = IDM_acceleration(vehicle, max(dist_to_end, 0.1), 0.0)
            vehicle["last_acceleration"] = acc
            vehicle["speed"] = max(0.0, vehicle["speed"] + acc * self.dt)
        else:
            leader, gap = self._find_leader(vehicle)
            acc = self._calculate_acceleration(vehicle, leader, gap)
            vehicle["speed"] = max(
                0.0, min(vehicle["speed"] + acc * self.dt, vehicle["max_speed"])
            )
            if vehicle["speed"] > 0.1:
                vehicle["waiting_time"] = max(0.0, vehicle["waiting_time"] - 0.5)

        # Position update
        delta = vehicle["speed"] * self.dt
        vehicle["position"] += delta
        vehicle["total_distance"] += delta

        # Emissions
        self.stats.calculate_fuel_consumption(vehicle, self.dt)
        self.stats.calculate_emissions(vehicle, self.dt)

        # Trajectory (now includes road_idx)
        vehicle["trajectory"].append({
            "time": float(sim_time),
            "road": vehicle["current_road"],
            "road_idx": vehicle["road_idx"],
            "position": float(vehicle["position"]),
            "speed": float(vehicle["speed"]),
            "acceleration": float(vehicle.get("last_acceleration", 0.0)),
        })

        # Road transition (loop to handle overshoot across multiple short roads)
        transitions = 0
        while (vehicle["position"] >= self.road_length
               and vehicle["state"] == "running"
               and transitions < 8):
            transitions += 1
            self.road_network.remove_vehicle(vehicle["current_road"], vehicle["id"])
            if vehicle["road_idx"] < len(vehicle["route"]) - 1:
                vehicle["position"] -= self.road_length
                vehicle["road_idx"] += 1
                vehicle["current_road"] = vehicle["route"][vehicle["road_idx"]]
                self.road_network.add_vehicle(vehicle["current_road"], vehicle)
            else:
                vehicle["state"] = "finished"
                vehicle["completed_step"] = step
                start_s = vehicle["actual_start_time"] if vehicle["actual_start_time"] is not None else sim_time
                self.stats.record_trip(
                    vehicle,
                    start_s,
                    sim_time,
                    len(vehicle["route"]) * self.road_length,
                )
                self.finished_vehicles.append(vehicle)

    # ---- One full step --------------------------------------------------
    def run_simulation_step(self, step, actions=None):
        sim_time = step * self.dt

        # Signals
        if self.enable_signals:
            for sig in self.traffic_signals.values():
                sig.update(self.dt)
            # Optional RL actions
            if actions is not None:
                for iid, act in actions.items():
                    if iid in self.traffic_signals:
                        self.traffic_signals[iid].apply_action(act, sim_time)

        # Vehicles
        running_before = [v for v in self.vehicles if v["state"] == "running"]
        for vehicle in self.vehicles:
            if vehicle["state"] != "finished":
                self._update_vehicle(vehicle, step, sim_time)

        # Completed this step
        completed_now = sum(1 for v in self.finished_vehicles
                            if v.get("completed_step") == step)

        # Stats
        self.stats.record_time_series(step, self.vehicles,
                                      self.road_network, completed_now)

        # Prune finished from the active list (keep in finished_vehicles)
        if completed_now > 0:
            self.vehicles = [v for v in self.vehicles if v["state"] != "finished"]

        # Progress
        if step % 50 == 0:
            running = [v for v in self.vehicles if v["state"] == "running"]
            avg = float(np.mean([v["speed"] for v in running])) if running else 0.0
            print(f"  step {step:4d} | t={sim_time:6.1f}s | "
                  f"active={len(running):4d} | avgV={avg:5.2f} m/s | "
                  f"done={len(self.finished_vehicles)}")

    def run(self, actions_fn=None):
        """Run full simulation. `actions_fn(step) -> dict[iid, 0/1]` optional."""
        print("\n" + "=" * 70)
        print("🚦 TRAFI SIMULATION STARTING")
        print("=" * 70)
        for step in range(self.total_steps):
            actions = actions_fn(step) if actions_fn else None
            self.run_simulation_step(step, actions)
        print("\n" + "=" * 70)
        print("✅ SIMULATION COMPLETE")
        print("=" * 70)
        return self.stats

    # =====================================================================
    # RL interface (per-intersection state / action / reward)
    # =====================================================================
    def get_intersection_state(self, iid):
        """
        Returns feature vector for one intersection:
            [queue_per_approach (normalized), avg_speed, total_vehicles, phase]
        padded to 4 approach slots.
        """
        if iid not in self.intersections:
            return np.zeros(7, dtype=np.float32)

        approaches = list(self.intersections[iid])
        queues = []
        speeds = []
        counts = []
        for road in approaches:
            vs = self.road_network.get_vehicles_on_road(road)
            q = sum(1 for v in vs if v["speed"] < 0.5)
            queues.append(q)
            speeds.append(float(np.mean([v["speed"] for v in vs])) if vs else 0.0)
            counts.append(len(vs))

        # Pad to 4 approaches
        while len(queues) < 4:
            queues.append(0); speeds.append(0.0); counts.append(0)

        # Current phase one-hot
        phase = self.traffic_signals[iid].current_phase if iid in self.traffic_signals else 0
        phase_vec = [1.0 if phase == 0 else 0.0, 1.0 if phase == 1 else 0.0]

        return np.array(
            queues[:4] + [float(np.mean(speeds[:4])), float(np.sum(counts[:4]))] + phase_vec,
            dtype=np.float32,
        )

    def get_intersection_reward(self, iid):
        """Reward: throughput bonus − queue/wait penalty."""
        if iid not in self.intersections:
            return 0.0
        approaches = list(self.intersections[iid])
        total_q = 0
        total_wait = 0.0
        total_veh = 0
        for road in approaches:
            vs = self.road_network.get_vehicles_on_road(road)
            for v in vs:
                total_veh += 1
                if v["speed"] < 0.5:
                    total_q += 1
                    total_wait += v["waiting_time"]
        return float(0.5 * total_veh - 1.0 * total_q - 0.1 * total_wait)

    def get_all_rl_states(self):
        return {iid: self.get_intersection_state(iid) for iid in self.intersections}

    def get_all_rl_rewards(self):
        return {iid: self.get_intersection_reward(iid) for iid in self.intersections}

    # ---- Legacy helpers (kept for backwards compatibility) -------------
    def get_intersection_id(self, road_name):
        return road_destination_key(road_name)

    def get_rl_state(self):
        """Global state vector (backwards-compat)."""
        ts = self.stats.time_series
        speed = ts["speed"][-1] if ts["speed"] else 0.0
        queue = ts["queue_length"][-1] if ts["queue_length"] else 0
        density = ts["density"][-1] if ts["density"] else 0.0
        return np.array([speed, queue, density], dtype=np.float32)

    def get_rl_reward(self):
        ts = self.stats.time_series
        speed = ts["speed"][-1] if ts["speed"] else 0.0
        queue = ts["queue_length"][-1] if ts["queue_length"] else 0
        delays = self.stats.delays[-5:] if self.stats.delays else [0.0]
        delay = float(np.mean(delays))
        stopped = sum(1 for v in self.vehicles if v["speed"] < 0.1)
        return float(0.6 * speed - 1.2 * queue - 0.4 * delay - 0.2 * stopped)

    # =====================================================================
    # Visualization
    # =====================================================================
    def visualize_results(self, save_figure=False):
        plt.style.use('seaborn-v0_8-darkgrid')
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle('TRAFI - Traffic Flow Analysis', fontsize=15, fontweight='bold')

        ts = self.stats.time_series

        # 1. Speed over time
        ax = axes[0, 0]
        if ts["speed"]:
            ax.plot(ts["speed"], color='green', lw=2)
            ax.axhline(np.mean(ts["speed"]), color='red', ls='--',
                       label=f'Avg: {np.mean(ts["speed"]):.2f} m/s')
            ax.legend()
        ax.set_xlabel("Step"); ax.set_ylabel("Speed (m/s)")
        ax.set_title("System Speed"); ax.grid(alpha=0.3)

        # 2. Queue over time
        ax = axes[0, 1]
        if ts["queue_length"]:
            ax.plot(ts["queue_length"], color='darkorange', lw=2)
            ax.fill_between(range(len(ts["queue_length"])),
                            ts["queue_length"], alpha=0.3, color='orange')
        ax.set_xlabel("Step"); ax.set_ylabel("Queued vehicles")
        ax.set_title("Queue Length"); ax.grid(alpha=0.3)

        # 3. Flow vs Density
        ax = axes[0, 2]
        if ts["density"] and ts["flow"]:
            sc = ax.scatter(ts["density"], ts["flow"], c=ts["speed"],
                            cmap='viridis', alpha=0.7, s=18)
            plt.colorbar(sc, ax=ax, label="Speed")
        ax.set_xlabel("Density (veh/km)"); ax.set_ylabel("Flow (veh/h)")
        ax.set_title("Fundamental Diagram"); ax.grid(alpha=0.3)

        # 4. Travel time distribution
        ax = axes[1, 0]
        if self.stats.travel_times:
            ax.hist(self.stats.travel_times, bins=20,
                    color='lightgreen', edgecolor='black')
            ax.axvline(np.mean(self.stats.travel_times), color='red', ls='--')
        ax.set_xlabel("Travel Time (s)"); ax.set_ylabel("Frequency")
        ax.set_title("Travel Time"); ax.grid(alpha=0.3)

        # 5. Grid snapshot at final step (or peak queue)
        ax = axes[1, 1]
        running = [v for v in self.vehicles if v["state"] == "running"]
        if running and parse_road(running[0]["current_road"]) and \
                parse_road(running[0]["current_road"])[0] == 'grid':
            xs, ys, cols = [], [], []
            for v in running:
                p = parse_road(v["current_road"])
                if not p:
                    continue
                _, x, y, d = p
                frac = v["position"] / self.road_length
                dx = {0: 1, 1: 0, 2: -1, 3: 0}[d]
                dy = {0: 0, 1: 1, 2: 0, 3: -1}[d]
                xs.append(x + dx * frac)
                ys.append(y + dy * frac)
                cols.append(v["speed"])
            if xs:
                sc = ax.scatter(xs, ys, c=cols, cmap='viridis', s=18, alpha=0.8)
                plt.colorbar(sc, ax=ax, label="Speed (m/s)")
            ax.set_aspect("equal")
            ax.set_xlabel("Grid X"); ax.set_ylabel("Grid Y")
            ax.set_title("Grid Snapshot (final)")
            ax.grid(alpha=0.2)
        else:
            ax.axis("off")
            ax.text(0.5, 0.5, "Simple road format\n(no grid to plot)",
                    ha="center", va="center", transform=ax.transAxes)

        # 6. Summary text
        ax = axes[1, 2]
        ax.axis("off")
        lines = ["SIMULATION SUMMARY", "=" * 30,
                 f"Vehicles initiated: {len(self.vehicles) + len(self.finished_vehicles)}",
                 f"Vehicles completed: {len(self.finished_vehicles)}",
                 f"Signals: {len(self.traffic_signals)}"]
        if self.stats.travel_times:
            lines += ["",
                      f"Avg travel: {np.mean(self.stats.travel_times):.1f}s",
                      f"Avg delay: {np.mean(self.stats.delays):.1f}s"]
        if self.stats.fuel_consumption:
            lines += ["",
                      f"Fuel: {sum(self.stats.fuel_consumption):.2f} L",
                      f"CO2: {sum(self.stats.emissions) / 1000:.2f} kg"]
        ax.text(0.05, 0.95, "\n".join(lines), transform=ax.transAxes,
                va='top', family='monospace', fontsize=10,
                bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))

        plt.tight_layout()
        if save_figure:
            ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
            fn = f"TRAFI_dashboard_{ts_str}.png"
            plt.savefig(fn, dpi=150, bbox_inches='tight')
            print(f"\n📊 Saved: {fn}")
        plt.show()

    # ---- Export ---------------------------------------------------------
    def export_results(self, prefix="TRAFI_results"):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        payload = {
            "metadata": {
                "timestamp": ts,
                "dt": self.dt,
                "total_steps": self.total_steps,
                "road_length": self.road_length,
                "car_following_model": self.car_following_model,
                "signal_mode": self.signal_mode,
                "num_intersections": len(self.intersections),
            },
            "vehicles": [
                {
                    "id": v["id"],
                    "route": v["route"],
                    "start_time": v["start_time"],
                    "actual_start_time": v["actual_start_time"],
                    "total_distance": v["total_distance"],
                    "waiting_time": v["waiting_time"],
                    "trajectory": v["trajectory"],
                }
                for v in self.finished_vehicles
            ],
        }
        traj_fn = f"{prefix}_trajectories_{ts}.json"
        with open(traj_fn, "w") as f:
            json.dump(payload, f, indent=2)
        stats_fn = f"{prefix}_statistics_{ts}.json"
        with open(stats_fn, "w") as f:
            json.dump({
                "travel_times": self.stats.travel_times,
                "average_speeds": self.stats.average_speeds,
                "delays": self.stats.delays,
                "waiting_times": self.stats.waiting_times,
                "fuel_consumption": self.stats.fuel_consumption,
                "emissions": self.stats.emissions,
                "time_series": self.stats.time_series,
            }, f, indent=2)
        print(f"\n💾 Exported:\n  • {traj_fn}\n  • {stats_fn}")


# =========================================================================
# CLI
# =========================================================================
def main():
    parser = argparse.ArgumentParser(
        description="TRAFI - Traffic Flow Simulator (17x17 grid ready)")
    parser.add_argument("--flow", type=str, default="flow_17_17_turn.json")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--dt", type=float, default=1.0)
    parser.add_argument("--road-length", type=float, default=100.0)
    parser.add_argument("--model", choices=["IDM", "GIPPS", "SAFE"], default="IDM")
    parser.add_argument("--no-signals", action="store_true")
    parser.add_argument("--signal-mode", choices=["RL", "FIXED"], default="RL")
    parser.add_argument("--min-green", type=float, default=5.0)
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--save-plot", action="store_true")
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--rl-demo", action="store_true",
                        help="Run with a random RL policy to exercise the interface")
    args = parser.parse_args()

    print("\n" + "=" * 70)
    print("🚗 TRAFI - Traffic Flow Simulator")
    print("=" * 70)

    try:
        sim = TRAFI_Simulator(
            flow_file=args.flow,
            dt=args.dt,
            total_steps=args.steps,
            road_length=args.road_length,
            car_following_model=args.model,
            enable_signals=not args.no_signals,
            signal_mode=args.signal_mode,
            min_green=args.min_green,
        )

        # Optional RL demo: random per-intersection actions
        actions_fn = None
        if args.rl_demo:
            rng = np.random.default_rng(38)

            def actions_fn(step):
                if step % int(sim.min_green) != 0:
                    return None  # only try to switch every min_green steps
                return {iid: int(rng.integers(0, 2))
                        for iid in sim.traffic_signals}

        stats = sim.run(actions_fn=actions_fn)
        stats.print_summary()

        if args.visualize:
            sim.visualize_results(save_figure=args.save_plot)
        if args.export:
            sim.export_results()

        print("\n🎉 TRAFI simulation completed successfully")

    except KeyboardInterrupt:
        print("\n⚠️ Interrupted")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
