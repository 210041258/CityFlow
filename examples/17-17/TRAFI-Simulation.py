"""
TRAFI Simulation - Improved for 17x17 Grid Networks

Key fixes & improvements:
- Fixed intersection detection (uses destination intersection, not origin)
- Fixed vehicle road transition (removed position-clamping bug)
- Stateless TrafficSignal with green-wave offsets across the grid
- Pre-creates signals for all grid intersections
- O(1) leader lookup via pre-computed sorted lists
- Adaptive scenario parameters for grid size
- Dynamic traffic jam at grid center
- Emergency routes auto-selected from the flow file
- Grid-aware spatial visualization
"""
import json
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict
import argparse
import os
from datetime import datetime

# --------------------------------------------------------------------------
# Car-Following Models
# --------------------------------------------------------------------------
def IDM_acceleration(vehicle, gap, leader_speed):
    """Intelligent Driver Model (IDM)."""
    v = vehicle["speed"]
    v0 = vehicle["max_speed"]
    s0 = vehicle.get("minGap", 2.0)
    T = vehicle.get("headwayTime", 1.5)
    a = vehicle["acceleration"]
    b = abs(vehicle["deceleration"])

    delta_v = v - leader_speed
    s_star = s0 + max(0.0, v * T + (v * delta_v) / (2.0 * np.sqrt(a * b)))

    if gap is not None and gap > 0:
        acc = a * (1.0 - (v / v0) ** 4 - (s_star / gap) ** 2)
    else:
        acc = a * (1.0 - (v / v0) ** 4)

    return float(max(min(acc, a), -b))


def Gipps_acceleration(vehicle, gap, leader_speed):
    """Gipps' Car-Following Model."""
    v = vehicle["speed"]
    v0 = vehicle["max_speed"]
    b = abs(vehicle["deceleration"])
    rt = 1.0
    term1 = 2.5 * vehicle["acceleration"] * rt * (1 - v / v0) * np.sqrt(0.025 + v / v0)
    if gap is None:
        return float(term1)
    leader_dec = 4.5
    disc = b ** 2 * rt ** 2 + b * (2 * max(gap, 0.1) - v * rt - leader_speed ** 2 / max(leader_dec, 0.1))
    term2 = b * rt + np.sqrt(max(disc, 0.0))
    return float(min(term1, term2 - v))


def safe_acceleration(vehicle, gap, leader_speed):
    """Simplified safe-distance model."""
    if gap is None:
        return float(min((vehicle["max_speed"] - vehicle["speed"]) / 2.0, vehicle["acceleration"]))
    safe_dist = vehicle["speed"] * 1.0 + vehicle["length"] * 1.5
    if gap < safe_dist:
        req = (vehicle["speed"] ** 2 - leader_speed ** 2) / (2.0 * max(gap, 0.1))
        return float(-min(abs(req), vehicle["deceleration"]))
    return float(vehicle["acceleration"])


# --------------------------------------------------------------------------
# Traffic Signal (stateless, offset-based -> green waves)
# --------------------------------------------------------------------------
class TrafficSignal:
    def __init__(self, phase_times=None, offset=0.0):
        if phase_times is None:
            phase_times = {
                "NS_green": 30, "NS_yellow": 5,
                "EW_green": 25, "EW_yellow": 5,
            }
        self.phase_times = phase_times
        self.cycle_time = float(sum(phase_times.values()))
        self.offset = float(offset % self.cycle_time) if self.cycle_time > 0 else 0.0

    def _phase_at(self, current_time):
        t = (current_time + self.offset) % self.cycle_time
        ns_g = self.phase_times["NS_green"]
        ns_y = ns_g + self.phase_times["NS_yellow"]
        ew_g = ns_y + self.phase_times["EW_green"]
        if t < ns_g:
            return "NS_green"
        if t < ns_y:
            return "NS_yellow"
        if t < ew_g:
            return "EW_green"
        return "EW_yellow"

    def get_state(self, road_direction, current_time):
        phase = self._phase_at(current_time)
        if phase == "NS_green":
            return "green" if road_direction in ("north", "south") else "red"
        if phase == "NS_yellow":
            return "yellow" if road_direction in ("north", "south") else "red"
        if phase == "EW_green":
            return "green" if road_direction in ("east", "west") else "red"
        return "yellow" if road_direction in ("east", "west") else "red"

    def get_summary(self, current_time):
        return {
            "current_phase": self._phase_at(current_time),
            "offset": float(self.offset),
            "cycle_time": float(self.cycle_time),
        }


# --------------------------------------------------------------------------
# State Generator
# --------------------------------------------------------------------------
class StateGenerator:
    def __init__(self, flow_file, dt=1.0, road_length=100.0):
        self.dt = dt
        self.road_length = road_length
        self.flows = self.load_flows(flow_file)
        self.vehicles = []
        self.road_network = defaultdict(list)
        self.traffic_signals = {}
        self.time = 0.0
        self.states_history = []
        self.scenario_type = "normal"
        self.grid_bounds = None  # (min_x, max_x, min_y, max_y)

    # ---- Loading ---------------------------------------------------------
    def load_flows(self, flow_file):
        try:
            with open(flow_file) as f:
                return json.load(f)
        except FileNotFoundError:
            print(f"Error: File {flow_file} not found.")
            return []
        except json.JSONDecodeError:
            print(f"Error: Invalid JSON in {flow_file}")
            return []

    # ---- Road-name parsing ----------------------------------------------
    @staticmethod
    def parse_road(road_name):
        """Return (x, y, direction_int) or None."""
        if not road_name or '_' not in road_name:
            return None
        parts = road_name.split('_')
        if len(parts) < 4:
            return None
        try:
            return int(parts[1]), int(parts[2]), int(parts[3])
        except ValueError:
            return None

    @classmethod
    def get_road_direction(cls, road_name):
        parsed = cls.parse_road(road_name)
        if not parsed:
            return "unknown"
        return {0: "east", 1: "north", 2: "west", 3: "south"}[parsed[2]]

    @classmethod
    def get_intersection_key(cls, road_name):
        """Return DESTINATION intersection (x_dest, y_dest) of a road segment."""
        parsed = cls.parse_road(road_name)
        if not parsed:
            return None
        x, y, d = parsed
        if d == 0:   # eastbound: (x,y) -> (x+1, y)
            return f"{x + 1}_{y}"
        if d == 1:   # northbound: (x,y) -> (x, y+1)
            return f"{x}_{y + 1}"
        if d == 2:   # westbound: (x,y) -> (x-1, y)
            return f"{x - 1}_{y}"
        if d == 3:   # southbound: (x,y) -> (x, y-1)
            return f"{x}_{y - 1}"
        return None

    # ---- Grid bounds ----------------------------------------------------
    def compute_grid_bounds(self):
        xs, ys = set(), set()
        for flow in self.flows:
            for road in flow.get("route", []):
                parsed = self.parse_road(road)
                if parsed:
                    x, y, d = parsed
                    xs.add(x)
                    ys.add(y)
                    dest = self.get_intersection_key(road)
                    if dest:
                        dx, dy = map(int, dest.split('_'))
                        xs.add(dx)
                        ys.add(dy)
        if not xs or not ys:
            return None
        self.grid_bounds = (min(xs), max(xs), min(ys), max(ys))
        return self.grid_bounds

    # ---- Signal creation ------------------------------------------------
    def initialize_traffic_signals(self):
        bounds = self.compute_grid_bounds()
        if not bounds:
            print("Warning: could not derive grid bounds from flow data")
            return

        min_x, max_x, min_y, max_y = bounds
        w = max_x - min_x + 1
        h = max_y - min_y + 1

        if "congestion" in self.scenario_type:
            phase_times = {"NS_green": 20, "NS_yellow": 3,
                           "EW_green": 15, "EW_yellow": 3}
        else:
            phase_times = {"NS_green": 30, "NS_yellow": 5,
                           "EW_green": 25, "EW_yellow": 5}

        cycle = sum(phase_times.values())

        count = 0
        for x in range(min_x, max_x + 1):
            for y in range(min_y, max_y + 1):
                # Diagonal green-wave: alternate phase between neighbors
                offset = ((x + y) % 2) * (cycle / 2.0)
                self.traffic_signals[f"{x}_{y}"] = TrafficSignal(phase_times, offset)
                count += 1

        print(f"Initialized {count} signals on a {w}x{h} grid "
              f"(x∈[{min_x},{max_x}], y∈[{min_y},{max_y}])")

    # ---- Initialization -------------------------------------------------
    def initialize_simulation(self, num_vehicles_per_flow=10,
                              congestion_factor=1.0, max_total_vehicles=None):
        self.vehicles = []
        self.road_network = defaultdict(list)

        if not self.flows:
            print("No flows to initialize")
            return

        # Compute per-flow count; optionally cap total
        per_flow = int(num_vehicles_per_flow)
        if max_total_vehicles is not None:
            per_flow = max(1, min(per_flow, max_total_vehicles // max(1, len(self.flows))))

        vehicle_id = 0
        for flow_idx, flow in enumerate(self.flows):
            template = flow["vehicle"]
            route = flow.get("route", [])
            if not route:
                continue

            interval = flow.get("interval", 2.0)
            adjusted_interval = max(1.5, interval / max(congestion_factor, 0.1))

            # Capacity: how many vehicles can physically fit on the first road
            v_len = template["length"]
            gap = template.get("minGap", 2.5)
            max_on_road = max(1, int(self.road_length / (v_len + gap)))

            n = min(per_flow, max_on_road)
            for i in range(n):
                start_time = flow.get("startTime", 0) + i * adjusted_interval
                initial_pos = 0.0  # start at the beginning of the first road

                vehicle = {
                    "id": vehicle_id,
                    "flow_id": flow_idx,
                    "route": list(route),
                    "current_road": route[0],
                    "road_idx": 0,
                    "position": initial_pos,
                    "speed": 0.0,
                    "max_speed": template["maxSpeed"],
                    "acceleration": template["usualPosAcc"],
                    "deceleration": abs(template["usualNegAcc"]),
                    "length": v_len,
                    "minGap": gap,
                    "headwayTime": template.get("headwayTime", 1.5),
                    "start_time": start_time,
                    "state": "waiting" if start_time > 0 else "running",
                    "waiting_time": 0.0,
                    "total_distance": 0.0,
                    "last_acceleration": 0.0,
                    "emergency": False,
                }
                self.vehicles.append(vehicle)
                self.road_network[vehicle["current_road"]].append(vehicle)
                vehicle_id += 1

        self.initialize_traffic_signals()
        print(f"Initialized {len(self.vehicles)} vehicles "
              f"(density={per_flow}/flow, interval÷{congestion_factor})")

    # ---- Update one vehicle ---------------------------------------------
    def update_vehicle_state(self, vehicle, leader=None, gap=None):
        if vehicle["state"] == "waiting":
            if self.time >= vehicle["start_time"]:
                vehicle["state"] = "running"
            else:
                return
        if vehicle["state"] != "running":
            return

        road_direction = self.get_road_direction(vehicle["current_road"])
        dest_key = self.get_intersection_key(vehicle["current_road"])
        distance_to_end = self.road_length - vehicle["position"]

        # Dynamic approach threshold based on stopping distance
        brake = max(abs(vehicle["deceleration"]), 0.1)
        stopping_dist = vehicle["speed"] ** 2 / (2.0 * brake) + 10.0
        approaching = distance_to_end < max(30.0, stopping_dist)

        signal_state = "green"
        if dest_key and approaching and dest_key in self.traffic_signals:
            signal_state = self.traffic_signals[dest_key].get_state(road_direction, self.time)

        # Emergency vehicles ignore red lights
        if vehicle["emergency"]:
            signal_state = "green"

        # ---- Apply signal logic ------------------------------------------
        if signal_state == "red" and distance_to_end < 25.0:
            vehicle["waiting_time"] += self.dt
            acc = IDM_acceleration(vehicle, max(distance_to_end, 0.1), 0.0)
            vehicle["speed"] = max(0.0, vehicle["speed"] + acc * self.dt)

        elif signal_state == "yellow" and distance_to_end < 25.0:
            can_stop = distance_to_end > (vehicle["speed"] ** 2 / (2.0 * brake)) + 2.0
            if can_stop:
                vehicle["waiting_time"] += self.dt
                acc = IDM_acceleration(vehicle, max(distance_to_end, 0.1), 0.0)
                vehicle["speed"] = max(0.0, vehicle["speed"] + acc * self.dt)
            else:
                leader_speed = leader["speed"] if leader else vehicle["max_speed"]
                acc = IDM_acceleration(vehicle, gap, leader_speed)
                vehicle["speed"] = max(0.0, min(vehicle["speed"] + acc * self.dt,
                                               vehicle["max_speed"]))
        else:
            # Normal car-following
            leader_speed = leader["speed"] if leader else vehicle["max_speed"]
            acc = IDM_acceleration(vehicle, gap, leader_speed)
            vehicle["speed"] = max(0.0, min(vehicle["speed"] + acc * self.dt,
                                           vehicle["max_speed"]))
            if vehicle["speed"] > 0.1:
                vehicle["waiting_time"] = max(0.0, vehicle["waiting_time"] - 0.5)

        # ---- Advance position -------------------------------------------
        vehicle["position"] += vehicle["speed"] * self.dt
        vehicle["total_distance"] += vehicle["speed"] * self.dt

        # ---- Road transition (with overflow carry-over, multi-road safe) -
        transitions = 0
        while (vehicle["position"] >= self.road_length
               and vehicle["state"] == "running"
               and transitions < 8):
            transitions += 1
            old_road = vehicle["current_road"]
            if old_road in self.road_network:
                self.road_network[old_road] = [
                    v for v in self.road_network[old_road]
                    if v["id"] != vehicle["id"]
                ]

            if vehicle["road_idx"] < len(vehicle["route"]) - 1:
                vehicle["position"] -= self.road_length
                vehicle["road_idx"] += 1
                vehicle["current_road"] = vehicle["route"][vehicle["road_idx"]]
                if vehicle["current_road"]:
                    self.road_network[vehicle["current_road"]].append(vehicle)
            else:
                vehicle["state"] = "finished"

    # ---- Simulation step ------------------------------------------------
    def simulate_step(self):
        running = [v for v in self.vehicles if v["state"] == "running"]

        # Group + sort once per road
        road_groups = defaultdict(list)
        for v in running:
            if v["current_road"]:
                road_groups[v["current_road"]].append(v)
        for road in road_groups:
            road_groups[road].sort(key=lambda v: v["position"], reverse=True)

        # Pre-compute leader + gap for each vehicle (O(V))
        leaders = {}
        for road, vs in road_groups.items():
            for idx, v in enumerate(vs):
                if idx > 0:
                    lead = vs[idx - 1]
                    gap = lead["position"] - v["position"] - lead["length"]
                    leaders[v["id"]] = (lead, gap)
                else:
                    leaders[v["id"]] = (None, None)

        # Update all vehicles
        for road, vs in road_groups.items():
            for v in vs:
                lead, gap = leaders[v["id"]]
                self.update_vehicle_state(v, lead, gap)

        # Remove finished
        self.vehicles = [v for v in self.vehicles if v["state"] != "finished"]

        self.time += self.dt
        return self.capture_state()

    # ---- State capture --------------------------------------------------
    def capture_state(self):
        state = {
            "time": float(self.time),
            "vehicles": [],
            "signals": {},
            "statistics": self.calculate_statistics(),
        }
        for v in self.vehicles:
            if v["state"] == "running":
                state["vehicles"].append({
                    "id": v["id"],
                    "flow_id": v["flow_id"],
                    "current_road": v["current_road"],
                    "position": float(v["position"]),
                    "speed": float(v["speed"]),
                    "waiting_time": float(v["waiting_time"]),
                    "total_distance": float(v["total_distance"]),
                    "emergency": v["emergency"],
                })
        for key, sig in self.traffic_signals.items():
            state["signals"][key] = sig.get_summary(self.time)
        return state

    # ---- Statistics -----------------------------------------------------
    def calculate_statistics(self):
        running = [v for v in self.vehicles if v["state"] == "running"]
        if not running:
            return {"total_vehicles": 0, "average_speed": 0.0,
                    "total_waiting_time": 0.0, "congestion_level": 0.0,
                    "roads_occupied": 0}

        speeds = [v["speed"] for v in running]
        waits = [v["waiting_time"] for v in running]

        active_roads = len([r for r in self.road_network if self.road_network[r]])
        capacity_per_road = max(1, int(self.road_length / 8.0))
        congestion = (min(1.0, len(running) / (capacity_per_road * active_roads))
                      if active_roads else 0.0)

        return {
            "total_vehicles": len(running),
            "average_speed": float(np.mean(speeds)) if speeds else 0.0,
            "total_waiting_time": float(sum(waits)),
            "congestion_level": float(congestion),
            "roads_occupied": active_roads,
        }

    # ---- Scenario-specific helpers --------------------------------------
    def _grid_center(self):
        if self.grid_bounds:
            min_x, max_x, min_y, max_y = self.grid_bounds
            cx, cy = (min_x + max_x) // 2, (min_y + max_y) // 2
            return f"{cx}_{cy}"
        return "8_8"

    def _create_stalled_vehicle(self, road, position, vehicle_id):
        return {
            "id": vehicle_id, "flow_id": -1, "route": [road],
            "current_road": road, "road_idx": 0, "position": position,
            "speed": 0.0, "max_speed": 16.67, "acceleration": 2.0,
            "deceleration": 4.5, "length": 5.0, "minGap": 2.5,
            "headwayTime": 1.5, "start_time": 0.0, "state": "running",
            "waiting_time": 30.0, "total_distance": 0.0,
            "last_acceleration": 0.0, "emergency": False,
        }

    def create_traffic_jam(self, intersection_key=None):
        """Create a jam around an intersection by planting stalled vehicles."""
        if intersection_key is None:
            intersection_key = self._grid_center()
        x, y = map(int, intersection_key.split('_'))

        # Four incoming roads to this intersection
        incoming = [
            (f"road_{x - 1}_{y}_0", self.road_length * 0.5),  # eastbound
            (f"road_{x + 1}_{y}_2", self.road_length * 0.5),  # westbound
            (f"road_{x}_{y - 1}_1", self.road_length * 0.5),  # northbound
            (f"road_{x}_{y + 1}_3", self.road_length * 0.5),  # southbound
        ]
        added = 0
        for i, (road, pos) in enumerate(incoming):
            # Skip invalid coordinates (e.g., x-1 < 0)
            parsed = self.parse_road(road)
            if not parsed:
                continue
            v = self._create_stalled_vehicle(road, pos, vehicle_id=10_000 + i)
            self.vehicles.append(v)
            self.road_network[road].append(v)
            added += 1

        print(f"Created traffic jam at intersection {intersection_key} "
              f"with {added} stalled vehicles")

    def add_emergency_vehicles(self, num=2):
        """Add emergency vehicles using longest non-overlapping routes."""
        if not self.flows:
            return
        sorted_flows = sorted(
            self.flows, key=lambda f: len(f.get("route", [])), reverse=True
        )

        selected = []
        for flow in sorted_flows:
            route = flow.get("route", [])
            if not route:
                continue
            if any(set(route) & set(sel) for sel in selected):
                continue
            selected.append(route)
            if len(selected) >= num:
                break
        if not selected and sorted_flows:
            selected = [sorted_flows[0]["route"]]

        for i, route in enumerate(selected):
            if not route:
                continue
            ev = {
                "id": 20_000 + i, "flow_id": -2, "route": list(route),
                "current_road": route[0], "road_idx": 0,
                "position": 0.0, "speed": 0.0,
                "max_speed": 25.0, "acceleration": 3.0, "deceleration": 6.0,
                "length": 6.0, "minGap": 3.0, "headwayTime": 1.0,
                "start_time": 10.0, "state": "running", "waiting_time": 0.0,
                "total_distance": 0.0, "last_acceleration": 0.0,
                "emergency": True,
            }
            self.vehicles.append(ev)
            self.road_network[ev["current_road"]].append(ev)

        print(f"Added {len(selected)} emergency vehicles")

    # ---- Run scenarios --------------------------------------------------
    def run_scenario(self, scenario_type="congestion", duration=300,
                     output_file=None):
        self.scenario_type = scenario_type
        self.states_history = []

        print(f"\nRunning {scenario_type.upper()} scenario for {duration}s...")

        # ---- Scenario-specific initialization ---------------------------
        if scenario_type == "congestion":
            self.initialize_simulation(
                num_vehicles_per_flow=12,
                congestion_factor=0.5,
                max_total_vehicles=800,
            )
            self.create_traffic_jam()  # auto grid-center

        elif scenario_type == "emergency":
            self.initialize_simulation(
                num_vehicles_per_flow=6,
                congestion_factor=1.0,
                max_total_vehicles=400,
            )
            self.add_emergency_vehicles(num=2)

        else:  # normal
            self.initialize_simulation(
                num_vehicles_per_flow=4,
                congestion_factor=1.0,
                max_total_vehicles=300,
            )

        # ---- Simulate ---------------------------------------------------
        steps = int(duration / self.dt)
        for step in range(steps):
            state = self.simulate_step()
            self.states_history.append(state)
            if step % 50 == 0:
                s = state["statistics"]
                print(f"  t={state['time']:6.1f}s | "
                      f"veh={s['total_vehicles']:4d} | "
                      f"avgV={s['average_speed']:5.2f} | "
                      f"cong={s['congestion_level']:.2f}")

        if output_file:
            self.save_states(output_file)
        return self.states_history

    # ---- Save / report --------------------------------------------------
    def save_states(self, filename):
        def convert(obj):
            if isinstance(obj, (np.integer, np.floating)):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, dict):
                return {k: convert(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [convert(i) for i in obj]
            return obj

        payload = {
            "scenario": self.scenario_type,
            "duration": float(self.time),
            "time_step": float(self.dt),
            "road_length": float(self.road_length),
            "grid_bounds": list(self.grid_bounds) if self.grid_bounds else None,
            "total_states": len(self.states_history),
            "states": convert(self.states_history),
        }
        os.makedirs(os.path.dirname(filename) or ".", exist_ok=True)
        with open(filename, "w") as f:
            json.dump(payload, f, indent=2, default=str)
        print(f"Saved {len(self.states_history)} states to {filename}")

    def generate_summary_report(self):
        if not self.states_history:
            return {"error": "No simulation data"}

        speeds, waits = [], []
        max_cong, max_veh = 0.0, 0
        for st in self.states_history:
            s = st["statistics"]
            speeds.append(s["average_speed"])
            waits.append(s["total_waiting_time"])
            max_cong = max(max_cong, s["congestion_level"])
            max_veh = max(max_veh, s["total_vehicles"])

        return {
            "scenario": self.scenario_type,
            "simulation_duration": float(self.time),
            "grid_bounds": list(self.grid_bounds) if self.grid_bounds else None,
            "final_statistics": self.states_history[-1]["statistics"],
            "overall_statistics": {
                "average_speed_over_time": float(np.mean(speeds)) if speeds else 0.0,
                "max_congestion_level": float(max_cong),
                "max_vehicles_simultaneously": int(max_veh),
                "total_waiting_time_accumulated": float(sum(waits)),
            },
            "traffic_signals": len(self.traffic_signals),
        }


# --------------------------------------------------------------------------
# Visualization helpers
# --------------------------------------------------------------------------
def road_pos_to_xy(road_name, position, road_length):
    parsed = StateGenerator.parse_road(road_name)
    if not parsed:
        return None
    x, y, d = parsed
    frac = position / max(road_length, 1e-6)
    if d == 0:
        return (x + frac, y)
    if d == 1:
        return (x, y + frac)
    if d == 2:
        return (x - frac, y)
    if d == 3:
        return (x, y - frac)
    return None


def generate_visualization(states, scenario_name, output_dir, road_length=100.0):
    if not states:
        return
    times = [s["time"] for s in states]
    speeds = [s["statistics"]["average_speed"] for s in states]
    congestion = [s["statistics"]["congestion_level"] for s in states]
    vehicles = [s["statistics"]["total_vehicles"] for s in states]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(f"Scenario: {scenario_name}", fontsize=14, fontweight="bold")

    ax = axes[0, 0]
    ax.plot(times, speeds, "b-", lw=2)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Avg Speed (m/s)")
    ax.set_title("System Speed Over Time"); ax.grid(alpha=0.3)

    ax = axes[0, 1]
    ax.plot(times, congestion, "r-", lw=2)
    ax.fill_between(times, congestion, alpha=0.3, color="red")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Congestion")
    ax.set_title("Congestion Over Time")
    ax.set_ylim(0, 1); ax.grid(alpha=0.3)

    ax = axes[1, 0]
    ax.plot(times, vehicles, "g-", lw=2)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Vehicles")
    ax.set_title("Active Vehicles"); ax.grid(alpha=0.3)

    # Grid-view scatter at peak congestion
    ax = axes[1, 1]
    if congestion:
        peak_idx = congestion.index(max(congestion))
        peak = states[peak_idx]
        xs, ys, cols = [], [], []
        for v in peak["vehicles"]:
            xy = road_pos_to_xy(v["current_road"], v["position"], road_length)
            if xy:
                xs.append(xy[0]); ys.append(xy[1])
                cols.append(v["speed"])
        if xs:
            sc = ax.scatter(xs, ys, c=cols, cmap="viridis", s=18, alpha=0.7)
            ax.set_xlabel("Grid X"); ax.set_ylabel("Grid Y")
            ax.set_title(f"Grid snapshot @ peak (t={peak['time']:.0f}s)")
            ax.set_aspect("equal"); ax.grid(alpha=0.2)
            plt.colorbar(sc, ax=ax, label="Speed (m/s)")

    plt.tight_layout()
    path = os.path.join(output_dir, f"{scenario_name}_analysis.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Visualization saved to: {path}")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="TRAFI simulation state generator (17x17 grid optimized)")
    parser.add_argument("--flow-file", type=str, default="flow_17_17_turn.json")
    parser.add_argument("--output-dir", type=str, default="output_states")
    parser.add_argument("--duration", type=int, default=300)
    parser.add_argument("--dt", type=float, default=1.0)
    parser.add_argument("--road-length", type=float, default=100.0)
    parser.add_argument("--scenario", choices=["congestion", "emergency", "both", "normal"],
                        default="both")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 70)
    print("TRAFI State Generator - 17x17 Grid")
    print("=" * 70)

    generator = StateGenerator(
        flow_file=args.flow_file, dt=args.dt, road_length=args.road_length)

    if args.scenario == "both":
        scenarios = [("congestion", "peak_congestion_scenario"),
                     ("emergency", "emergency_traffic_scenario")]
    elif args.scenario == "normal":
        scenarios = [("normal", "normal_traffic_scenario")]
    else:
        scenarios = [(args.scenario, f"{args.scenario}_scenario")]

    all_reports = {}
    for sc_type, sc_name in scenarios:
        print(f"\n{'=' * 70}\nScenario: {sc_name.upper()}\n{'=' * 70}")
        out_file = os.path.join(args.output_dir, f"{sc_name}_states.json")
        try:
            states = generator.run_scenario(sc_type, args.duration, out_file)
            report = generator.generate_summary_report()
            all_reports[sc_name] = report
            with open(os.path.join(args.output_dir, f"{sc_name}_report.json"), "w") as f:
                json.dump(report, f, indent=2)
            try:
                generate_visualization(states, sc_name, args.output_dir,
                                       args.road_length)
            except Exception as e:
                print(f"Warning: visualization skipped: {e}")
        except Exception as e:
            print(f"Error running {sc_name}: {e}")
            import traceback
            traceback.print_exc()

    if all_reports:
        print(f"\n{'=' * 70}\nKEY FINDINGS\n{'=' * 70}")
        for name, rep in all_reports.items():
            s = rep.get("final_statistics", {})
            print(f"\n{name.upper()}:")
            print(f"  • congestion: {s.get('congestion_level', 0):.2f}")
            print(f"  • avg speed : {s.get('average_speed', 0):.2f} m/s")
            print(f"  • vehicles  : {s.get('total_vehicles', 0)}")


if __name__ == "__main__":
    main()
