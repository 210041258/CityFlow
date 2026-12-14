#!/usr/bin/env python3
"""
Traffic-aware grid generator
=============================

Maps a single traffic-intensity input `x` through a logistic model to
network-design parameters:

    y = L / (1 + exp(-k * (x - x0)))

    rows, cols                  = traffic_to_grid_size(y)
    left/straight/right lanes   = traffic_to_lane_counts(y)
    lane max speed              = traffic_to_speed(y)
    spawn interval              = traffic_to_interval(y)

All mappings are overflow-safe and clamped, so extreme inputs (very
large `x`, extreme `L`) cannot produce degenerate networks.  A zero
logistic output produces `interval = inf` (no spawns) instead of
`ZeroDivisionError`.

CLI
---
    python generate_grid_logistic_full_trafficaware.py 60
    python generate_grid_logistic_full_trafficaware.py 60 --turn --tlPlan
    python generate_grid_logistic_full_trafficaware.py 60 --L 300 --k 0.014 --x0 100
    python generate_grid_logistic_full_trafficaware.py 60 --dry-run --summary s.json
"""

import argparse
import json
import math
import os

from generate_json_from_grid import gridToRoadnet


# ===========================================================================
# NUMERICAL PRIMITIVES
# ===========================================================================
def _require_finite(*values):
    for v in values:
        if not math.isfinite(v):
            raise ValueError(f"Expected finite value, got {v!r}")


def safe_sigmoid(z):
    """Overflow-safe 1/(1 + exp(-z)) for any finite z."""
    _require_finite(z)
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def safe_logistic(x, L, k, x0):
    """Overflow-safe logistic L/(1 + exp(-k*(x - x0)))."""
    _require_finite(x, L, k, x0)
    if L < 0.0:
        raise ValueError(f"L must be non-negative, got {L}")
    if k <= 0.0:
        raise ValueError(f"k must be positive, got {k}")
    return L * safe_sigmoid(k * (x - x0))


# Backward-compatible defaults from the original calibration
DEFAULT_L = 302.2328
DEFAULT_K = 0.0143
DEFAULT_X0 = 101.5374


def logistic(x, L=DEFAULT_L, k=DEFAULT_K, x0=DEFAULT_X0):
    """Backward-compatible logistic (delegates to safe_logistic)."""
    return safe_logistic(x, L, k, x0)


# ===========================================================================
# FRACTIONAL MAPPINGS  (y -> network design parameters)
# ===========================================================================
MIN_GRID = 2
MAX_GRID = 30
MIN_LANES = 1
MAX_LANES = 5
MIN_SPEED = 5.0
MAX_SPEED = 25.0
MIN_INTERVAL = 0.5


def _clamp(value, lo, hi):
    return max(lo, min(hi, value))


def traffic_to_grid_size(y, min_size=MIN_GRID, max_size=MAX_GRID):
    """Map logistic output y to (rows, cols) in [min_size, max_size]²."""
    _require_finite(y)
    if y < 0.0:
        raise ValueError(f"y must be non-negative, got {y}")
    raw = int(y // 10)
    size = _clamp(max(2, raw), min_size, max_size)
    return size, size


def traffic_to_lane_counts(y, max_lanes=MAX_LANES):
    """Map logistic output y to (left, straight, right) lane counts."""
    _require_finite(y)
    if y < 0.0:
        raise ValueError(f"y must be non-negative, got {y}")
    straight = _clamp(int(y // 100), MIN_LANES, max_lanes)
    left = max(MIN_LANES, straight // 2)
    right = max(MIN_LANES, straight // 2)
    return left, straight, right


def traffic_to_speed(y, min_speed=MIN_SPEED, max_speed=MAX_SPEED):
    """Higher traffic -> lower lane max speed, clamped to [min_speed, max_speed]."""
    _require_finite(y)
    if y < 0.0:
        raise ValueError(f"y must be non-negative, got {y}")
    raw = max_speed - (y / 20.0)
    return _clamp(raw, min_speed, max_speed)


def traffic_to_interval(y, min_interval=MIN_INTERVAL):
    """Higher traffic -> shorter spawn interval; y≈0 → inf (no spawns)."""
    _require_finite(y)
    if y < 0.0:
        raise ValueError(f"y must be non-negative, got {y}")
    if y < 1e-6:
        return float("inf")
    raw = 10.0 / (y / 50.0)
    return _clamp(raw, min_interval, float("inf"))


# ===========================================================================
# ROUTE GENERATION
# ===========================================================================
def generate_route(rowNum, colNum, turn=False):
    """Return the list of routes for the grid network."""
    routes = []
    move = [(1, 0), (0, 1), (-1, 0), (0, -1)]

    def get_straight_route(start, direction, step):
        x, y = start
        route = []
        for _ in range(step):
            route.append(f"road_{x}_{y}_{direction}")
            x += move[direction][0]
            y += move[direction][1]
        return route

    for i in range(1, rowNum + 1):
        routes.append(get_straight_route((0, i), 0, colNum + 1))
        routes.append(get_straight_route((colNum + 1, i), 2, colNum + 1))
    for i in range(1, colNum + 1):
        routes.append(get_straight_route((i, 0), 1, rowNum + 1))
        routes.append(get_straight_route((i, rowNum + 1), 3, rowNum + 1))

    if turn:
        def get_turn_route(start, direction):
            if direction[0] % 2 == 0:
                step = min(rowNum * 2, colNum * 2 + 1)
            else:
                step = min(colNum * 2, rowNum * 2 + 1)
            x, y = start
            route = []
            cur = 0
            for _ in range(step):
                route.append(f"road_{x}_{y}_{direction[cur]}")
                x += move[direction[cur]][0]
                y += move[direction[cur]][1]
                cur = 1 - cur
            return route

        routes.append(get_turn_route((1, 0), (1, 0)))
        routes.append(get_turn_route((0, 1), (0, 1)))
        routes.append(get_turn_route((colNum + 1, rowNum), (2, 3)))
        routes.append(get_turn_route((colNum, rowNum + 1), (3, 2)))
        routes.append(get_turn_route((0, rowNum), (0, 3)))
        routes.append(get_turn_route((1, rowNum + 1), (3, 0)))
        routes.append(get_turn_route((colNum + 1, 1), (2, 1)))
        routes.append(get_turn_route((colNum, 0), (1, 2)))

    return routes


# ===========================================================================
# CONFIGURATION COMPOSER
# ===========================================================================
def compute_config(y, turn=False, tlPlan=False, **overrides):
    """Compute the full grid + flow configuration from logistic output `y`."""
    _require_finite(y)
    if y < 0.0:
        raise ValueError(f"y must be non-negative, got {y}")

    rows, cols = traffic_to_grid_size(
        y,
        min_size=overrides.get("min_grid", MIN_GRID),
        max_size=overrides.get("max_grid", MAX_GRID),
    )
    left, straight, right = traffic_to_lane_counts(
        y, max_lanes=overrides.get("max_lanes", MAX_LANES),
    )
    speed = traffic_to_speed(
        y,
        min_speed=overrides.get("min_speed", MIN_SPEED),
        max_speed=overrides.get("max_speed", MAX_SPEED),
    )
    interval = traffic_to_interval(
        y, min_interval=overrides.get("min_interval", MIN_INTERVAL),
    )

    grid = {
        "rowNumber": rows,
        "columnNumber": cols,
        "rowDistances": [300] * (cols - 1),
        "columnDistances": [300] * (rows - 1),
        "outRowDistance": 300,
        "outColumnDistance": 300,
        "intersectionWidths": [[30] * cols] * rows,
        "numLeftLanes": left,
        "numStraightLanes": straight,
        "numRightLanes": right,
        "laneMaxSpeed": speed,
        "tlPlan": tlPlan,
    }

    routes = generate_route(rows, cols, turn)

    flow_template = {
        "length": 5.0,
        "width": 2.0,
        "maxPosAcc": 2.0,
        "maxNegAcc": 4.5,
        "usualPosAcc": 2.0,
        "usualNegAcc": 4.5,
        "minGap": 2.5,
        "maxSpeed": speed,
        "headwayTime": 1.5,
    }

    return {
        "rows": rows, "cols": cols,
        "left_lanes": left, "straight_lanes": straight,
        "right_lanes": right,
        "lane_speed": speed, "interval": interval,
        "grid": grid, "routes": routes,
        "flow_template": flow_template,
    }


def write_outputs(config, out_dir, turn, dry_run=False):
    """Write roadnet + flow JSON files from a computed configuration."""
    rows, cols = config["rows"], config["cols"]
    suffix = "_turn" if turn else ""
    roadnet_file = os.path.join(out_dir, f"roadnet_{rows}_{cols}{suffix}.json")
    flow_file = os.path.join(out_dir, f"flow_{rows}_{cols}{suffix}.json")

    if dry_run:
        print(f"[dry-run] would write: {roadnet_file}")
        print(f"[dry-run] would write: {flow_file}")
        return roadnet_file, flow_file

    os.makedirs(out_dir, exist_ok=True)
    json.dump(gridToRoadnet(**config["grid"]),
              open(roadnet_file, "w"), indent=2)

    flow = [
        {
            "vehicle": config["flow_template"],
            "route": route,
            "interval": config["interval"],
            "startTime": 0,
            "endTime": -1,
        }
        for route in config["routes"]
    ]
    json.dump(flow, open(flow_file, "w"), indent=2)
    return roadnet_file, flow_file


# ===========================================================================
# CLI
# ===========================================================================
def parse_args():
    p = argparse.ArgumentParser(
        description="Generate traffic-aware grid roadnet from a logistic model.",
    )
    p.add_argument("x", type=float, help="Traffic intensity input for logistic model")
    p.add_argument("--turn", action="store_true", help="Include turn routes")
    p.add_argument("--tlPlan", action="store_true", help="Enable traffic-light plans")
    p.add_argument("--dir", type=str, default="./", help="Output directory")

    # Logistic parameters (defaults preserve original behaviour)
    p.add_argument("--L", type=float, default=DEFAULT_L)
    p.add_argument("--k", type=float, default=DEFAULT_K)
    p.add_argument("--x0", type=float, default=DEFAULT_X0)

    # Grid bounds
    p.add_argument("--min-grid", type=int, default=MIN_GRID)
    p.add_argument("--max-grid", type=int, default=MAX_GRID)
    p.add_argument("--max-lanes", type=int, default=MAX_LANES)
    p.add_argument("--min-speed", type=float, default=MIN_SPEED)
    p.add_argument("--max-speed", type=float, default=MAX_SPEED)
    p.add_argument("--min-interval", type=float, default=MIN_INTERVAL)

    # Modes
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--summary", type=str, default=None,
                   help="Optional JSON summary output path")
    return p.parse_args()


def main():
    args = parse_args()

    _require_finite(args.x)
    if args.x < 0.0:
        raise SystemExit(f"Error: x must be non-negative, got {args.x}")

    try:
        y = safe_logistic(args.x, args.L, args.k, args.x0)
    except ValueError as exc:
        raise SystemExit(f"Error evaluating logistic: {exc}")

    config = compute_config(
        y, turn=args.turn, tlPlan=args.tlPlan,
        min_grid=args.min_grid, max_grid=args.max_grid,
        max_lanes=args.max_lanes,
        min_speed=args.min_speed, max_speed=args.max_speed,
        min_interval=args.min_interval,
    )

    print(
        f"Logistic Traffic Model -> y={y:.2f}, "
        f"grid={config['rows']}x{config['cols']}, "
        f"interval={config['interval']:.2f}, "
        f"Lanes(L/S/R)={config['left_lanes']}/"
        f"{config['straight_lanes']}/{config['right_lanes']}, "
        f"laneMaxSpeed={config['lane_speed']:.2f}"
    )

    roadnet_file, flow_file = write_outputs(
        config, args.dir, args.turn, dry_run=args.dry_run,
    )
    if not args.dry_run:
        print(f"Generated: {roadnet_file} & {flow_file}")

    if args.summary:
        summary = {
            "input_x": args.x,
            "logistic": {"L": args.L, "k": args.k, "x0": args.x0, "y": y},
            "network": {
                "rows": config["rows"], "cols": config["cols"],
                "left_lanes": config["left_lanes"],
                "straight_lanes": config["straight_lanes"],
                "right_lanes": config["right_lanes"],
                "lane_speed": config["lane_speed"],
                "interval": config["interval"],
            },
            "paths": {"roadnet": roadnet_file, "flow": flow_file},
        }
        with open(args.summary, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"Summary written to: {args.summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
