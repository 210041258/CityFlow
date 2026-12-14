#!/usr/bin/env python3
"""Non-MARL traffic control algorithms (fixed-time / adaptive / optimized)."""
from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Literal, Tuple

logger = logging.getLogger(__name__)
AlgorithmType = Literal["fixed-time", "adaptive", "optimized"]

CYCLE, PHASE = 60.0, 30.0
BASE = 30.0
MIN_G, MAX_G = 8.0, 60.0
LOST = 3.0 + 2.0
HYST = 0.15
HISTORY = 5000


@dataclass(frozen=True)
class PhaseDecision:
    intersection: str
    phase: int
    duration: float
    algorithm: str


class TrafficControlAlgorithm:
    def __init__(self, algorithm_type: AlgorithmType = "adaptive") -> None:
        if algorithm_type not in ("fixed-time", "adaptive", "optimized"):
            raise ValueError(f"Unknown algorithm_type: {algorithm_type!r}")
        self.algorithm_type = algorithm_type
        self.optimization_events = 0
        self.phase_decisions: Deque[PhaseDecision] = deque(maxlen=HISTORY)
        self._last: Dict[str, int] = {}

    def fixed_time_control(self, iid: str, t: float) -> Tuple[int, float]:
        if t < 0:
            raise ValueError("current_time must be >= 0")
        return int((t % CYCLE) // PHASE), PHASE

    def adaptive_control(self, iid: str, ns: int, ew: int, cong: float):
        ns, ew = _sanitize(ns, ew)
        c = _clamp(cong, 0.0, 1.0)
        tot = ns + ew
        nr = ns / tot if tot else 0.5
        er = 1.0 - nr
        if c > 0.7:
            nt = BASE * (1.3 if nr > 0.6 else 0.7)
            et = BASE * (1.3 if er > 0.6 else 0.7)
        else:
            nt = et = BASE
        self.optimization_events += 1
        return self._select(iid, nt, et, nr, er)

    def optimized_control(self, iid: str, ns: int, ew: int,
                          wns: float, wew: float, cong: float):
        ns, ew = _sanitize(ns, ew)
        wns, wew = max(0.0, float(wns)), max(0.0, float(wew))
        c = _clamp(cong, 0.0, 1.0)
        nu, eu = ns * 0.4 + wns * 0.6, ew * 0.4 + wew * 0.6
        m = max(nu, eu)
        np_, ep = (nu / m, eu / m) if m > 0 else (0.5, 0.5)
        cycle = CYCLE * (0.8 if c > 0.8 else 1.2 if c < 0.3 else 1.0)
        usable = max(cycle - LOST, 2 * MIN_G)
        tp = max(np_ + ep, 1e-9)
        ng = _clamp(usable * (np_ / tp), MIN_G, MAX_G)
        eg = _clamp(usable * (ep / tp), MIN_G, MAX_G)
        self.optimization_events += 1
        return self._select(iid, ng, eg, np_, ep)

    def control_signal(self, iid: str, vehicle_count_ns: int = 0,
                       vehicle_count_ew: int = 0, waiting_ns: float = 0.0,
                       waiting_ew: float = 0.0, current_time: float = 0.0,
                       current_congestion: float = 0.0) -> Tuple[int, float]:
        if self.algorithm_type == "fixed-time":
            p, d = self.fixed_time_control(iid, current_time)
        elif self.algorithm_type == "adaptive":
            p, d = self.adaptive_control(iid, vehicle_count_ns,
                                         vehicle_count_ew, current_congestion)
        else:
            p, d = self.optimized_control(iid, vehicle_count_ns,
                                          vehicle_count_ew, waiting_ns,
                                          waiting_ew, current_congestion)
        dec = PhaseDecision(iid, p, round(float(d), 2), self.algorithm_type)
        self.phase_decisions.append(dec)
        return dec.phase, dec.duration

    def get_metrics(self) -> Dict[str, float]:
        n = len(self.phase_decisions)
        avg = sum(d.duration for d in self.phase_decisions) / n if n else 0.0
        return {
            "algorithm_type": self.algorithm_type,
            "algorithm_total_decisions": n,
            "algorithm_optimization_events": self.optimization_events,
            "algorithm_avg_phase_duration": round(avg, 2),
        }

    def _select(self, iid: str, ng: float, eg: float,
                nr: float, er: float) -> Tuple[int, float]:
        last = self._last.get(iid)
        p = 0 if nr >= er else 1
        if last is not None and p != last and abs(nr - er) < HYST:
            p = last
        self._last[iid] = p
        return p, _clamp(ng if p == 0 else eg, MIN_G, MAX_G)


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _sanitize(ns, ew) -> Tuple[int, int]:
    try:
        return max(int(ns), 0), max(int(ew), 0)
    except (TypeError, ValueError):
        return 0, 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for algo in ("fixed-time", "adaptive", "optimized"):
        logger.info("=== %s ===", algo.upper())
        c = TrafficControlAlgorithm(algo)
        for t in range(5):
            p, d = c.control_signal("intersection_0", 50, 30, 10, 5, t * 30, 0.6)
            logger.info("t=%ss phase=%s dur=%.1fs", t * 30, p, d)
        logger.info("Metrics: %s", c.get_metrics())
