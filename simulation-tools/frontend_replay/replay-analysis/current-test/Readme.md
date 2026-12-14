# Multi-Attack V2X/V2V Training & Traffic-Dynamics Toolkit

A collection of Python modules for adversarial V2X/V2V traffic-signal
training, replay-file analysis, and traffic-aware network generation.
All modules share one **numerical contract**: every ratio, power, and
logistic evaluation goes through a small set of overflow-safe primitives
so results are comparable, bounded, and unit-testable in isolation.

---

## Table of Contents

- [Modules at a Glance](#modules-at-a-glance)
- [Shared Numerical Primitives](#shared-numerical-primitives)
- [The Fractional-Key Contract](#the-fractional-key-contract)
- [Primitive → Module Usage Matrix](#primitive--module-usage-matrix)
- [Quickstart](#quickstart)
- [Testing](#testing)
- [Design Principles](#design-principles)

---

## Modules at a Glance

| Module | Role | Key exports |
|---|---|---|
| `multi_attack_training.py` | DQN + algorithm training over jamming / wormhole / tamper / replay_burst / dos attack datasets | `encode_attack_factors`, `logistic_threshold_score`, `recap_formula`, `safe_ratio`, `clamped_ratio`, `inverted_ratio`, `safe_power`, `clamp_unit` |
| `traffic_control_algorithm.py` | Non-MARL baseline controllers (fixed-time / adaptive / optimized) | `TrafficControlAlgorithm`, `PhaseDecision` |
| `currnet.PY` | Replay-file analysis — growth, congestion peaks, AIC/BIC model comparison | `safe_sigmoid`, `safe_logistic`, `safe_exp`, `safe_ratio`, `clamped_ratio`, `inverted_ratio`, `analyze_traffic_dynamics`, `fit_logistic_mechanistic` |
| `generate_grid_logistic_full_trafficaware.py` | Logistic-driven grid roadnet generator | `safe_sigmoid`, `safe_logistic`, `logistic`, `traffic_to_grid_size`, `traffic_to_lane_counts`, `traffic_to_speed`, `traffic_to_interval`, `compute_config` |
| `TRAFI-Simulation.py` | Stateful microsimulation with IDM / Gipps / Safe car-following | `TrafficSignal`, `StateGenerator` |
| `synthetic_dataset.py` | Bounded `K_*` feature tensor generator | `SyntheticTrafficDataset` |
| `test_multi_attack_training.py` | Cross-module unit + domain + scenario tests | — |

---

## Shared Numerical Primitives

Every module defines (or imports) the same small set of numerical guards.
They are **not** general-purpose helpers — they encode the domain contract
that traffic quantities are bounded, finite, and monotone.

### `safe_sigmoid(z)`

Overflow-safe `1 / (1 + exp(-z))` for any finite `z`.

```python
safe_sigmoid(0.0)    -> 0.5
safe_sigmoid(1000.0) -> 1.0   # no OverflowError
safe_sigmoid(-1000.0)-> 0.0
