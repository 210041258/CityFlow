# CityFlow Traffic Simulation Experiments

[![Repository](https://img.shields.io/badge/GitHub-210041258%2FCityFlow-blue?logo=github)](https://github.com/210041258/CityFlow)
[![Simulator](https://img.shields.io/badge/Simulator-CityFlow-informational)](https://github.com/cityflow-project/CityFlow)

A collection of **CityFlow** traffic-simulation examples, grid-network and traffic-flow data, experiment outputs, replay-visualization tools, and utilities for generating or converting simulation inputs. The examples span several grid sizes and include **TRAFI/V2X-related** experiment artifacts.

> **Repository:** <https://github.com/210041258/CityFlow>

---

## Table of Contents

- [Repository Map](#repository-map)
- [Quick Start](#quick-start)
  - [1. Clone the Repository](#1-clone-the-repository)
  - [2. Run the Small CityFlow Example](#2-run-the-small-cityflow-example)
  - [3. Generate a Grid Scenario](#3-generate-a-grid-scenario)
  - [4. View a Replay](#4-view-a-replay)
- [Research Background and Implementation Status](#research-background-and-implementation-status)
- [Data and Outputs](#data-and-outputs)
- [Notes](#notes)
- [References](#references)

---

## Repository Map

| Path | Contents |
| --- | --- |
| [`examples/`](https://github.com/210041258/CityFlow/tree/main/examples) | Sample road-network and traffic-flow JSON files, runnable simulation examples, TRAFI scripts, and saved experiment outputs. The `3-4/cityflow/` folder holds a small CityFlow example; other numbered folders contain additional grid scenarios. |
| [`tools/generator/`](https://github.com/210041258/CityFlow/tree/main/tools/generator) | Scripts and documentation for generating grid road networks and traffic flows. See its [`readme.md`](https://github.com/210041258/CityFlow/blob/main/tools/generator/readme.md). |
| [`tools/converter/`](https://github.com/210041258/CityFlow/tree/main/tools/converter) | Utilities for converting simulation data. |
| [`tools/debug/`](https://github.com/210041258/CityFlow/tree/main/tools/debug) | A small C++ debugging example. |
| [`simulation-tools/frontend_replay/`](https://github.com/210041258/CityFlow/tree/main/simulation-tools/frontend_replay) | Replay visualization and analysis tools, with usage notes in its `README.md`. |
| [`frontend/`](https://github.com/210041258/CityFlow/tree/main/frontend) | Browser-based replay viewer. See [`frontend/README.md`](https://github.com/210041258/CityFlow/blob/main/frontend/README.md). |

---

## Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/210041258/CityFlow.git
cd CityFlow
