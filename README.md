# Headless MuJoCo Simulation & Telemetry Test Harness

A containerized, deterministic physics regression and telemetry profiling test suite built with **MuJoCo**, **pytest**, and **Docker**.
Designed to validate quadruped actuator policies, external disturbance recovery, and real-time compute budgets (RTF, p99 step latency, and runtime RSS memory growth) in headless CI/CD pipelines.

---

## Architecture Overview

```text
mujoco-sim-harness/
├── src/
│   ├── simulator.py      # Headless MuJoCo runner (500Hz stepping, keyframe resets, external wrenches)
│   ├── telemetry.py      # Joint & base KPI analyzer (quaternion tilt, RMSE, mechanical energy, 98% saturation)
│   ├── profiler.py       # Real-Time Factor (RTF), p99 step latency, and isolated runtime RSS leak tracking
│   └── renderer.py       # Decoupled offscreen MP4 replay via mj_forward + OSMesa (zero physics overhead)
├── tests/
│   ├── conftest.py       # Pytest fixtures defaulting to Boston Dynamics Spot
│   ├── test_regression.py    # Bitwise determinism, RTF/latency/memory gates, and golden baseline diffing
│   └── test_perturbations.py # Multi-directional external impulse pushes and dynamic low-friction ice slip
├── scripts/
│   └── visualize_episode.py  # Local interactive 3D MuJoCo passive viewer for debugging scenarios
├── baselines/            # Version-controlled golden KPI snapshots for CI regression gating
├── artifacts/            # Generated JSON telemetry reports and failure/on-demand MP4 replays
├── Dockerfile            # Headless Ubuntu/Python image with OSMesa software OpenGL and Menagerie models
└── pyproject.toml        # Package configuration and pytest-xdist parallel execution defaults
```

### Key Design Decisions
* **Decoupled Replay Rendering (`src/renderer.py`):** Offscreen rendering (`MUJOCO_GL=osmesa`) is intentionally decoupled from `HeadlessSimulator.run_episode()`. Physics runs purely on the CPU without OpenGL overhead so Real-Time Factor (`RTF`) and step latency metrics remain unpolluted; MP4 videos are reconstructed post-episode from logged `qpos` states via `mujoco.mj_forward()` only on test failure or when `RECORD_VIDEO=1` is set.
* **Isolated Runtime Memory Profiling (`src/profiler.py`):** Captures `model_rss_mb` immediately after `MjModel`/`MjData` load to separate static 3D mesh asset footprint (e.g., Spot's visual meshes) from per-episode runtime allocation growth (`peak_rss_mb - model_rss_mb`).
* **Parallel CI Execution (`pytest-xdist`):** Configured with `-n auto` to distribute physics rollouts across isolated OS worker processes while tagging artifacts with `PYTEST_XDIST_WORKER` to prevent file collisions.

---

## Quickstart (Local Development)

### 1. Install in Editable Mode
```bash
pip install -e .
```

### 2. Run the Regression & Perturbation Suite
By default, the harness targets `boston_dynamics_spot/scene.xml`:
```bash
pytest
```
* **First run:** Seeds a golden baseline JSON under `baselines/` if none exists.
* **Subsequent runs:** Asserts determinism (`atol=1e-12`), real-time speed (`RTF >= 1.0`), step latency (`p99 < 2.0 ms`), fall stability, and KPI parity against `baselines/`.

To test against another `mujoco_menagerie` robot (e.g., Unitree Go2):
```bash
MUJOCO_MODEL_PATH=assets/mujoco_menagerie/unitree_go2/scene.xml pytest
```

### 3. Generate MP4 Replay Artifacts or Launch Interactive 3D Viewer
* **Headless MP4 replay export (saves to `artifacts/`):**
  ```bash
  RECORD_VIDEO=1 pytest tests/test_perturbations.py
  ```
* **Interactive desktop 3D viewer:**
  ```bash
  python scripts/visualize_episode.py
  ```

---

## Running in Docker (Headless CI Mode)

Build the headless container image (`MUJOCO_GL=osmesa` preconfigured):
```bash
docker build -t mujoco-sim-harness .
```

Run the suite while mounting `baselines/` and `artifacts/` so generated snapshots and telemetry logs persist on the host:
```bash
docker run --rm \
  -v "\$(pwd)/baselines:/app/baselines" \
  -v "\$(pwd)/artifacts:/app/artifacts" \
  mujoco-sim-harness
```

---

## Tracked Telemetry & Compute KPIs

| Metric | Source | Purpose |
| :--- | :--- | :--- |
| **Determinism (`qpos`/`qvel`)** | `test_regression.py` | Verifies identical trajectory rollouts (`atol=1e-12`) across clean `"home"` keyframe resets. |
| **Base Height & Quaternion Tilt** | `telemetry.py` | Detects falls without Euler gimbal lock via $\cos(\theta) = 1 - 2(x^2 + y^2)$. |
| **Actuator Saturation Ratio** | `telemetry.py` | Flags joints hitting $\ge 98\%$ force/control limits even when the robot remains upright. |
| **Mechanical Energy (J)** | `telemetry.py` | Integrates $\sum |\tau \cdot \dot{q}| \, \Delta t$ across actuators to catch efficiency regressions. |
| **Real-Time Factor (RTF)** | `profiler.py` | Ensures `sim_time / wall_time >= 1.0` so controllers meet onboard real-time budgets. |
| **p99 Step Latency & RSS Delta** | `profiler.py` | Catches worst-case physics jitter (`p99_step_ms`) and per-episode memory leaks (`peak_rss_mb - model_rss_mb`). |
