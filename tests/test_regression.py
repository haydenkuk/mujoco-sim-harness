import json
import os
import numpy as np
import pytest

from pathlib import Path
from src.renderer import render_trajectory_video
from src.telemetry import TelemetryAnalyzer


BASELINE_DIR = Path("baselines")


def _reference_policy(model, data, sim_t: float) -> np.ndarray:
    base = model.key_ctrl[0].copy() if model.nkey > 0 else np.zeros(model.nu)
    wave = 0.08 * np.sin(2.0 * np.pi * 1.0 * sim_t)
    target = base + wave
    limited = model.actuator_ctrllimited.astype(bool)
    target[limited] = np.clip(
        target[limited],
        model.actuator_ctrlrange[limited, 0],
        model.actuator_ctrlrange[limited, 1],
    )
    return target


def test_simulation_determinism(sim):
    sim.reset(keyframe="home")
    log_a, _ = sim.run_episode(
        duration_s=1.5,
        control_fn=_reference_policy,
    )
    sim.reset(keyframe="home")
    log_b, _ = sim.run_episode(
        duration_s=1.5,
        control_fn=_reference_policy,
    )
    np.testing.assert_allclose(
        log_a[-1]["qpos"],
        log_b[-1]["qpos"],
        rtol=0.0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        log_a[-1]["qvel"],
        log_b[-1]["qvel"],
        rtol=0.0,
        atol=1e-12,
    )
    

def test_telemetry_and_rtf_regression(sim, artifact_dir):
    robot_name = Path(sim.xml_path).parent.name
    worker_id = os.getenv("PYTEST_XDIST_WORKER", "master")
    
    raw_log, perf = sim.run_episode(
        duration_s=2.0,
        control_fn=_reference_policy,
    )
    analyzer = TelemetryAnalyzer(sim.model)
    report = analyzer.evaluate(
        scenario_name=f"{robot_name}_regression",
        raw_log=raw_log,
    )
    report.save_json(artifact_dir / f"{robot_name}_regression_{worker_id}.json")
    
    assert perf.rtf >= 1.0, f"RTF regression: {perf.rtf:.2f} < 1.0"
    assert perf.p99_step_ms < 2.0, f"Step latency p99 spike: {perf.p99_step_ms:.3f} ms"
    assert perf.peak_sim_rss_mb < 50, f"Memory regression: {perf.peak_sim_rss_mb:.1f} MB"                                                                                   
    
    BASELINE_DIR.mkdir(parents=True, exist_ok=True)
    baseline_file = BASELINE_DIR / f"{robot_name}_baseline.json"

    current_kpis = {
        "min_base_height_m": report.min_base_height_m,
        "max_tilt_deg": report.max_tilt_deg,
        "mean_tracking_rmse": report.mean_tracking_rmse,
        "total_mechanical_energy_j": report.total_mechanical_energy_j,
    }
    
    if not baseline_file.exists():
        baseline_file.write_text(json.dumps(current_kpis, indent=2))
        pytest.skip(f"Seeded new golden baseline at {baseline_file}")
        
    expected = json.loads(baseline_file.read_text())
    assert not report.fell_over, "Regression failure: robot fell during baseline trajectory"
    assert report.min_base_height_m == pytest.approx(expected["min_base_height_m"], abs=0.01)
    assert report.mean_tracking_rmse <= expected["mean_tracking_rmse"] * 1.15 + 1e-4
    assert report.total_mechanical_energy_j == pytest.approx(
        expected["total_mechanical_energy_j"], rel=0.15, abs=0.5,
    )


def test_lateral_impulse_recovery(sim, artifact_dir):
    robot_name = Path(sim.xml_path).parent.name
    worker_id = os.getenv("PYTEST_XDIST_WORKER", "master")
    root_body = sim.root_body_name
    
    def _lateral_push(simulator, sim_t: float) -> None:
        if 0.5 <= sim_t <= 0.7:
            simulator.apply_external_wrench(
                body_name=root_body,
                force=np.array([0.0, 50.0, 0.0]),
            )
        else:
            simulator.clear_external_wrenches()

    raw_log, _ = sim.run_episode(
        duration_s=2.0,
        control_fn=_reference_policy,
        perturbation_fn=_lateral_push,
    )
    
    analyzer = TelemetryAnalyzer(sim.model)
    report = analyzer.evaluate(
        scenario_name=f"{robot_name}_lateral_push",
        raw_log=raw_log
    )
    report.save_json(artifact_dir / f"{robot_name}_lateral_push_{worker_id}")
    
    if report.fell_over or os.getenv("RECORD_VIDEO") == "1":
        render_trajectory_video(
            xml_path=sim.xml_path,
            telemetry_log=raw_log,
            output_path=artifact_dir / f"{robot_name}_lateral_push_{worker_id}.mp4",
        )

    assert not report.fell_over, (
        f"Robot fell under lateral push (min_z={report.min_base_height_m})m, "
        f"max_title={report.max_tilt_deg} deg"
    )