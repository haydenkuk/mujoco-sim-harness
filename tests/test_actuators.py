import numpy as np
import pytest


from src.telemetry import TelemetryAnalyzer


def test_actuator_sinusoidal_tracking(sim, artifact_dir):
    base_ctrl = sim.model.key_ctrl[0].copy() if sim.model.nkey > 0 else np.zeros(sim.model.nu)
    ctrl_min = sim.model.actuator_ctrlrange[:, 0]
    ctrl_max = sim.model.actuator_ctrlrange[:, 1]

    def sine_wave_controller(model, data, sim_t: float) -> np.ndarray:
        offset = 0.12 * np.sin(2.0 * np.pi * 1.5 * sim_t)
        target = base_ctrl + offset
        limited = model.actuator_ctrllimited.astype(bool)
        target[limited] = np.clip(
            target[limited],
            ctrl_min[limited],
            ctrl_max[limited]
        )
        return target
    
    raw_log, perf = sim.run_episode(
        duration_s=2.5,
        control_fn=sine_wave_controller,
        
    )
    analyzer = TelemetryAnalyzer(sim.model)
    report = analyzer.evaluate(
        scenario_name="actuator_sine_tracking",
        raw_log=raw_log,
    )
    report.save_json(artifact_dir / "actuator_sine_tracking.json")
    assert report.mean_tracking_rmse < 0.25, f"High joint tracking RMSE: {report.mean_tracking_rmse}"
    assert perf.rtf >= 1.0, f"Real-time violation: RTF={perf.rtf:.2f}"
    

def test_actuator_step_response_and_limits(sim, artifact_dir):
    base_ctrl = sim.model.key_ctrl[0].copy() if sim.model.nkey > 0 else np.zeros(sim.model.nu)
    ctrl_min = sim.model.actuator_ctrlrange[:, 0]
    ctrl_max = sim.model.actuator_ctrlrange[:, 1]

    def step_controller(model, data, sim_t: float) -> np.ndarray:
        target = base_ctrl.copy()
        if sim_t >= 0.5:
            target += 0.20
        limited = model.actuator_ctrllimited.astype(bool)
        target[limited] = np.clip(
            target[limited],
            ctrl_min[limited],
            ctrl_max[limited],
        )
        return target

    raw_log, perf = sim.run_episode(
        duration_s=2.0,
        control_fn=step_controller,
    )
    analyzer = TelemetryAnalyzer(sim.model)
    report = analyzer.evaluate(
        scenario_name="actuator_step_response",
        raw_log=raw_log,
    )
    report.save_json(artifact_dir / "actuator_step_response.json")
    assert np.isfinite(report.total_mechanical_energy_j)
    assert perf.peak_rss_mb < 512.0, f"Memory footprint exceeded 512MB: {perf.peak_rss_mb:.1f}MB"