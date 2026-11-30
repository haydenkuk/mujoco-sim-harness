import os
import mujoco
import numpy as np
import pytest


from src.telemetry import TelemetryAnalyzer
from pathlib import Path
from src.renderer import render_trajectory_video


record: str | None = os.getenv("RECORD_VIDEO")
worker_id = os.getenv("PYTEST_XDIST_WORKER", "master")


def _video_path(
    artifact_dir: Path,
    robot_name: str,
    scenario_name: str,
    worker_id: str
) -> Path:
    return artifact_dir / f"{robot_name}_{scenario_name}_{worker_id}.mp4"


def standing_pd_controller(model, data, sim_t: float) -> np.ndarray:
    if model.nkey > 0:
        return model.key_ctrl[0].copy()
    return np.zeros(model.nu)


def _find_floor_geom_id(model) -> int:
    floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    if floor_id >= 0:
        return floor_id
    plane_ids = np.where(model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE)[0]
    if len(plane_ids) > 0:
        return int(plane_ids[0])
    raise ValueError("No floor/plane geom found in model.")


@pytest.mark.parametrize(
    "scenario_name, force_vec, push_start_s, push_duration_s",
    [
        ("lateral_push_light", np.array([0.0, 80.0, 0.0]), 1.0, 0.2),
        ("lateral_push_heavy", np.array([0.0, 150.0, 0.0]), 1.0, 0.25),
        ("frontal_impulse", np.array([-120.0, 0.0, 0.0]), 1.2, 0.2),
        ("diagonal_shove", np.array([90.0, 90.0, -20.0]), 1.0, 0.25),
    ],
)
def test_external_wrench_recovery(
    sim,
    artifact_dir,
    scenario_name: str,
    force_vec: np.ndarray,
    push_start_s: float,
    push_duration_s: float,
):
    target_body = sim.root_body_name
    robot_name = Path(sim.xml_path).parent.name
    
    def perturbation_hook(simulator, sim_t: float):
        if push_start_s <= sim_t <= (push_start_s + push_duration_s):
            simulator.apply_external_wrench(
                body_name=target_body,
                force=force_vec,
            )
        else:
            simulator.clear_external_wrenches()
    
    raw_log, perf = sim.run_episode(
        duration_s=3.0,
        control_fn= standing_pd_controller,
        perturbation_fn=perturbation_hook,
    )
    analyzer = TelemetryAnalyzer(
        sim.model,
        min_valid_base_z=0.35,
        max_tilt_deg=40.0,
    )
    report = analyzer.evaluate(
        scenario_name=scenario_name,
        raw_log=raw_log,
    )
    report.save_json(artifact_dir / f"{scenario_name}_telemetry.json")
    
    if record == "1" or report.fell_over:
        render_trajectory_video(
            xml_path=sim.xml_path,
            telemetry_log=raw_log,
            output_path=_video_path(
                artifact_dir,
                robot_name,
                scenario_name,
                worker_id,
            ),
        )

    assert not report.fell_over, (
        f"[{scenario_name}] Robot fell! min_z={report.min_base_height_m}m, "
        f"max_tilt={report.max_tilt_deg}deg"
    )
    assert report.max_saturation_ratio < 0.20, (
        f"[{scenario_name}] Actuator saturation too high: {report.max_saturation_ratio:.1%}"
    )
    assert perf.rtf >= 1.0, f"[{scenario_name}] Dropped below real-time: RTF={perf.rtf:.2f}"
    assert perf.p99_step_ms < 2.0, f"[{scenario_name}] Step latency spike: p99={perf.p99_step_ms:.3f}ms"
    

def test_low_friction_surface_slip(sim, artifact_dir):
    robot_name = Path(sim.xml_path).parent.name
    floor_geom_id = _find_floor_geom_id(sim.model)
    original_friction = sim.model.geom_friction[floor_geom_id].copy()
    
    def slip_perturbation(simulator, sim_t: float):
        if 1.0 <= sim_t <= 2.0:
            simulator.model.geom_friction[floor_geom_id, 0] = 0.08
        else:
            simulator.model.geom_friction[floor_geom_id] = original_friction
    
    try:
        raw_log, perf = sim.run_episode(
            duration_s=3.0,
            control_fn=standing_pd_controller,
            perturbation_fn=slip_perturbation,
        )
    finally:
        sim.model.geom_friction[floor_geom_id] = original_friction
    
    analyzer = TelemetryAnalyzer(
        sim.model,
        min_valid_base_z=0.20,
        max_tilt_deg=35.0,
    )
    report = analyzer.evaluate(
        scenario_name="low_friction_slip",
        raw_log=raw_log,
    )
    report.save_json(artifact_dir / "low_friction_slip_telemetry.json")
    
    if record == "1" or report.fell_over:
        render_trajectory_video(
            xml_path=sim.xml_path,
            telemetry_log=raw_log,
            output_path=_video_path(
                artifact_dir,
                robot_name,
                scenario_name="low_friction_surface_slip",
                worker_id=worker_id,
            )
        )
    assert not report.fell_over
    assert perf.rtf >= 1.0