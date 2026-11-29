from __future__ import annotations


import json
import mujoco
import numpy as np


from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class JointKPI:
    name: str
    rmse_error: float
    max_abs_error: float
    peak_torque: float
    rms_torque: float
    saturation_ratio: float
    mechanical_energy_j: float
    

@dataclass
class EpisodeKPIReport:
    scenario_name: str
    duration_s: float
    num_steps: int
    fell_over: bool
    min_base_height_m: float
    max_tilt_deg: float
    total_mechanical_energy_j: float
    mean_tracking_rmse: float
    max_saturation_ratio: float
    joints: dict[str, JointKPI] = field(default_factory=dict)
    
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
    
    
    def save_json(self, output_path: str | Path) -> None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))


class TelemetryAnalyzer:
    
    def __init__(
        self,
        model: mujoco.MjModel,
        min_valid_base_z: float = 0.20,
        max_tilt_deg: float = 45.0,
    ) -> None:
        self.model = model
        self.dt = float(model.opt.timestep)
        self.min_valid_base_z = min_valid_base_z
        self.max_tilt_deg = max_tilt_deg
        self._has_free_joint = (
            model.njnt > 0 and model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE
        )
        self._actuator_map = self._build_actuator_mapping()
        
    
    def _build_actuator_mapping(self) -> list[dict[str, Any]]:
        mappings = []
        for act_id in range(self.model.nu):
            act_name = mujoco.mj_id2name(
                self.model,
                mujoco.mjtObj.mjOBJ_ACTUATOR,
                act_id
            ) or f"act_{act_id}"
            jnt_id = int(self.model.actuator_trnid[act_id, 0])
            qpos_adr = int(self.model.jnt_qposadr[jnt_id]) if jnt_id >= 0 else -1
            dof_adr = int(self.model.jnt_dofadr[jnt_id]) if jnt_id >= 0 else -1
            
            if self.model.actuator_forcelimited[act_id]:
                max_limit = float(np.max(np.abs(self.model.actuator_forcerange[act_id])))
            elif self.model.actuator_ctrllimited[act_id]:
                max_limit = float(np.max(np.abs(self.model.actuator_ctrlrange[act_id])))
            else:
                max_limit = np.inf
            
            mappings.append({
                "act_id": act_id,
                "name": act_name,
                "qpos_adr": qpos_adr,
                "dof_adr": dof_adr,
                "max_limit": max_limit,
            })
        return mappings

    
    @staticmethod
    def _quat_tilt_deg(quat_wxyz: np.ndarray) -> np.ndarray:
        w, x, y, z = quat_wxyz[:, 0], quat_wxyz[:, 1], quat_wxyz[:, 2], quat_wxyz[:, 3]
        cos_tilt = np.clip(1.0 - 2.0 * (x**2 + y**2), -1.0, 1.0)
        return np.degrees(np.arccos(cos_tilt))
    

    def evaluate(
        self,
        scenario_name: str,
        raw_log: list[dict[str, np.ndarray]]
    ) -> EpisodeKPIReport:
        if not raw_log:
            raise ValueError("Cannot evaluate empty telemetry log.")

        num_steps = len(raw_log)
        duration_s = num_steps * self.dt
        
        qpos_arr = np.asarray([step["qpos"] for step in raw_log])
        qvel_arr = np.asarray([step["qvel"] for step in raw_log])
        ctrl_arr = np.asarray([step["ctrl"] for step in raw_log])
        force_arr = np.asarray([step["actuator_force"] for step in raw_log])

        if self._has_free_joint:
            base_z = qpos_arr[:, 2]
            base_quat = qpos_arr[:, 3:7]
            tilts = self._quat_tilt_deg(base_quat)

            min_base_z = float(np.min(base_z))
            max_tilt = float(np.max(tilts))
            fell_over = bool(
                (min_base_z < self.min_valid_base_z) or
                (max_tilt > self.max_tilt_deg)
            )
        else:
            min_base_z = 0.0
            max_tilt = 0.0
            fell_over = False
        
        joint_kpis: dict[str, JointKPI] = {}
        for info in self._actuator_map:
            idx = info["act_id"]
            name = info["name"]
            qpos_adr = info["qpos_adr"]
            dof_adr = info["dof_adr"]
            max_limit = info["max_limit"]

            cmd = ctrl_arr[:, idx]
            forces = force_arr[:, idx]
                
            if qpos_adr >= 0:
                actual_pos = qpos_arr[:, qpos_adr]
                err = cmd - actual_pos
                rmse = float(np.sqrt(np.mean(err**2)))
                max_err = float(np.max(np.abs(err)))
            else:
                rmse, max_err = 0.0, 0.0
            
            peak_torque = float(np.max(np.abs(forces)))
            rms_torque = float(np.sqrt(np.mean(forces**2)))

            if np.isfinite(max_limit) and max_limit > 0:
                saturated_steps = np.sum(np.abs(forces) >= 0.98 * max_limit)
                sat_ratio = float(saturated_steps / num_steps)
            else:
                sat_ratio = 0.0
            
            if dof_adr >= 0:
                vel = qvel_arr[:, dof_adr]
                energy_j = float(np.sum(np.abs(forces * vel)) * self.dt)
            else:
                energy_j = 0.0
            
            joint_kpis[name] = JointKPI(
                name=name,
                rmse_error=round(rmse, 5),
                max_abs_error=round(max_err, 5),
                peak_torque=round(peak_torque, 4),
                rms_torque=round(rms_torque, 4),
                saturation_ratio=round(sat_ratio, 4),
                mechanical_energy_j=round(energy_j, 4),
            )
        
        total_energy = sum(j.mechanical_energy_j for j in joint_kpis.values())
        mean_rmse = float(np.mean([j.rmse_error for j in joint_kpis.values()]))
        max_sat = max((j.saturation_ratio for j in joint_kpis.values()), default=0.0)
        return EpisodeKPIReport(
            scenario_name=scenario_name,
            duration_s=round(duration_s, 4),
            num_steps=num_steps,
            fell_over=fell_over,
            min_base_height_m=round(min_base_z, 4),
            max_tilt_deg=round(max_tilt, 2),
            total_mechanical_energy_j=round(total_energy, 4),
            mean_tracking_rmse=round(mean_rmse, 5),
            max_saturation_ratio=round(max_sat, 4),
            joints=joint_kpis,
        )