import mujoco
import numpy as np
import imageio.v2 as imageio


from pathlib import Path
from src.profiler import SimulationProfiler, ProfileMetrics

# nu = robot motor count
# timestep = 0.002 seconds = 500 ticks per simulated second
# qpos = current position
# qvel = current velocity
# xfrc_applied = pushing/twisting force

class HeadlessSimulator:
  
  def __init__(self, xml_path: str | Path):
    self.xml_path = str(xml_path)
    self.model = mujoco.MjModel.from_xml_path(self.xml_path)
    self.data = mujoco.MjData(self.model)
    self.profiler = SimulationProfiler()


  @property
  def root_body_name(self) -> str:
    for body_id in range(1, self.model.nbody):
      name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, body_id)
      if name:
        return name
    raise ValueError("Model has no named dynamic bodies beyond 'world'.")
  
  
  def reset(self, keyframe: str | None = None) -> None:
    mujoco.mj_resetData(self.model, self.data)
    if keyframe is not None:
      key_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, keyframe)
      if key_id >= 0:
        mujoco.mj_resetDataKeyframe(self.model, self.data, key_id)
    mujoco.mj_forward(self.model, self.data)
  
  
  def apply_external_wrench(
    self,
    body_name: str,
    force: np.ndarray,
    torque: np.ndarray | None = None
  ) -> None:
    if not body_name:
      raise ValueError("body_name must be a non-empty string.")
    body_id = mujoco.mj_name2id(
      self.model,
      mujoco.mjtObj.mjOBJ_BODY,
      body_name
    )
    if body_id < 0:
      raise ValueError(f"Body '{body_name}' not found in model.")
    self.data.xfrc_applied[body_id, :3] = force
    if torque is not None:
      self.data.xfrc_applied[body_id, 3:] = torque
    
  
  def clear_external_wrenches(self) -> None:
    self.data.xfrc_applied[:] = 0.0
    
  
  def run_episode(
    self,
    duration_s: float,
    control_fn=None,
    perturbation_fn=None,
  ) -> tuple[list[dict], ProfileMetrics]:
    steps = int(duration_s / self.model.opt.timestep)
    start_sim_t = self.data.time
    telemetry_log = []
    
    self.profiler.start()
    for _ in range(steps):
      sim_t = self.data.time
      if perturbation_fn is not None:
        perturbation_fn(self, sim_t)
      if control_fn is not None:
        self.data.ctrl[:] = control_fn(self.model, self.data, sim_t)
      
      self.profiler.begin_step()
      mujoco.mj_step(self.model, self.data)
      self.profiler.end_step()

      telemetry_log.append({
        "time": self.data.time,
        "qpos": self.data.qpos.copy(),
        "qvel": self.data.qvel.copy(),
        "ctrl": self.data.ctrl.copy(),
        "actuator_force": self.data.actuator_force.copy(),
      })
        
    elapsed_sim_t = self.data.time - start_sim_t
    metrics = self.profiler.stop(total_sim_time_s=elapsed_sim_t)
    return telemetry_log, metrics