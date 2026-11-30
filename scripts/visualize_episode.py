# Visualize simulation episodes, default: boston_dynamics_spot

import time
import mujoco
import mujoco.viewer
import numpy as np


from pathlib import Path
from src.simulator import HeadlessSimulator
from tests.test_regression import _reference_policy


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCENE = REPO_ROOT / "assets" / "mujoco_menagerie" / "boston_dynamics_spot" / "scene.xml"


def main():
    sim = HeadlessSimulator(DEFAULT_SCENE)
    sim.reset(keyframe="home")
    root_body = sim.root_body_name
    
    with mujoco.viewer.launch_passive(sim.model, sim.data) as viewer:
        start_wall = time.perf_counter()
        
        while viewer.is_running() and sim.data.time < 3.0:
            sim_t = sim.data.time
            
            if 0.5 <= sim_t <= 0.7:
                sim.apply_external_wrench(
                    root_body,
                    np.array([0.0, 50.0, 0.0]),
                )
            else:
                sim.clear_external_wrenches()
            
            sim.data.ctrl[:] = _reference_policy(sim.model, sim.data, sim_t)
            mujoco.mj_step(sim.model, sim.data)
            
            viewer.sync()
            time_until_next_step = sim.model.opt.timestep - (time.perf_counter() - start_wall)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)
            start_wall = time.perf_counter()


if __name__=="__main__":
    main()