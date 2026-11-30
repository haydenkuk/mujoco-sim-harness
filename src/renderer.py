import imageio.v2 as imageio
import mujoco
import numpy as np


from pathlib import Path


def render_trajectory_video(
    xml_path: str | Path,
    telemetry_log: list[dict[str, np.ndarray]],
    output_path: str | Path,
    fps: int = 30,
    width: int = 640,
    height: int = 480,
) -> Path:
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    
    render_every = max(1, int(round(1.0 / (fps * model.opt.timestep))))
    frames = []
    
    renderer = mujoco.Renderer(model, height=height, width=width)
    try:
        for step_idx in range(0, len(telemetry_log), render_every):
            data.qpos[:] = telemetry_log[step_idx]["qpos"]
            mujoco.mj_forward(model, data)
            renderer.update_scene(data)
            frames.append(renderer.render())
    finally:
        renderer.close()
    
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out, frames, fps=fps)
    return out