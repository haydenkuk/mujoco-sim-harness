import json
import os
import pytest


from pathlib import Path
from src.simulator import HeadlessSimulator


ROOT_PATH = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = ROOT_PATH / "assets" / "mujoco_menagerie" / "boston_dynamics_spot" / "scene.xml"


@pytest.fixture(scope="function")
def sim() -> HeadlessSimulator:
    model_path = Path(os.getenv("MUJOCO_MODEL_PATH", DEFAULT_MODEL_PATH))
    if not model_path.exists():
        pytest.fail(f"MuJoCo model not found at {model_path}. Set MUJOCO_MODEL_PATH.")
    simulator = HeadlessSimulator(xml_path=model_path)
    simulator.reset(keyframe="home")
    return simulator


@pytest.fixture(scope="session")
def artifact_dir() -> Path:
    out = Path("artifacts")
    out.mkdir(parents=True, exist_ok=True)
    return out