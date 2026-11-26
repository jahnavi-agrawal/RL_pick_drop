"""Central file locations for the pick-and-lift project.

Every path is anchored to this file, so scripts work no matter which
directory they are launched from.
"""

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
REPO_ROOT = PROJECT_DIR.parent

SCENE_XML = PROJECT_DIR / "assets" / "panda_pick_place.xml"

DATA_DIR = PROJECT_DIR / "data"
GRASP_Q = DATA_DIR / "grasp_q.npy"
PREGRASP_Q = DATA_DIR / "pregrasp_q.npy"

RUNS_DIR = PROJECT_DIR / "runs"
LOGS_DIR = PROJECT_DIR / "logs"
DEFAULT_RUN = "panda_grasp_lift_v1"
