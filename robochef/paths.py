"""File locations for RoboChef, anchored to this file so any working directory works."""

from pathlib import Path

ROBOCHEF_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROBOCHEF_DIR.parent

ASSETS_DIR = ROBOCHEF_DIR / "assets"
BASE_SCENE_XML = ASSETS_DIR / "kitchen_base.xml"
CONFIG_DIR = ROBOCHEF_DIR / "config"
SCENE_CONFIG = CONFIG_DIR / "scene.yaml"

MODELS_DIR = ROBOCHEF_DIR / "models"
LOGS_DIR = ROBOCHEF_DIR / "logs"
VIDEOS_DIR = ROBOCHEF_DIR / "videos"
