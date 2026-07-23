"""Charge config.yaml et le rend accessible au reste du programme."""

from pathlib import Path
import yaml

CONFIG_PATH = Path(__file__).parent / "config.yaml"
TOOL_PROFILES_DIR = Path(__file__).parent / "tool_profiles"


def load_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_active_tool_dir(cfg: dict = None) -> Path:
    """
    Retourne le dossier config/tool_profiles/<active_tool>/ de l'outil
    actuellement actif -- c'est ici que vivent tray_slots.json,
    all_slots_cartesian.json, pixel_to_robot_calibration.npz et
    pixel_to_robot_corrections.json POUR CET OUTIL SPÉCIFIQUE.
    """
    if cfg is None:
        cfg = load_config()
    tool_dir = TOOL_PROFILES_DIR / cfg["active_tool"]
    tool_dir.mkdir(parents=True, exist_ok=True)
    return tool_dir


def get_active_tcp_offset_z_mm(cfg: dict = None) -> float:
    """Retourne le décalage TCP (mm) configuré pour l'outil actif."""
    if cfg is None:
        cfg = load_config()
    return cfg["tool_profiles"][cfg["active_tool"]].get("tcp_offset_z_mm", 0.0)
