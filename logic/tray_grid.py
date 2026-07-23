"""
Charge les 32 positions articulaires du plateau, enseignées
manuellement au robot -- SPÉCIFIQUES À L'OUTIL ACTUELLEMENT MONTÉ
(cf. config.yaml -> active_tool). Une pince plus longue ou plus
courte change la géométrie réelle, donc chaque outil a son propre
jeu de 32 positions dans config/tool_profiles/<active_tool>/.

Contrairement à une grille calculée automatiquement (origine + pas),
chaque position ici a été relevée à la main via UFactory Studio, pour
garantir que le robot suit toujours une trajectoire sûre entre les
cases sans risquer de heurter la caméra ou le portique.
"""

import json
import logging
from pathlib import Path

from logic.tray_state import TraySlot
from config.loader import load_config, get_active_tool_dir

logger = logging.getLogger(__name__)


def load_taught_slots(path: Path = None) -> list[TraySlot]:
    """
    Charge les positions enseignées pour l'outil actif (ou un chemin
    explicite si fourni) et retourne la liste des 32 TraySlot (sans
    numéro d'arc, à remplir lors du scan).
    """
    if path is None:
        cfg = load_config()
        path = get_active_tool_dir(cfg) / "tray_slots.json"

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    slots = []
    for case_id_str, joint_position in data.items():
        slots.append(TraySlot(slot_id=int(case_id_str), joint_position=joint_position))

    slots.sort(key=lambda s: s.slot_id)

    expected = set(range(32))
    found = {s.slot_id for s in slots}
    missing = expected - found
    if missing:
        logger.warning(f"Cases manquantes dans {path} : {sorted(missing)}")

    logger.info(f"{len(slots)} positions de case chargées depuis {path}")
    return slots


if __name__ == "__main__":
    slots = load_taught_slots()
    for s in slots[:3]:
        print(f"Case {s.slot_id} : {s.joint_position}")
    print("...")
    print(f"Total : {len(slots)} cases")
