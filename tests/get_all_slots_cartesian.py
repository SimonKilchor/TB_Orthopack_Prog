"""
Déplace le robot vers les 32 positions articulaires enseignées
(tray_slots.json) et lit la position cartésienne (X, Y, Z) résultante
à chacune -- à faire plateau et outil RETIRÉS du robot pour ce test
(aucun risque de collision avec le plateau/les arcs).

Ces 32 couples (pixel, cartésien) serviront à calculer la
transformation géométrique (homographie) permettant de convertir une
position détectée par vision (en pixels) en position réelle pour le
robot -- avec 32 points plutôt que 4, l'ajustement est bien plus
robuste (moindres carrés sur l'ensemble, pas juste une solution exacte
sur 4 points).

Utilisation :
    python -m tests.get_all_slots_cartesian
"""

import sys
import json
import time
import logging
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

from config.loader import load_config, get_active_tool_dir, get_active_tcp_offset_z_mm
from hardware.robot_lite6 import RobotLite6
from logic.tray_grid import load_taught_slots

SAFE_POSITION_PATH = Path(__file__).resolve().parent.parent / "config" / "safe_position.json"

PAUSE_BETWEEN_MOVES_S = 0.5


def load_safe_position():
    with open(SAFE_POSITION_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    cfg = load_config()
    tool_dir = get_active_tool_dir(cfg)
    output_path = tool_dir / "all_slots_cartesian.json"

    print(f"Outil actif : {cfg['active_tool']}")
    slots = load_taught_slots()
    safe_position = load_safe_position()

    print(f"{len(slots)} positions à scanner (plateau et outil doivent être retirés).")
    input("Confirme que le plateau et l'outil sont bien retirés, puis appuie sur Entrée...")

    robot = RobotLite6(
        ip=cfg["network"]["robot_lite6"]["ip"], speed=20, acc=60,
        tcp_offset_z_mm=get_active_tcp_offset_z_mm(cfg),
    )
    print("Connexion et activation du robot...")
    if not robot.connect():
        print("Échec de connexion. Vérifie qu'UFactory Studio n'est pas déjà connecté.")
        return

    results = {}

    print("\nPassage par la position sûre avant de commencer...")
    robot.move_to_joints(safe_position, wait=True)

    try:
        for i, slot in enumerate(slots):
            case_id = slot.slot_id
            print(f"Case {case_id} ({i + 1}/{len(slots)})...", end=" ")

            ok = robot.move_to_joints(slot.joint_position, wait=True)
            if not ok:
                print("échec du mouvement.")
                continue

            time.sleep(PAUSE_BETWEEN_MOVES_S)
            pos = robot.get_position()
            if pos is None:
                print("échec de lecture de la position.")
                continue

            x, y, z, roll, pitch, yaw = pos
            print(f"x={x:.1f}, y={y:.1f}, z={z:.1f}")
            results[case_id] = {"x": x, "y": y, "z": z}

    except KeyboardInterrupt:
        print("\nInterrompu par l'utilisateur -- sauvegarde des résultats obtenus jusqu'ici.")

    print("\nRetour à la position sûre...")
    robot.move_to_joints(safe_position, wait=True)
    robot.close()

    OUTPUT_PATH = output_path
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\n{len(results)}/{len(slots)} case(s) enregistrée(s) : {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
