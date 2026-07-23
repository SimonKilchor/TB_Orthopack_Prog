"""
Déplace le robot vers les 4 coins du plateau (positions articulaires
déjà enseignées dans tray_slots.json) et lit la position cartésienne
(X, Y) résultante à chaque coin.

Ces 4 couples (pixel, cartésien) serviront à calculer la transformation
géométrique (homographie) permettant de convertir une position
détectée par vision (en pixels) en position réelle pour le robot.

ATTENTION : ceci déplace réellement le robot. Vérifie que rien
n'obstrue sa trajectoire avant de lancer, et reste prêt à couper si un
mouvement semble anormal.

Utilisation :
    python -m tests.get_corner_cartesian
"""

import sys
import json
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config.loader import load_config
from hardware.robot_lite6 import RobotLite6
from logic.tray_grid import load_taught_slots

CORNER_CASES = [0, 3, 28, 31]
OUTPUT_PATH = Path(__file__).resolve().parent.parent / "config" / "corner_calibration_points.json"
SAFE_POSITION_PATH = Path(__file__).resolve().parent.parent / "config" / "safe_position.json"


def load_safe_position():
    with open(SAFE_POSITION_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    cfg = load_config()
    slots = {s.slot_id: s for s in load_taught_slots()}
    safe_position = load_safe_position()

    robot = RobotLite6(ip=cfg["network"]["robot_lite6"]["ip"], speed=15, acc=50)
    print("Connexion et activation du robot...")
    if not robot.connect():
        print("Échec de connexion. Vérifie qu'UFactory Studio n'est pas déjà connecté.")
        return

    results = {}

    print("\nPassage par la position sûre avant de commencer...")
    robot.move_to_joints(safe_position, wait=True)

    for case_id in CORNER_CASES:
        slot = slots.get(case_id)
        if slot is None:
            print(f"Case {case_id} introuvable dans tray_slots.json, ignorée.")
            continue

        input(f"\n>> Appuie sur Entrée pour déplacer le robot vers la case {case_id} "
              f"(en passant par la position sûre)...")

        ok = robot.move_to_joints(slot.joint_position, wait=True)
        if not ok:
            print(f"Échec du mouvement vers la case {case_id}.")
            continue

        pos = robot.get_position()
        if pos is None:
            print(f"Échec de lecture de la position pour la case {case_id}.")
            continue

        x, y, z, roll, pitch, yaw = pos
        print(f"Case {case_id} -> position cartésienne : x={x:.1f}, y={y:.1f}, z={z:.1f}")
        results[case_id] = {"x": x, "y": y, "z": z}

        print("Retour à la position sûre avant le prochain coin...")
        robot.move_to_joints(safe_position, wait=True)

    robot.close()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\n{len(results)}/{len(CORNER_CASES)} coin(s) enregistré(s) : {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
