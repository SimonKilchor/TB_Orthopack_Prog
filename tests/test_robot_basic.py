"""
Test minimal du robot Lite 6 -- connexion + activation UNIQUEMENT.

Ne fait AUCUN mouvement volontairement (station pas encore finalisée).
Objectif : vérifier que le robot répond, s'active sans erreur, et lire
sa position actuelle pour information.

Utilisation :
    python -m tests.test_robot_basic
"""

import logging
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config.loader import load_config
from hardware.robot_lite6 import RobotLite6

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def main():
    cfg = load_config()
    robot = RobotLite6(ip=cfg["network"]["robot_lite6"]["ip"])

    print("Connexion et activation du robot (aucun mouvement ne sera effectué)...")
    if not robot.connect():
        print("Échec de connexion/activation. Vérifie l'IP et qu'UFactory Studio n'est pas déjà connecté.")
        return

    print("\n=== Robot connecté et activé avec succès ===")

    # Vérification des codes d'erreur/warning du robot
    code_err = robot.arm.error_code
    code_warn = robot.arm.warn_code
    print(f"Code erreur : {code_err} (0 = OK)")
    print(f"Code warning : {code_warn} (0 = OK)")

    # Lecture de la position actuelle, sans bouger le robot
    pos = robot.get_position()
    if pos:
        print(f"Position actuelle du TCP (x, y, z, roll, pitch, yaw) : {pos}")

    print("\nAucun mouvement n'a été demandé. Le robot reste où il est.")
    robot.close()


if __name__ == "__main__":
    main()
