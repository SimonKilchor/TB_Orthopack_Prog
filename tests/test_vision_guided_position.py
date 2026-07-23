"""
Test bout-en-bout, sur UNE case.

Séquence exacte :
    1. Robot -> position OCR (hors du champ de la caméra)
    2. Capture de l'image du plateau (le robot ne gêne pas la vue)
    3. Détection de la position réelle de l'arc dans la case indiquée
    4. Robot -> sortie OCR (transit)
    5. Robot -> position sûre (centre plateau)
    6. Robot -> survol de l'arc détecté (+25mm, ne descend pas)
    7. Robot -> position sûre (centre plateau)
    8. Robot -> sortie OCR (transit)
    9. Robot -> position OCR (rangé, hors champ, prêt pour le prochain cycle)

Utilisation :
    python -m tests.test_vision_guided_position <case_id>
"""

import sys
import json
import logging
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

from config.loader import load_config, get_active_tcp_offset_z_mm
from hardware.camera_daheng import DahengCamera
from hardware.robot_lite6 import RobotLite6
from logic.camera_calibration import undistort_image
from logic.arc_detection import detect_arc_in_slot
from logic.tray_grid import load_taught_slots
from logic.pick_sequence import position_above_arc, descend_to_close_approach, ascend_to_hover

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"


def load_position(filename):
    with open(CONFIG_DIR / filename, "r", encoding="utf-8") as f:
        return json.load(f)


def move_step(robot, label, joints):
    input(f"\n>> Appuie sur Entrée pour aller vers : {label}...")
    ok = robot.move_to_joints(joints, wait=True)
    if not ok:
        print(f"Échec du mouvement vers : {label}.")
    return ok


def main():
    if len(sys.argv) < 2:
        print("Utilisation : python -m tests.test_vision_guided_position <case_id>")
        return
    case_id = int(sys.argv[1])

    cfg = load_config()

    with open(CONFIG_DIR / "tray_cells_pixels.json") as f:
        cell_boxes = {int(k): v for k, v in json.load(f).items()}
    if case_id not in cell_boxes:
        print(f"Case {case_id} inconnue dans tray_cells_pixels.json.")
        return

    slots = {s.slot_id: s for s in load_taught_slots()}
    slot = slots.get(case_id)
    if slot is None:
        print(f"Case {case_id} introuvable dans tray_slots.json.")
        return

    safe_position = load_position("safe_position.json")
    exit_ocr_position = load_position("exit_ocr_position.json")
    ocr_position = load_position("ocr_position.json")

    print(f"Outil actif : {cfg['active_tool']}")

    robot = RobotLite6(
        ip=cfg["network"]["robot_lite6"]["ip"], speed=40, acc=100,
        tcp_offset_z_mm=get_active_tcp_offset_z_mm(cfg),
    )
    print("Connexion et activation du robot...")
    if not robot.connect():
        print("Échec de connexion robot. Vérifie qu'UFactory Studio n'est pas déjà connecté.")
        return

    # 1. Position OCR -- hors du champ de la caméra, avant toute capture
    if not move_step(robot, "position OCR (hors champ caméra)", ocr_position):
        robot.close()
        return

    # 2. Capture de l'image du plateau
    print("\nConnexion à la caméra vision_position...")
    camera = DahengCamera(sn=cfg["cameras"]["vision_position"]["sn"], name="vision_position")
    if not camera.connect():
        print("Échec de connexion caméra. Vérifie que Galaxy Viewer est fermé.")
        robot.close()
        return

    print("Capture et correction de distorsion...")
    image = camera.capture_image()
    camera.close()
    if image is None:
        print("Échec de la capture.")
        robot.close()
        return
    image = undistort_image(image)

    # 3. Détection de l'arc
    print(f"Détection de l'arc dans la case {case_id}...")
    x1, y1, x2, y2 = cell_boxes[case_id]
    margin_x = cfg["tray_vision"]["cell_margin_x"]
    margin_y = cfg["tray_vision"]["cell_margin_y"]
    roi = (x1 + margin_x, y1 + margin_y, x2 - margin_x, y2 - margin_y)

    result = detect_arc_in_slot(
        image, roi=roi,
        min_area=cfg["tray_vision"]["min_area"],
        max_area=cfg["tray_vision"]["max_area"],
        min_width=cfg["tray_vision"]["min_width"],
        min_height=cfg["tray_vision"]["min_height"],
        border_margin=cfg["tray_vision"]["border_margin"],
    )
    if result is None:
        print(f"Aucun arc détecté dans la case {case_id}.")
        robot.close()
        return

    cx, cy = result["center"]
    print(f"Arc détecté à ({cx}, {cy}) px, angle={result['angle']:.1f}°")

    # 4. Sortie OCR (transit)
    if not move_step(robot, "sortie OCR (transit)", exit_ocr_position):
        robot.close()
        return

    # 5. Position sûre (centre)
    if not move_step(robot, "position sûre (centre plateau)", safe_position):
        robot.close()
        return

    # 6. Survol de l'arc détecté (+25mm)
    from logic.pixel_to_robot import pixel_to_robot
    x_check, y_check, z_check = pixel_to_robot(cx, cy, case_id=case_id)
    print(f"\n[Diagnostic] Position de préhension calculée : x={x_check:.1f}, "
          f"y={y_check:.1f}, z_prehension={z_check:.1f}")
    print(f"[Diagnostic] Z de survol prévu (avec offset +25mm) : {z_check + 25.0:.1f}")

    input("\n>> Appuie sur Entrée pour positionner le robot au-dessus de l'arc détecté...")
    ok = position_above_arc(robot, slot, cx, cy, hover_offset_mm=25.0)
    if not ok:
        print("Échec du positionnement au-dessus de l'arc.")
        robot.close()
        return
    print("Positionnement au-dessus de l'arc réussi.")

    # 6bis. Descente prudente jusqu'à +1mm au-dessus de la préhension
    input("\n>> Appuie sur Entrée pour descendre PRUDEMMENT jusqu'à +5mm "
          "au-dessus de la préhension (vérification de hauteur)...")
    ok = descend_to_close_approach(robot, slot, cx, cy, close_margin_mm=5.0)
    if not ok:
        print("Échec de la descente de vérification.")
        robot.close()
        return
    print("Descente de vérification réussie -- rien touché.")

    # 6ter. Remontée à la hauteur de survol (+25mm)
    input("\n>> Appuie sur Entrée pour remonter à la hauteur de survol (+25mm)...")
    ok = ascend_to_hover(robot, slot, cx, cy, hover_offset_mm=25.0)
    if not ok:
        print("Échec de la remontée au survol.")
        robot.close()
        return
    print("Remontée au survol réussie.")

    # 7. Retour position sûre
    if not move_step(robot, "position sûre (centre plateau)", safe_position):
        robot.close()
        return

    # 8. Sortie OCR (transit)
    if not move_step(robot, "sortie OCR (transit)", exit_ocr_position):
        robot.close()
        return

    # 9. Position OCR (rangé, prêt pour le prochain cycle)
    if not move_step(robot, "position OCR (rangement final)", ocr_position):
        robot.close()
        return

    robot.close()
    print("\nSéquence complète terminée avec succès.")


if __name__ == "__main__":
    main()