"""
Calcule la transformation géométrique reliant une position en pixels
(vision) à une position réelle dans le repère du robot (X, Y), ainsi
qu'un plan pour le Z (capte une éventuelle légère inclinaison du
plateau).

Entrées :
    config/tray_cells_pixels.json   -- rectangles de case en pixels
    config/all_slots_cartesian.json -- position cartésienne robot par case

Sortie :
    config/pixel_to_robot_calibration.npz

Utilisation :
    python -m tests.calibrate_pixel_to_robot
"""

import sys
import json
from pathlib import Path
import numpy as np
import cv2

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config.loader import load_config, get_active_tool_dir

CELLS_PATH = Path(__file__).resolve().parent.parent / "config" / "tray_cells_pixels.json"

# Cases à exclure du calcul -- vide pour l'instant, la case 23 a été
# corrigée après l'incident de collision initial.
EXCLUDE_CASES = set()


def cell_center(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def main():
    cfg = load_config()
    tool_dir = get_active_tool_dir(cfg)
    cartesian_path = tool_dir / "all_slots_cartesian.json"
    output_path = tool_dir / "pixel_to_robot_calibration.npz"
    corrections_path = tool_dir / "pixel_to_robot_corrections.json"

    print(f"Outil actif : {cfg['active_tool']}")

    with open(CELLS_PATH, "r", encoding="utf-8") as f:
        cells = {int(k): v for k, v in json.load(f).items()}
    with open(cartesian_path, "r", encoding="utf-8") as f:
        cartesian = {int(k): v for k, v in json.load(f).items()}

    common_ids = sorted(set(cells.keys()) & set(cartesian.keys()) - EXCLUDE_CASES)
    print(f"{len(common_ids)} cases utilisées pour la calibration "
          f"(exclues : {sorted(EXCLUDE_CASES)}).")

    pixel_pts = np.array([cell_center(cells[i]) for i in common_ids], dtype=np.float64)
    robot_xy = np.array([[cartesian[i]["x"], cartesian[i]["y"]] for i in common_ids], dtype=np.float64)
    robot_z = np.array([cartesian[i]["z"] for i in common_ids], dtype=np.float64)

    # --- Transformation X/Y : homographie (capture un éventuel résidu
    # de perspective non absorbé par la correction de distorsion de
    # l'objectif) -- légèrement plus précise qu'une simple affine sur
    # ces données (testé empiriquement : 2.74mm vs 3.08mm d'erreur moyenne) ---
    pixel_pts32 = pixel_pts.astype(np.float32)
    robot_xy32 = robot_xy.astype(np.float32)
    homography, inlier_mask = cv2.findHomography(pixel_pts32, robot_xy32, method=0)
    print(f"\nHomographie pixel -> robot (X, Y) :\n{homography}")

    # Erreur de reprojection
    ones = np.ones((len(pixel_pts), 1), dtype=np.float32)
    pixel_h = np.hstack([pixel_pts32, ones])
    predicted_h = (homography @ pixel_h.T).T
    predicted_xy = predicted_h[:, :2] / predicted_h[:, 2:3]
    errors_xy = np.linalg.norm(predicted_xy - robot_xy, axis=1)
    print(f"Erreur X/Y -- moyenne : {errors_xy.mean():.2f} mm, max : {errors_xy.max():.2f} mm")

    # --- Z : régression linéaire z = a*x + b*y + c (plan) sur les coordonnées ROBOT ---
    A = np.column_stack([robot_xy[:, 0], robot_xy[:, 1], np.ones(len(robot_xy))])
    plane_coeffs, residuals, rank, sv = np.linalg.lstsq(A, robot_z, rcond=None)
    predicted_z = A @ plane_coeffs
    errors_z = np.abs(predicted_z - robot_z)
    print(f"\nPlan Z (a,b,c) : {plane_coeffs}")
    print(f"Erreur Z -- moyenne : {errors_z.mean():.2f} mm, max : {errors_z.max():.2f} mm")
    print(f"Z moyen mesuré : {robot_z.mean():.2f} mm, écart-type : {robot_z.std():.2f} mm")

    np.savez(
        output_path,
        homography=homography,
        plane_coeffs=plane_coeffs,
        z_mean=robot_z.mean(),
        z_std=robot_z.std(),
    )
    print(f"\nCalibration sauvegardée : {output_path}")

    # --- Corrections résiduelles par case -- élimine la quasi-totalité
    # de l'erreur restante pour le centre de chaque case déjà mesurée
    # (voir logic/pixel_to_robot.py pour l'utilisation) ---
    corrections = {}
    for idx, case_id in enumerate(common_ids):
        dx = float(robot_xy[idx, 0] - predicted_xy[idx, 0])
        dy = float(robot_xy[idx, 1] - predicted_xy[idx, 1])
        corrections[case_id] = {"dx": dx, "dy": dy}

    with open(corrections_path, "w", encoding="utf-8") as f:
        json.dump(corrections, f, indent=2)
    print(f"Corrections résiduelles sauvegardées ({len(corrections)} cases) : {corrections_path}")


if __name__ == "__main__":
    main()
