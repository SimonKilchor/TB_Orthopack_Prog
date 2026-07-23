"""
Visualise le plateau entier : superpose la grille des 32 cases
(numérotées selon la convention de tray_slots.json -- case 31 en
haut-gauche, case 0 en bas-droite) et détecte l'arc présent dans
chaque case (contour vert + centre rouge + angle).

Utile pour debug et documentation (rapport), indépendamment du
pilotage réel du robot (qui capture case par case via arc_detection.py).

Utilisation :
    python -m tests.visualize_full_tray
"""

import sys
from pathlib import Path
from datetime import datetime
import cv2

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config.loader import load_config
from hardware.camera_daheng import DahengCamera
from logic.tray_vision import scan_full_tray, binary_mask
from logic.camera_calibration import undistort_image
import numpy as np

OUTPUT_DIR = Path(__file__).parent / "output" / "tray_overview"


def main():
    cfg = load_config()
    camera = DahengCamera(sn=cfg["cameras"]["vision_position"]["sn"], name="vision_position")

    print("Connexion à la caméra vision_position...")
    if not camera.connect():
        print("Échec de connexion. Vérifie que Galaxy Viewer est fermé.")
        return

    print("Capture d'une image du plateau complet...")
    image = camera.capture_image()
    camera.close()

    if image is None:
        print("Échec de la capture.")
        return

    print("Correction de la distorsion (calibration d'hier)...")
    image = undistort_image(image)

    print("Détection sur les 32 cases...")
    results = scan_full_tray(image, cfg["tray_vision"])

    # Diagnostic : reconstruit un masque complet à partir des seuillages
    # LOCAUX par case (cohérent avec ce que fait réellement scan_full_tray
    # maintenant -- un seuillage global sur toute l'image serait trompeur,
    # voir la discussion sur le contraste dominant plateau/pièce sombre)
    gray_full = image if len(image.shape) == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    debug_mask = np.zeros(gray_full.shape, dtype=np.uint8)
    margin_x = cfg["tray_vision"]["cell_margin_x"]
    margin_y = cfg["tray_vision"]["cell_margin_y"]
    fixed_threshold = cfg["tray_vision"].get("fixed_threshold", None)
    method = cfg["tray_vision"].get("threshold_method", "fixed")
    block_size = cfg["tray_vision"].get("adaptive_block_size", 51)
    adaptive_c = cfg["tray_vision"].get("adaptive_c", 5)
    close_kernel_size = cfg["tray_vision"].get("close_kernel_size", 21)
    close_iterations = cfg["tray_vision"].get("close_iterations", 3)
    open_kernel_size = cfg["tray_vision"].get("open_kernel_size", 3)
    open_iterations = cfg["tray_vision"].get("open_iterations", 1)
    for case_id, det in results.items():
        cx1, cy1, cx2, cy2 = det["cell_bbox"]
        ix1, iy1 = cx1 + margin_x, cy1 + margin_y
        ix2, iy2 = cx2 - margin_x, cy2 - margin_y
        cell_gray = gray_full[iy1:iy2, ix1:ix2]
        debug_mask[iy1:iy2, ix1:ix2] = binary_mask(
            cell_gray, method=method, fixed_threshold=fixed_threshold,
            block_size=block_size, C=adaptive_c,
            close_kernel_size=close_kernel_size, close_iterations=close_iterations,
            open_kernel_size=open_kernel_size, open_iterations=open_iterations
        )

    display = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if len(image.shape) == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    detections = 0
    for case_id, det in results.items():
        x1, y1, x2, y2 = det["cell_bbox"]
        cv2.rectangle(display, (x1, y1), (x2, y2), (80, 80, 80), 1)
        cv2.putText(display, str(case_id), (x1 + 8, y1 + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        if det["found"]:
            cv2.drawContours(display, det["contours"], -1, (0, 255, 0), 2)
            cx, cy = det["center"]
            cv2.circle(display, (cx, cy), 8, (0, 0, 255), -1)
            detections += 1

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = OUTPUT_DIR / f"tray_overview_{timestamp}.png"
    cv2.imwrite(str(output_path), display)

    mask_path = OUTPUT_DIR / f"mask_{timestamp}.png"
    cv2.imwrite(str(mask_path), debug_mask)
    print(f"Masque binaire sauvegardé (diagnostic) : {mask_path}")

    total = len(results)
    print(f"\n{detections} arc(s) détecté(s) sur {total} cases.")
    for case_id in sorted(results.keys()):
        det = results[case_id]
        if det["found"]:
            print(f"  Case {case_id:02d} : centre={det['center']}, angle={det['angle']:.1f}°")
    print(f"\nImage sauvegardée : {output_path}")


if __name__ == "__main__":
    main()