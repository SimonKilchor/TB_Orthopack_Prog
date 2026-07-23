"""
Test de la détection d'arc sur une image en direct de la caméra
vision_position -- capture une image, détecte l'arc (centre + angle),
et sauvegarde une image annotée pour vérification visuelle.

Utilisation :
    python -m tests.test_arc_detection
"""

import sys
from pathlib import Path
from datetime import datetime
import cv2
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config.loader import load_config
from hardware.camera_daheng import DahengCamera
from logic.arc_detection import detect_arc_in_slot

OUTPUT_DIR = Path(__file__).parent / "output" / "arc_detection"


def main():
    cfg = load_config()
    camera = DahengCamera(sn=cfg["cameras"]["vision_position"]["sn"], name="vision_position")

    print("Connexion à la caméra vision_position...")
    if not camera.connect():
        print("Échec de connexion. Vérifie que Galaxy Viewer est fermé.")
        return

    print("Capture d'une image...")
    image = camera.capture_image()
    camera.close()

    if image is None:
        print("Échec de la capture.")
        return

    print("Détection de l'arc...")
    result = detect_arc_in_slot(image)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Image annotée pour vérification visuelle
    is_color_image = len(image.shape) == 3
    if is_color_image:
        display = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    else:
        display = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    if result is None:
        print("\nAucun arc détecté. Vérifie qu'un arc est bien présent dans le champ de la caméra, "
              "et que l'éclairage/contraste est suffisant.")
        cv2.putText(display, "AUCUN ARC DETECTE", (30, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
    else:
        cx, cy = result["center"]
        angle = result["angle"]
        cv2.drawContours(display, [result["contour"]], -1, (0, 255, 0), 3)
        cv2.circle(display, (cx, cy), 8, (0, 0, 255), -1)
        cv2.putText(display, f"centre=({cx},{cy}) angle={angle:.1f}deg", (30, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        print(f"\nArc détecté : centre = ({cx}, {cy}) px, angle = {angle:.1f} deg")

    output_path = OUTPUT_DIR / f"detection_{timestamp}.png"
    cv2.imwrite(str(output_path), display)
    print(f"Image annotée sauvegardée : {output_path}")


if __name__ == "__main__":
    main()
