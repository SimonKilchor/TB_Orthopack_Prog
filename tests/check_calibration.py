"""
Vérification visuelle rapide d'une calibration caméra.

Applique la correction de distorsion sur une image capturée et sauvegarde
le résultat à côté de l'original, pour jugement visuel : les lignes du
damier doivent rester droites après correction, sans déformation aberrante
sur les bords.

Utilisation :
    python -m tests.check_calibration chemin/vers/image.png
"""

import sys
from pathlib import Path
import numpy as np
import cv2

sys.path.append(str(Path(__file__).resolve().parent.parent))

CALIB_PATH = Path(__file__).parent / "output" / "calibration" / "vision_position_calibration.npz"


def main():
    if len(sys.argv) < 2:
        print("Utilisation : python -m tests.check_calibration chemin/vers/image.png")
        return

    image_path = sys.argv[1]
    data = np.load(CALIB_PATH)
    camera_matrix = data["camera_matrix"]
    dist_coeffs = data["dist_coeffs"]

    img = cv2.imread(image_path)
    if img is None:
        print(f"Impossible de lire l'image : {image_path}")
        return

    h, w = img.shape[:2]
    new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(
        camera_matrix, dist_coeffs, (w, h), 1, (w, h)
    )
    undistorted = cv2.undistort(img, camera_matrix, dist_coeffs, None, new_camera_matrix)

    output_path = Path(image_path).parent / f"undistorted_{Path(image_path).name}"
    cv2.imwrite(str(output_path), undistorted)
    print(f"Image corrigée sauvegardée : {output_path}")
    print("Compare les deux images : les lignes du damier doivent rester droites, "
          "sans déformation étrange sur les bords.")


if __name__ == "__main__":
    main()