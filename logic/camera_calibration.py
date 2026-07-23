"""
Charge la calibration de la caméra vision_position (calculée par
tests/calibrate_camera.py) et applique la correction de distorsion
sur une image capturée.

À utiliser systématiquement après une capture, avant tout traitement
géométrique (détection de position, grille du plateau, future
calibration main-oeil) -- sans cette correction, les positions en
pixels ne correspondent pas exactement à la réalité, surtout en
bordure d'image.
"""

import logging
from pathlib import Path
import numpy as np
import cv2

logger = logging.getLogger(__name__)

CALIBRATION_PATH = (
    Path(__file__).resolve().parent.parent
    / "tests" / "output" / "calibration" / "vision_position_calibration.npz"
)

_cached_calibration = None


def _load_calibration(path: Path = CALIBRATION_PATH):
    global _cached_calibration
    if _cached_calibration is None:
        data = np.load(path)
        _cached_calibration = (data["camera_matrix"], data["dist_coeffs"])
        logger.info(f"Calibration chargée depuis {path}")
    return _cached_calibration


def undistort_image(image: np.ndarray, path: Path = CALIBRATION_PATH) -> np.ndarray:
    """Corrige la distorsion d'une image capturée par vision_position."""
    camera_matrix, dist_coeffs = _load_calibration(path)
    h, w = image.shape[:2]
    new_camera_matrix, _ = cv2.getOptimalNewCameraMatrix(
        camera_matrix, dist_coeffs, (w, h), 1, (w, h)
    )
    return cv2.undistort(image, camera_matrix, dist_coeffs, None, new_camera_matrix)
