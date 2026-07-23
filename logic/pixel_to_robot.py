"""
Convertit une position détectée par vision (en pixels, dans l'image
complète du plateau) en position réelle exploitable par le robot
(X, Y, Z), à partir de la calibration calculée par
tests/calibrate_pixel_to_robot.py.

Si le numéro de case est connu (toujours le cas en pratique -- on
détecte toujours DANS une case précise, jamais dans le vide), une
correction résiduelle spécifique à cette case peut être appliquée :
l'écart mesuré entre la prédiction de l'homographie et la vraie
position robot pour cette case, ce qui élimine la quasi-totalité de
l'erreur résiduelle (bruit de mesure réparti, pas un vrai défaut de
modèle géométrique -- voir tests/calibrate_pixel_to_robot.py).
"""

import json
from pathlib import Path
import numpy as np

from config.loader import get_active_tool_dir

_cached_calibration = None
_cached_corrections = None
_cached_tool_dir = None


def _get_tool_dir():
    global _cached_tool_dir
    if _cached_tool_dir is None:
        _cached_tool_dir = get_active_tool_dir()
    return _cached_tool_dir


def _load_calibration(path: Path = None):
    global _cached_calibration
    if path is None:
        path = _get_tool_dir() / "pixel_to_robot_calibration.npz"
    if _cached_calibration is None:
        data = np.load(path)
        _cached_calibration = {
            "homography": data["homography"],
            "plane_coeffs": data["plane_coeffs"],
        }
    return _cached_calibration


def _load_corrections(path: Path = None):
    global _cached_corrections
    if path is None:
        path = _get_tool_dir() / "pixel_to_robot_corrections.json"
    if _cached_corrections is None:
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                _cached_corrections = {int(k): v for k, v in json.load(f).items()}
        else:
            _cached_corrections = {}
    return _cached_corrections


def pixel_to_robot(cx: float, cy: float, case_id: int = None,
                    path: Path = None, corrections_path: Path = None):
    """
    Convertit un point (cx, cy) en pixels (repère de l'image complète
    du plateau, après correction de distorsion) en coordonnées robot
    (x, y, z) en mm.

    case_id : si fourni et qu'une correction résiduelle existe pour
        cette case (cf. calibrate_pixel_to_robot.py), elle est ajoutée
        au résultat de l'homographie -- réduit l'erreur de ~2mm à
        quasi 0 pour les cases déjà mesurées.

    Le Z est estimé par le plan ajusté sur le plateau (capte une
    éventuelle légère inclinaison) -- à utiliser comme hauteur de
    préhension de référence, ajustée ensuite par un décalage
    d'approche (voir logic/pick_sequence.py).
    """
    calib = _load_calibration(path)
    H = calib["homography"]
    a, b, c = calib["plane_coeffs"]

    point_h = np.array([cx, cy, 1.0])
    result_h = H @ point_h
    x = result_h[0] / result_h[2]
    y = result_h[1] / result_h[2]

    if case_id is not None:
        corrections = _load_corrections(corrections_path)
        correction = corrections.get(case_id)
        if correction:
            x += correction["dx"]
            y += correction["dy"]

    z = a * x + b * y + c

    return x, y, z
