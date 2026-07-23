"""
Détection de la position réelle d'un arc dans une image de la caméra
vision_position, adapté du pipeline de détection par contours
(CLAHE + Canny + filtrage de contours).

Contexte d'usage : le robot amène la caméra au-dessus de la position
THEORIQUE d'une case (calculée par tray_grid.py), mais l'arc à
l'intérieur de cette case n'est pas forcément centré. Ce module
détecte sa position RÉELLE en pixels dans l'image capturée à cet
instant, pour affiner la position finale de préhension du robot.
"""

import logging
import cv2
import numpy as np

logger = logging.getLogger(__name__)


def preprocess(gray: np.ndarray) -> np.ndarray:
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(blur)


def detect_contours(gray: np.ndarray):
    prep = preprocess(gray)
    edges = cv2.Canny(prep, 40, 120)
    kernel_close = np.ones((5, 5), np.uint8)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel_close, iterations=2)
    kernel_dilate = np.ones((3, 3), np.uint8)
    dilated = cv2.dilate(closed, kernel_dilate, iterations=1)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return contours, edges, dilated


def filter_contours(contours, img_shape, min_area, max_area, min_width, min_height, border_margin):
    h, w = img_shape[:2]
    valid = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw < min_width or bh < min_height:
            continue
        # border_margin <= 0 désactive complètement ce filtre -- sinon,
        # même à 0, un contour touchant EXACTEMENT le bord (x+bw == w)
        # était encore rejeté, ce qui arrive très souvent pour un arc
        # qui remplit presque toute la case.
        if border_margin > 0:
            if x <= border_margin or y <= border_margin:
                continue
            if x + bw >= w - border_margin or y + bh >= h - border_margin:
                continue
        valid.append(cnt)
    return valid


def contour_center(cnt):
    M = cv2.moments(cnt)
    if M["m00"] == 0:
        return None
    return (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))


def detect_arc_in_slot(
    image: np.ndarray,
    roi: tuple = None,
    min_area: int = 300,
    max_area: int = 500000,
    min_width: int = 20,
    min_height: int = 20,
    border_margin: int = 5,
):
    """
    Détecte l'arc dans une image capturée au-dessus d'UNE case.

    Retourne un dict {"center": (cx, cy), "angle": angle_deg, "contour": contour}
    -- centre en pixels dans le repère de l'image ORIGINALE (offset ROI
    déjà réappliqué), angle en degrés (orientation du rectangle englobant
    minimal, utile puisque l'arc peut être tourné dans sa case) -- ou
    None si aucun arc valide détecté.

    Si plusieurs contours valides sont trouvés (ne devrait pas arriver
    en usage normal, une case = un arc), retourne celui avec la plus
    grande aire (le plus probable d'être le vrai arc, pas du bruit).
    """
    x_offset, y_offset = 0, 0
    working_image = image
    if roi is not None:
        x1, y1, x2, y2 = roi
        working_image = image[y1:y2, x1:x2].copy()
        x_offset, y_offset = x1, y1

    gray = working_image if len(working_image.shape) == 2 else cv2.cvtColor(working_image, cv2.COLOR_RGB2GRAY)

    contours, _, _ = detect_contours(gray)
    valid = filter_contours(contours, working_image.shape, min_area, max_area, min_width, min_height, border_margin)

    if not valid:
        logger.warning("Aucun arc détecté dans cette case.")
        return None

    # Si plusieurs contours valides, garde le plus grand (le plus probable d'être l'arc réel)
    best = max(valid, key=cv2.contourArea)
    center = contour_center(best)
    if center is None:
        return None

    cx, cy = center

    # Orientation : rectangle englobant minimal -- angle en degrés.
    # Note : l'angle de cv2.minAreaRect est ambigu à 180° près (une
    # forme allongée tournée de 180° donne le même rectangle), ce qui
    # est suffisant pour un arc (pas de distinction gauche/droite à
    # faire ici) mais à garder en tête si un jour ça pose souci.
    rect = cv2.minAreaRect(best)
    angle = rect[2]

    contour_shifted = best.copy()
    contour_shifted[:, :, 0] += x_offset
    contour_shifted[:, :, 1] += y_offset

    return {
        "center": (cx + x_offset, cy + y_offset),
        "angle": angle,
        "contour": contour_shifted,
    }