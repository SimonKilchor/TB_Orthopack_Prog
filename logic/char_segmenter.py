"""
Segmentation AUTOMATIQUE d'un numéro gravé complet (ex. "0.4", "13") en
caractères individuels -- sans clic manuel, contrairement à tout ce qui
existait jusqu'ici (tests/split_dataset_characters.py). Nécessaire pour
lire un arc en conditions réelles (le but final de la station) : on ne
peut pas demander à un opérateur de cliquer chaque caractère à chaque
pièce.

Principe : réutilise le prétraitement de logic/ocr_pipeline_v7.py (qui
consolide le contour brillant en pointillés en un blob plein par
caractère, via dilate + seuillage + fermeture morphologique + remplissage
de contour) -- mais au lieu de donner ce résultat binaire à un OCR
générique (qui échoue, cf. discussion du 15/07), on l'utilise juste pour
DÉLIMITER où se trouve chaque caractère (cv2.connectedComponentsWithStats),
puis on découpe le caractère BRUT (niveaux de gris non traités) à cet
endroit -- pour rester cohérent avec la base de référence construite par
tests/split_dataset_characters.py (crops bruts, pas binarisés), que
logic/digit_matcher.py compare ensuite par corrélation.

Limite connue : suppose un alignement à peu près HORIZONTAL des
caractères (vrai pour tous les exemples capturés jusqu'ici, triés par
coordonnée x). Une gravure très inclinée casserait ce tri -- pas
rencontré pour l'instant mais à garder en tête.
"""

import logging
import cv2
import numpy as np

from logic.ocr_reader import enhance_relief

logger = logging.getLogger(__name__)


def _binarize_for_segmentation(gray: np.ndarray, cfg: dict) -> np.ndarray:
    """
    Reprend les étapes 1 à 6 de preprocess_v7() (logic/ocr_pipeline_v7.py)
    SANS l'upscale final -- on veut que les coordonnées des blobs restent
    alignées sur gray tel quel, pour pouvoir y découper directement les
    crops bruts ensuite (voir segment_characters()).
    """
    median_ksize = cfg.get("median_blur_ksize", 5)
    if median_ksize % 2 == 0:
        median_ksize += 1
    denoised = cv2.medianBlur(gray, median_ksize) if median_ksize > 1 else gray

    relief = enhance_relief(denoised, cfg)

    pre_dilate_ksize = cfg.get("pre_dilate_kernel_size", 5)
    if pre_dilate_ksize > 1:
        kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pre_dilate_ksize, pre_dilate_ksize))
        relief = cv2.dilate(relief, kernel_dilate, iterations=1)

    method = cfg.get("threshold_method", "otsu")
    if method == "otsu":
        _, binary = cv2.threshold(relief, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:  # adaptive
        block_size = cfg.get("adaptive_block_size", 25)
        if block_size % 2 == 0:
            block_size += 1
        binary = cv2.adaptiveThreshold(
            relief, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
            block_size, cfg.get("adaptive_c", 5),
        )

    close_ksize = cfg.get("close_kernel_size", 15)
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close, iterations=cfg.get("close_iterations", 2))

    min_area = cfg.get("min_contour_area", 200)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(closed)
    for cnt in contours:
        if cv2.contourArea(cnt) >= min_area:
            cv2.drawContours(filled, [cnt], -1, 255, thickness=cv2.FILLED)

    return filled


def find_character_boxes(gray: np.ndarray, cfg: dict = None, merge_gap_ratio: float = None) -> list:
    """
    Détecte les boîtes englobantes des caractères dans gray (crop complet
    d'un numéro), triées de gauche à droite.

    merge_gap_ratio : fusionne deux blobs voisins si l'écart horizontal
    entre eux est inférieur à ce ratio de la largeur médiane des blobs --
    utile si un caractère se retrouve coupé en 2 morceaux malgré le
    closing (le contour ne s'est pas complètement refermé).

    Retourne une liste de (x1, y1, x2, y2) en coordonnées de gray.
    """
    if cfg is None:
        cfg = {}
    if merge_gap_ratio is None:
        merge_gap_ratio = cfg.get("merge_gap_ratio", 0.35)

    binary = _binarize_for_segmentation(gray, cfg)
    min_area = cfg.get("min_contour_area", 200)

    num_labels, _labels, stats, _centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)

    boxes = []
    for i in range(1, num_labels):  # le label 0 est le fond
        x, y, w, h, area = stats[i]
        if area < min_area:
            continue
        boxes.append([int(x), int(y), int(x + w), int(y + h)])

    if not boxes:
        return []

    boxes.sort(key=lambda b: b[0])
    median_w = float(np.median([b[2] - b[0] for b in boxes]))
    merge_gap = median_w * merge_gap_ratio

    merged = [boxes[0]]
    for b in boxes[1:]:
        last = merged[-1]
        gap = b[0] - last[2]
        vertical_overlap = min(b[3], last[3]) - max(b[1], last[1])
        if gap < merge_gap and vertical_overlap > 0:
            last[0] = min(last[0], b[0])
            last[1] = min(last[1], b[1])
            last[2] = max(last[2], b[2])
            last[3] = max(last[3], b[3])
        else:
            merged.append(list(b))

    return [tuple(b) for b in merged]


def segment_characters(gray: np.ndarray, cfg: dict = None, margin: int = 10) -> list:
    """
    Détecte les boîtes (find_character_boxes), puis découpe le crop BRUT
    (gray, non binarisé) à chaque boîte avec une petite marge -- pour
    rester cohérent avec les crops de référence construits manuellement
    par tests/split_dataset_characters.py.

    Retourne une liste de (box, crop_gray) triée de gauche à droite, où
    box = (x1, y1, x2, y2) en coordonnées de gray (marge incluse).
    """
    h, w = gray.shape[:2]
    boxes = find_character_boxes(gray, cfg)

    results = []
    for (x1, y1, x2, y2) in boxes:
        mx1 = max(0, x1 - margin)
        my1 = max(0, y1 - margin)
        mx2 = min(w, x2 + margin)
        my2 = min(h, y2 + margin)
        crop = gray[my1:my2, mx1:mx2]
        results.append(((mx1, my1, mx2, my2), crop))

    return results
