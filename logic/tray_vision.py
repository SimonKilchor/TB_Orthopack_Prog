"""
Détection d'arcs sur le plateau complet (32 cases), en une seule image.

Contrairement à arc_detection.py (qui traite une image capturée
au-dessus d'UNE case pendant le pilotage réel du robot), ce module
traite l'image du plateau ENTIER -- utile pour debug, documentation,
et vérifier rapidement l'état du plateau sans bouger le robot.

Approche : découpe le plateau en 32 cases (grille 8x4), avec une
marge interne pour éviter les faux contours dus aux lignes physiques
de la grille. Le centre retourné est le centroïde des contours
fusionnés de la case -- ce qui, empiriquement, tombe sur la partie la
plus dense/tressée de l'arc plutôt que sur le vide entre deux
branches, un point de préhension généralement plus pertinent que le
centre géométrique pur de la forme.

Numérotation des cases : case 0 en haut-gauche DE L'IMAGE CAMÉRA,
croissante vers la droite puis vers le bas, case 31 en bas-droite de
l'image. Attention : la caméra voit le plateau tourné à 180° par
rapport au point de vue physique réel (face au robot) -- la case 0
enseignée (cf. tray_slots.json) correspond physiquement au coin
bas-droite du plateau vu de face, mais apparaît en haut-gauche dans
l'image caméra.
"""

import logging
import cv2
import numpy as np

from logic.arc_detection import preprocess, filter_contours

logger = logging.getLogger(__name__)


def detect_edges_mask(gray: np.ndarray):
    """
    Ancienne approche par contours (Canny) -- conservée pour référence,
    mais voir binary_mask() ci-dessous, mieux adaptée au rétro-éclairage.
    """
    prep = preprocess(gray)
    edges = cv2.Canny(prep, 40, 120)
    kernel_close = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel_close, iterations=2)
    kernel_dilate = np.ones((3, 3), np.uint8)
    mask = cv2.dilate(mask, kernel_dilate, iterations=1)
    return edges, mask


def preprocess_for_threshold(gray: np.ndarray) -> np.ndarray:
    """
    Préprocessing LÉGER pour le seuillage (flou seulement, PAS de CLAHE).

    CLAHE réajuste le contraste localement, ce qui est utile pour Canny
    (recherche de transitions) mais contre-productif pour un seuillage
    à valeur FIXE -- sur une toute petite case, l'égalisation locale
    (tuiles 8x8, ~24x24px chacune ici) peut complètement dérégler la
    relation stable entre "sombre" et "clair" dont un seuil fixe a
    besoin pour être prévisible d'une case à l'autre.
    """
    return cv2.GaussianBlur(gray, (5, 5), 0)


def binary_mask(gray: np.ndarray, method: str = "fixed", fixed_threshold: int = None,
                 block_size: int = 51, C: int = 5,
                 close_kernel_size: int = 21, close_iterations: int = 3,
                 open_kernel_size: int = 3, open_iterations: int = 1):
    """
    Seuillage binaire -- l'arc, rétro-éclairé, apparaît comme une
    silhouette plus SOMBRE que le fond clair.

    method="fixed" : seuil absolu (fixed_threshold). Simple, mais
        suppose un éclairage uniforme sur tout le plateau -- si
        certaines zones sont plus lumineuses que d'autres, une seule
        valeur ne convient pas partout.

    method="otsu" : seuil calculé automatiquement, mais par CASE.
        Suppose qu'il y a toujours deux groupes de pixels à séparer,
        ce qui invente parfois un faux contour à partir d'un simple
        dégradé d'éclairage dans une case vide.

    method="adaptive" : compare chaque pixel à la moyenne locale de
        son VOISINAGE (fenêtre de block_size pixels), pas à une valeur
        globale. Robuste si l'éclairage varie d'une zone à l'autre du
        plateau, mais peut fragmenter un arc en plein de petits blobs
        séparés (un par "dent" du maillage), avec des trous entre eux.

    close_kernel_size / close_iterations : comble les trous ENTRE les
        fragments proches (dents voisines d'un même arc) pour qu'ils
        se rejoignent en un seul blob plein avant le filtrage. Plus
        grand/plus d'itérations = comble des trous plus larges, mais
        risque de fusionner deux objets vraiment distincts s'ils sont
        trop proches l'un de l'autre.

    open_kernel_size / open_iterations : enlève le bruit ponctuel
        isolé, sans manger la forme principale (garder petit).
    """
    prep = preprocess_for_threshold(gray)

    if method == "fixed":
        _, mask = cv2.threshold(prep, fixed_threshold, 255, cv2.THRESH_BINARY_INV)
    elif method == "otsu":
        _, mask = cv2.threshold(prep, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    elif method == "adaptive":
        if block_size % 2 == 0:
            block_size += 1  # doit être impair
        mask = cv2.adaptiveThreshold(
            prep, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV,
            block_size, C
        )
    else:
        raise ValueError(f"method inconnue : {method}")

    close_kernel = np.ones((close_kernel_size, close_kernel_size), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel, iterations=close_iterations)

    open_kernel = np.ones((open_kernel_size, open_kernel_size), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel, iterations=open_iterations)

    return mask


def get_blob_from_mask(mask_cell: np.ndarray, min_area: float, max_area: float,
                        min_width: float, min_height: float, border_margin: float):
    """
    Retourne (center, angle, contours_valides) ou (None, None, []) si
    rien de valide dans la case. Le centre est le centroïde des
    contours fusionnés (voir docstring du module) ; l'angle vient du
    rectangle englobant minimal de l'ensemble des points fusionnés.

    Le filtrage par aire SEULE laisse passer beaucoup de bruit (reflets,
    grain d'éclairage) qui dépasse une petite aire minimale sans être
    un vrai arc -- filter_contours() ajoute des critères de largeur et
    hauteur minimales, qui éliminent bien mieux les faux positifs.
    """
    contours, _ = cv2.findContours(mask_cell, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    valid = filter_contours(contours, mask_cell.shape, min_area, max_area,
                             min_width, min_height, border_margin)
    if not valid:
        return None, None, []

    all_points = np.vstack(valid)
    M = cv2.moments(all_points)
    if M["m00"] == 0:
        return None, None, valid

    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])

    rect = cv2.minAreaRect(all_points)
    angle = rect[2]

    return (cx, cy), angle, valid


def case_id_from_row_col(row: int, col: int, nb_rows: int, nb_cols: int) -> int:
    """
    Case 0 en haut-gauche DE L'IMAGE CAMÉRA, croissante vers la droite
    puis le bas (case 31 en bas-droite de l'image).

    Attention : la caméra voit le plateau tourné à 180° par rapport au
    point de vue physique réel (face au robot) -- la case 0, qui
    correspond physiquement au coin bas-droite du plateau vu de face,
    apparaît donc en haut-gauche dans l'image caméra.
    """
    return row * nb_cols + col


def load_manual_cell_boxes(path) -> dict:
    """
    Charge les rectangles de case définis manuellement (via
    tests/pick_cell_boundaries.py) -- {case_id: (x1,y1,x2,y2)}.

    Préférable à une division automatique en grille égale, qui suppose
    une grille parfaitement rectangulaire alors que la perspective de
    la caméra déforme légèrement la grille physique réelle en image.
    """
    import json
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {int(cid): tuple(box) for cid, box in data.items()}


def scan_full_tray(image: np.ndarray, cfg: dict):
    """
    cfg : le dict cfg['tray_vision'] de config.yaml (cell_boxes_path,
    cell_margin_x/y, min_area, max_area, min_width, min_height,
    border_margin).

    Retourne un dict {case_id: detection}, où detection est
    {"found": bool, "center": (x,y) en pixels DANS L'IMAGE ORIGINALE,
    "angle": deg, "contours": [...] déjà recalés, "cell_bbox": (x1,y1,x2,y2)}.
    """
    margin_x = cfg["cell_margin_x"]
    margin_y = cfg["cell_margin_y"]
    min_area = cfg["min_area"]
    max_area = cfg["max_area"]
    min_width = cfg.get("min_width", 20)
    min_height = cfg.get("min_height", 20)
    border_margin = cfg.get("border_margin", 3)
    fixed_threshold = cfg.get("fixed_threshold", None)
    method = cfg.get("threshold_method", "fixed")
    block_size = cfg.get("adaptive_block_size", 51)
    adaptive_c = cfg.get("adaptive_c", 5)
    close_kernel_size = cfg.get("close_kernel_size", 21)
    close_iterations = cfg.get("close_iterations", 3)
    open_kernel_size = cfg.get("open_kernel_size", 3)
    open_iterations = cfg.get("open_iterations", 1)

    cell_boxes = load_manual_cell_boxes(cfg["cell_boxes_path"])

    gray_full = image if len(image.shape) == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    results = {}

    for case_id, (cx1, cy1, cx2, cy2) in cell_boxes.items():
        ix1, iy1 = cx1 + margin_x, cy1 + margin_y
        ix2, iy2 = cx2 - margin_x, cy2 - margin_y

        # Seuillage calculé LOCALEMENT sur la sous-image de la case,
        # pas sur l'image entière -- sinon le fort contraste global
        # (plateau très lumineux vs pièce très sombre autour) domine
        # le calcul du seuil Otsu et masque le contraste beaucoup plus
        # subtil entre l'arc et le fond éclairé DANS une case.
        cell_gray = gray_full[iy1:iy2, ix1:ix2]
        cell_mask = binary_mask(
            cell_gray, method=method, fixed_threshold=fixed_threshold,
            block_size=block_size, C=adaptive_c,
            close_kernel_size=close_kernel_size, close_iterations=close_iterations,
            open_kernel_size=open_kernel_size, open_iterations=open_iterations
        )

        center_local, angle, contours = get_blob_from_mask(
            cell_mask, min_area, max_area, min_width, min_height, border_margin
        )

        cell_bbox = (cx1, cy1, cx2, cy2)

        if center_local is None:
            results[case_id] = {"found": False, "cell_bbox": cell_bbox}
            continue

        # Recalage : case interne (avec marge) -> image originale
        px = ix1 + center_local[0]
        py = iy1 + center_local[1]

        shifted_contours = []
        for cnt in contours:
            shifted = cnt.copy()
            shifted[:, :, 0] += ix1
            shifted[:, :, 1] += iy1
            shifted_contours.append(shifted)

        results[case_id] = {
            "found": True,
            "center": (px, py),
            "angle": angle,
            "contours": shifted_contours,
            "cell_bbox": cell_bbox,
        }

    return results