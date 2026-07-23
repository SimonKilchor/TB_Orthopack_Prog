"""
Lecture par OCR du numéro gravé sur un arc, à partir d'une image de la
caméra ocr (monochrome, éclairage UV rasant).

Pipeline : agrandissement -> CLAHE (contraste local) -> binarisation ->
Tesseract (pytesseract). Chaque étape est pilotée par config.yaml
(section ocr_reading), même logique que logic/arc_detection.py et
logic/tray_vision.py pour rester réglable sans toucher au code.

Prérequis : le binaire Tesseract OCR doit être installé sur la machine
(pas seulement le paquet pip pytesseract, qui n'est qu'un wrapper) --
voir https://github.com/tesseract-ocr/tesseract pour l'installeur Windows.
"""

import logging
from pathlib import Path
import cv2
import numpy as np
import pytesseract
from pytesseract import Output

logger = logging.getLogger(__name__)

# Chemin d'installation Windows du binaire Tesseract -- pytesseract ne le
# trouve pas tout seul si "Add to PATH" n'a pas été coché à l'installation.
# À adapter si le poste de déploiement (Neo Z100-Aero) a un chemin différent.
_TESSERACT_CMD = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
if _TESSERACT_CMD.exists():
    pytesseract.pytesseract.tesseract_cmd = str(_TESSERACT_CMD)

# Deux conventions de numérotation possibles pour l'instant (pas encore
# tranché -- à confirmer par les essais réels sur pièce) :
#   - entier 1-99 (ex. "23")
#   - décimal 0.1-9.9, un chiffre après la virgule (ex. "3.5")
# parse_arc_value() détecte automatiquement laquelle s'applique selon la
# présence ou non d'un point dans le texte reconnu, et valide en
# conséquence -- sert à écarter les caractères parasites (bruit,
# fragments de gravure) que Tesseract peut renvoyer.
MIN_ARC_INTEGER = 1
MAX_ARC_INTEGER = 99
MIN_ARC_DECIMAL = 0.1
MAX_ARC_DECIMAL = 9.9


def parse_arc_value(text: str):
    """
    Interprète le texte reconnu par Tesseract selon l'une des deux
    conventions ci-dessus. Retourne (value, valid) -- value est un
    int pour la forme entière, un float pour la forme décimale, ou
    None si le texte n'est ni l'un ni l'autre. valid=False si value
    est hors de la plage attendue pour la forme détectée.
    """
    text = text.strip()
    if not text:
        return None, False

    if "." in text:
        try:
            value = float(text)
        except ValueError:
            return None, False
        return value, MIN_ARC_DECIMAL <= value <= MAX_ARC_DECIMAL

    if text.isdigit():
        value = int(text)
        return value, MIN_ARC_INTEGER <= value <= MAX_ARC_INTEGER

    return None, False


def crop_rotated(gray: np.ndarray, p1, p2, height: float, margin: int = 15) -> np.ndarray:
    """
    Découpe un rectangle tourné le long de l'axe p1->p2 (le sens du
    numéro gravé, qui n'est pas forcément horizontal dans l'image --
    l'arc est posé à l'angle où le gripper l'a déposé). Redresse
    d'abord l'image par rotation pour amener cet axe à l'horizontale
    (Tesseract lit mal du texte penché), puis découpe un rectangle de
    hauteur 'height' (perpendiculaire à l'axe) + marge autour de l'axe.

    p1, p2 doivent être cliqués dans le sens de lecture du numéro
    (gauche -> droite) -- sinon le texte redressé se retrouve à
    l'envers.
    """
    x1, y1 = p1
    x2, y2 = p2
    angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
    center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
    length = np.hypot(x2 - x1, y2 - y1)

    h, w = gray.shape[:2]
    rot_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(gray, rot_matrix, (w, h))

    half_len = length / 2 + margin
    half_h = height / 2 + margin
    cx, cy = center
    x1c = max(0, int(cx - half_len))
    y1c = max(0, int(cy - half_h))
    x2c = min(w, int(cx + half_len))
    y2c = min(h, int(cy + half_h))

    if x2c <= x1c or y2c <= y1c:
        raise ValueError(
            f"ROI hors de l'image (image {w}x{h}, centre du ROI à ({cx:.0f}, {cy:.0f})) -- "
            "l'image capturée n'a probablement pas la même résolution que celle utilisée "
            "pour définir le ROI (vérifie les réglages de la caméra, ex. AOI/binning dans "
            "Galaxy Viewer), ou alors redéfinis le ROI avec tests/pick_ocr_roi.py."
        )

    return rotated[y1c:y2c, x1c:x2c]


def get_roi_gray(image: np.ndarray, roi=None) -> np.ndarray:
    """
    Convertit en niveaux de gris (si besoin) et découpe selon roi.
    Factorisé ici (au lieu de rester dans read_arc_number) pour être
    réutilisé par d'autres moteurs OCR -- ex. logic/ocr_easyocr.py --
    sans dupliquer la logique de ROI droit/tourné.

    roi : None (image entière), tuple (x1, y1, x2, y2), ou dict
    {"p1", "p2", "height", "margin"} pour un rectangle tourné (voir
    crop_rotated()).
    """
    gray_full = image if len(image.shape) == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    if roi is None:
        return gray_full
    if isinstance(roi, dict):
        return crop_rotated(gray_full, roi["p1"], roi["p2"], roi["height"], roi.get("margin", 15))

    x1, y1, x2, y2 = roi
    return gray_full[y1:y2, x1:x2]


def enhance_relief(gray: np.ndarray, cfg: dict) -> np.ndarray:
    """
    Renforce le relief de la gravure avant tout le reste -- reprend un
    enchaînement classique de retouche photo (high-pass -> overlay/hard
    light -> courbes -> emboss léger). Opération générique sur des
    niveaux de gris, indépendante du moteur OCR utilisé ensuite :
    utilisable aussi bien avant la binarisation Tesseract (preprocess())
    qu'en entrée directe d'EasyOCR (logic/ocr_easyocr.py, qui lui NE
    binarise PAS -- il s'en sort mieux avec un niveau de gris continu).

    Désactivé par défaut (cfg["relief_enhancement"] = False) -- encore
    expérimental, à comparer avec/sans sur les mêmes images.
    """
    gray_f = gray.astype(np.float32)

    # 1. High-pass : isole le détail fin (la gravure), enlève les
    #    variations lentes d'éclairage (dégradés de reflet sur la
    #    surface brillante).
    radius = cfg.get("high_pass_radius", 3)
    blurred = cv2.GaussianBlur(gray_f, (0, 0), sigmaX=radius)
    high_pass = gray_f - blurred + 128

    # 2. Overlay/Hard Light : recombine le détail fin avec l'original
    #    pour booster le contraste local sans casser l'exposition
    #    générale.
    base = gray_f / 255.0
    blend = np.clip(high_pass, 0, 255) / 255.0
    if cfg.get("relief_blend_mode", "hard_light") == "overlay":
        result = np.where(base < 0.5, 2 * base * blend, 1 - 2 * (1 - base) * (1 - blend))
    else:  # hard_light -- même formule, base/blend inversés
        result = np.where(blend < 0.5, 2 * base * blend, 1 - 2 * (1 - base) * (1 - blend))
    result = np.clip(result * 255, 0, 255).astype(np.uint8)

    # 3. Courbes : renforce le contraste dans les tons sombres (les
    #    creux de la gravure) via une simple LUT gamma.
    gamma = cfg.get("relief_curve_gamma", 0.7)
    lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], dtype=np.uint8)
    result = cv2.LUT(result, lut)

    # 4. Emboss léger optionnel -- accentue le relief directionnel.
    emboss_strength = cfg.get("emboss_strength", 0.0)
    if emboss_strength > 0:
        kernel = np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]], dtype=np.float32)
        embossed = cv2.filter2D(result.astype(np.float32), -1, kernel) + 128
        result = np.clip(
            result.astype(np.float32) * (1 - emboss_strength) + embossed * emboss_strength,
            0, 255,
        ).astype(np.uint8)

    return result


def preprocess(gray: np.ndarray, cfg: dict) -> np.ndarray:
    """Prépare l'image pour l'OCR : agrandissement, CLAHE, binarisation."""
    scale = cfg.get("scale_factor", 3)
    if scale != 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    if cfg.get("relief_enhancement", False):
        gray = enhance_relief(gray, cfg)

    clahe = cv2.createCLAHE(
        clipLimit=cfg.get("clahe_clip_limit", 3.0),
        tileGridSize=(cfg.get("clahe_tile_grid", 8), cfg.get("clahe_tile_grid", 8)),
    )
    enhanced = clahe.apply(gray)

    # Débruitage avant seuillage -- indispensable sur une surface lisse/brillante :
    # sans ça, le moindre bruit de capteur amplifié par CLAHE se transforme en
    # confettis noir/blanc partout une fois binarisé (surtout en adaptive).
    median_ksize = cfg.get("median_blur_ksize", 5)
    if median_ksize and median_ksize > 1:
        if median_ksize % 2 == 0:
            median_ksize += 1
        enhanced = cv2.medianBlur(enhanced, median_ksize)

    method = cfg.get("threshold_method", "adaptive")
    if method == "fixed":
        _, binary = cv2.threshold(enhanced, cfg.get("fixed_threshold", 128), 255, cv2.THRESH_BINARY)
    elif method == "otsu":
        _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    elif method == "adaptive":
        block_size = cfg.get("adaptive_block_size", 35)
        if block_size % 2 == 0:
            block_size += 1
        binary = cv2.adaptiveThreshold(
            enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
            block_size, cfg.get("adaptive_c", 5),
        )
    else:
        raise ValueError(f"threshold_method inconnu : {method}")

    if cfg.get("invert", False):
        binary = cv2.bitwise_not(binary)

    return binary


def read_arc_number(image: np.ndarray, roi=None, cfg: dict = None) -> dict:
    """
    Lit le numéro gravé sur un arc dans une image capturée par la caméra ocr.

    roi optionnel, deux formats possibles :
      - tuple (x1, y1, x2, y2) : rectangle droit classique
      - dict {"p1": [x, y], "p2": [x, y], "height": h, "margin": m} :
        rectangle tourné le long de l'axe p1->p2 (voir crop_rotated()) --
        à utiliser quand le numéro n'est pas horizontal dans l'image.
    Si roi=None, l'image entière est utilisée.

    Retourne un dict avec les clés "text" (str), "confidence" (float 0-100),
    "value" (int, float ou None), "valid" (bool), "processed_image" (np.ndarray).

    confidence est la moyenne des confiances Tesseract des mots non vides
    détectés -- 0.0 si rien n'est reconnu. text est vide si Tesseract ne
    détecte aucun caractère. value/valid viennent de parse_arc_value() --
    voir sa docstring pour les deux conventions de numérotation gérées.
    """
    if cfg is None:
        cfg = {}

    gray = get_roi_gray(image, roi)
    processed = preprocess(gray, cfg)

    tess_config = f"--psm {cfg.get('tesseract_psm', 7)}"
    whitelist = cfg.get("tesseract_whitelist")
    if whitelist:
        tess_config += f" -c tessedit_char_whitelist={whitelist}"

    data = pytesseract.image_to_data(processed, config=tess_config, output_type=Output.DICT)

    words, confidences = [], []
    for text, conf in zip(data["text"], data["conf"]):
        text = text.strip()
        conf = float(conf)
        if text and conf >= 0:
            words.append(text)
            confidences.append(conf)

    result_text = "".join(words)
    result_confidence = sum(confidences) / len(confidences) if confidences else 0.0

    if not result_text:
        logger.warning("Aucun caractère reconnu par Tesseract sur cette image.")

    value, valid = parse_arc_value(result_text)

    if value is not None and not valid:
        logger.warning(f"Numéro reconnu ({value}) hors plage attendue -- lecture rejetée.")

    return {
        "text": result_text,
        "confidence": result_confidence,
        "value": value,
        "valid": valid,
        "processed_image": processed,
    }
