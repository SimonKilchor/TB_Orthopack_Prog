"""
grid_search_v2_complet.py

Grid search OCR sur une image unique, avec ~75 variantes de prétraitement
(morphologie, relief, binarisation avancée, gradients, canaux, etc.),
testées avec Tesseract et EasyOCR, exportées dans un Excel avec miniatures.

Version étendue de tests/grid_search_ocr.py -- 11 familles de filtres
(A à K) au lieu de 3, dont Sauvola/Niblack (seuillage adaptatif local
via scikit-image), Laplacien de Gaussienne (LoG), différence de
Gaussiennes (DoG), gradient morphologique, black-hat, CLAHE, et canaux
couleur simulés.

Corrections apportées par rapport à la version d'origine :
  - Le lecteur EasyOCR est maintenant mis en cache (créé une seule fois)
    au lieu d'être rechargé à chaque variante -- sinon les ~75 variantes
    x plusieurs secondes de chargement de modèle rendent le script
    quasi inutilisable (dizaines de minutes au lieu de ~1-2 minutes).
  - parse_arc_value() distingue maintenant les deux conventions (entier
    1-99 SANS point, décimal 0.1-9.9 AVEC point) comme dans
    logic/ocr_reader.py, au lieu d'accepter n'importe quel nombre dans
    l'une ou l'autre plage (ex. "50.5" n'est plus validé à tort via la
    plage entière).

Note sur le style K (canaux couleur) : l'image de départ est déjà en
niveaux de gris (caméra ocr monochrome) -- un cv2.cvtColor(GRAY2BGR)
duplique la même valeur dans R/G/B, donc les 3 variantes de canal
donneront exactement le même résultat. Gardé tel quel (au cas où tu
testes un jour sur une image couleur), mais ne t'attends pas à une
différence ici.

Usage (depuis venv_ocr_compare -- a besoin de scikit-image en plus) :
    pip install openpyxl scikit-image easyocr pillow opencv-python
    python -m tests.grid_search_v2_complet chemin/vers/image.png
"""

import sys
import json
from pathlib import Path
from datetime import datetime
import cv2
import numpy as np
import pytesseract
from pytesseract import Output
from PIL import Image
from skimage.filters import threshold_sauvola, threshold_niblack

# Chemin d'installation Windows du binaire Tesseract -- pytesseract ne le
# trouve pas tout seul si "Add to PATH" n'a pas été coché à l'installation
# (même réglage que logic/ocr_reader.py -- ce script-ci est autonome et
# ne l'importe pas, donc il faut le refaire ici).
_TESSERACT_CMD = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
if _TESSERACT_CMD.exists():
    pytesseract.pytesseract.tesseract_cmd = str(_TESSERACT_CMD)

# ----------------------------------------------------------------------
# CONFIG MINIMALE
# ----------------------------------------------------------------------
BASE_OUTPUT_DIR = Path(__file__).parent / "output" / "OCR_Tesseract"

_easyocr_reader = None  # instance EasyOCR mise en cache -- voir note en tête de fichier


def get_easyocr_reader():
    global _easyocr_reader
    if _easyocr_reader is None:
        import easyocr
        print("Chargement du modèle EasyOCR (une seule fois)...")
        _easyocr_reader = easyocr.Reader(["en"], gpu=False)
    return _easyocr_reader


# ----------------------------------------------------------------------
# STYLES DE PRÉTRAITEMENT
# Chaque style prend un gray (uint8) + params, retourne une image uint8.
# ----------------------------------------------------------------------

def style_tophat_close_fill(gray, median_ksize, tophat_ksize, close_ksize, min_area, scale):
    denoised = cv2.medianBlur(gray, median_ksize) if median_ksize > 1 else gray
    kernel_tophat = cv2.getStructuringElement(cv2.MORPH_RECT, (tophat_ksize, tophat_ksize))
    tophat = cv2.morphologyEx(denoised, cv2.MORPH_TOPHAT, kernel_tophat)
    _, binary = cv2.threshold(tophat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close, iterations=2)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(closed)
    for cnt in contours:
        if cv2.contourArea(cnt) >= min_area:
            cv2.drawContours(filled, [cnt], -1, 255, thickness=cv2.FILLED)
    if scale != 1:
        filled = cv2.resize(filled, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return filled


def style_relief_close_fill(gray, median_ksize, high_pass_radius, close_ksize, min_area, scale):
    denoised = cv2.medianBlur(gray, median_ksize) if median_ksize > 1 else gray
    # relief simple : high-pass + blend
    blur = cv2.GaussianBlur(denoised, (0, 0), high_pass_radius)
    high = cv2.addWeighted(denoised, 1.8, blur, -0.8, 0)
    _, binary = cv2.threshold(high, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close, iterations=2)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(closed)
    for cnt in contours:
        if cv2.contourArea(cnt) >= min_area:
            cv2.drawContours(filled, [cnt], -1, 255, thickness=cv2.FILLED)
    if scale != 1:
        filled = cv2.resize(filled, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return filled


def style_grayscale_direct(gray, median_ksize, use_relief, scale):
    denoised = cv2.medianBlur(gray, median_ksize) if median_ksize > 1 else gray
    if use_relief:
        blur = cv2.GaussianBlur(denoised, (0, 0), 3)
        denoised = cv2.addWeighted(denoised, 1.8, blur, -0.8, 0)
    if scale != 1:
        denoised = cv2.resize(denoised, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return denoised


def style_blackhat_close_fill(gray, median_ksize, blackhat_ksize, close_ksize, min_area, scale):
    denoised = cv2.medianBlur(gray, median_ksize) if median_ksize > 1 else gray
    kernel_bh = cv2.getStructuringElement(cv2.MORPH_RECT, (blackhat_ksize, blackhat_ksize))
    blackhat = cv2.morphologyEx(denoised, cv2.MORPH_BLACKHAT, kernel_bh)
    _, binary = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close, iterations=2)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(closed)
    for cnt in contours:
        if cv2.contourArea(cnt) >= min_area:
            cv2.drawContours(filled, [cnt], -1, 255, thickness=cv2.FILLED)
    if scale != 1:
        filled = cv2.resize(filled, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return filled


def style_gradient_close_fill(gray, median_ksize, grad_ksize, close_ksize, min_area, scale):
    denoised = cv2.medianBlur(gray, median_ksize) if median_ksize > 1 else gray
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grad_ksize, grad_ksize))
    dil = cv2.dilate(denoised, kernel)
    ero = cv2.erode(denoised, kernel)
    grad = cv2.subtract(dil, ero)
    _, binary = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close, iterations=2)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(closed)
    for cnt in contours:
        if cv2.contourArea(cnt) >= min_area:
            cv2.drawContours(filled, [cnt], -1, 255, thickness=cv2.FILLED)
    if scale != 1:
        filled = cv2.resize(filled, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return filled


def style_clahe_close_fill(gray, median_ksize, clahe_clip, clahe_grid, close_ksize, min_area, scale):
    denoised = cv2.medianBlur(gray, median_ksize) if median_ksize > 1 else gray
    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(clahe_grid, clahe_grid))
    enhanced = clahe.apply(denoised)
    _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close, iterations=2)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(closed)
    for cnt in contours:
        if cv2.contourArea(cnt) >= min_area:
            cv2.drawContours(filled, [cnt], -1, 255, thickness=cv2.FILLED)
    if scale != 1:
        filled = cv2.resize(filled, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return filled


def style_sauvola_close_fill(gray, median_ksize, sauvola_k, sauvola_window, close_ksize, min_area, scale):
    denoised = cv2.medianBlur(gray, median_ksize) if median_ksize > 1 else gray
    thresh = threshold_sauvola(denoised, window_size=sauvola_window, k=sauvola_k)
    binary = (denoised > thresh).astype(np.uint8) * 255
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close, iterations=2)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(closed)
    for cnt in contours:
        if cv2.contourArea(cnt) >= min_area:
            cv2.drawContours(filled, [cnt], -1, 255, thickness=cv2.FILLED)
    if scale != 1:
        filled = cv2.resize(filled, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return filled


def style_niblack_close_fill(gray, median_ksize, niblack_k, niblack_window, close_ksize, min_area, scale):
    denoised = cv2.medianBlur(gray, median_ksize) if median_ksize > 1 else gray
    thresh = threshold_niblack(denoised, window_size=niblack_window, k=niblack_k)
    binary = (denoised > thresh).astype(np.uint8) * 255
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close, iterations=2)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(closed)
    for cnt in contours:
        if cv2.contourArea(cnt) >= min_area:
            cv2.drawContours(filled, [cnt], -1, 255, thickness=cv2.FILLED)
    if scale != 1:
        filled = cv2.resize(filled, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return filled


def style_log_close_fill(gray, median_ksize, log_sigma, close_ksize, min_area, scale):
    denoised = cv2.medianBlur(gray, median_ksize) if median_ksize > 1 else gray
    blur = cv2.GaussianBlur(denoised, (0, 0), log_sigma)
    log = cv2.Laplacian(blur, cv2.CV_16S, ksize=3)
    log = cv2.convertScaleAbs(log)
    _, binary = cv2.threshold(log, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close, iterations=2)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(closed)
    for cnt in contours:
        if cv2.contourArea(cnt) >= min_area:
            cv2.drawContours(filled, [cnt], -1, 255, thickness=cv2.FILLED)
    if scale != 1:
        filled = cv2.resize(filled, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return filled


def style_dog_close_fill(gray, median_ksize, sigma1, sigma2, close_ksize, min_area, scale):
    denoised = cv2.medianBlur(gray, median_ksize) if median_ksize > 1 else gray
    g1 = cv2.GaussianBlur(denoised, (0, 0), sigma1)
    g2 = cv2.GaussianBlur(denoised, (0, 0), sigma2)
    dog = cv2.subtract(g1, g2)
    dog = cv2.convertScaleAbs(dog)
    _, binary = cv2.threshold(dog, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close, iterations=2)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(closed)
    for cnt in contours:
        if cv2.contourArea(cnt) >= min_area:
            cv2.drawContours(filled, [cnt], -1, 255, thickness=cv2.FILLED)
    if scale != 1:
        filled = cv2.resize(filled, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return filled


def style_color_channel(gray, median_ksize, channel, scale):
    # gray ici est déjà L, mais on simule un passage couleur -> canal
    # pour rester compatible avec ton pipeline.
    denoised = cv2.medianBlur(gray, median_ksize) if median_ksize > 1 else gray
    # fake BGR à partir de gray
    bgr = cv2.cvtColor(denoised, cv2.COLOR_GRAY2BGR)
    if channel == "r":
        chan = bgr[:, :, 2]
    elif channel == "g":
        chan = bgr[:, :, 1]
    else:
        chan = bgr[:, :, 0]
    if scale != 1:
        chan = cv2.resize(chan, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return chan


# ----------------------------------------------------------------------
# VARIANTES
# ----------------------------------------------------------------------

def build_variants():
    variants = []

    # --- A : Top-hat + close + fill ---
    for tophat_k in (9, 15, 21):
        for close_k in (5, 9, 13):
            variants.append({
                "name": f"A_tophat{tophat_k}_close{close_k}",
                "style": "A",
                "params": {"median_ksize": 5, "tophat_ksize": tophat_k,
                           "close_ksize": close_k, "min_area": 30, "scale": 2},
                "psm": 7,
            })

    # --- B : Relief + close + fill ---
    for hp_r in (2, 3, 4):
        for close_k in (7, 11, 15):
            variants.append({
                "name": f"B_relief_hp{hp_r}_close{close_k}",
                "style": "B",
                "params": {"median_ksize": 5, "high_pass_radius": hp_r,
                           "close_ksize": close_k, "min_area": 40, "scale": 2},
                "psm": 7,
            })

    # --- C : Grayscale direct (avec/sans relief, différents PSM) ---
    for use_relief in (True, False):
        for psm in (6, 7, 8, 11, 13):
            variants.append({
                "name": f"C_gray_relief{use_relief}_psm{psm}",
                "style": "C",
                "params": {"median_ksize": 5, "use_relief": use_relief, "scale": 2},
                "psm": psm,
            })

    # --- D : Black-hat ---
    for bh_k in (9, 13, 17):
        for close_k in (9, 11):
            variants.append({
                "name": f"D_blackhat{bh_k}_close{close_k}",
                "style": "D",
                "params": {"median_ksize": 5, "blackhat_ksize": bh_k,
                           "close_ksize": close_k, "min_area": 30, "scale": 2},
                "psm": 7,
            })

    # --- E : Gradient morphologique ---
    for grad_k in (5, 7, 9):
        for close_k in (7, 11):
            variants.append({
                "name": f"E_gradient{grad_k}_close{close_k}",
                "style": "E",
                "params": {"median_ksize": 5, "grad_ksize": grad_k,
                           "close_ksize": close_k, "min_area": 30, "scale": 2},
                "psm": 7,
            })

    # --- F : CLAHE ---
    for clahe_clip in (2.0, 3.0):
        for close_k in (9, 11, 13):
            variants.append({
                "name": f"F_clahe{int(clahe_clip)}_close{close_k}",
                "style": "F",
                "params": {"median_ksize": 5, "clahe_clip": clahe_clip,
                           "clahe_grid": 8, "close_ksize": close_k,
                           "min_area": 30, "scale": 2},
                "psm": 7,
            })

    # --- G : Sauvola ---
    for k in (0.2, 0.3):
        for close_k in (9, 13):
            variants.append({
                "name": f"G_sauvola_k{k}_close{close_k}",
                "style": "G",
                "params": {"median_ksize": 5, "sauvola_k": k,
                           "sauvola_window": 25 if k == 0.2 else 31,
                           "close_ksize": close_k, "min_area": 30, "scale": 2},
                "psm": 7,
            })

    # --- H : Niblack ---
    for k in (0.2, 0.3):
        for close_k in (9, 13):
            variants.append({
                "name": f"H_niblack_k{k}_close{close_k}",
                "style": "H",
                "params": {"median_ksize": 5, "niblack_k": k,
                           "niblack_window": 25 if k == 0.2 else 31,
                           "close_ksize": close_k, "min_area": 30, "scale": 2},
                "psm": 7,
            })

    # --- I : LoG ---
    for sigma in (1.0, 2.0, 3.0):
        for close_k in (7, 11):
            variants.append({
                "name": f"I_log_sigma{sigma}_close{close_k}",
                "style": "I",
                "params": {"median_ksize": 5, "log_sigma": sigma,
                           "close_ksize": close_k, "min_area": 30, "scale": 2},
                "psm": 7,
            })

    # --- J : DoG ---
    for (s1, s2) in ((1, 2), (1, 3), (2, 4)):
        for close_k in (7, 11):
            variants.append({
                "name": f"J_dog_{s1}_{s2}_close{close_k}",
                "style": "J",
                "params": {"median_ksize": 5, "sigma1": s1, "sigma2": s2,
                           "close_ksize": close_k, "min_area": 30, "scale": 2},
                "psm": 7,
            })

    # --- K : canaux couleur simulés (R/G/B) ---
    for channel in ("r", "g", "b"):
        for psm in (7, 8):
            variants.append({
                "name": f"K_color_{channel}_psm{psm}",
                "style": "K",
                "params": {"median_ksize": 5, "channel": channel, "scale": 2},
                "psm": psm,
            })

    # --- Approfondissement autour du top du 1er run (blackhat/gradient/
    # tophat + EasyOCR étaient en tête) -- noyaux plus grands, mêmes styles. ---
    for bh_k, close_k in ((19, 9), (19, 13), (23, 11), (23, 15)):
        variants.append({
            "name": f"D_blackhat{bh_k}_close{close_k}",
            "style": "D",
            "params": {"median_ksize": 5, "blackhat_ksize": bh_k,
                       "close_ksize": close_k, "min_area": 30, "scale": 2},
            "psm": 7,
        })

    for grad_k, close_k in ((11, 11), (11, 13), (13, 13), (13, 15)):
        variants.append({
            "name": f"E_gradient{grad_k}_close{close_k}",
            "style": "E",
            "params": {"median_ksize": 5, "grad_ksize": grad_k,
                       "close_ksize": close_k, "min_area": 30, "scale": 2},
            "psm": 7,
        })

    for tophat_k, close_k in ((25, 13), (25, 15), (29, 13), (29, 17)):
        variants.append({
            "name": f"A_tophat{tophat_k}_close{close_k}",
            "style": "A",
            "params": {"median_ksize": 5, "tophat_ksize": tophat_k,
                       "close_ksize": close_k, "min_area": 30, "scale": 2},
            "psm": 7,
        })

    return variants


# ----------------------------------------------------------------------
# OCR
# ----------------------------------------------------------------------

def run_tesseract(processed, psm, whitelist="0123456789."):
    tess_config = f"--psm {psm}"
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
    return result_text, result_confidence


def run_easyocr(processed, allowlist="0123456789."):
    reader = get_easyocr_reader()  # mis en cache -- voir note en tête de fichier
    results = reader.readtext(processed, allowlist=allowlist)
    if not results:
        return "", 0.0
    text = "".join(r[1] for r in results)
    confidence = 100 * sum(r[2] for r in results) / len(results)
    return text, confidence


def parse_arc_value(text):
    """
    Comme logic.ocr_reader.parse_arc_value() : distingue les deux
    conventions selon la présence d'un point (entier 1-99 SANS point,
    décimal 0.1-9.9 AVEC point) au lieu d'accepter n'importe quel
    nombre dans l'une ou l'autre plage.
    """
    text = text.strip()
    if not text:
        return None, False

    if "." in text:
        try:
            value = float(text)
        except ValueError:
            return None, False
        return value, 0.1 <= value <= 9.9

    if text.isdigit():
        value = int(text)
        return value, 1 <= value <= 99

    return None, False


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------

def main():
    if len(sys.argv) > 1:
        image_path = Path(sys.argv[1])
    else:
        print("Passe un chemin d'image en argument.")
        return

    OUTPUT_DIR = BASE_OUTPUT_DIR
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Image utilisée : {image_path}")
    image = np.array(Image.open(image_path).convert("L"))
    gray = image  # ici, pas de ROI pour simplifier

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    thumb_dir = OUTPUT_DIR / f"grid_search_v2_{timestamp}"
    thumb_dir.mkdir(parents=True, exist_ok=True)

    variants = build_variants()
    print(f"\n{len(variants)} variantes à tester (Tesseract + EasyOCR)...\n")
    get_easyocr_reader()  # charge le modèle une seule fois avant la boucle

    results = []
    for i, v in enumerate(variants, 1):
        p = v["params"]
        try:
            style = v["style"]
            if style == "A":
                processed = style_tophat_close_fill(
                    gray, p["median_ksize"], p["tophat_ksize"],
                    p["close_ksize"], p["min_area"], p["scale"])
            elif style == "B":
                processed = style_relief_close_fill(
                    gray, p["median_ksize"], p["high_pass_radius"],
                    p["close_ksize"], p["min_area"], p["scale"])
            elif style == "C":
                processed = style_grayscale_direct(
                    gray, p["median_ksize"], p["use_relief"], p["scale"])
            elif style == "D":
                processed = style_blackhat_close_fill(
                    gray, p["median_ksize"], p["blackhat_ksize"],
                    p["close_ksize"], p["min_area"], p["scale"])
            elif style == "E":
                processed = style_gradient_close_fill(
                    gray, p["median_ksize"], p["grad_ksize"],
                    p["close_ksize"], p["min_area"], p["scale"])
            elif style == "F":
                processed = style_clahe_close_fill(
                    gray, p["median_ksize"], p["clahe_clip"], p["clahe_grid"],
                    p["close_ksize"], p["min_area"], p["scale"])
            elif style == "G":
                processed = style_sauvola_close_fill(
                    gray, p["median_ksize"], p["sauvola_k"], p["sauvola_window"],
                    p["close_ksize"], p["min_area"], p["scale"])
            elif style == "H":
                processed = style_niblack_close_fill(
                    gray, p["median_ksize"], p["niblack_k"], p["niblack_window"],
                    p["close_ksize"], p["min_area"], p["scale"])
            elif style == "I":
                processed = style_log_close_fill(
                    gray, p["median_ksize"], p["log_sigma"],
                    p["close_ksize"], p["min_area"], p["scale"])
            elif style == "J":
                processed = style_dog_close_fill(
                    gray, p["median_ksize"], p["sigma1"], p["sigma2"],
                    p["close_ksize"], p["min_area"], p["scale"])
            elif style == "K":
                processed = style_color_channel(
                    gray, p["median_ksize"], p["channel"], p["scale"])
            else:
                processed = gray.copy()

            # Tesseract et EasyOCR sont chacun dans leur propre try/except --
            # si Tesseract n'est toujours pas trouvé sur ta machine, ça ne
            # doit pas faire perdre le résultat EasyOCR de la variante.
            try:
                tess_text, tess_confidence = run_tesseract(processed, v["psm"])
                tess_value, tess_valid = parse_arc_value(tess_text)
            except Exception as e:
                tess_text, tess_confidence, tess_value, tess_valid = f"(erreur : {e})", 0.0, None, False

            easy_text, easy_confidence = run_easyocr(processed)
            easy_value, easy_valid = parse_arc_value(easy_text)

            thumb_name = f"{v['name']}.png"
            Image.fromarray(processed, mode="L").save(thumb_dir / thumb_name)

            results.append({
                "name": v["name"], "style": v["style"], "params": p, "psm": v["psm"],
                "tess_text": tess_text, "tess_confidence": tess_confidence,
                "tess_value": tess_value, "tess_valid": tess_valid,
                "easy_text": easy_text, "easy_confidence": easy_confidence,
                "easy_value": easy_value, "easy_valid": easy_valid,
                "thumb_path": thumb_dir / thumb_name,
            })
            best_valid = tess_valid or easy_valid
            print(f"[{i}/{len(variants)}] {v['name']:35s} -- Tesseract '{tess_text}' (conf {tess_confidence:.0f}) "
                  f"| EasyOCR '{easy_text}' (conf {easy_confidence:.0f})"
                  f"{'  <-- valide' if best_valid else ''}")

        except Exception as e:
            print(f"[{i}/{len(variants)}] {v['name']:35s} -> ERREUR : {e}")
            results.append({
                "name": v["name"], "style": v["style"], "params": p, "psm": v["psm"],
                "tess_text": "", "tess_confidence": 0.0, "tess_value": None, "tess_valid": False,
                "easy_text": "", "easy_confidence": 0.0, "easy_value": None, "easy_valid": False,
                "thumb_path": None, "error": str(e),
            })

    def sort_key(r):
        any_valid = r["tess_valid"] or r["easy_valid"]
        best_conf = max(r["tess_confidence"], r["easy_confidence"])
        return (not any_valid, -best_conf)

    results.sort(key=sort_key)

    write_excel(results, thumb_dir, OUTPUT_DIR / f"grid_search_v2_results_{timestamp}.xlsx")
    print(f"\nRésultats Excel : {OUTPUT_DIR / f'grid_search_v2_results_{timestamp}.xlsx'}")
    print(f"Miniatures dans : {thumb_dir}")


def write_excel(results, thumb_dir, out_path):
    from openpyxl import Workbook
    from openpyxl.drawing.image import Image as XLImage
    from openpyxl.styles import Font

    wb = Workbook()
    ws = wb.active
    ws.title = "Grid search OCR v2"

    headers = ["Rang", "Miniature", "Nom variante", "Style", "Paramètres", "PSM",
               "Tesseract : texte", "Tesseract : valeur", "Tesseract : valide", "Tesseract : conf.",
               "EasyOCR : texte", "EasyOCR : valeur", "EasyOCR : valide", "EasyOCR : conf."]
    ws.append(headers)
    for cell in ws[1]:
        cell.font = Font(bold=True)

    ws.column_dimensions["B"].width = 22
    ws.column_dimensions["C"].width = 30
    ws.column_dimensions["E"].width = 45

    for row_idx, r in enumerate(results, start=2):
        ws.row_dimensions[row_idx].height = 110
        ws.cell(row=row_idx, column=1, value=row_idx - 1)
        ws.cell(row=row_idx, column=3, value=r["name"])
        ws.cell(row=row_idx, column=4, value=r["style"])
        ws.cell(row=row_idx, column=5, value=json.dumps(r["params"], ensure_ascii=False))
        ws.cell(row=row_idx, column=6, value=r["psm"])
        ws.cell(row=row_idx, column=7, value=r["tess_text"] or r.get("error", ""))
        ws.cell(row=row_idx, column=8, value=r["tess_value"])
        ws.cell(row=row_idx, column=9, value="OUI" if r["tess_valid"] else "non")
        ws.cell(row=row_idx, column=10, value=round(r["tess_confidence"], 1))
        ws.cell(row=row_idx, column=11, value=r["easy_text"])
        ws.cell(row=row_idx, column=12, value=r["easy_value"])
        ws.cell(row=row_idx, column=13, value="OUI" if r["easy_valid"] else "non")
        ws.cell(row=row_idx, column=14, value=round(r["easy_confidence"], 1))

        if r.get("thumb_path"):
            try:
                img = XLImage(str(r["thumb_path"]))
                img.height = 140
                img.width = 140
                ws.add_image(img, f"B{row_idx}")
            except Exception as e:
                ws.cell(row=row_idx, column=2, value=f"(erreur miniature : {e})")

    wb.save(out_path)


if __name__ == "__main__":
    main()
