"""
Grid search OCR -- au lieu de régler les filtres à la main un par un,
ce script essaie automatiquement une trentaine de combinaisons de
prétraitement sur la MÊME image déjà capturée, lance Tesseract sur
chacune, et exporte un fichier Excel trié par confiance décroissante
(les lectures valides -- 1-99 ou 0.1-9.9 -- en premier), avec une
miniature de l'image obtenue à côté de chaque ligne.

Trois familles de variantes testées (les mêmes idées explorées à la main
dans v2/v5/v6/v7, mais systématisées) :
  A. tophat_close_fill  -- top-hat -> seuil otsu -> closing -> fill contours
  B. relief_close_fill  -- enhance_relief -> dilate (optionnel) -> seuil
     otsu -> closing -> fill contours
  C. grayscale_direct   -- PAS de binarisation, juste flou/relief +
     agrandissement, envoyé tel quel à Tesseract avec différents --psm
     (pertinent si la binarisation détruit plus qu'elle n'aide -- cf.
     comparaison du 14/07 où l'image en niveaux de gris était plus
     lisible à l'œil que toutes les versions binarisées).

Chaque variante est lue à la fois par Tesseract ET EasyOCR (colonnes
séparées) -- le premier run (sans EasyOCR) a confirmé que la famille C
(pas de binarisation) est la plus prometteuse pour Tesseract ; reste à
voir si EasyOCR, entraîné sur du texte "en situation réelle", s'en sort
mieux que Tesseract sur les familles A/B (contour binarisé).

Utilisation (depuis venv_ocr_compare -- a besoin d'openpyxl en plus) :
    pip install openpyxl
    python -m tests.grid_search_ocr
    python -m tests.grid_search_ocr chemin/vers/image.png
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

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config.loader import load_config
from logic.ocr_reader import get_roi_gray, parse_arc_value, enhance_relief
from logic.ocr_easyocr import get_reader as get_easyocr_reader

BASE_OUTPUT_DIR = Path(__file__).parent / "output" / "OCR_Tesseract"


def find_latest_raw_image(output_dir: Path):
    candidates = sorted(output_dir.glob("ocr_raw_*.png"))
    return candidates[-1] if candidates else None


# ------------------------------------------------------------------
# Les 3 familles de prétraitement -- chacune retourne l'image finale
# (à donner à Tesseract) à partir du ROI en niveaux de gris.
# ------------------------------------------------------------------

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


def style_relief_close_fill(gray, median_ksize, pre_dilate_ksize, close_ksize, min_area, scale):
    denoised = cv2.medianBlur(gray, median_ksize) if median_ksize > 1 else gray
    relief_cfg = {"high_pass_radius": 3, "relief_blend_mode": "hard_light",
                  "relief_curve_gamma": 0.7, "emboss_strength": 0.0}
    relief = enhance_relief(denoised, relief_cfg)
    if pre_dilate_ksize > 1:
        kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pre_dilate_ksize, pre_dilate_ksize))
        relief = cv2.dilate(relief, kernel_dilate, iterations=1)
    _, binary = cv2.threshold(relief, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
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
        relief_cfg = {"high_pass_radius": 3, "relief_blend_mode": "hard_light",
                      "relief_curve_gamma": 0.7, "emboss_strength": 0.0}
        denoised = enhance_relief(denoised, relief_cfg)
    if scale != 1:
        denoised = cv2.resize(denoised, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return denoised


def build_variants():
    """Liste curatée de variantes (pas un produit cartésien complet --
    ça ferait des centaines de lignes illisibles). Ajuste ces listes si
    tu veux explorer d'autres valeurs."""
    variants = []

    for tophat_k in (9, 15, 21):
        for close_k in (5, 9, 13):
            variants.append({
                "name": f"A_tophat{tophat_k}_close{close_k}",
                "style": "A",
                "params": {"median_ksize": 5, "tophat_ksize": tophat_k,
                           "close_ksize": close_k, "min_area": 30, "scale": 2},
                "psm": 7,
            })

    for pre_dilate in (0, 5, 9):
        for close_k in (7, 11, 15):
            variants.append({
                "name": f"B_dilate{pre_dilate}_close{close_k}",
                "style": "B",
                "params": {"median_ksize": 5, "pre_dilate_ksize": pre_dilate,
                           "close_ksize": close_k, "min_area": 40, "scale": 2},
                "psm": 7,
            })

    for use_relief in (True, False):
        for psm in (6, 7, 8, 11, 13):
            variants.append({
                "name": f"C_gray_relief{use_relief}_psm{psm}",
                "style": "C",
                "params": {"median_ksize": 5, "use_relief": use_relief, "scale": 2},
                "psm": psm,
            })

    return variants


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
    reader = get_easyocr_reader()
    results = reader.readtext(processed, allowlist=allowlist)
    if not results:
        return "", 0.0
    text = "".join(r[1] for r in results)
    confidence = 100 * sum(r[2] for r in results) / len(results)
    return text, confidence


def main():
    cfg = load_config()
    lighting_profile = cfg["cameras"]["ocr"].get("lighting_profile", "default")
    OUTPUT_DIR = BASE_OUTPUT_DIR / lighting_profile
    print(f"Profil d'éclairage actif : {lighting_profile} -> {OUTPUT_DIR}")

    if len(sys.argv) > 1:
        image_path = Path(sys.argv[1])
    else:
        image_path = find_latest_raw_image(OUTPUT_DIR)
        if image_path is None:
            print(f"Aucune image trouvée dans {OUTPUT_DIR}. "
                  "Lance d'abord tests.test_ocr_read, ou passe un chemin en argument.")
            return

    print(f"Image utilisée : {image_path}")
    image = np.array(Image.open(image_path).convert("L"))

    roi_path = Path(__file__).parent.parent / "config" / "ocr_roi.json"
    roi = None
    if roi_path.exists():
        with open(roi_path, "r", encoding="utf-8") as f:
            roi = json.load(f)
        print(f"ROI orienté chargé : {roi}")
    else:
        print("Aucun ROI défini -- lecture sur l'image entière (pas idéal).")

    gray = get_roi_gray(image, roi)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    thumb_dir = OUTPUT_DIR / f"grid_search_{timestamp}"
    thumb_dir.mkdir(parents=True, exist_ok=True)

    variants = build_variants()
    print(f"\n{len(variants)} variantes à tester (Tesseract + EasyOCR)...\n")
    print("Chargement du modèle EasyOCR (patience, une seule fois)...")
    get_easyocr_reader()  # forcé ici pour ne pas polluer le timing/log de chaque variante

    results = []
    for i, v in enumerate(variants, 1):
        p = v["params"]
        try:
            if v["style"] == "A":
                processed = style_tophat_close_fill(
                    gray, p["median_ksize"], p["tophat_ksize"], p["close_ksize"], p["min_area"], p["scale"])
            elif v["style"] == "B":
                processed = style_relief_close_fill(
                    gray, p["median_ksize"], p["pre_dilate_ksize"], p["close_ksize"], p["min_area"], p["scale"])
            else:  # C
                processed = style_grayscale_direct(gray, p["median_ksize"], p["use_relief"], p["scale"])

            tess_text, tess_confidence = run_tesseract(processed, v["psm"])
            tess_value, tess_valid = parse_arc_value(tess_text)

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

    # Tri : au moins un des deux moteurs valide d'abord, puis par la
    # meilleure confiance des deux (max Tesseract/EasyOCR) décroissante.
    def sort_key(r):
        any_valid = r["tess_valid"] or r["easy_valid"]
        best_conf = max(r["tess_confidence"], r["easy_confidence"])
        return (not any_valid, -best_conf)

    results.sort(key=sort_key)

    write_excel(results, thumb_dir, OUTPUT_DIR / f"grid_search_results_{timestamp}.xlsx")
    print(f"\nRésultats Excel : {OUTPUT_DIR / f'grid_search_results_{timestamp}.xlsx'}")
    print(f"Miniatures dans : {thumb_dir}")


def write_excel(results, thumb_dir, out_path):
    from openpyxl import Workbook
    from openpyxl.drawing.image import Image as XLImage
    from openpyxl.styles import Font

    wb = Workbook()
    ws = wb.active
    ws.title = "Grid search OCR"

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
