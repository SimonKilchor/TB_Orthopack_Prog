"""
Test de lecture OCR bout en bout : connexion à la caméra ocr, capture
avec l'exposition/gain configurés (config.yaml -- cameras.ocr), puis
lecture du numéro gravé via logic/ocr_reader.py.

Sauvegarde l'image brute ET l'image prétraitée (celle vue par Tesseract)
dans tests/output/, pour vérifier visuellement pourquoi une lecture
échoue ou est peu fiable.

Utilisation :
    python -m tests.test_ocr_read
"""

import logging
import json
import sys
from pathlib import Path
from datetime import datetime
import cv2
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config.loader import load_config
from hardware.camera_daheng import DahengCamera
from logic.ocr_reader import read_arc_number, get_roi_gray, enhance_relief
from logic.trace_log import append_trace

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

BASE_OUTPUT_DIR = Path(__file__).parent / "output" / "OCR_Tesseract"


def main():
    cfg = load_config()
    ocr_cfg = cfg["cameras"]["ocr"]
    reading_cfg = cfg.get("ocr_reading", {})
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    lighting_profile = ocr_cfg.get("lighting_profile", "default")
    OUTPUT_DIR = BASE_OUTPUT_DIR / lighting_profile
    print(f"Profil d'éclairage actif : {lighting_profile} -> {OUTPUT_DIR}")

    print(f"=== Caméra ocr ({ocr_cfg['model']}, SN={ocr_cfg['sn']}) ===")
    camera = DahengCamera(sn=ocr_cfg["sn"], name="ocr")

    if not camera.connect():
        print("Échec de connexion. Vérifie que Galaxy Viewer est fermé et que la caméra est branchée.")
        return

    camera.set_exposure(exposure_us=ocr_cfg.get("exposure_us", 50000))
    camera.set_gain(gain_db=ocr_cfg.get("gain_db", 0.0))

    print("Capture d'une image...")
    image = camera.capture_image()
    camera.close()

    if image is None:
        print("Échec de la capture. Vérifie l'éclairage UV et l'exposition (tests/tune_ocr_exposure.py).")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_path = OUTPUT_DIR / f"ocr_raw_{timestamp}.png"
    Image.fromarray(image, mode="L").save(raw_path)
    print(f"Image brute sauvegardée : {raw_path} "
          f"(résolution={image.shape[1]}x{image.shape[0]}, "
          f"min={image.min()}, max={image.max()}, moyenne={image.mean():.1f} / 255)")

    roi_path = Path(__file__).parent.parent / "config" / "ocr_roi.json"
    roi = None
    if roi_path.exists():
        with open(roi_path, "r", encoding="utf-8") as f:
            roi = json.load(f)  # dict {"p1", "p2", "height", "margin"} -- voir pick_ocr_roi.py
        print(f"ROI orienté chargé : {roi}")
    else:
        print("Aucun ROI défini (config/ocr_roi.json absent) -- lecture sur l'image entière.")

    # Sauvegarde du crop ROI brut, et de sa version relief-enhanced (si
    # activé), AVANT CLAHE/seuillage -- pour voir l'effet réel du filtre
    # indépendamment de ce que le seuillage adaptatif fait ensuite (qui
    # peut masquer la différence dans le résultat binarisé final).
    roi_crop = get_roi_gray(image, roi)
    roi_crop_path = OUTPUT_DIR / f"ocr_roi_crop_{timestamp}.png"
    Image.fromarray(roi_crop, mode="L").save(roi_crop_path)
    print(f"Crop ROI (avant tout traitement) sauvegardé : {roi_crop_path}")

    if reading_cfg.get("relief_enhancement", False):
        relief_img = enhance_relief(roi_crop, reading_cfg)
        relief_path = OUTPUT_DIR / f"ocr_relief_enhanced_{timestamp}.png"
        Image.fromarray(relief_img, mode="L").save(relief_path)
        print(f"Crop relief-enhanced (avant CLAHE/seuillage) sauvegardé : {relief_path}")

        # Test isolé : seuillage simple (Otsu, sans CLAHE ni flou médian ni
        # adaptatif) directement sur l'image relief-enhanced -- pour voir si
        # le high-pass/overlay/courbes suffit déjà à donner un binaire propre,
        # sans passer par le pipeline complet de preprocess().
        _, relief_binary = cv2.threshold(relief_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        relief_binary_path = OUTPUT_DIR / f"ocr_relief_binary_otsu_{timestamp}.png"
        Image.fromarray(relief_binary, mode="L").save(relief_binary_path)
        print(f"Crop relief-enhanced + seuillage Otsu simple sauvegardé : {relief_binary_path}")

    result = read_arc_number(image, roi=roi, cfg=reading_cfg)

    processed_path = OUTPUT_DIR / f"ocr_processed_{timestamp}.png"
    Image.fromarray(result["processed_image"], mode="L").save(processed_path)
    print(f"Image prétraitée sauvegardée : {processed_path}")

    print(f"\nTexte reconnu : '{result['text']}'")
    print(f"Confiance moyenne : {result['confidence']:.1f} / 100")
    print(f"Valeur interprétée : {result['value']} -- {'valide' if result['valid'] else 'INVALIDE'}")
    print("(rappel : deux conventions possibles, entier 1-99 ou décimal 0.1-9.9 -- "
          "à trancher une fois que des lectures réelles arrivent)")

    append_trace(OUTPUT_DIR, {
        "event": "test_ocr_read",
        "lighting_profile": lighting_profile,
        "exposure_us": ocr_cfg.get("exposure_us"),
        "gain_db": ocr_cfg.get("gain_db"),
        "roi": roi,
        "relief_enhancement": reading_cfg.get("relief_enhancement", False),
        "raw_image": raw_path.name,
        "processed_image": processed_path.name,
        "text": result["text"],
        "confidence": result["confidence"],
        "value": result["value"],
        "valid": result["valid"],
    })


if __name__ == "__main__":
    main()
