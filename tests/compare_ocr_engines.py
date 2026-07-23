"""
Compare Tesseract, EasyOCR et PaddleOCR sur la même image déjà capturée --
pas besoin de reconnecter la caméra. Charge par défaut la dernière capture
brute dans tests/output/OCR_Tesseract/ (ocr_raw_*.png), applique le ROI
configuré (config/ocr_roi.json) s'il existe, et lance les trois moteurs.

Utilisation :
    python -m tests.compare_ocr_engines
    python -m tests.compare_ocr_engines chemin/vers/image.png
"""

import sys
import json
from pathlib import Path
from datetime import datetime
import numpy as np
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config.loader import load_config
from logic.ocr_reader import read_arc_number
from logic.ocr_easyocr import read_arc_number_easyocr
from logic.ocr_paddleocr import read_arc_number_paddleocr
from logic.trace_log import append_trace

BASE_OUTPUT_DIR = Path(__file__).parent / "output" / "OCR_Tesseract"


def find_latest_raw_image(output_dir: Path):
    candidates = sorted(output_dir.glob("ocr_raw_*.png"))
    return candidates[-1] if candidates else None


def main():
    cfg = load_config()
    reading_cfg = cfg.get("ocr_reading", {})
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
        print("Aucun ROI défini -- lecture sur l'image entière (pas idéal pour comparer).")

    # Chaque moteur est sauvegardé tout de suite après son propre résultat --
    # comme ça, si PaddleOCR plante (dépendance encore instable chez nous),
    # on garde quand même les images et résultats de Tesseract/EasyOCR au
    # lieu de tout perdre.
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    trace_event = {
        "event": "compare_ocr_engines",
        "lighting_profile": lighting_profile,
        "image_used": image_path.name,
        "roi": roi,
    }

    print("\n=== Tesseract ===")
    tess_result = read_arc_number(image, roi=roi, cfg=reading_cfg)
    print(f"Texte : '{tess_result['text']}' -- confiance {tess_result['confidence']:.1f}/100 "
          f"-- valeur {tess_result['value']} ({'valide' if tess_result['valid'] else 'invalide'})")
    tess_out_name = f"compare_tesseract_input_{timestamp}.png"
    Image.fromarray(tess_result["processed_image"], mode="L").save(OUTPUT_DIR / tess_out_name)
    print(f"Image sauvegardée : {OUTPUT_DIR / tess_out_name}")
    trace_event["tesseract"] = {"text": tess_result["text"], "confidence": tess_result["confidence"],
                                 "value": tess_result["value"], "valid": tess_result["valid"]}

    print("\n=== EasyOCR (chargement du modèle possible au premier lancement -- patience) ===")
    easy_result = read_arc_number_easyocr(image, roi=roi, cfg=reading_cfg)
    print(f"Texte : '{easy_result['text']}' -- confiance {easy_result['confidence']:.1f}/100 "
          f"-- valeur {easy_result['value']} ({'valide' if easy_result['valid'] else 'invalide'})")
    easy_out_name = f"compare_easyocr_input_{timestamp}.png"
    Image.fromarray(easy_result["cropped_image"], mode="L").save(OUTPUT_DIR / easy_out_name)
    print(f"Image sauvegardée : {OUTPUT_DIR / easy_out_name}")
    trace_event["easyocr"] = {"text": easy_result["text"], "confidence": easy_result["confidence"],
                               "value": easy_result["value"], "valid": easy_result["valid"]}

    print("\n=== PaddleOCR (chargement du modèle possible au premier lancement -- patience) ===")
    try:
        paddle_result = read_arc_number_paddleocr(image, roi=roi, cfg=reading_cfg)
        print(f"Texte : '{paddle_result['text']}' -- confiance {paddle_result['confidence']:.1f}/100 "
              f"-- valeur {paddle_result['value']} ({'valide' if paddle_result['valid'] else 'invalide'})")
        paddle_out_name = f"compare_paddleocr_input_{timestamp}.png"
        Image.fromarray(paddle_result["processed_image"], mode="L").save(OUTPUT_DIR / paddle_out_name)
        print(f"Image sauvegardée : {OUTPUT_DIR / paddle_out_name}")
        trace_event["paddleocr"] = {"text": paddle_result["text"], "confidence": paddle_result["confidence"],
                                     "value": paddle_result["value"], "valid": paddle_result["valid"]}
    except Exception as e:
        print(f"PaddleOCR a échoué (environnement encore instable) : {e}")
        trace_event["paddleocr"] = {"error": str(e)}

    append_trace(OUTPUT_DIR, trace_event)


if __name__ == "__main__":
    main()
