"""
Teste le pipeline expérimental n°6 (logic/ocr_pipeline_v6.py) avec
Tesseract ET EasyOCR, sur la même image déjà capturée -- part de
enhance_relief() (au lieu d'un top-hat brut comme v5) puis enchaîne
seuillage -> closing -> fill contours -> upscale.

À lancer depuis venv_ocr_compare (a besoin de pytesseract ET easyocr).

Utilisation :
    python -m tests.test_pipeline_v6
    python -m tests.test_pipeline_v6 chemin/vers/image.png
"""

import sys
import json
from pathlib import Path
from datetime import datetime
import numpy as np
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config.loader import load_config
from logic.ocr_pipeline_v6 import read_arc_number_v6_tesseract, read_arc_number_v6_easyocr
from logic.trace_log import append_trace

BASE_OUTPUT_DIR = Path(__file__).parent / "output" / "OCR_Tesseract"


def find_latest_raw_image(output_dir: Path):
    candidates = sorted(output_dir.glob("ocr_raw_*.png"))
    return candidates[-1] if candidates else None


def main():
    cfg = load_config()
    v6_cfg = cfg.get("ocr_reading_v6", {})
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

    print("\n=== Pipeline v6 + Tesseract ===")
    tess_result = read_arc_number_v6_tesseract(image, roi=roi, cfg=v6_cfg)
    print(f"Texte : '{tess_result['text']}' -- confiance {tess_result['confidence']:.1f}/100 "
          f"-- valeur {tess_result['value']} ({'valide' if tess_result['valid'] else 'invalide'})")

    print("\n=== Pipeline v6 + EasyOCR (chargement du modèle possible -- patience) ===")
    easy_result = read_arc_number_v6_easyocr(image, roi=roi, cfg=v6_cfg)
    print(f"Texte : '{easy_result['text']}' -- confiance {easy_result['confidence']:.1f}/100 "
          f"-- valeur {easy_result['value']} ({'valide' if easy_result['valid'] else 'invalide'})")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tess_out_name = f"pipeline_v6_tesseract_input_{timestamp}.png"
    easy_out_name = f"pipeline_v6_easyocr_input_{timestamp}.png"
    Image.fromarray(tess_result["processed_image"], mode="L").save(OUTPUT_DIR / tess_out_name)
    Image.fromarray(easy_result["processed_image"], mode="L").save(OUTPUT_DIR / easy_out_name)
    print(f"\nImages sauvegardées dans {OUTPUT_DIR} ({tess_out_name} / {easy_out_name})")

    append_trace(OUTPUT_DIR, {
        "event": "test_pipeline_v6",
        "lighting_profile": lighting_profile,
        "image_used": image_path.name,
        "roi": roi,
        "tesseract": {"text": tess_result["text"], "confidence": tess_result["confidence"],
                      "value": tess_result["value"], "valid": tess_result["valid"]},
        "easyocr": {"text": easy_result["text"], "confidence": easy_result["confidence"],
                    "value": easy_result["value"], "valid": easy_result["valid"]},
    })


if __name__ == "__main__":
    main()
