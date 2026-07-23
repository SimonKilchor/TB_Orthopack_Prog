"""
Teste Tesseract ET EasyOCR sur TOUTES tes captures déjà labellisées
(labels.jsonl), séparément pour "entier" (1-99, sans point) et "décimal"
(0.1-9.9, avec point) -- au lieu de comparer les moteurs à la main, une
capture à la fois, comme tests/compare_ocr_engines.py (qui reste utile
pour un test rapide en direct, mais ne donne pas de pourcentage global).

Pourquoi ce script : jusqu'ici, Tesseract/EasyOCR n'ont été essayés qu'à
l'œil sur un mélange d'exemples "entier" et "décimal" (les 2e étant plus
complexes -- chiffre + point + chiffre, 3 caractères). Vu qu'on vient de
mesurer que l'approche par corrélation marche BEAUCOUP mieux sur "entier"
seul (35.7% de fiabilité) que sur "décimal" (0%), il vaut la peine de
vérifier si Tesseract/EasyOCR -- écartés en bloc à l'époque -- s'en
sortent mieux sur les "entier" isolés (numéro plus simple, pas de point
à confondre avec le fond).

Utilise directement les crops complets de labels.jsonl (déjà bien
cadrés, pas besoin de ROI supplémentaire) avec le prétraitement standard
de chaque moteur (logic/ocr_reader.read_arc_number, logic/ocr_easyocr.
read_arc_number_easyocr, config.yaml section ocr_reading).

Utilisation :
    python -m tests.test_ocr_engines_on_dataset
"""

import sys
import json
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np
from PIL import Image

from config.loader import load_config
from logic.ocr_reader import read_arc_number
from logic.ocr_easyocr import read_arc_number_easyocr

BASE_OUTPUT_DIR = Path(__file__).parent / "output" / "OCR_dataset"


def load_labels(labels_path: Path) -> list:
    entries = []
    if not labels_path.exists():
        return entries
    with open(labels_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


def group_of(value: str) -> str:
    return "decimal" if "." in value else "entier"


def values_match(true_value_str: str, parsed_value) -> bool:
    """Compare la valeur labellisée (string, ex. '13' ou '0.4') à la
    valeur parsée par le moteur (int, float, ou None)."""
    if parsed_value is None:
        return False
    try:
        if "." in true_value_str:
            return abs(float(true_value_str) - float(parsed_value)) < 1e-6
        return int(true_value_str) == int(parsed_value)
    except (ValueError, TypeError):
        return False


def main():
    cfg_all = load_config()
    lighting_profile = cfg_all["cameras"]["ocr"].get("lighting_profile", "default")
    profile_dir = BASE_OUTPUT_DIR / lighting_profile
    labels_path = profile_dir / "labels.jsonl"

    tess_cfg = cfg_all.get("ocr_reading", {})

    entries = load_labels(labels_path)
    if not entries:
        print(f"Aucune entrée dans {labels_path}.")
        return

    GROUPS = ("global", "entier", "decimal")
    ENGINES = ("tesseract", "easyocr")

    stats = {g: {e: {"correct": 0, "total": 0} for e in ENGINES} for g in GROUPS}
    mistakes = {e: [] for e in ENGINES}

    for entry in entries:
        crop_path = profile_dir / entry["crop_file"]
        if not crop_path.exists():
            continue
        value = entry["value"]
        group = group_of(value)

        try:
            gray = np.array(Image.open(crop_path).convert("L"))
        except (OSError, ValueError) as e:
            print(f"Crop ignoré (illisible) : {crop_path.name} ({e})")
            continue

        try:
            tess_result = read_arc_number(gray, cfg=tess_cfg)
        except Exception as e:
            tess_result = {"value": None, "text": f"<erreur: {e}>"}

        try:
            easy_result = read_arc_number_easyocr(gray, cfg=tess_cfg)
        except Exception as e:
            easy_result = {"value": None, "text": f"<erreur: {e}>"}

        results = {"tesseract": tess_result, "easyocr": easy_result}

        for engine in ENGINES:
            ok = values_match(value, results[engine].get("value"))
            for g in ("global", group):
                stats[g][engine]["total"] += 1
                if ok:
                    stats[g][engine]["correct"] += 1
            if not ok:
                mistakes[engine].append((crop_path.name, value, results[engine].get("text", "")))

    labels_txt = {"global": "GLOBAL (tout confondu)", "entier": "ENTIER 1-99 (sans point)",
                  "decimal": "DECIMAL 0.1-9.9 (avec point)"}

    for g in GROUPS:
        print(f"=== {labels_txt[g]} ===")
        total = stats[g]["tesseract"]["total"]
        if total == 0:
            print("  Aucun exemple dans ce groupe.\n")
            continue
        for engine in ENGINES:
            c, t = stats[g][engine]["correct"], stats[g][engine]["total"]
            print(f"  {engine:10s} : {c}/{t} = {100 * c / t:.1f}%")
        print()

    for engine in ENGINES:
        if mistakes[engine]:
            print(f"\nErreurs {engine} (fichier -- attendu -> texte brut lu) :")
            for name, value, text in mistakes[engine][:30]:
                print(f"  {name} -- '{value}' -> '{text}'")
            if len(mistakes[engine]) > 30:
                print(f"  ... et {len(mistakes[engine]) - 30} de plus.")


if __name__ == "__main__":
    main()
