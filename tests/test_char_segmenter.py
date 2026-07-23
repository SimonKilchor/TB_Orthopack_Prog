"""
Validation BOUT-EN-BOUT : capture complète (numéro entier, ex. "0.4") ->
segmentation automatique (logic/char_segmenter.py) -> reconnaissance par
corrélation (logic/digit_matcher.py) -- SANS AUCUN clic manuel,
contrairement à tout ce qui a été testé jusqu'ici (qui nécessitait
tests/split_dataset_characters.py pour séparer les caractères à la main).

Deux métriques rapportées séparément :
  1. Taux de segmentation correcte : le nombre de caractères détectés
     automatiquement correspond-il exactement au nombre attendu (longueur
     de la valeur labellisée) ? Si non, la lecture bout-en-bout de cet
     exemple n'est pas testée (pas d'alignement fiable possible).
  2. Précision de lecture bout-en-bout : parmi les cas où la segmentation
     est correcte, le numéro reconstruit (caractère par caractère, via
     corrélation) est-il EXACTEMENT égal à la valeur labellisée ?

IMPORTANT (honnêteté du test) : quand on reconnaît un caractère
automatiquement découpé dans une photo donnée, on exclut de la base de
référence TOUS les exemples manuels provenant de la MÊME photo (même
préfixe de timestamp) -- pas seulement le clic exact comme dans
tests/test_digit_matcher.py. Sinon le test triche : un crop automatique
et le crop manuel du même caractère, sur la même vraie image, sont
quasi identiques, ce qui gonflerait artificiellement le score sans
prouver que ça généralise à un nouvel arc.

Découpage supplémentaire par CONVENTION DE NUMÉROTATION (à la demande de
Simon le 16/07, qui soupçonne que les arcs "entier 1-99" et les arcs
"décimal 0.1-9.9" sont dans des matières différentes, donc pas forcément
éclairés/lus avec la même fiabilité) : les résultats sont reportés à la
fois globalement ET séparément pour value SANS point (entier, 1-99) vs
value AVEC point (décimal, 0.1-9.9) -- si un des deux groupes est
nettement pire, ça pointe vers un problème de matière/éclairage
spécifique à ce groupe plutôt qu'un problème d'algorithme général.

Utilisation :
    python -m tests.test_char_segmenter
"""

import sys
import json
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from PIL import Image

from config.loader import load_config
from logic.digit_matcher import load_reference_database, char_for_class, DEFAULT_RESIZE
from logic.char_segmenter import segment_characters

BASE_OUTPUT_DIR = Path(__file__).parent / "output" / "OCR_dataset"


def _similarity(a: np.ndarray, b: np.ndarray) -> float:
    result = cv2.matchTemplate(a.astype(np.float32), b.astype(np.float32), cv2.TM_CCOEFF_NORMED)
    return float(result[0, 0])


def match_excluding_timestamp(char_gray: np.ndarray, db: dict, timestamp: str,
                               resize_to=DEFAULT_RESIZE) -> str:
    """Comme digit_matcher.match_character(), mais exclut TOUTE la photo
    d'origine (préfixe de timestamp), pas juste un chemin exact -- voir
    docstring du module."""
    query = cv2.resize(char_gray, resize_to, interpolation=cv2.INTER_AREA)
    best_class, best_score = None, -2.0
    for class_name, images in db.items():
        for img_path, ref_img in images:
            if img_path.stem.startswith(timestamp):
                continue
            score = _similarity(query, ref_img)
            if score > best_score:
                best_score = score
                best_class = class_name
    return best_class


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


def main():
    cfg_all = load_config()
    lighting_profile = cfg_all["cameras"]["ocr"].get("lighting_profile", "default")
    profile_dir = BASE_OUTPUT_DIR / lighting_profile
    labels_path = profile_dir / "labels.jsonl"
    characters_dir = profile_dir / "characters"

    seg_cfg = cfg_all.get("char_segmentation", {})

    db = load_reference_database(characters_dir)
    if not db:
        print(f"Base de référence vide dans {characters_dir}. "
              "Lance d'abord tests.label_ocr_dataset puis tests.split_dataset_characters.")
        return

    entries = load_labels(labels_path)
    if not entries:
        print(f"Aucune entrée dans {labels_path}.")
        return

    GROUPS = ("global", "entier", "decimal")

    def group_of(value: str) -> str:
        return "decimal" if "." in value else "entier"

    stats = {g: {"seg_correct": 0, "seg_total": 0, "e2e_correct": 0, "e2e_total": 0,
                 "seg_mistakes": [], "e2e_mistakes": []} for g in GROUPS}

    for entry in entries:
        crop_path = profile_dir / entry["crop_file"]
        if not crop_path.exists():
            continue
        value = entry["value"]
        timestamp = entry["timestamp"]
        group = group_of(value)

        try:
            gray = np.array(Image.open(crop_path).convert("L"))
        except (OSError, ValueError) as e:
            print(f"Crop ignoré (illisible) : {crop_path.name} ({e})")
            continue
        segments = segment_characters(gray, seg_cfg)

        for g in ("global", group):
            stats[g]["seg_total"] += 1
        seg_ok = len(segments) == len(value)
        if seg_ok:
            for g in ("global", group):
                stats[g]["seg_correct"] += 1
        else:
            for g in ("global", group):
                stats[g]["seg_mistakes"].append((crop_path.name, value, len(segments)))
            continue  # pas d'alignement fiable si le compte est faux -- pas de lecture bout-en-bout

        predicted_chars = []
        for (_box, char_crop) in segments:
            predicted_class = match_excluding_timestamp(char_crop, db, timestamp)
            predicted_chars.append(char_for_class(predicted_class) if predicted_class else "?")
        predicted_value = "".join(predicted_chars)

        for g in ("global", group):
            stats[g]["e2e_total"] += 1
        if predicted_value == value:
            for g in ("global", group):
                stats[g]["e2e_correct"] += 1
        else:
            for g in ("global", group):
                stats[g]["e2e_mistakes"].append((crop_path.name, value, predicted_value))

    labels = {"global": "GLOBAL (tout confondu)", "entier": "ENTIER 1-99 (sans point)",
              "decimal": "DECIMAL 0.1-9.9 (avec point)"}

    for g in GROUPS:
        s = stats[g]
        print(f"=== {labels[g]} ===")
        if s["seg_total"] == 0:
            print("  Aucun exemple dans ce groupe.\n")
            continue
        print(f"  Segmentation correcte : {s['seg_correct']}/{s['seg_total']} = "
              f"{100 * s['seg_correct'] / s['seg_total']:.1f}%")
        if s["e2e_total"]:
            print(f"  Lecture bout-en-bout   : {s['e2e_correct']}/{s['e2e_total']} = "
                  f"{100 * s['e2e_correct'] / s['e2e_total']:.1f}%")
            overall = 100 * s["e2e_correct"] / s["seg_total"]
            print(f"  Fiabilité globale (sur toutes les captures du groupe, pas juste "
                  f"celles bien segmentées) : {s['e2e_correct']}/{s['seg_total']} = {overall:.1f}%")
        else:
            print("  Aucun cas avec segmentation correcte -- lecture bout-en-bout non testable.")
        print()

    if stats["global"]["seg_mistakes"]:
        print("Échecs de segmentation (fichier -- valeur attendue (nb attendu) -- nb trouvé) :")
        for name, value, found in stats["global"]["seg_mistakes"]:
            print(f"  {name} -- '{value}' ({len(value)} attendu(s)) -- {found} trouvé(s)")
        print()

    if stats["global"]["e2e_mistakes"]:
        print("Erreurs de lecture bout-en-bout (fichier -- attendu -> lu) :")
        for name, value, predicted in stats["global"]["e2e_mistakes"]:
            print(f"  {name} -- '{value}' -> '{predicted}'")


if __name__ == "__main__":
    main()
