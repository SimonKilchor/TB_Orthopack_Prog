"""
Balayage systématique des paramètres de logic/char_segmenter.py --
même principe que tests/grid_search_v2_complet.py (essayer plein de
variantes et mesurer, plutôt que deviner à l'œil).

Diagnostic du 16/07 (tests/test_char_segmenter.py, 9.7% de segmentation
correcte) : un noyau de fermeture trop petit (11px, hérité de
ocr_reading_v7) fragmente le contour en pointillés en dizaines de
mini-blobs de bruit sur un numéro à plusieurs caractères ; un noyau
beaucoup trop grand (61px) fusionne au contraire plusieurs caractères
voisins en un seul blob. Il existe forcément un compromis entre les
deux -- ce script le cherche pour de vrai, sur TOUT le dataset labellisé
(contrairement au sondage partiel fait pendant le développement, limité
à un sous-ensemble ancien).

Ce que ça mesure, pour chaque combinaison (close_kernel_size,
pre_dilate_kernel_size, min_contour_area, merge_gap_ratio) :
  - le taux de "segmentation correcte" (nombre de caractères détectés
    == longueur de la valeur labellisée) sur TOUS les exemples de
    labels.jsonl.

À la fin, prend la MEILLEURE combinaison et calcule aussi la précision
de lecture bout-en-bout avec (comme tests/test_char_segmenter.py,
même exclusion honnête par timestamp).

Utilisation :
    python -m tests.tune_char_segmenter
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
from logic.char_segmenter import find_character_boxes, segment_characters

BASE_OUTPUT_DIR = Path(__file__).parent / "output" / "OCR_dataset"

# Grille testée -- élargis si le meilleur résultat se retrouve sur un bord
# de la grille (ex. close_kernel_size=41 gagne alors que 41 est la plus
# grande valeur testée -- signe qu'il faudrait tester encore plus grand).
CLOSE_KERNEL_SIZES = [19, 21, 23, 25, 27, 29, 31]
PRE_DILATE_SIZES = [5, 7, 9]
MIN_AREAS = [4000, 6000, 8000, 10000, 13000, 16000]
MERGE_GAP_RATIOS = [0.35]


def _similarity(a, b):
    result = cv2.matchTemplate(a.astype(np.float32), b.astype(np.float32), cv2.TM_CCOEFF_NORMED)
    return float(result[0, 0])


def match_excluding_timestamp(char_gray, db, timestamp, resize_to=DEFAULT_RESIZE):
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


def load_labels(labels_path):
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

    entries = load_labels(labels_path)
    if not entries:
        print(f"Aucune entrée dans {labels_path}.")
        return

    print("Chargement des images en mémoire...")
    data = []  # (value, timestamp, gray)
    for entry in entries:
        crop_path = profile_dir / entry["crop_file"]
        if not crop_path.exists():
            continue
        try:
            gray = np.array(Image.open(crop_path).convert("L"))
        except (OSError, ValueError) as e:
            print(f"  Ignoré (illisible) : {crop_path.name} ({e})")
            continue
        data.append((entry["value"], entry["timestamp"], gray))
    print(f"{len(data)}/{len(entries)} images chargées.\n")

    if not data:
        print("Aucune image exploitable.")
        return

    base_cfg = dict(cfg_all.get("char_segmentation", {}))

    total_combos = len(CLOSE_KERNEL_SIZES) * len(PRE_DILATE_SIZES) * len(MIN_AREAS) * len(MERGE_GAP_RATIOS)
    print(f"Balayage de {total_combos} combinaisons sur {len(data)} images "
          f"({total_combos * len(data)} segmentations à calculer -- patience)...\n")

    results = []
    done = 0
    for close_k in CLOSE_KERNEL_SIZES:
        for pre_dil in PRE_DILATE_SIZES:
            for min_area in MIN_AREAS:
                for merge_ratio in MERGE_GAP_RATIOS:
                    cfg = dict(base_cfg)
                    cfg.update({
                        "pre_dilate_kernel_size": pre_dil,
                        "close_kernel_size": close_k,
                        "min_contour_area": min_area,
                        "merge_gap_ratio": merge_ratio,
                    })
                    correct = 0
                    for value, _timestamp, gray in data:
                        boxes = find_character_boxes(gray, cfg)
                        if len(boxes) == len(value):
                            correct += 1
                    pct = 100 * correct / len(data)
                    results.append((pct, close_k, pre_dil, min_area, merge_ratio, correct))
                    done += 1
                    if done % 20 == 0:
                        print(f"  ... {done}/{total_combos} combinaisons testées")

    results.sort(reverse=True)

    print("\nTop 15 combinaisons (segmentation correcte) :")
    for pct, close_k, pre_dil, min_area, merge_ratio, correct in results[:15]:
        print(f"  close={close_k:3d} pre_dilate={pre_dil:3d} min_area={min_area:5d} "
              f"merge_gap={merge_ratio:.2f} -> {correct}/{len(data)} = {pct:.1f}%")

    best_pct, best_close, best_pre_dil, best_min_area, best_merge, best_correct = results[0]
    print(f"\nMeilleure combinaison : close={best_close} pre_dilate={best_pre_dil} "
          f"min_area={best_min_area} merge_gap={best_merge:.2f} -> {best_pct:.1f}%")
    print("-> Mets à jour ces 4 valeurs dans config.yaml, section char_segmentation, si ce "
          "résultat te convient.\n")

    # Lecture bout-en-bout avec la meilleure config trouvée.
    db = load_reference_database(characters_dir)
    if not db:
        print(f"Base de référence vide dans {characters_dir} -- lecture bout-en-bout non testée.")
        return

    best_cfg = dict(base_cfg)
    best_cfg.update({
        "pre_dilate_kernel_size": best_pre_dil,
        "close_kernel_size": best_close,
        "min_contour_area": best_min_area,
        "merge_gap_ratio": best_merge,
    })

    e2e_correct = 0
    e2e_total = 0
    for value, timestamp, gray in data:
        segments = segment_characters(gray, best_cfg)
        if len(segments) != len(value):
            continue
        predicted = "".join(
            char_for_class(match_excluding_timestamp(crop, db, timestamp)) or "?"
            for _box, crop in segments
        )
        e2e_total += 1
        if predicted == value:
            e2e_correct += 1

    if e2e_total:
        print(f"Lecture bout-en-bout avec la meilleure config : "
              f"{e2e_correct}/{e2e_total} = {100 * e2e_correct / e2e_total:.1f}%")
    else:
        print("Aucun cas testable pour la lecture bout-en-bout avec cette config.")


if __name__ == "__main__":
    main()
