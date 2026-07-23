"""
Vérifie une hypothèse précise : min_contour_area=4000 (calibré le 16/07
pour éliminer le bruit de fond) élimine-t-il aussi le POINT décimal,
qui est le plus petit caractère de tous ? Repéré suite au retour de
Simon : le point n'est pas toujours détecté, et un "0" mal éclairé se
scinde parfois en 2 blobs (gauche/droite) au lieu d'un seul.

Pour chaque exemple dont la valeur contient un ".", affiche l'aire de
TOUS les blobs trouvés (avant filtrage par min_area) -- si l'aire du
vrai point tombe régulièrement sous 4000, c'est la preuve que le
seuil actuel le supprime.

Utilisation :
    python -m tests.diagnose_dot_area
"""

import sys
import json
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from PIL import Image

from config.loader import load_config
from logic.char_segmenter import _binarize_for_segmentation

BASE_OUTPUT_DIR = Path(__file__).parent / "output" / "OCR_dataset"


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

    seg_cfg = cfg_all.get("char_segmentation", {})
    current_min_area = seg_cfg.get("min_contour_area", 4000)

    entries = load_labels(labels_path)
    dot_entries = [e for e in entries if "." in e["value"]]
    print(f"{len(dot_entries)} exemples contiennent un point sur {len(entries)} au total.")
    print(f"Seuil min_contour_area actuel : {current_min_area}\n")

    below_threshold_count = 0
    all_small_areas = []

    for entry in dot_entries:
        crop_path = profile_dir / entry["crop_file"]
        if not crop_path.exists():
            continue
        try:
            gray = np.array(Image.open(crop_path).convert("L"))
        except (OSError, ValueError):
            continue

        binary = _binarize_for_segmentation(gray, seg_cfg)
        num_labels, _labels, stats, _centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)

        areas = sorted(int(stats[i][4]) for i in range(1, num_labels))
        # Le point est presque toujours le plus petit blob NON-bruit -- on
        # regarde les 5 plus petites aires pour repérer où il se situe.
        smallest = areas[:5]
        below = sum(1 for a in areas if a < current_min_area)
        print(f"{entry['timestamp']} valeur='{entry['value']}' -- "
              f"{len(areas)} blobs, 5 plus petites aires: {smallest}, "
              f"{below} sous le seuil de {current_min_area}")

        if areas:
            all_small_areas.append(min(areas))

    if all_small_areas:
        all_small_areas.sort()
        print(f"\nPlus petite aire trouvée, par exemple, sur les {len(all_small_areas)} captures : "
              f"{all_small_areas[:10]} ...")
        print(f"Médiane des minimums : {all_small_areas[len(all_small_areas)//2]}")


if __name__ == "__main__":
    main()
