"""
Visualise les ÉCHECS de segmentation automatique (logic/char_segmenter.py)
-- au lieu d'une simple liste de noms de fichiers avec des nombres, dessine
les boîtes détectées directement sur chaque crop en échec, pour voir d'un
coup d'œil si c'est un cas de FRAGMENTATION (trop de petites boîtes -- bruit
de fond non consolidé) ou de FUSION (une boîte englobe plusieurs caractères
à la fois).

Pour chaque exemple où le nombre de caractères détectés != longueur de la
valeur labellisée, sauvegarde une image annotée (boîtes vertes + index) dans
tests/output/OCR_dataset/<profil>/segmentation_debug/.

Utilisation :
    python -m tests.debug_segmentation
"""

import sys
import json
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from PIL import Image

from config.loader import load_config
from logic.char_segmenter import find_character_boxes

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


def main():
    cfg_all = load_config()
    lighting_profile = cfg_all["cameras"]["ocr"].get("lighting_profile", "default")
    profile_dir = BASE_OUTPUT_DIR / lighting_profile
    labels_path = profile_dir / "labels.jsonl"
    debug_dir = profile_dir / "segmentation_debug"
    debug_dir.mkdir(parents=True, exist_ok=True)

    seg_cfg = cfg_all.get("char_segmentation", {})

    entries = load_labels(labels_path)
    if not entries:
        print(f"Aucune entrée dans {labels_path}.")
        return

    ok = 0
    fail = 0
    for entry in entries:
        crop_path = profile_dir / entry["crop_file"]
        if not crop_path.exists():
            continue
        value = entry["value"]
        timestamp = entry["timestamp"]

        try:
            gray = np.array(Image.open(crop_path).convert("L"))
        except (OSError, ValueError) as e:
            print(f"Crop ignoré (illisible) : {crop_path.name} ({e})")
            continue

        boxes = find_character_boxes(gray, seg_cfg)
        expected = len(value)
        found = len(boxes)

        if found == expected:
            ok += 1
            continue

        fail += 1
        kind = "FRAGMENTE" if found > expected else "FUSIONNE" if found < expected else "?"

        display = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        for i, (x1, y1, x2, y2) in enumerate(boxes):
            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 3)
            cv2.putText(display, str(i), (x1, max(0, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        cv2.putText(display, f"'{value}' -- attendu {expected}, trouve {found} ({kind})",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

        # reduit un peu si l'image est tres grande, pour rester facile a ouvrir
        max_width = 1600
        if display.shape[1] > max_width:
            scale = max_width / display.shape[1]
            display = cv2.resize(display, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

        out_name = f"{timestamp}_{kind}_{expected}vs{found}.png"
        cv2.imwrite(str(debug_dir / out_name), display)

    print(f"{ok} segmentations correctes, {fail} échecs annotés dans :\n  {debug_dir}")
    print("Noms de fichiers du style '<timestamp>_FRAGMENTE_3vs17.png' ou '..._FUSIONNE_2vs1.png' "
          "-- trie/filtre par ce mot-clé pour regarder un type d'échec à la fois.")


if __name__ == "__main__":
    main()
