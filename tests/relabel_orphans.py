"""
Récupère les captures orphelines de tests/label_ocr_dataset.py -- des
paires {timestamp}_raw.png / {timestamp}_crop.png dont la valeur n'a
JAMAIS été écrite dans labels.jsonl (bug constaté le 16/07 : sur une
session de 70 captures, les images étaient bien sauvegardées mais
labels.jsonl n'a reçu aucune nouvelle ligne -- cause probable : le
fichier était verrouillé/synchronisé par un service type OneDrive au
moment de l'écriture, voir le nouveau bloc try/except dans
label_ocr_dataset.py qui affichera désormais l'erreur au lieu de la
laisser passer en silence).

Rien n'est perdu : les crops existent et sont lisibles à l'œil -- ce
script te les remontre un par un pour que tu retapes juste la valeur.

Utilisation :
    python -m tests.relabel_orphans
"""

import sys
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config.loader import load_config
from logic.trace_log import append_trace

BASE_OUTPUT_DIR = Path(__file__).parent / "output" / "OCR_dataset"
DISPLAY_SCALE = 2.0
WINDOW = "Quelle valeur est gravee ici ? (tape la reponse dans le terminal)"


def load_labeled_timestamps(labels_path: Path) -> set:
    timestamps = set()
    if not labels_path.exists():
        return timestamps
    with open(labels_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                timestamps.add(json.loads(line)["timestamp"])
    return timestamps


def find_orphans(output_dir: Path, labeled: set):
    orphans = []
    for crop_path in sorted(output_dir.glob("*_crop.png")):
        timestamp = crop_path.name.replace("_crop.png", "")
        if timestamp not in labeled:
            raw_path = output_dir / f"{timestamp}_raw.png"
            orphans.append((timestamp, crop_path, raw_path if raw_path.exists() else None))
    return orphans


def main():
    cfg = load_config()
    lighting_profile = cfg["cameras"]["ocr"].get("lighting_profile", "default")
    OUTPUT_DIR = BASE_OUTPUT_DIR / lighting_profile
    labels_path = OUTPUT_DIR / "labels.jsonl"

    labeled = load_labeled_timestamps(labels_path)
    orphans = find_orphans(OUTPUT_DIR, labeled)

    if not orphans:
        print("Aucune capture orpheline -- tout est déjà labellisé.")
        return

    print(f"{len(orphans)} capture(s) orpheline(s) trouvée(s) dans {OUTPUT_DIR}.\n"
          "Pour chacune : regarde l'image affichée et tape la valeur gravée. "
          "ENTREE vide = laisser de côté (tu pourras relancer ce script plus tard).\n")

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

    recovered = 0
    for i, (timestamp, crop_path, raw_path) in enumerate(orphans, 1):
        crop = np.array(Image.open(crop_path).convert("L"))
        display = cv2.resize(
            cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR), None, fx=DISPLAY_SCALE, fy=DISPLAY_SCALE,
            interpolation=cv2.INTER_NEAREST,
        )
        cv2.imshow(WINDOW, display)
        cv2.waitKey(1)  # force le rafraîchissement de la fenêtre avant l'input() bloquant

        value_text = input(f"[{i}/{len(orphans)}] {crop_path.name} -- valeur gravée : ").strip()
        if not value_text:
            print("  -> laissé de côté.")
            continue

        entry = {
            "timestamp": timestamp,
            "value": value_text,
            "raw_file": raw_path.name if raw_path else None,
            "crop_file": crop_path.name,
            "roi": None,  # perdu avec le bug -- pas utilisé par tests.split_dataset_characters de toute façon
        }
        with open(labels_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

        append_trace(OUTPUT_DIR, {"event": "relabel_orphans", "value": value_text, "crop_file": crop_path.name})
        recovered += 1
        print(f"  -> récupéré : '{value_text}'")

    cv2.destroyAllWindows()
    print(f"\n{recovered}/{len(orphans)} exemples récupérés dans {labels_path}.")


if __name__ == "__main__":
    main()
