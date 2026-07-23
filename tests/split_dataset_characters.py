"""
Découpe chaque crop labellisé (tests/label_ocr_dataset.py, labels.jsonl)
en caractères INDIVIDUELS -- nécessaire pour construire une base de
référence par classe (0-9, point décimal) au lieu de par numéro entier
("0.4", "13", ...). Avec ~188 numéros possibles au total, une base par
numéro entier ne généraliserait jamais à un nouvel arc -- une base par
CARACTÈRE (10-11 classes seulement) le peut, avec bien moins d'exemples.

Pour chaque exemple non encore traité :
    - la valeur ("0.4", "13", ...) donne la liste des caractères attendus
      dans l'ordre ('0','.','4' ou '1','3').
    - tu cliques le centre de CHAQUE caractère, dans cet ordre, sur le
      crop affiché (agrandi pour cliquer plus précisément).
    - +/- ajuste la taille de la boîte extraite autour de chaque clic.
    - 'u' annule le dernier clic (utile en cas d'erreur).
    - ÉCHAP passe cet exemple sans le découper (tu pourras le refaire
      plus tard en le retirant de characters/_processed.json).
    - Dès que tous les caractères attendus ont été cliqués, l'exemple
      est sauvegardé automatiquement et on passe au suivant.

Résultat : tests/output/OCR_dataset/<profil>/characters/<classe>/*.png
(classe = "0".."9" ou "dot" pour le point décimal -- "." n'est pas un
nom de dossier valide sur Windows).

Utilisation :
    python -m tests.split_dataset_characters
"""

import sys
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config.loader import load_config

BASE_OUTPUT_DIR = Path(__file__).parent / "output" / "OCR_dataset"
DISPLAY_SCALE = 3.0
BOX_STEP = 10
DEFAULT_BOX_SIZE = 400  # côté de la boîte carrée extraite, en pixels ORIGINAUX (avant upscale d'affichage)
# NOTE : 70px, puis 40px, se sont révélés BEAUCOUP TROP PETITS -- diagnostic
# du 16/07 (tests/analyze_character_sizes.py + inspection de la luminosité
# max de chaque crop) : la quasi-totalité des exemples de "2","3","4","5",
# "6","7","8","9" (découpés avec le défaut de 40px jamais ajusté) avaient
# une luminosité max de 30-150 au lieu de ~255 -- signe que le contour
# gravé brillant tombait en dehors de la boîte, pas dedans. Seuls "0" et
# "dot" (ajustés manuellement à ~380-480px la plupart du temps) atteignaient
# 255 et donnaient une bonne précision en leave-one-out (94%/96% contre
# 0-33% pour le reste). 400px est la nouvelle valeur par défaut, basée sur
# ce qui marchait déjà pour "0"/"dot" -- ajuste avec +/- seulement si un
# caractère précis déborde sur son voisin ou est encore incomplet (le
# garde-fou anti-doublon plus bas te préviendra en cas de débordement).
# Zoom d'affichage réduit à 3x (au lieu de 5x) pour que la boîte, bien
# plus grande, tienne à l'écran.

WINDOW = "Clique le centre de chaque caractere, dans l'ordre -- u=annuler dernier, ECHAP=passer"


def class_name_for_char(ch: str) -> str:
    return "dot" if ch == "." else ch


def load_labels(labels_path: Path):
    entries = []
    if not labels_path.exists():
        return entries
    with open(labels_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


def load_processed(processed_path: Path) -> set:
    if not processed_path.exists():
        return set()
    with open(processed_path, "r", encoding="utf-8") as f:
        return set(json.load(f))


def save_processed(processed_path: Path, processed: set):
    with open(processed_path, "w", encoding="utf-8") as f:
        json.dump(sorted(processed), f, indent=2)


def split_one(crop_path: Path, value_text: str, characters_dir: Path, timestamp: str) -> bool:
    """Affiche le crop, collecte 1 clic par caractère de value_text (dans
    l'ordre), sauvegarde chaque sous-image dans son dossier de classe.
    Retourne False si l'utilisateur a annulé (ECHAP)."""
    crop = np.array(Image.open(crop_path).convert("L"))
    chars = list(value_text)

    # box_sizes[i] = taille du i-ème clic. Un nouveau clic démarre à
    # DEFAULT_BOX_SIZE ; +/- ajuste ensuite toujours le DERNIER clic posé
    # (impossible de juger la bonne taille avant d'avoir cliqué) -- donc
    # le flux est : clique -> ajuste avec +/- -> clique le suivant ->
    # ajuste -> etc. Chaque taille reste indépendante des autres (avant :
    # une seule taille partagée était appliquée à la fin à TOUS les clics
    # de l'exemple, donc ajuster +/- entre 2 clics changeait aussi la
    # taille du premier -- confirmé en pratique).
    state = {"clicks": [], "box_sizes": [], "cancelled": False}

    def on_mouse(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if len(state["clicks"]) < len(chars):
            state["clicks"].append((x / DISPLAY_SCALE, y / DISPLAY_SCALE))
            state["box_sizes"].append(DEFAULT_BOX_SIZE)

    display_base = cv2.resize(
        cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR), None, fx=DISPLAY_SCALE, fy=DISPLAY_SCALE,
        interpolation=cv2.INTER_NEAREST,
    )

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW, on_mouse)

    while len(state["clicks"]) < len(chars) and not state["cancelled"]:
        display = display_base.copy()

        for i, (cx, cy) in enumerate(state["clicks"]):
            half_i = int(state["box_sizes"][i] * DISPLAY_SCALE / 2)
            dcx, dcy = int(cx * DISPLAY_SCALE), int(cy * DISPLAY_SCALE)
            color = (0, 165, 255) if i == len(state["clicks"]) - 1 else (0, 255, 0)  # dernier clic en orange
            cv2.rectangle(display, (dcx - half_i, dcy - half_i), (dcx + half_i, dcy + half_i), color, 2)
            cv2.putText(display, chars[i], (dcx - half_i, dcy - half_i - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        next_idx = len(state["clicks"])
        if state["clicks"]:
            txt = (f"'{chars[next_idx - 1]}' place a {state['box_sizes'][-1]}px (+/- ajuste) -- "
                   + (f"clique '{chars[next_idx]}' pour le suivant" if next_idx < len(chars) else "termine"))
        else:
            txt = f"Valeur: '{value_text}' -- clique '{chars[0]}' (1/{len(chars)})"
        cv2.putText(display, txt, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.imshow(WINDOW, display)

        key = cv2.waitKey(20) & 0xFF
        if key == ord("u") and state["clicks"]:
            state["clicks"].pop()
            state["box_sizes"].pop()
        elif key in (ord("+"), ord("=")) and state["box_sizes"]:
            state["box_sizes"][-1] += BOX_STEP
        elif key in (ord("-"), ord("_")) and state["box_sizes"]:
            state["box_sizes"][-1] = max(BOX_STEP, state["box_sizes"][-1] - BOX_STEP)
        elif key == 27:
            state["cancelled"] = True

    cv2.destroyWindow(WINDOW)

    if state["cancelled"]:
        return False

    h, w = crop.shape[:2]
    saved = []
    for i, (cx, cy) in enumerate(state["clicks"]):
        ch = chars[i]
        cls = class_name_for_char(ch)
        class_dir = characters_dir / cls
        class_dir.mkdir(parents=True, exist_ok=True)

        half_i = state["box_sizes"][i] // 2
        x1, y1 = max(0, int(cx - half_i)), max(0, int(cy - half_i))
        x2, y2 = min(w, int(cx + half_i)), min(h, int(cy + half_i))
        char_crop = crop[y1:y2, x1:x2]

        out_name = f"{timestamp}_{i}.png"
        Image.fromarray(char_crop, mode="L").save(class_dir / out_name)
        saved.append((i, chars[i], char_crop))

    # Garde-fou : si 2 clics de ce même exemple donnent des crops quasi
    # identiques, la boîte a probablement débordé sur le caractère voisin
    # (vécu : 2 clics différents -> image identique au pixel près). On
    # prévient tout de suite au lieu de laisser l'erreur traîner jusqu'à
    # la validation leave-one-out.
    common_size = (48, 48)
    for a in range(len(saved)):
        for b in range(a + 1, len(saved)):
            idx_a, ch_a, crop_a = saved[a]
            idx_b, ch_b, crop_b = saved[b]
            ra = cv2.resize(crop_a, common_size).astype(np.float32)
            rb = cv2.resize(crop_b, common_size).astype(np.float32)
            score = float(cv2.matchTemplate(ra, rb, cv2.TM_CCOEFF_NORMED)[0, 0])
            if score > 0.97:
                print(f"  ATTENTION : caractères '{ch_a}' et '{ch_b}' de cet exemple "
                      f"se ressemblent à {score:.2f} -- la boîte a peut-être débordé "
                      f"sur le voisin, vérifie/refais ces clics si besoin.")

    return True


def main():
    cfg = load_config()
    lighting_profile = cfg["cameras"]["ocr"].get("lighting_profile", "default")
    OUTPUT_DIR = BASE_OUTPUT_DIR / lighting_profile
    labels_path = OUTPUT_DIR / "labels.jsonl"
    characters_dir = OUTPUT_DIR / "characters"
    processed_path = characters_dir / "_processed.json"
    characters_dir.mkdir(parents=True, exist_ok=True)

    entries = load_labels(labels_path)
    if not entries:
        print(f"Aucun exemple trouvé dans {labels_path}. Lance d'abord tests.label_ocr_dataset.")
        return

    processed = load_processed(processed_path)
    todo = [e for e in entries if e["timestamp"] not in processed]

    print(f"{len(entries)} exemples au total, {len(todo)} à découper "
          f"({len(processed)} déjà faits).\n")

    done_count = 0
    for entry in todo:
        crop_path = OUTPUT_DIR / entry["crop_file"]
        if not crop_path.exists():
            print(f"Fichier manquant, ignoré : {crop_path}")
            continue

        print(f"[{entry['timestamp']}] valeur '{entry['value']}' -- {crop_path.name}")
        ok = split_one(crop_path, entry["value"], characters_dir, entry["timestamp"])

        if ok:
            processed.add(entry["timestamp"])
            save_processed(processed_path, processed)  # sauvegarde au fur et à mesure
            done_count += 1
            print("  -> découpé et sauvegardé.")
        else:
            print("  -> passé (ECHAP).")

    print(f"\n{done_count} exemples découpés cette session. Base de caractères dans : {characters_dir}")


if __name__ == "__main__":
    main()
