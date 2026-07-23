"""
Outil de labellisation -- capture des exemples annotés (image + valeur
gravée RÉELLE, donnée par toi) pour construire une base de référence en
vue d'une reconnaissance par corrélation (comparer un nouveau chiffre à
une bibliothèque d'exemples connus, plutôt que de compter sur un OCR
générique qui échoue sur ce style de gravure -- discussion du 15/07).

IMPORTANT : fais cette collecte avec le montage physique DÉFINITIF
(fond noir, objectif, éclairage, exposition/gain) -- si tu retouches le
matériel après coup, les exemples déjà labellisés deviennent moins
comparables aux nouvelles captures (cf. section ocr_reading -- même
logique que les autres scripts : le "lighting_profile" doit rester
stable pour qu'une base de référence reste valable).

Boucle, pour chaque arc :
    1. Une fenêtre affiche le flux EN DIRECT de la caméra (pas juste une
       image figée) -- repositionne l'arc en le voyant vraiment. ESPACE
       fige et capture l'image affichée à cet instant. 'q' à ce moment-là
       termine la session. (L'exposition étant longue -- 500ms-1s -- le
       flux se rafraîchit à ce rythme-là, pas en vidéo fluide -- normal.)
    2. Clique les 2 extrémités du numéro, DANS LE SENS DE LECTURE (comme
       tests/pick_ocr_roi.py) -- +/- ajuste la hauteur du rectangle.
    3. ENTRÉE (ou 'c') dans la fenêtre pour valider ce ROI.
       ÉCHAP annule cette capture (rien n'est sauvegardé, retour à l'étape 1).
    4. Dans le terminal : tape la valeur réelle gravée (ex. "0.4" ou "23"),
       puis ENTRÉE. Une ligne vide annule aussi cette capture.
    5. L'exemple est sauvegardé IMMÉDIATEMENT (pas besoin d'attendre la
       fin -- rien n'est perdu si tu fermes la session en cours de route).
    6. Retour à l'étape 1 (flux en direct), jusqu'à ce que tu appuies sur 'q'.

Chaque exemple sauvegardé (dans tests/output/OCR_dataset/<profil>/) :
    {timestamp}_raw.png   -- image brute complète (traçabilité)
    {timestamp}_crop.png  -- crop ROI orienté, NON traité (matière brute
                             pour construire la base de référence plus tard,
                             avec le prétraitement qu'on choisira au final)
    labels.jsonl          -- une ligne JSON par exemple : timestamp, valeur,
                             fichiers, ROI utilisé

Utilisation :
    python -m tests.label_ocr_dataset
"""

import sys
import json
import time
from pathlib import Path
from datetime import datetime
import cv2
import numpy as np
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config.loader import load_config
from hardware.camera_daheng import DahengCamera
from logic.ocr_reader import crop_rotated
from logic.trace_log import append_trace

BASE_OUTPUT_DIR = Path(__file__).parent / "output" / "OCR_dataset"
DISPLAY_MAX_WIDTH = 1100
HEIGHT_STEP = 10
DEFAULT_HEIGHT = 150
MARGIN = 15

WINDOW_LIVE = "Flux en direct -- ESPACE=capturer, q=quitter la session"
WINDOW_MAIN = "Clique les 2 extremites du numero (sens de lecture) -- u=refaire, ENTREE=valider, ECHAP=annuler"
WINDOW_PREVIEW = "Apercu redresse -- +/- hauteur"


def live_capture(camera: DahengCamera, count: int):
    """
    Affiche le flux caméra en direct (déjà démarré via camera.start_stream())
    jusqu'à ce que l'utilisateur appuie sur ESPACE (capture l'image
    affichée à cet instant) ou 'q' (quitte la session).

    Retourne l'image capturée (niveaux de gris, résolution complète), ou
    None si l'utilisateur a quitté.
    """
    display_scale = None
    cv2.namedWindow(WINDOW_LIVE, cv2.WINDOW_NORMAL)

    while True:
        frame = camera.get_frame()
        if frame is None:
            continue

        if display_scale is None:
            display_scale = min(1.0, DISPLAY_MAX_WIDTH / frame.shape[1])

        display = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        if display_scale != 1.0:
            display = cv2.resize(display, None, fx=display_scale, fy=display_scale)
        cv2.putText(display, f"[{count} enregistres] ESPACE = capturer -- q = quitter",
                    (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow(WINDOW_LIVE, display)

        key = cv2.waitKey(1) & 0xFF
        if key == 32:  # ESPACE
            cv2.destroyWindow(WINDOW_LIVE)
            return frame
        elif key in (ord("q"), ord("Q")):
            cv2.destroyWindow(WINDOW_LIVE)
            return None


def pick_roi(image: np.ndarray):
    """
    Reprend l'interaction de tests/pick_ocr_roi.py (2 clics + hauteur),
    mais retourne le ROI choisi au lieu de le sauvegarder directement --
    ici on l'utilise pour découper un exemple, pas pour fixer le ROI de
    lecture définitif.

    Retourne (p1, p2, height) ou None si annulé (ÉCHAP).
    """
    state = {"clicks": [], "p1": None, "p2": None, "height": DEFAULT_HEIGHT, "scale": 1.0}

    def on_mouse(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        scale = state["scale"]
        state["clicks"].append((x, y))
        if len(state["clicks"]) == 2:
            (dx1, dy1), (dx2, dy2) = state["clicks"]
            state["p1"] = (dx1 / scale, dy1 / scale)
            state["p2"] = (dx2 / scale, dy2 / scale)
            state["clicks"] = []

    display_base = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    scale = min(1.0, DISPLAY_MAX_WIDTH / display_base.shape[1])
    state["scale"] = scale
    display_base = cv2.resize(display_base, None, fx=scale, fy=scale)
    display = display_base.copy()

    cv2.namedWindow(WINDOW_MAIN, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW_MAIN, on_mouse)

    cancelled = False
    confirmed = False

    while not confirmed and not cancelled:
        display[:] = display_base
        s = state["scale"]

        if state["p1"] is not None and state["p2"] is not None:
            pt1 = (int(state["p1"][0] * s), int(state["p1"][1] * s))
            pt2 = (int(state["p2"][0] * s), int(state["p2"][1] * s))
            cv2.line(display, pt1, pt2, (0, 255, 0), 2)
            cv2.circle(display, pt1, 5, (0, 0, 255), -1)
            cv2.circle(display, pt2, 5, (255, 0, 0), -1)

        for (dx, dy) in state["clicks"]:
            cv2.circle(display, (dx, dy), 5, (0, 0, 255), -1)

        txt = "Clic 1/2 (debut du numero)" if len(state["clicks"]) == 0 else "Clic 2/2 (fin du numero)"
        if state["p1"] is not None:
            txt = f"hauteur={state['height']}px -- +/- ajuster, u=refaire, ENTREE=valider, ECHAP=annuler"
        cv2.putText(display, txt, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        cv2.imshow(WINDOW_MAIN, display)

        if state["p1"] is not None and state["p2"] is not None:
            preview = crop_rotated(image, state["p1"], state["p2"], state["height"], MARGIN)
            if preview.size > 0:
                cv2.imshow(WINDOW_PREVIEW, cv2.cvtColor(preview, cv2.COLOR_GRAY2BGR))

        key = cv2.waitKey(20) & 0xFF

        if key == ord("u"):
            state["p1"] = None
            state["p2"] = None
            state["clicks"] = []
            cv2.destroyWindow(WINDOW_PREVIEW)
        elif key in (ord("+"), ord("=")):
            state["height"] += HEIGHT_STEP
        elif key in (ord("-"), ord("_")):
            state["height"] = max(HEIGHT_STEP, state["height"] - HEIGHT_STEP)
        elif key in (13, ord("c")):  # ENTREE ou 'c'
            if state["p1"] is not None and state["p2"] is not None:
                confirmed = True
        elif key == 27:  # ECHAP
            cancelled = True

    cv2.destroyAllWindows()

    if cancelled or state["p1"] is None or state["p2"] is None:
        return None
    return state["p1"], state["p2"], state["height"]


def main():
    cfg = load_config()
    ocr_cfg = cfg["cameras"]["ocr"]
    lighting_profile = ocr_cfg.get("lighting_profile", "default")
    OUTPUT_DIR = BASE_OUTPUT_DIR / lighting_profile
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    labels_path = OUTPUT_DIR / "labels.jsonl"

    print(f"Profil d'éclairage actif : {lighting_profile} -> {OUTPUT_DIR}")
    print("RAPPEL : fais cette collecte avec le montage physique définitif "
          "(fond, objectif, éclairage) -- voir docstring du fichier.\n")

    camera = DahengCamera(sn=ocr_cfg["sn"], name="ocr")
    if not camera.connect():
        print("Échec de connexion. Vérifie que Galaxy Viewer est fermé.")
        return

    camera.set_exposure(exposure_us=ocr_cfg.get("exposure_us", 500000))
    camera.set_gain(gain_db=ocr_cfg.get("gain_db", 5.0))
    camera.start_stream()

    count = 0
    try:
        while True:
            image = live_capture(camera, count)
            if image is None:
                break

            roi_result = pick_roi(image)
            if roi_result is None:
                print("Capture annulée (ECHAP), rien de sauvegardé.")
                continue
            p1, p2, height = roi_result

            value_text = input("Valeur réelle gravée (ex. 0.4 ou 23), ENTREE vide = annuler : ").strip()
            if not value_text:
                print("Annulé, rien de sauvegardé.")
                continue

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            raw_name = f"{timestamp}_raw.png"
            crop_name = f"{timestamp}_crop.png"

            crop = crop_rotated(image, p1, p2, height, MARGIN)

            Image.fromarray(image, mode="L").save(OUTPUT_DIR / raw_name)
            Image.fromarray(crop, mode="L").save(OUTPUT_DIR / crop_name)

            entry = {
                "timestamp": timestamp,
                "value": value_text,
                "raw_file": raw_name,
                "crop_file": crop_name,
                "roi": {"p1": list(p1), "p2": list(p2), "height": height, "margin": MARGIN},
            }

            # Écriture protégée -- vécu le 16/07 : sur 70 captures d'affilée,
            # les images se sauvegardaient très bien mais labels.jsonl n'a
            # reçu AUCUNE ligne, en silence (probablement le fichier
            # verrouillé un instant par un service de synchronisation type
            # OneDrive). Maintenant : 3 tentatives, et si ça échoue quand
            # même, un message d'erreur BIEN VISIBLE au lieu de continuer
            # sans rien dire -- utilise tests.relabel_orphans pour
            # rattraper les images sauvegardées sans leur label.
            saved = False
            last_error = None
            for attempt in range(3):
                try:
                    with open(labels_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                        f.flush()
                    saved = True
                    break
                except OSError as e:
                    last_error = e
                    time.sleep(0.5)

            if not saved:
                print(f"\n!!! ERREUR : impossible d'écrire dans {labels_path} ({last_error}) !!!")
                print(f"!!! L'image ({raw_name} / {crop_name}) est bien sauvegardée, mais SANS label. "
                      "Utilise tests.relabel_orphans pour la récupérer plus tard.\n")
            else:
                append_trace(OUTPUT_DIR, {"event": "label_ocr_dataset", "value": value_text, "crop_file": crop_name})
                count += 1
                print(f"Sauvegardé : {crop_name} -> valeur '{value_text}'\n")

    finally:
        camera.stop_stream()
        camera.close()
        cv2.destroyAllWindows()

    print(f"\nSession terminée -- {count} nouveaux exemples dans {OUTPUT_DIR}")
    print(f"Labels : {labels_path}")


if __name__ == "__main__":
    main()
