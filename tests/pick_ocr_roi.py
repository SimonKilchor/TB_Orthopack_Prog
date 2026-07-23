"""
Outil interactif pour définir le rectangle ORIENTÉ (ROI) autour du
numéro gravé sur l'arc, dans l'image de la caméra ocr.

Le numéro n'est pas forcément horizontal dans l'image (l'arc est posé
à l'angle où le gripper l'a déposé) -- un rectangle droit classique
engloberait alors beaucoup de fond inutile. Ici on clique les deux
extrémités du numéro (son axe), et le code redresse l'image par
rotation avant de découper -- voir logic/ocr_reader.py, crop_rotated().

Contrôles :
    clic gauche : place un point (2 points = axe validé)
    +/- : augmente/diminue la hauteur du rectangle (perpendiculaire à l'axe)
    u   : efface et recommence les clics
    q   : termine et sauvegarde

IMPORTANT : clique les 2 points dans le SENS DE LECTURE du numéro
(gauche -> droite), sinon le texte redressé se retrouve à l'envers.

Utilisation :
    python -m tests.pick_ocr_roi
"""

import sys
import json
from pathlib import Path
import cv2

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config.loader import load_config
from hardware.camera_daheng import DahengCamera
from logic.ocr_reader import crop_rotated

OUTPUT_PATH = Path(__file__).resolve().parent.parent / "config" / "ocr_roi.json"
DISPLAY_MAX_WIDTH = 1100
HEIGHT_STEP = 10
DEFAULT_HEIGHT = 150
MARGIN = 15

WINDOW_MAIN = "Clique les 2 extremites du numero (sens de lecture) -- u=refaire, q=sauvegarder"
WINDOW_PREVIEW = "Apercu redresse -- +/- hauteur"

state = {
    "clicks": [],       # clics en coordonnées d'AFFICHAGE (avant division par scale)
    "p1": None,          # coordonnées image ORIGINALE
    "p2": None,
    "height": DEFAULT_HEIGHT,
    "scale": 1.0,
}


def redraw_main(display_base, display):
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
        txt = f"hauteur={state['height']}px -- +/- ajuster, u=refaire, q=sauvegarder"
    cv2.putText(display, txt, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
    cv2.imshow(WINDOW_MAIN, display)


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


def main():
    cfg = load_config()
    ocr_cfg = cfg["cameras"]["ocr"]

    camera = DahengCamera(sn=ocr_cfg["sn"], name="ocr")
    print("Connexion à la caméra ocr...")
    if not camera.connect():
        print("Échec de connexion. Vérifie que Galaxy Viewer est fermé.")
        return

    camera.set_exposure(exposure_us=ocr_cfg.get("exposure_us", 500000))
    camera.set_gain(gain_db=ocr_cfg.get("gain_db", 10.0))

    print("Capture d'une image...")
    image = camera.capture_image()
    camera.close()

    if image is None:
        print("Échec de la capture.")
        return

    display_base = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    scale = min(1.0, DISPLAY_MAX_WIDTH / display_base.shape[1])
    state["scale"] = scale
    display_base = cv2.resize(display_base, None, fx=scale, fy=scale)
    display = display_base.copy()

    cv2.namedWindow(WINDOW_MAIN, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW_MAIN, on_mouse)

    print("\nClique le début puis la fin du numéro, DANS LE SENS DE LECTURE.")
    print("Ensuite : +/- pour la hauteur, u pour refaire, q pour sauvegarder.\n")

    while True:
        redraw_main(display_base, display)

        if state["p1"] is not None and state["p2"] is not None:
            preview = crop_rotated(image, state["p1"], state["p2"], state["height"], MARGIN)
            if preview.size > 0:
                preview_bgr = cv2.cvtColor(preview, cv2.COLOR_GRAY2BGR)
                cv2.imshow(WINDOW_PREVIEW, preview_bgr)

        key = cv2.waitKey(20) & 0xFF

        if key == ord("u"):
            state["p1"] = None
            state["p2"] = None
            state["clicks"] = []
            cv2.destroyWindow(WINDOW_PREVIEW)
            print("Axe effacé, recommence.")

        elif key in (ord("+"), ord("=")):
            state["height"] += HEIGHT_STEP

        elif key in (ord("-"), ord("_")):
            state["height"] = max(HEIGHT_STEP, state["height"] - HEIGHT_STEP)

        elif key == ord("q"):
            break

    cv2.destroyAllWindows()

    if state["p1"] is None or state["p2"] is None:
        print("Aucun axe défini, rien de sauvegardé.")
        return

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    roi_data = {
        "p1": list(state["p1"]),
        "p2": list(state["p2"]),
        "height": state["height"],
        "margin": MARGIN,
    }
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(roi_data, f, indent=2)

    print(f"\nROI orienté sauvegardé -> {OUTPUT_PATH}")
    print(roi_data)


if __name__ == "__main__":
    main()
