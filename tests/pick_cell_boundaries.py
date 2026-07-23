"""
Outil interactif pour définir les 32 rectangles de case en cliquant
directement sur une image du plateau -- plus rapide et plus précis
qu'une division automatique en grille égale, surtout si la perspective
déforme légèrement la grille physique.

Pour chaque case (dans l'ordre 0 à 31, case 0 = haut-gauche de
l'image, croissant vers la droite puis le bas -- même convention que
logic/tray_vision.py), clique 2 points : coin haut-gauche, puis coin
bas-droit de la case.

Contrôles :
    clic gauche : place un point (2 points = une case validée)
    u : annule la dernière case validée (en cas d'erreur de clic)
    q : termine et sauvegarde ce qui a été fait (même incomplet)

Utilisation :
    python -m tests.pick_cell_boundaries
"""

import sys
import json
from pathlib import Path
import cv2

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config.loader import load_config
from hardware.camera_daheng import DahengCamera
from logic.camera_calibration import undistort_image

OUTPUT_PATH = Path(__file__).resolve().parent.parent / "config" / "tray_cells_pixels.json"
DISPLAY_MAX_WIDTH = 900

NB_ROWS = 8
NB_COLS = 4
TOTAL_CELLS = NB_ROWS * NB_COLS

state = {
    "case_id": 0,
    "current_clicks": [],
    "boxes": {},  # case_id -> (x1, y1, x2, y2) en coordonnées image ORIGINALE
    "scale": 1.0,
}


def redraw(display_base, display):
    display[:] = display_base
    for cid, (x1, y1, x2, y2) in state["boxes"].items():
        s = state["scale"]
        p1 = (int(x1 * s), int(y1 * s))
        p2 = (int(x2 * s), int(y2 * s))
        cv2.rectangle(display, p1, p2, (0, 255, 0), 2)
        cv2.putText(display, str(cid), (p1[0] + 4, p1[1] + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    for (dx, dy) in state["current_clicks"]:
        cv2.circle(display, (dx, dy), 5, (0, 0, 255), -1)

    remaining = TOTAL_CELLS - len(state["boxes"])
    txt = f"Case {state['case_id']} -- {remaining} restantes -- clic 1/2" \
        if len(state["current_clicks"]) == 0 else \
        f"Case {state['case_id']} -- clic 2/2 (coin bas-droit)"
    cv2.putText(display, txt, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
    cv2.imshow("Clique haut-gauche puis bas-droit de chaque case -- u=annuler, q=terminer", display)


def on_mouse(event, x, y, flags, param):
    if event != cv2.EVENT_LBUTTONDOWN:
        return

    state["current_clicks"].append((x, y))

    if len(state["current_clicks"]) == 2:
        s = state["scale"]
        (dx1, dy1), (dx2, dy2) = state["current_clicks"]
        # coordonnées image originale (avant mise à l'échelle d'affichage)
        x1, y1 = dx1 / s, dy1 / s
        x2, y2 = dx2 / s, dy2 / s
        state["boxes"][state["case_id"]] = (int(x1), int(y1), int(x2), int(y2))
        state["case_id"] += 1
        state["current_clicks"] = []


def main():
    cfg = load_config()
    camera = DahengCamera(sn=cfg["cameras"]["vision_position"]["sn"], name="vision_position")

    print("Connexion à la caméra vision_position...")
    if not camera.connect():
        print("Échec de connexion. Vérifie que Galaxy Viewer est fermé.")
        return

    print("Capture et correction de distorsion...")
    image = camera.capture_image()
    camera.close()

    if image is None:
        print("Échec de la capture.")
        return

    image = undistort_image(image)
    display_base = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if len(image.shape) == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    scale = min(1.0, DISPLAY_MAX_WIDTH / display_base.shape[1])
    state["scale"] = scale
    display_base = cv2.resize(display_base, None, fx=scale, fy=scale)
    display = display_base.copy()

    window_name = "Clique haut-gauche puis bas-droit de chaque case -- u=annuler, q=terminer"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, on_mouse)

    print(f"\nClique sur les coins de chaque case, dans l'ordre 0 à {TOTAL_CELLS - 1} "
          f"(case 0 = haut-gauche de l'image).")
    print("u = annuler la dernière case, q = terminer et sauvegarder.\n")

    while True:
        redraw(display_base, display)
        key = cv2.waitKey(20) & 0xFF

        if key == ord("u") and state["boxes"]:
            last_id = max(state["boxes"].keys())
            del state["boxes"][last_id]
            state["case_id"] = last_id
            print(f"Case {last_id} annulée, à refaire.")

        elif key == ord("q"):
            break

        if len(state["boxes"]) == TOTAL_CELLS:
            print("Les 32 cases ont été définies.")
            break

    cv2.destroyAllWindows()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    data = {str(cid): list(box) for cid, box in state["boxes"].items()}
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    print(f"\n{len(state['boxes'])}/{TOTAL_CELLS} case(s) sauvegardée(s) : {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
