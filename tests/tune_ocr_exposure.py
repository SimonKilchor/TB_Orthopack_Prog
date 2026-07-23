"""
Outil interactif pour régler l'exposition et le gain de la caméra OCR
(MER2-1220-32U3M) en direct, avant de figer des valeurs dans config.yaml.

Contexte : les premières captures de cette caméra (voir
tests/output/capture_ocr_*.png) étaient très sous-exposées -- moyenne de
pixels ~5-25 sur une échelle de 0-255, alors que DahengCamera ne réglait
même pas l'exposition (valeurs par défaut du capteur). Ce script affiche
un flux vidéo en direct avec les statistiques de l'image, pour trouver
au clavier des valeurs d'exposition/gain qui rendent le numéro gravé
lisible, sous l'éclairage UV rasant réel.

Contrôles :
    +/- : augmente/diminue l'exposition (x1.2 / /1.2 -- multiplicatif,
          car la plage utile s'étend sur plusieurs ordres de grandeur)
    ] / [ : augmente/diminue le gain (+/- 1 dB)
    a   : bascule exposition + gain automatiques (référence rapide,
          pratique pour voir où le capteur "veut" aller, mais pas
          reproductible -- à ne pas garder en usage final)
    r   : revient aux valeurs de config.yaml
    s   : affiche les valeurs actuelles dans la console (à copier
          manuellement dans config.yaml -- ce script n'écrit pas
          le fichier, pour ne pas écraser ses commentaires)
    q   : quitte

Utilisation :
    python -m tests.tune_ocr_exposure
"""

import sys
from pathlib import Path
import cv2

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config.loader import load_config
from hardware.camera_daheng import DahengCamera

DISPLAY_MAX_WIDTH = 1100
EXPOSURE_STEP_FACTOR = 1.2
GAIN_STEP_DB = 1.0
WINDOW_NAME = "Réglage exposition/gain OCR -- +/- expo, [/] gain, a=auto, r=reset, s=afficher, q=quitter"


def clamp(value, rng):
    if rng is None:
        return value
    return max(rng["min"], min(rng["max"], value))


def draw_overlay(frame_gray, exposure_us, gain_db, auto: bool):
    display = cv2.cvtColor(frame_gray, cv2.COLOR_GRAY2BGR)
    scale = min(1.0, DISPLAY_MAX_WIDTH / display.shape[1])
    display = cv2.resize(display, None, fx=scale, fy=scale)

    mn, mx, mean = int(frame_gray.min()), int(frame_gray.max()), frame_gray.mean()
    lines = [
        f"exposition = {exposure_us:.0f} us" + (" (AUTO)" if auto else ""),
        f"gain = {gain_db:.1f} dB" + (" (AUTO)" if auto else ""),
        f"pixels: min={mn} max={mx} moyenne={mean:.1f} / 255",
    ]
    for i, line in enumerate(lines):
        y = 30 + i * 28
        cv2.putText(display, line, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(display, line, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 1)

    return display


def main():
    cfg = load_config()
    ocr_cfg = cfg["cameras"]["ocr"]
    start_exposure = float(ocr_cfg.get("exposure_us", 50000))
    start_gain = float(ocr_cfg.get("gain_db", 0.0))

    camera = DahengCamera(sn=ocr_cfg["sn"], name="ocr")
    print(f"Connexion à la caméra ocr (SN={ocr_cfg['sn']})...")
    if not camera.connect():
        print("Échec de connexion. Vérifie que Galaxy Viewer est fermé et que la caméra est branchée.")
        return

    exposure_range = camera.get_exposure_range()
    gain_range = camera.get_gain_range()
    print(f"Plage exposition : {exposure_range}")
    print(f"Plage gain : {gain_range}")

    exposure_us = clamp(start_exposure, exposure_range)
    gain_db = clamp(start_gain, gain_range)
    auto = False
    camera.set_exposure(exposure_us=exposure_us)
    camera.set_gain(gain_db=gain_db)

    camera.start_stream()
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    print("\nFlux en direct démarré. Ajuste au clavier (fenêtre active requise) :")
    print("  +/- exposition, [/] gain, a=auto on/off, r=reset config, s=afficher valeurs, q=quitter\n")

    try:
        while True:
            frame = camera.get_frame()
            if frame is None:
                continue

            if auto:
                exposure_us = camera.get_exposure() or exposure_us
                gain_db = camera.get_gain() or gain_db

            display = draw_overlay(frame, exposure_us, gain_db, auto)
            cv2.imshow(WINDOW_NAME, display)

            key = cv2.waitKey(30) & 0xFF

            if key in (ord("q"), 27):
                break

            elif key == ord("a"):
                auto = not auto
                camera.set_exposure(auto=auto, exposure_us=None if auto else exposure_us)
                camera.set_gain(auto=auto, gain_db=None if auto else gain_db)
                print(f"Mode automatique : {'activé' if auto else 'désactivé'}")

            elif key == ord("r"):
                auto = False
                exposure_us = clamp(start_exposure, exposure_range)
                gain_db = clamp(start_gain, gain_range)
                camera.set_exposure(exposure_us=exposure_us)
                camera.set_gain(gain_db=gain_db)
                print(f"Reset -> exposition={exposure_us:.0f} us, gain={gain_db:.1f} dB")

            elif key == ord("s"):
                print("\nValeurs actuelles à reporter dans config.yaml (cameras.ocr) :")
                print(f"  exposure_us: {exposure_us:.0f}")
                print(f"  gain_db: {gain_db:.1f}\n")

            elif not auto and key in (ord("+"), ord("=")):
                exposure_us = clamp(exposure_us * EXPOSURE_STEP_FACTOR, exposure_range)
                camera.set_exposure(exposure_us=exposure_us)

            elif not auto and key in (ord("-"), ord("_")):
                exposure_us = clamp(exposure_us / EXPOSURE_STEP_FACTOR, exposure_range)
                camera.set_exposure(exposure_us=exposure_us)

            elif not auto and key == ord("]"):
                gain_db = clamp(gain_db + GAIN_STEP_DB, gain_range)
                camera.set_gain(gain_db=gain_db)

            elif not auto and key == ord("["):
                gain_db = clamp(gain_db - GAIN_STEP_DB, gain_range)
                camera.set_gain(gain_db=gain_db)

    finally:
        camera.stop_stream()
        camera.close()
        cv2.destroyAllWindows()

    print(f"\nDernières valeurs -- exposition={exposure_us:.0f} us, gain={gain_db:.1f} dB")
    print("Reporte-les dans config.yaml (cameras.ocr.exposure_us / gain_db) si elles conviennent.")


if __name__ == "__main__":
    main()
