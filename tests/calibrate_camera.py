"""
Calibration de la caméra 'vision_position' (MER2-630-60U3C) avec un damier.

Corrige la distorsion de l'objectif et calcule les paramètres intrinsèques
de la caméra (matrice caméra + coefficients de distorsion). C'est une
étape purement géométrique -- ne concerne PAS la caméra OCR.

Vue en direct : le damier détecté est dessiné en overlay pour t'aider à
bien le positionner avant chaque capture.

Contrôles :
    c : capturer l'image actuelle comme échantillon de calibration
        (uniquement si le damier est détecté)
    q : terminer la capture et lancer le calcul de calibration
        (besoin d'au moins ~10-15 échantillons à des angles/positions variés)

Utilisation :
    python -m tests.calibrate_camera
"""

import sys
from pathlib import Path
import numpy as np
import cv2

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config.loader import load_config
from hardware.camera_daheng import DahengCamera

OUTPUT_DIR = Path(__file__).parent / "output" / "calibration"
CAPTURES_DIR = OUTPUT_DIR / "captures"


def main():
    cfg = load_config()
    cb_cfg = cfg["calibration_checkerboard"]
    pattern_size = (cb_cfg["pattern_cols"], cb_cfg["pattern_rows"])
    square_size = cb_cfg["square_size_mm"]

    print(f"Damier configuré : {pattern_size[0]}x{pattern_size[1]} coins internes, "
          f"cases de {square_size} mm")
    print("Vérifie que ce nombre de coins correspond à ton damier physique "
          "avant de continuer (sinon la détection échouera).\n")

    camera = DahengCamera(sn=cfg["cameras"]["vision_position"]["sn"], name="vision_position")
    if not camera.connect():
        print("Échec de connexion à la caméra. Vérifie que Galaxy Viewer est fermé.")
        return

    # Préparation des points 3D du damier (Z=0, plan)
    objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2)
    objp *= square_size

    objpoints = []  # points 3D réels (mm)
    imgpoints = []  # points 2D détectés dans l'image (pixels)
    image_shape = None

    camera.start_stream()
    print("Flux démarré. Positionne le damier, 'c' pour capturer, 'q' pour terminer.\n")

    DISPLAY_SCALE = 0.3  # réduction pour la détection/affichage en direct (vitesse)
    last_found_corners_small = None
    last_found_gray_full = None
    last_found_frame_full = None
    cv2.namedWindow("Calibration vision_position -- c=capturer, q=terminer", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Calibration vision_position -- c=capturer, q=terminer", 900, 600)

    try:
        while True:
            frame = camera.get_frame()
            if frame is None:
                continue

            image_shape = frame.shape[:2]
            gray_full = frame if not camera.is_color else cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)

            # Détection sur une version réduite -- beaucoup plus rapide,
            # évite l'accumulation de frames en attente (latence croissante)
            small = cv2.resize(gray_full, None, fx=DISPLAY_SCALE, fy=DISPLAY_SCALE)
            found, corners_small = cv2.findChessboardCorners(
                small, pattern_size, None,
                cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
            )

            if found:
                last_found_corners_small = corners_small
                last_found_gray_full = gray_full
                last_found_frame_full = frame

            display = frame.copy() if camera.is_color else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            if found:
                corners_display = corners_small / DISPLAY_SCALE
                cv2.drawChessboardCorners(display, pattern_size, corners_display, found)
                cv2.putText(display, f"DETECTE - {len(objpoints)} captures", (20, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)
            else:
                cv2.putText(display, f"non detecte - {len(objpoints)} captures", (20, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)

            cv2.imshow("Calibration vision_position -- c=capturer, q=terminer", display)
            key = cv2.waitKey(1) & 0xFF

            # Tolérance : on capture si détecté à l'instant, OU si détecté il y a
            # moins de quelques frames (clignotement ponctuel de l'algo, damier immobile)
            if key == ord("c") and (found or last_found_corners_small is not None):
                use_corners_small = corners_small if found else last_found_corners_small
                use_gray_full = gray_full if found else last_found_gray_full
                use_frame_full = frame if found else last_found_frame_full

                corners_full_guess = (use_corners_small / DISPLAY_SCALE).astype(np.float32)
                criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
                corners_refined = cv2.cornerSubPix(
                    use_gray_full, corners_full_guess, (11, 11), (-1, -1), criteria
                )
                objpoints.append(objp)
                imgpoints.append(corners_refined)

                # Sauvegarde de l'image brute utilisée pour cette capture,
                # pour pouvoir la réutiliser plus tard sans reprendre de photo
                CAPTURES_DIR.mkdir(parents=True, exist_ok=True)
                save_path = CAPTURES_DIR / f"capture_{len(objpoints):02d}.png"
                if camera.is_color:
                    cv2.imwrite(str(save_path), cv2.cvtColor(use_frame_full, cv2.COLOR_RGB2BGR))
                else:
                    cv2.imwrite(str(save_path), use_frame_full)

                print(f"Capture {len(objpoints)} enregistrée -> {save_path}")
                last_found_corners_small = None  # évite de recapturer la même pose par erreur

            elif key == ord("q"):
                break
    finally:
        camera.stop_stream()
        camera.close()
        cv2.destroyAllWindows()

    if len(objpoints) < 10:
        print(f"\nSeulement {len(objpoints)} capture(s) -- il en faut au moins 10-15 "
              f"à des angles/distances variés pour une calibration fiable. Relance le script.")
        return

    print(f"\nCalcul de la calibration à partir de {len(objpoints)} captures...")
    ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, image_shape[::-1], None, None,
        flags=cv2.CALIB_FIX_K3
    )

    print(f"\nErreur de reprojection moyenne : {ret:.4f} pixels (plus bas = meilleur, viser < 0.5)")
    print(f"Matrice caméra :\n{camera_matrix}")
    print(f"Coefficients de distorsion :\n{dist_coeffs}")

    # Diagnostic par image -- repère les captures problématiques
    # (ex: damier tenu à l'envers/tourné à 180° par rapport aux autres,
    # ce qui fausse la correspondance des points sans que ça se voie à l'oeil)
    print("\n=== Erreur de reprojection par capture ===")
    per_view_errors = []
    for i in range(len(objpoints)):
        imgpoints_proj, _ = cv2.projectPoints(
            objpoints[i], rvecs[i], tvecs[i], camera_matrix, dist_coeffs
        )
        diff = imgpoints[i].reshape(-1, 2) - imgpoints_proj.reshape(-1, 2)
        squared_dists = np.sum(diff ** 2, axis=1)
        error = np.sqrt(np.mean(squared_dists))  # RMS, cohérent avec 'ret' global
        per_view_errors.append(error)
        print(f"  Capture {i + 1} : {error:.4f} px")

    mean_err = np.mean(per_view_errors)
    std_err = np.std(per_view_errors)
    print(f"\nMoyenne : {mean_err:.4f} px, écart-type : {std_err:.4f} px")
    suspects = [i + 1 for i, e in enumerate(per_view_errors) if e > mean_err + 1.5 * std_err]
    if suspects:
        print(f"Captures suspectes (erreur anormalement élevée) : {suspects}")
        print("-> Vérifie si le damier était tenu à l'envers/tourné à 180° sur ces prises.")
        print("   Si oui, relance le script en évitant de recapturer ces poses-là.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "vision_position_calibration.npz"
    np.savez(output_path, camera_matrix=camera_matrix, dist_coeffs=dist_coeffs,
             reprojection_error=ret)
    print(f"\nCalibration sauvegardée : {output_path}")


if __name__ == "__main__":
    main()