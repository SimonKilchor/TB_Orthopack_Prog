"""
Test de capture d'image -- les deux caméras Daheng (vision position + OCR).

Capture une image de chaque caméra et les sauvegarde dans tests/output/
pour vérification visuelle.

Utilisation :
    python -m tests.test_camera_capture
"""

import logging
import sys
from pathlib import Path
from datetime import datetime
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config.loader import load_config
from hardware.camera_daheng import DahengCamera

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

OUTPUT_DIR = Path(__file__).parent / "output"


def test_one_camera(key: str, cfg_camera: dict, timestamp: str):
    print(f"\n=== Caméra '{key}' ({cfg_camera['model']}, SN={cfg_camera['sn']}) ===")
    print(f"Rôle : {cfg_camera['role']}")

    camera = DahengCamera(sn=cfg_camera["sn"], name=key)

    if not camera.connect():
        print(f"Échec de connexion à '{key}'. Vérifie que Galaxy Viewer est bien fermé "
              f"et que la caméra est branchée/alimentée.")
        return

    print("Capture d'une image...")
    numpy_image = camera.capture_image()

    if numpy_image is None:
        print(f"Échec de la capture pour '{key}'. Vérifie l'éclairage et l'exposition.")
        camera.close()
        return

    OUTPUT_DIR.mkdir(exist_ok=True)
    output_path = OUTPUT_DIR / f"capture_{key}_{timestamp}.png"

    mode = "RGB" if camera.is_color else "L"  # L = niveaux de gris (Pillow)
    Image.fromarray(numpy_image, mode=mode).save(output_path)

    print(f"Image sauvegardée : {output_path}")
    print(f"Résolution : {numpy_image.shape[1]}x{numpy_image.shape[0]}")

    camera.close()


def main():
    cfg = load_config()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    for key, cfg_camera in cfg["cameras"].items():
        test_one_camera(key, cfg_camera, timestamp)

    print("\nTerminé. Ouvre les images dans tests/output/ pour vérifier visuellement.")


if __name__ == "__main__":
    main()