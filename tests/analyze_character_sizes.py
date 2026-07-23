"""
Diagnostic (pas de resize, pas de matching) : pour chaque classe de
characters/<classe>/*.png, regarde la taille RÉELLE en pixels de chaque
crop AVANT tout redimensionnement -- cette taille correspond exactement
à la boîte choisie au clic dans split_dataset_characters.py (+/- ajusté
manuellement, cf. son docstring).

Pourquoi : dans digit_matcher.py, chaque crop est ensuite redimensionné
en 64x64 sans distinction -- si la boîte de clic variait beaucoup d'un
exemple à l'autre pour la MÊME classe, le même chiffre physique se
retrouve "zoomé" différemment selon l'exemple (boîte serrée = chiffre
qui remplit tout le cadre, boîte large = chiffre entouré de plus de
fond) -- une variance qui n'a rien à voir avec le chiffre lui-même mais
qui peut suffire à tromper la corrélation. Si "0" et "dot" (formes
simples, plus tolérantes à un changement d'échelle) s'en sortent bien
alors que les chiffres à traits fins non, ce diagnostic aide à trancher
si c'est bien la piste à creuser avant de coder autre chose.

Utilisation :
    python -m tests.analyze_character_sizes
"""

import sys
from pathlib import Path
from collections import defaultdict

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config.loader import load_config
from PIL import Image

BASE_OUTPUT_DIR = Path(__file__).parent / "output" / "OCR_dataset"


def main():
    cfg = load_config()
    lighting_profile = cfg["cameras"]["ocr"].get("lighting_profile", "default")
    characters_dir = BASE_OUTPUT_DIR / lighting_profile / "characters"

    if not characters_dir.exists():
        print(f"Dossier introuvable : {characters_dir}")
        return

    print(f"{'Classe':6s} {'N':>4s} {'min':>6s} {'max':>6s} {'moy':>6s} {'ecart-type':>10s}")

    for class_dir in sorted(characters_dir.iterdir()):
        if not class_dir.is_dir() or class_dir.name.startswith("_"):
            continue
        sizes = []
        for img_path in sorted(class_dir.glob("*.png")):
            with Image.open(img_path) as img:
                w, h = img.size
                sizes.append((w + h) / 2)  # les boites sont carrees, mais au cas ou

        if not sizes:
            continue

        n = len(sizes)
        mn, mx = min(sizes), max(sizes)
        mean = sum(sizes) / n
        variance = sum((s - mean) ** 2 for s in sizes) / n
        std = variance ** 0.5

        print(f"{class_dir.name:6s} {n:4d} {mn:6.0f} {mx:6.0f} {mean:6.1f} {std:10.1f}")

    print(
        "\nSi l'ecart-type est grand (proche ou superieur a ~20% de la moyenne) pour\n"
        "des classes qui echouent (1,2,3,4,5,6,7,8,9), c'est un signe que la taille de\n"
        "boite variable au clic ajoute du bruit d'echelle -- a corriger en decoupant\n"
        "avec une taille de boite plus constante plutot qu'en l'ajustant a l'oeil a\n"
        "chaque caractere."
    )


if __name__ == "__main__":
    main()
