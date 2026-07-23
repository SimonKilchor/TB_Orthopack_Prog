"""
Compare la précision leave-one-out AVEC et SANS les exemples
synthétiques (générés par IA) mélangés à la vraie base de référence --
pour trancher objectivement si ça aide ou si ça dégrade la précision,
au lieu de deviner (voir discussion du 16/07 : une gravure générée par
IA a un contour trop lisse/continu comparé au vrai contour en pointillés
de nos captures réelles -- suspect que ça pollue plus que ça n'aide).

Principe : pour chaque exemple RÉEL déjà labellisé (jamais les
synthétiques -- on ne leur fait pas confiance comme "vérité", ils ne
servent qu'à enrichir le bassin de comparaison), on regarde si la bonne
classe est retrouvée :
  1. en le comparant à tous les AUTRES exemples réels seulement (le score
     de base, celui qu'on a déjà avec tests.test_digit_matcher)
  2. en le comparant à tous les autres exemples réels + TOUS les
     synthétiques (le score "augmenté")

Si (2) > (1), le synthétique aide. Si (2) < (1), il pollue -- à ne pas
intégrer à la vraie base.

Les exemples synthétiques doivent être dans :
    tests/output/OCR_dataset/<profil>/characters_synthetic/<classe>/*.png
(même structure que characters/ -- "0".."9" ou "dot").

Utilisation :
    python -m tests.test_digit_matcher_synthetic
"""

import sys
from pathlib import Path
from collections import defaultdict

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config.loader import load_config
from logic.digit_matcher import load_reference_database, match_character

BASE_OUTPUT_DIR = Path(__file__).parent / "output" / "OCR_dataset"


def merge_databases(db_a: dict, db_b: dict) -> dict:
    """Concatène 2 bases (même format que load_reference_database())."""
    merged = {cls: list(images) for cls, images in db_a.items()}
    for cls, images in db_b.items():
        merged.setdefault(cls, [])
        merged[cls].extend(images)
    return merged


def evaluate(real_db: dict, comparison_db: dict) -> dict:
    """
    Pour chaque exemple réel testable (>= 2 exemples réels dans sa
    classe -- sinon leave-one-out n'a rien à comparer), vérifie si le
    meilleur match dans comparison_db (moins l'exemple lui-même) tombe
    dans la bonne classe.

    Retourne {"correct", "total", "per_class": {classe: (correct, total)}}.
    """
    testable = {c: imgs for c, imgs in real_db.items() if len(imgs) >= 2}

    correct = 0
    total = 0
    per_class = defaultdict(lambda: {"correct": 0, "total": 0})

    for true_class, images in testable.items():
        for path, ref_img in images:
            result = match_character(ref_img, comparison_db, exclude_path=path)
            total += 1
            per_class[true_class]["total"] += 1
            if result is not None and result["class"] == true_class:
                correct += 1
                per_class[true_class]["correct"] += 1

    return {"correct": correct, "total": total, "per_class": per_class}


def print_report(label: str, report: dict):
    c, t = report["correct"], report["total"]
    pct = 100 * c / t if t else 0.0
    print(f"{label} : {c}/{t} = {pct:.1f}%")
    for cls in sorted(report["per_class"].keys()):
        cc = report["per_class"][cls]["correct"]
        ct = report["per_class"][cls]["total"]
        print(f"    {cls:4s} : {cc}/{ct} = {100 * cc / ct:.0f}%")


def main():
    cfg = load_config()
    lighting_profile = cfg["cameras"]["ocr"].get("lighting_profile", "default")
    profile_dir = BASE_OUTPUT_DIR / lighting_profile

    real_db = load_reference_database(profile_dir / "characters")
    synthetic_db = load_reference_database(profile_dir / "characters_synthetic")

    if not real_db:
        print(f"Base réelle vide dans {profile_dir / 'characters'}.")
        return
    if not synthetic_db:
        print(f"Aucun exemple synthétique trouvé dans {profile_dir / 'characters_synthetic'} -- "
              "mets-y tes images générées par IA (organisées en sous-dossiers 0-9/dot), puis relance.")
        return

    synth_total = sum(len(v) for v in synthetic_db.values())
    print(f"Base réelle : {sum(len(v) for v in real_db.values())} exemples.")
    print(f"Base synthétique : {synth_total} exemples.\n")

    baseline = evaluate(real_db, real_db)
    augmented = evaluate(real_db, merge_databases(real_db, synthetic_db))

    print_report("SANS synthétique (référence)", baseline)
    print()
    print_report("AVEC synthétique ajouté", augmented)

    print()
    diff = augmented["correct"] / augmented["total"] - baseline["correct"] / baseline["total"] if baseline["total"] else 0
    if diff > 0:
        print(f"Le synthétique AIDE : +{100 * diff:.1f} points de précision. "
              "Ça vaut le coup de l'intégrer à la vraie base.")
    elif diff < 0:
        print(f"Le synthétique DÉGRADE : {100 * diff:.1f} points de précision. "
              "Ne pas l'intégrer tel quel -- garde-le séparé.")
    else:
        print("Aucun effet mesurable.")


if __name__ == "__main__":
    main()
