"""
Validation LEAVE-ONE-OUT de la base de référence par corrélation
(logic/digit_matcher.py) -- avant de construire quoi que ce soit
d'autre par-dessus, on veut savoir si l'approche marche DU TOUT.

Principe : pour chaque exemple déjà labellisé, on le compare à TOUS LES
AUTRES exemples de la base (jamais à lui-même), et on regarde si la
classe du meilleur match est la bonne. Ça donne un vrai pourcentage de
réussite, pas une impression à l'œil.

Compare 3 variantes dans la même passe (mêmes exemples, même base) :
  - top-1 : match_character() -- le seul meilleur exemple décide
  - k=3 et k=5 : match_character_knn() -- vote à la majorité parmi les
    k meilleurs exemples (toutes classes confondues), cf. sa docstring
    dans logic/digit_matcher.py -- idée testée le 16/07 pour lisser les
    erreurs dues à un unique exemple limite/bruité, sans avoir besoin de
    plus de données.

Les classes avec un seul exemple ne peuvent pas être testées
honnêtement (le seul exemple exclu, il ne reste rien à comparer) --
elles sont listées à part.

Utilisation :
    python -m tests.test_digit_matcher
"""

import sys
from pathlib import Path
from collections import defaultdict

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config.loader import load_config
from logic.digit_matcher import load_reference_database, match_character, match_character_knn, char_for_class

BASE_OUTPUT_DIR = Path(__file__).parent / "output" / "OCR_dataset"

VARIANTS = [
    ("top-1", lambda ref_img, db, path: match_character(ref_img, db, exclude_path=path)),
    ("knn k=3", lambda ref_img, db, path: match_character_knn(ref_img, db, k=3, exclude_path=path)),
    ("knn k=5", lambda ref_img, db, path: match_character_knn(ref_img, db, k=5, exclude_path=path)),
]


def main():
    cfg = load_config()
    lighting_profile = cfg["cameras"]["ocr"].get("lighting_profile", "default")
    characters_dir = BASE_OUTPUT_DIR / lighting_profile / "characters"

    db = load_reference_database(characters_dir)
    if not db:
        print(f"Base de référence vide dans {characters_dir}. "
              "Lance d'abord tests.label_ocr_dataset puis tests.split_dataset_characters.")
        return

    print("Exemples par classe :")
    for class_name, images in sorted(db.items()):
        print(f"  {class_name:4s} ({char_for_class(class_name)!r}) : {len(images)} exemple(s)")
    print()

    testable = {c: imgs for c, imgs in db.items() if len(imgs) >= 2}
    not_testable = {c: imgs for c, imgs in db.items() if len(imgs) < 2}
    if not_testable:
        print("Classes avec un seul exemple (non testables en leave-one-out) : "
              + ", ".join(sorted(not_testable.keys())) + "\n")

    results = {}  # nom_variante -> {"correct", "total", "per_class", "mistakes"}
    for name, _fn in VARIANTS:
        results[name] = {"correct": 0, "total": 0,
                          "per_class": defaultdict(lambda: {"correct": 0, "total": 0}),
                          "mistakes": []}

    for true_class, images in testable.items():
        for path, ref_img in images:
            for name, fn in VARIANTS:
                result = fn(ref_img, db, path)
                r = results[name]
                r["total"] += 1
                r["per_class"][true_class]["total"] += 1
                if result is not None and result["class"] == true_class:
                    r["correct"] += 1
                    r["per_class"][true_class]["correct"] += 1
                else:
                    predicted = result["class"] if result else "?"
                    r["mistakes"].append((path, true_class, predicted))

    total_any = results["top-1"]["total"]
    if total_any == 0:
        print("Aucune classe testable (il faut au moins 2 exemples dans au moins une classe).")
        return

    print("Précision globale (leave-one-out) par variante :")
    for name, _fn in VARIANTS:
        c, t = results[name]["correct"], results[name]["total"]
        print(f"  {name:8s} : {c}/{t} = {100 * c / t:.1f}%")
    print()

    print("Détail par classe (top-1 / knn k=3 / knn k=5) :")
    for class_name in sorted(results["top-1"]["per_class"].keys()):
        parts = []
        for name, _fn in VARIANTS:
            pc = results[name]["per_class"][class_name]
            c, t = pc["correct"], pc["total"]
            parts.append(f"{100 * c / t:.0f}%")
        print(f"  {class_name:4s} : " + " / ".join(parts))

    best_name = max(VARIANTS, key=lambda v: results[v[0]]["correct"])[0]
    print(f"\nMeilleure variante : {best_name} "
          f"({results[best_name]['correct']}/{results[best_name]['total']} = "
          f"{100 * results[best_name]['correct'] / results[best_name]['total']:.1f}%)")

    mistakes = results[best_name]["mistakes"]
    if mistakes:
        print(f"\nErreurs restantes avec {best_name} (fichier -- vraie classe -> classe prédite) :")
        for path, true_class, predicted in mistakes:
            print(f"  {path.name} -- {true_class} -> {predicted}")


if __name__ == "__main__":
    main()
