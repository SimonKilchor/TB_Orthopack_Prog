"""
Reconnaissance d'un caractère gravé par CORRÉLATION avec une base de
référence labellisée (tests/label_ocr_dataset.py + tests/split_dataset_
characters.py), au lieu d'un OCR générique -- approche retenue après que
Tesseract/EasyOCR/PaddleOCR aient tous échoué sur ce style de gravure
(contour brillant en pointillés, éclairage UV rasant -- voir discussion
du 15/07).

Principe : redimensionner le caractère à reconnaître et chaque exemple
de référence à la même taille, puis mesurer la corrélation croisée
normalisée (cv2.matchTemplate, TM_CCOEFF_NORMED) entre les deux -- la
classe (0-9, point décimal) dont un exemple donne le meilleur score est
la réponse. Fonctionne même avec peu d'exemples par classe (contrairement
à un classifieur entraîné), s'améliore au fur et à mesure qu'on ajoute
des exemples.

Limite connue (pas encore résolue) : ce module reconnaît un caractère
DÉJÀ DÉCOUPÉ individuellement -- il ne découpe pas tout seul un numéro
complet en caractères séparés. Pour l'instant le découpage est manuel
(tests/split_dataset_characters.py). Une segmentation automatique reste
à construire si on veut lire un nouvel arc sans intervention manuelle.
"""

import logging
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

DEFAULT_RESIZE = (64, 64)


def char_for_class(class_name: str) -> str:
    """Inverse de tests.split_dataset_characters.class_name_for_char()."""
    return "." if class_name == "dot" else class_name


def normalize_character(gray: np.ndarray, canvas_size: int = 64, margin_ratio: float = 0.15) -> np.ndarray:
    """
    TESTÉ LE 16/07, ABANDONNÉ -- gardé ici en référence seulement, ne
    plus appeler cette fonction dans load_reference_database()/
    match_character() (voir plus bas -- elles font un simple resize).

    Idée de départ : recentrer le caractère sur son propre contenu
    (bounding box de l'"encre" après seuillage) avant resize, au lieu
    d'un simple resize de la boîte de clic brute -- l'hypothèse étant
    que "0" et le point (formes simples, quasi symétriques) réussissaient
    bien à cause de leur simplicité, mais que les chiffres à traits
    directionnels (1,3,4,6,7...) plafonnaient à cause d'un problème
    d'ALIGNEMENT, pas de quantité de données.

    Résultat en leave-one-out : précision globale 57.4% -> 50.8% (pire).
    Et surtout, ce sont "0" (94%->86%) et "dot" (96%->63%) -- les deux
    classes qui marchaient déjà bien -- qui se sont dégradées le plus,
    l'inverse de ce qui était prévu. Deux explications probables :
      1. Le redimensionnement "en gardant le ratio puis on remplit le
         canevas" efface la TAILLE RELATIVE du caractère dans sa boîte
         -- un point (petit blob) et un chiffre plein (grand blob)
         étaient auparavant faciles à distinguer par leur taille dans
         l'image 64x64 brute ; en les recentrant/agrandissant tous pour
         remplir le canevas, cette différence de taille (un signal utile
         en pratique) disparaît.
      2. Le seuillage Otsu pour isoler "l'encre" est instable sur des
         petites formes / fond texturé (grain du fond, gravure en
         pointillés) -- la boîte englobante peut suivre du bruit de fond
         plutôt que le vrai caractère, introduisant plus de variance
         qu'elle n'en corrige.

    Bref : les chiffres ont tranché contre cette hypothèse. Le simple
    resize (sans cette fonction) reste la meilleure version connue.

    Étapes (pour référence) :
      1. Seuillage (otsu) pour isoler le contour brillant (l'"encre") du
         fond sombre.
      2. Boîte englobante de tous les pixels d'encre trouvés.
      3. Recadrage sur cette boîte, redimensionnement EN GARDANT LE RATIO
         (pas d'étirement non uniforme comme un resize direct en carré),
         puis centrage sur un canevas carré avec une petite marge.

    Si aucun pixel d'encre n'est trouvé (image vide/uniforme), on
    retombe sur un simple resize pour ne pas planter.
    """
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ys, xs = np.nonzero(binary)

    if len(xs) == 0:
        return cv2.resize(gray, (canvas_size, canvas_size), interpolation=cv2.INTER_AREA)

    x1, x2 = xs.min(), xs.max()
    y1, y2 = ys.min(), ys.max()
    cropped = gray[y1:y2 + 1, x1:x2 + 1]
    h, w = cropped.shape[:2]

    target = max(1, int(canvas_size * (1 - margin_ratio)))
    scale = target / max(h, w)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
    y_off = (canvas_size - new_h) // 2
    x_off = (canvas_size - new_w) // 2
    canvas[y_off:y_off + new_h, x_off:x_off + new_w] = resized
    return canvas


def _load_and_resize(path: Path, resize_to) -> np.ndarray:
    img = np.array(Image.open(path).convert("L"))
    return cv2.resize(img, resize_to, interpolation=cv2.INTER_AREA)


def load_reference_database(characters_dir: Path, resize_to=DEFAULT_RESIZE) -> dict:
    """
    Charge tous les exemples de référence en mémoire, groupés par classe
    (nom de sous-dossier -- "0".."9" ou "dot"). Simple resize de la boîte
    de clic brute (voir docstring de normalize_character() ci-dessus pour
    la tentative de recentrage qui a été essayée et abandonnée -- elle
    dégradait la précision).

    Retourne {class_name: [(chemin, image_redimensionnée), ...], ...}.
    """
    characters_dir = Path(characters_dir)
    db = {}
    if not characters_dir.exists():
        logger.warning(f"Dossier de référence introuvable : {characters_dir}")
        return db

    for class_dir in sorted(characters_dir.iterdir()):
        if not class_dir.is_dir() or class_dir.name.startswith("_"):
            continue
        images = []
        for img_path in sorted(class_dir.glob("*.png")):
            try:
                images.append((img_path, _load_and_resize(img_path, resize_to)))
            except (OSError, ValueError) as e:
                # Ignore un fichier illisible/corrompu au lieu de tout faire
                # planter -- arrivé en pratique avec un souci de synchronisation
                # de dossier réseau/cloud (fichier vu comme vide/tronqué
                # temporairement). Le reste de la base charge normalement.
                logger.warning(f"Image ignorée (illisible) : {img_path} ({e})")
        if images:
            db[class_dir.name] = images

    total = sum(len(v) for v in db.values())
    logger.info(f"Base de référence chargée : {len(db)} classes, {total} exemples au total.")
    return db


def _similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Corrélation croisée normalisée entre 2 images de même taille (1 = identique)."""
    result = cv2.matchTemplate(a.astype(np.float32), b.astype(np.float32), cv2.TM_CCOEFF_NORMED)
    return float(result[0, 0])


def _score_all(query: np.ndarray, db: dict, exclude_path: Path = None) -> list:
    """Corrèle query à tous les exemples de db (sauf exclude_path), triés du meilleur au pire.
    Retourne une liste de (classe, chemin, score)."""
    scores = []
    for class_name, images in db.items():
        for img_path, ref_img in images:
            if exclude_path is not None and img_path == exclude_path:
                continue
            scores.append((class_name, img_path, _similarity(query, ref_img)))
    scores.sort(key=lambda t: -t[2])
    return scores


def match_character(char_gray: np.ndarray, db: dict, resize_to=DEFAULT_RESIZE, top_k: int = 3,
                     exclude_path: Path = None) -> dict:
    """
    Compare char_gray à tous les exemples de la base, retourne la classe
    dont le meilleur exemple a le score de corrélation le plus élevé
    (1 seul "voisin" décide -- voir match_character_knn() pour une
    variante à plusieurs voisins qui votent).

    exclude_path : ignore cet exemple précis pendant la comparaison --
    sert à la validation leave-one-out (tests/test_digit_matcher.py),
    pour ne pas comparer un exemple à lui-même.

    Retourne {"class", "char", "score", "top_matches"} ou None si la
    base est vide. top_matches est la liste des (classe, chemin, score)
    les mieux notés, utile pour du débogage visuel.
    """
    if not db:
        return None

    query = cv2.resize(char_gray, resize_to, interpolation=cv2.INTER_AREA)
    scores = _score_all(query, db, exclude_path)

    if not scores:
        return None

    best_class = scores[0][0]

    return {
        "class": best_class,
        "char": char_for_class(best_class),
        "score": scores[0][2],
        "top_matches": scores[:top_k],
    }


def match_character_knn(char_gray: np.ndarray, db: dict, resize_to=DEFAULT_RESIZE, k: int = 5,
                         exclude_path: Path = None) -> dict:
    """
    Variante k-NN de match_character() : au lieu de faire confiance au
    SEUL meilleur exemple (qui peut être un exemple bruité/limite), on
    prend les k meilleurs exemples (toutes classes confondues) et on
    vote à la majorité -- en cas d'égalité, la classe dont le meilleur
    exemple a le score le plus élevé gagne.

    Idée : avec peu d'exemples par classe (8-16), un seul mauvais match
    peut suffire à se tromper (cf. beaucoup d'erreurs à faible score
    dans tests.test_digit_matcher, ex. 0.3-0.5) -- regarder plusieurs
    voisins avant de trancher devrait lisser ce bruit sans avoir besoin
    de plus de données ni de changer le pré-traitement des images.

    Retourne {"class", "char", "votes", "top_matches"} ou None si la
    base est vide.
    """
    if not db:
        return None

    query = cv2.resize(char_gray, resize_to, interpolation=cv2.INTER_AREA)
    scores = _score_all(query, db, exclude_path)

    if not scores:
        return None

    top = scores[:k]
    vote_count = {}
    best_score_per_class = {}
    for class_name, _path, score in top:
        vote_count[class_name] = vote_count.get(class_name, 0) + 1
        best_score_per_class[class_name] = max(best_score_per_class.get(class_name, -1.0), score)

    best_class = max(vote_count.keys(), key=lambda c: (vote_count[c], best_score_per_class[c]))

    return {
        "class": best_class,
        "char": char_for_class(best_class),
        "votes": vote_count[best_class],
        "k": len(top),
        "top_matches": scores[:max(k, 3)],
    }
