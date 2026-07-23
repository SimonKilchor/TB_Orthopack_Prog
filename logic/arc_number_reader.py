"""
Lecture AUTOMATIQUE du numéro gravé sur un arc -- SANS aucun clic manuel,
contrairement à tout ce qui a précédé (tests/label_ocr_dataset.py,
tests/split_dataset_characters.py). Combine en une seule fonction les 2
briques construites et calibrées le 16/07 :
  1. logic/char_segmenter.py : délimite chaque caractère automatiquement
     dans le crop complet du numéro (segment_characters()).
  2. logic/digit_matcher.py : reconnaît chaque caractère par corrélation
     avec une base de référence labellisée à la main (match_character()).

Approche retenue après que Tesseract/EasyOCR/PaddleOCR (logic/ocr_reader.py,
logic/ocr_easyocr.py, logic/ocr_paddleocr.py, pipelines v2-v7) aient tous
échoué sur ce style de gravure (contour brillant en pointillés, éclairage
UV rasant).

Performance mesurée le 16/07 sur les 144 exemples réels de labels.jsonl
(tests/tune_char_segmenter.py) : 67.4% de segmentation correcte, 36.1% de
lecture bout-en-bout (base de référence excluant TOUTE la photo d'origine
pendant la mesure, pas seulement le clic exact -- voir tests/test_char_
segmenter.py pour le détail de cette précaution). Le reste des échecs est
lié à des variations d'éclairage/matériau entre arcs (confirmé par Simon
le 16/07 : certains arcs réfléchissent moins bien l'UV, le contour gravé
peut alors être trop faible pour être détecté du tout -- pas un problème
d'algorithme, pas réparable par un réglage de plus).

Utilisation :
    from logic.arc_number_reader import read_arc_number_auto
    result = read_arc_number_auto(image, roi=roi)
    if result["valid"]:
        print(result["value"])
"""

import logging
from pathlib import Path

import numpy as np

from config.loader import load_config
from logic.char_segmenter import segment_characters
from logic.digit_matcher import load_reference_database, match_character, char_for_class
from logic.ocr_reader import get_roi_gray, parse_arc_value

logger = logging.getLogger(__name__)

_reference_db = None  # cache -- chargement disque (centaines de PNG) coûteux,
                      # une seule fois par process (même principe que
                      # get_easyocr_reader() dans logic/ocr_pipeline_v7.py)


def get_reference_database(force_reload: bool = False) -> dict:
    """Charge (et met en cache) la base de référence de caractères pour le
    profil d'éclairage actif (config.yaml, cameras.ocr.lighting_profile)."""
    global _reference_db
    if _reference_db is None or force_reload:
        cfg_all = load_config()
        lighting_profile = cfg_all["cameras"]["ocr"].get("lighting_profile", "default")
        characters_dir = (
            Path(__file__).resolve().parent.parent
            / "tests" / "output" / "OCR_dataset" / lighting_profile / "characters"
        )
        _reference_db = load_reference_database(characters_dir)
        if not _reference_db:
            logger.warning(f"Base de référence vide ou introuvable : {characters_dir}")
    return _reference_db


def read_arc_number_auto(image: np.ndarray, roi=None, cfg: dict = None, db: dict = None) -> dict:
    """
    Lecture bout-en-bout, sans intervention manuelle : segmente le crop
    ROI en caractères individuels, puis reconnaît chacun par corrélation.

    roi : même format que logic.ocr_reader.read_arc_number() (None,
    tuple (x1,y1,x2,y2), ou dict rectangle tourné).

    cfg : config de segmentation -- si None, prend config.yaml section
    char_segmentation. db : base de référence -- si None, prend le cache
    partagé (get_reference_database()), à charger une seule fois au
    démarrage du process appelant plutôt qu'à chaque lecture.

    Retourne un dict au même format que logic.ocr_reader.read_arc_number()
    -- {"text", "confidence", "value", "valid"} -- pour rester
    interchangeable avec les autres moteurs déjà câblés ailleurs
    (tests/compare_ocr_engines.py). Clé en plus : "num_chars_found".

    confidence : score de corrélation MINIMUM parmi les caractères lus
    (converti en 0-100 comme les autres moteurs) -- le maillon le plus
    faible de la lecture, pas la moyenne, pour rester prudent : un seul
    caractère incertain doit faire chuter la confiance globale, pas être
    noyé/masqué par de bons scores sur les autres caractères.

    valid=False si la segmentation ne trouve aucun caractère, si un
    caractère n'a pas pu être comparé (base de référence vide), ou si le
    texte reconstruit ne correspond à aucune des 2 conventions de
    numérotation connues (voir parse_arc_value()).
    """
    if cfg is None:
        cfg_all = load_config()
        cfg = cfg_all.get("char_segmentation", {})
    if db is None:
        db = get_reference_database()

    if not db:
        return {"text": "", "confidence": 0.0, "value": None, "valid": False, "num_chars_found": 0}

    gray = get_roi_gray(image, roi)
    segments = segment_characters(gray, cfg)

    if not segments:
        logger.warning("Aucun caractère détecté par la segmentation automatique.")
        return {"text": "", "confidence": 0.0, "value": None, "valid": False, "num_chars_found": 0}

    chars = []
    scores = []
    for _box, char_crop in segments:
        result = match_character(char_crop, db)
        if result is None:
            chars.append("?")
            scores.append(0.0)
        else:
            chars.append(result["char"])
            scores.append(result["score"])

    text = "".join(chars)
    confidence = 100.0 * min(scores) if scores else 0.0
    value, valid = parse_arc_value(text)

    if "?" in chars:
        valid = False  # au moins un caractère non reconnu -- lecture pas fiable

    return {
        "text": text,
        "confidence": confidence,
        "value": value,
        "valid": valid,
        "num_chars_found": len(segments),
    }
