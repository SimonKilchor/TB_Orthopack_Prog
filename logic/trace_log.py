"""
Petit utilitaire de traçabilité pour les essais OCR -- ajoute une ligne
JSON par évènement dans un fichier _trace.jsonl à la racine du dossier
de sortie (un dossier par profil d'éclairage, cf. config.yaml
cameras.ocr.lighting_profile), pour garder un historique de ce qui a
été testé (réglages caméra, ROI, pipeline, moteur, résultat) sans avoir
à tout retenir/reconstituer à la main.

Aucune dépendance lourde (json/datetime/pathlib uniquement) -- utilisable
depuis n'importe quel venv (principal ou venv_ocr_compare).
"""

import json
from datetime import datetime
from pathlib import Path


def append_trace(output_dir: Path, event: dict):
    """Ajoute une ligne {timestamp, **event} à output_dir/_trace.jsonl."""
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "_trace.jsonl"
    entry = {"timestamp": datetime.now().isoformat(timespec="seconds"), **event}
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
