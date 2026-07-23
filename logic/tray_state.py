"""
Gestion de l'état du plateau de 32 cases.

Rôle : associer chaque case physique du plateau au numéro d'arc qui s'y
trouve, une fois lu par OCR. Cette association est construite pendant
la phase de scan (phase 1) et utilisée pendant la phase d'ensachage
(phase 2) pour retrouver "où est l'arc n°X" à partir de son numéro.

Les positions de chaque case sont des positions ARTICULAIRES (joints
J1-J6) enseignées manuellement au robot (voir config/tray_slots.json),
et non calculées via une grille -- choix délibéré pour garantir des
trajectoires sûres et répétables qui évitent toute collision avec la
caméra ou le portique, quitte à perdre en généricité.

Cet état est propre à un cycle de production (un chargement de plateau
donné) -- ce n'est PAS une configuration matérielle statique comme
config.yaml, donc il vit dans un fichier de données séparé, sauvegardé
sur disque pour survivre à un redémarrage du programme en cours de
cycle.
"""

import json
import logging
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class TraySlot:
    slot_id: int                      # 0 à 31
    joint_position: dict               # positions articulaires enseignées (j1..j6, degrés)
                                       # -- None dans le flux officiel (prise guidée
                                       # par caméra, cf. logic/scan_phase.py)
    arc_number: Optional[str] = None  # numéro OCR lu, None tant que pas scanné
    bagged: bool = False              # True une fois mis en sachet
    # --- Champs ajoutés pour le programme officiel (bloc 2, 17/07/2026) ---
    center_px: Optional[list] = None  # centre de l'arc détecté par la caméra (px)
    status: str = "unknown"           # "present" (arc détecté) / "scanned" (numéro lu)
                                       # / "hs" (numéro illisible, déposé en Arc Out)
                                       # / "error" (prise échouée 3x) / "empty"
    hs_slot: Optional[int] = None     # case Arc Out utilisée si status == "hs"


class TrayState:
    def __init__(self, slots: list[TraySlot]):
        self.slots = {slot.slot_id: slot for slot in slots}

    # ---------- Construction / accès de base ----------

    def get_slot(self, slot_id: int) -> Optional[TraySlot]:
        return self.slots.get(slot_id)

    def unscanned_slots(self) -> list[TraySlot]:
        """Cases dont l'arc n'a pas encore été identifié par OCR."""
        return [s for s in self.slots.values() if s.arc_number is None]

    def all_scanned(self) -> bool:
        return len(self.unscanned_slots()) == 0

    # ---------- Phase 1 : scan ----------

    def record_arc_number(self, slot_id: int, arc_number: str):
        """Enregistre le numéro d'arc lu par OCR pour une case donnée."""
        slot = self.get_slot(slot_id)
        if slot is None:
            logger.error(f"Case {slot_id} inconnue.")
            return
        slot.arc_number = arc_number
        logger.info(f"Case {slot_id} -> arc '{arc_number}'")

    # ---------- Phase 2 : ensachage ----------

    def find_slot_by_arc_number(self, arc_number: str) -> Optional[TraySlot]:
        """Retrouve la case contenant un numéro d'arc donné (pour l'ensachage)."""
        for slot in self.slots.values():
            if slot.arc_number == arc_number and not slot.bagged:
                return slot
        return None

    def mark_bagged(self, slot_id: int):
        slot = self.get_slot(slot_id)
        if slot:
            slot.bagged = True

    def unbagged_count(self) -> int:
        return sum(1 for s in self.slots.values() if not s.bagged)

    # ---------- Persistance ----------

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        data = [asdict(slot) for slot in self.slots.values()]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        logger.info(f"État du plateau sauvegardé : {path}")

    @classmethod
    def load(cls, path: Path) -> "TrayState":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        slots = [TraySlot(**item) for item in data]
        return cls(slots)
