"""
Chargement des positions articulaires enseignées (config/taught_positions.json).

Ces positions ont été enseignées manuellement au robot par Simon (via
UFactory Studio) et transcrites depuis son tableau Excel -- ce sont les
points de passage FIXES du cycle officiel : position safe plateau, sortie
plateau, station OCR, bagger, carton, et les 6 cases du plateau "Arc Out"
(arcs dont le numéro n'a pas pu être lu).

Choix identique à logic/tray_state.py : positions ARTICULAIRES (j1-j6)
plutôt que cartésiennes, pour garantir des trajectoires répétables validées
physiquement, quitte à perdre en généricité.

Utilisation :
    from logic.taught_positions import load_taught_positions

    tp = load_taught_positions()
    robot.move_to_joints(tp.position("safe_plateau"))
    for name in tp.route("aller_ocr"):
        robot.move_to_joints(tp.position(name))
    robot.move_to_joints(tp.arc_out_slot(0))
"""

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

TAUGHT_POSITIONS_PATH = Path(__file__).resolve().parent.parent / "config" / "taught_positions.json"

_JOINT_KEYS = ("j1", "j2", "j3", "j4", "j5", "j6")


class TaughtPositions:
    """Accès nommé aux positions enseignées, avec validation au chargement
    (mieux vaut planter au démarrage qu'en plein cycle devant le jury)."""

    _CARTESIAN_KEYS = ("x", "y", "z", "roll", "pitch", "yaw")
    _ANGLED_PICK_WAYPOINTS = ("descente_90", "tcp_incline", "translation_vers_arc")

    def __init__(self, data: dict):
        self._positions = data.get("positions", {})
        self._arc_out_slots = data.get("arc_out_slots", [])
        self._routes = data.get("routes", {})
        self._angled_pick = data.get("angled_pick", {})
        self._validate()

    def _validate(self):
        """Vérifie que chaque position a bien ses 6 joints et que chaque
        route ne référence que des positions existantes."""
        for name, pos in self._positions.items():
            missing = [k for k in _JOINT_KEYS if k not in pos]
            if missing:
                raise ValueError(f"Position '{name}' : joints manquants {missing}")
        for i, slot in enumerate(self._arc_out_slots):
            missing = [k for k in _JOINT_KEYS if k not in slot]
            if missing:
                raise ValueError(f"arc_out_slots[{i}] : joints manquants {missing}")
        for route_name, steps in self._routes.items():
            for step in steps:
                if step not in self._positions:
                    raise ValueError(f"Route '{route_name}' : position inconnue '{step}'")
        if self._angled_pick:
            for wp in self._ANGLED_PICK_WAYPOINTS:
                if wp not in self._angled_pick:
                    raise ValueError(f"angled_pick : waypoint manquant '{wp}'")
                missing = [k for k in self._CARTESIAN_KEYS if k not in self._angled_pick[wp]]
                if missing:
                    raise ValueError(f"angled_pick.{wp} : clés manquantes {missing}")
            if "remontee_mm" not in self._angled_pick:
                raise ValueError("angled_pick : 'remontee_mm' manquant")

    # ---------- Accès ----------

    def position(self, name: str) -> dict:
        """Retourne le dict {j1..j6} d'une position nommée (sans la clé _role),
        directement utilisable par RobotLite6.move_to_joints()."""
        if name not in self._positions:
            raise KeyError(f"Position enseignée inconnue : '{name}'")
        pos = self._positions[name]
        return {k: pos[k] for k in _JOINT_KEYS}

    def arc_out_slot(self, index: int) -> dict:
        """Retourne la position {j1..j6} de la case Arc Out n° index (0-5)."""
        if not 0 <= index < len(self._arc_out_slots):
            raise IndexError(f"Case Arc Out {index} inexistante "
                             f"(0-{len(self._arc_out_slots) - 1})")
        slot = self._arc_out_slots[index]
        return {k: slot[k] for k in _JOINT_KEYS}

    @property
    def nb_arc_out_slots(self) -> int:
        return len(self._arc_out_slots)

    def route(self, name: str) -> list[str]:
        """Retourne la liste ordonnée des noms de positions d'une route."""
        if name not in self._routes:
            raise KeyError(f"Route inconnue : '{name}'")
        return list(self._routes[name])

    def angled_pick_waypoint(self, name: str) -> dict:
        """Retourne un waypoint CARTÉSIEN {x,y,z,roll,pitch,yaw} de la prise
        à 45° (descente_90 / tcp_incline / translation_vers_arc)."""
        if name not in self._angled_pick:
            raise KeyError(f"Waypoint angled_pick inconnu : '{name}'")
        wp = self._angled_pick[name]
        return {k: wp[k] for k in self._CARTESIAN_KEYS}

    @property
    def angled_pick_remontee_mm(self) -> float:
        """Hauteur de remontée (mm) après la préhension, avec l'angle."""
        return float(self._angled_pick["remontee_mm"])

    @property
    def has_angled_pick(self) -> bool:
        return bool(self._angled_pick)


def load_taught_positions(path: Path = None) -> TaughtPositions:
    path = TAUGHT_POSITIONS_PATH if path is None else path
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    tp = TaughtPositions(data)
    logger.info(f"Positions enseignées chargées : {len(tp._positions)} positions, "
                f"{tp.nb_arc_out_slots} cases Arc Out, {len(tp._routes)} routes")
    return tp
