"""
Prise et re-pose d'un arc avec la pince Rochu inclinée (~45° en roll).

Séquence enseignée par Simon le 17/07/2026 sur UNE case d'exemple
(waypoints cartésiens dans config/taught_positions.json, section
angled_pick), généralisée à n'importe quel arc trouvé par la caméra
par TRANSLATION x/y : tous les waypoints sont décalés du vecteur
(point caméra - point de référence enseigné), z et orientations
conservés. Hypothèses validées avec Simon :
  - le point de référence = position de préhension finale
    ("translation_vers_arc") = le point trouvé par la caméra ;
  - tous les arcs sont posés dans le même sens dans leurs cases
    (sinon il faudrait orienter l'approche selon l'angle détecté).

Séquence de PRISE (pick_arc_angled) :
  1. transit horizontal à la hauteur courante (sûre) au-dessus du point
     de descente, TCP 90° -- même principe que logic/pick_sequence.py
  2. descente verticale au waypoint "descente_90" (TCP vertical,
     décalé de -15mm par rapport au creux de l'arc)
  3. bascule au waypoint "tcp_incline" (roll 177.8 -> 134.7, le TCP
     recule en même temps pour dégager l'espace)
  4. OUVERTURE de la pince Rochu
  5. avance lente jusqu'à "translation_vers_arc" (la pince ouverte
     s'engage autour de l'arc)
  6. FERMETURE de la pince (l'arc est saisi)
  7. remontée de remontee_mm (+25mm) en GARDANT l'angle
  8. retour du TCP à 90° (à hauteur sûre)

Séquence de RE-POSE (place_arc_angled) : miroir de la prise --
approche à 90°, bascule à l'angle en hauteur, descente au point de
préhension, ouverture (l'arc est relâché dans sa case), recul,
fermeture, retour 90°, remontée.

Sens de la pince Rochu (confirmé par Simon) : au repos FERMÉE,
DO pince_rochu=True -> OUVERTE.
"""

import logging
import time

logger = logging.getLogger(__name__)

# Temps laissé à la pince pneumatique pour s'ouvrir/se fermer (s) --
# pas de capteur de position sur la pince, on temporise.
PINCE_DELAY_S = 0.5

# Vitesses (mm/s) -- lentes près du plateau, comme logic/pick_sequence.py.
# Réduites à 10 pour la mise au point (18/07) -- remonter à 15-20 une fois
# la séquence validée si le cycle est trop lent.
APPROACH_SPEED = 10.0
APPROACH_ACC = 30.0


class AngledPickError(Exception):
    """Levée quand un mouvement de la séquence de prise/re-pose échoue."""


def open_pince(adam):
    """Ouvre la pince Rochu (DO True = ouverte, repos = fermée)."""
    adam.set_output("pince_rochu", True)
    time.sleep(PINCE_DELAY_S)


def close_pince(adam):
    """Ferme la pince Rochu (retour au repos)."""
    adam.set_output("pince_rochu", False)
    time.sleep(PINCE_DELAY_S)


def _move(robot, wp: dict, label: str, speed=None, acc=None):
    """Petit wrapper : mouvement cartésien + erreur explicite si échec."""
    ok = robot.move_to(wp["x"], wp["y"], wp["z"],
                       wp["roll"], wp["pitch"], wp["yaw"],
                       wait=True, speed=speed, acc=acc)
    if not ok:
        raise AngledPickError(f"Échec du mouvement '{label}' "
                              f"(x={wp['x']:.1f}, y={wp['y']:.1f}, z={wp['z']:.1f})")


def _translated_waypoints(tp, arc_x: float, arc_y: float) -> dict:
    """Retourne les 3 waypoints translatés pour un arc au point caméra
    (arc_x, arc_y) -- z et orientations conservés tels qu'enseignés."""
    ref = tp.angled_pick_waypoint("translation_vers_arc")
    dx = arc_x - ref["x"]
    dy = arc_y - ref["y"]
    logger.info(f"Prise à 45° : translation ({dx:+.1f}, {dy:+.1f}) mm "
                f"par rapport à la case enseignée")

    waypoints = {}
    for name in ("descente_90", "tcp_incline", "translation_vers_arc"):
        wp = tp.angled_pick_waypoint(name)
        wp["x"] += dx
        wp["y"] += dy
        waypoints[name] = wp
    return waypoints


def pick_arc_angled(robot, adam, tp, arc_x: float, arc_y: float):
    """
    Prend un arc au point caméra (arc_x, arc_y) avec la séquence à 45°.

    robot : RobotLite6 connecté, DÉJÀ à une hauteur cartésienne sûre
        (typiquement après move_to_joints(safe_plateau)).
    adam  : Adam6050 connecté (pilote la pince Rochu).
    tp    : TaughtPositions (section angled_pick chargée).

    Lève AngledPickError si un mouvement échoue. La réussite de la
    PRÉHENSION elle-même (l'arc est-il vraiment dans la pince ?) est
    vérifiée séparément par re-photo du plateau (cf. scan_phase.py).
    """
    wps = _translated_waypoints(tp, arc_x, arc_y)
    p90 = wps["descente_90"]
    p_incline = wps["tcp_incline"]
    p_arc = wps["translation_vers_arc"]
    remontee = tp.angled_pick_remontee_mm

    # 1. Transit horizontal à la hauteur courante (sûre), orientation 90°
    current = robot.get_position()
    if current is None:
        raise AngledPickError("Impossible de lire la position courante.")
    z_safe = current[2]
    _move(robot, {**p90, "z": z_safe}, "transit au-dessus du point de descente")

    # 2. Descente verticale au point décalé, TCP 90° -- lente (proche plateau)
    _move(robot, p90, "descente TCP 90°", speed=APPROACH_SPEED, acc=APPROACH_ACC)

    # 3. Bascule du TCP à ~45° (recule en même temps, comme enseigné)
    _move(robot, p_incline, "bascule TCP incliné", speed=APPROACH_SPEED, acc=APPROACH_ACC)

    # 4. Ouverture de la pince
    open_pince(adam)

    # 5. Avance lente : la pince ouverte s'engage autour de l'arc
    _move(robot, p_arc, "translation vers l'arc", speed=APPROACH_SPEED, acc=APPROACH_ACC)

    # 6. Fermeture : l'arc est saisi
    close_pince(adam)

    # 7. Remontée en gardant l'angle
    _move(robot, {**p_arc, "z": p_arc["z"] + remontee},
          "remontée avec angle", speed=APPROACH_SPEED, acc=APPROACH_ACC)

    # 8. Retour du TCP à 90° (à la hauteur de remontée, orientation de descente_90)
    _move(robot, {**p90, "z": p_arc["z"] + remontee}, "retour TCP 90°",
          speed=APPROACH_SPEED, acc=APPROACH_ACC)

    logger.info("Prise à 45° terminée (préhension à vérifier par re-photo).")


def place_arc_angled(robot, adam, tp, arc_x: float, arc_y: float):
    """
    Re-pose l'arc tenu par la pince à sa position d'origine (arc_x, arc_y)
    -- séquence miroir de pick_arc_angled. À VALIDER sur la machine :
    l'ordre exact des bascules près du plateau vient de la symétrie de la
    prise, pas d'un enseignement dédié.
    """
    wps = _translated_waypoints(tp, arc_x, arc_y)
    p90 = wps["descente_90"]
    p_incline = wps["tcp_incline"]
    p_arc = wps["translation_vers_arc"]
    remontee = tp.angled_pick_remontee_mm

    # 1. Transit horizontal à la hauteur courante, TCP 90°
    current = robot.get_position()
    if current is None:
        raise AngledPickError("Impossible de lire la position courante.")
    z_safe = current[2]
    _move(robot, {**p90, "z": z_safe}, "transit au-dessus de la case")

    # 2. Descente à hauteur de remontée, TCP 90°
    _move(robot, {**p90, "z": p_arc["z"] + remontee}, "descente à hauteur d'approche",
          speed=APPROACH_SPEED, acc=APPROACH_ACC)

    # 3. Bascule à l'angle (au-dessus du point de préhension)
    _move(robot, {**p_arc, "z": p_arc["z"] + remontee}, "bascule TCP incliné",
          speed=APPROACH_SPEED, acc=APPROACH_ACC)

    # 4. Descente au point de préhension, avec l'angle (l'arc revient dans sa case)
    _move(robot, p_arc, "descente au point de dépose", speed=APPROACH_SPEED, acc=APPROACH_ACC)

    # 5. Ouverture : l'arc est relâché
    open_pince(adam)

    # 6. Recul (même geste que l'aller, en sens inverse)
    _move(robot, p_incline, "recul pince ouverte", speed=APPROACH_SPEED, acc=APPROACH_ACC)

    # 7. Fermeture de la pince (repos)
    close_pince(adam)

    # 8. Retour TCP 90° puis remontée à hauteur sûre
    _move(robot, p90, "retour TCP 90°", speed=APPROACH_SPEED, acc=APPROACH_ACC)
    _move(robot, {**p90, "z": z_safe}, "remontée à hauteur sûre",
          speed=APPROACH_SPEED, acc=APPROACH_ACC)

    logger.info("Re-pose de l'arc terminée.")
