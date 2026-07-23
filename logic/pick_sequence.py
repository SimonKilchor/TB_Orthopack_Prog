"""
Positionne le robot au-dessus de la position RÉELLE d'un arc
(détectée par vision), en partant d'une position CARTÉSIENNE déjà sûre
(typiquement la position sûre au centre du plateau) et en appliquant
une correction issue de la calibration pixel -> robot.

ATTENTION -- historique du choix de conception : la première version
faisait un mouvement ARTICULAIRE direct depuis la position sûre
jusqu'à la position enseignée de la case visée. Ce type de mouvement
interpole les ANGLES des moteurs, pas une ligne droite dans l'espace
réel -- la trajectoire résultante peut donc "plonger" au milieu du
déplacement et heurter les parois du plateau (~12mm de haut), même si
le point de départ et le point d'arrivée sont individuellement sûrs.
Un incident réel (arrêt d'urgence déclenché par l'utilisateur en
observant le bras frôler les cases) a confirmé ce risque.

Nouvelle approche : uniquement des mouvements CARTÉSIENS, en deux
temps -- (1) déplacement horizontal en restant à la hauteur courante
(supposée sûre, ex: hauteur de la position sûre), (2) descente
verticale seulement une fois aligné au-dessus de la bonne case. Cette
trajectoire "monte/traverse/descend" est le schéma standard en
pick-and-place pour éviter de traverser des obstacles au ras du sol.
"""

import logging
from logic.pixel_to_robot import pixel_to_robot

logger = logging.getLogger(__name__)


def position_above_arc(robot, slot, cx: float, cy: float, hover_offset_mm: float = 20.0,
                        transit_speed: float = None, transit_acc: float = None,
                        approach_speed: float = 15.0, approach_acc: float = 50.0):
    """
    robot : instance de RobotLite6, déjà connectée, DÉJÀ POSITIONNÉE
        à une hauteur cartésienne sûre (typiquement la position sûre
        au centre du plateau, atteinte via move_to_joints AVANT
        d'appeler cette fonction -- ce mouvement articulaire initial
        reste sûr car c'est un point unique enseigné, pas une
        transition entre deux zones différentes du plateau).
    slot : TraySlot (utilisé pour le numéro de case, pour la
        correction résiduelle de calibration -- plus pour le
        déplacement lui-même).
    cx, cy : position détectée de l'arc, en pixels (image complète du
        plateau après correction de distorsion -- cf. arc_detection.py)
    hover_offset_mm : hauteur d'approche au-dessus du point de préhension
    transit_speed/transit_acc : vitesse du déplacement horizontal
        (étape 1, loin du plateau) -- None = vitesse par défaut de
        l'instance (peut être rapide, pas de risque à cette hauteur).
    approach_speed/approach_acc : vitesse de la descente finale vers
        le survol (étape 2, se rapproche du plateau) -- gardée lente
        par défaut (15 mm/s), indépendamment de la vitesse de transit.

    Retourne True si le mouvement a réussi.
    """
    current_pos = robot.get_position()
    if current_pos is None:
        logger.error("Échec de lecture de la position courante.")
        return False
    x_cur, y_cur, z_cur, roll, pitch, yaw = current_pos

    x_target, y_target, z_target = pixel_to_robot(cx, cy, case_id=slot.slot_id)
    z_hover = z_target + hover_offset_mm

    logger.info(f"Correction vision : x={x_target:.1f}, y={y_target:.1f}, "
                f"z_prehension={z_target:.1f}, survol à z={z_hover:.1f}")

    # Étape 1 : déplacement horizontal, en restant à la hauteur COURANTE
    # (supposée sûre -- on ne descend jamais pendant ce déplacement).
    # Loin du plateau à cette hauteur -- peut aller à vitesse normale/rapide.
    safe_transit_z = z_cur
    logger.info(f"Transit horizontal à z={safe_transit_z:.1f} (hauteur sûre courante)...")
    ok = robot.move_to(x_target, y_target, safe_transit_z, roll, pitch, yaw, wait=True,
                        speed=transit_speed, acc=transit_acc)
    if not ok:
        logger.error("Échec du transit horizontal.")
        return False

    # Étape 2 : descente verticale, une fois bien aligné au-dessus de la case --
    # se rapproche du plateau, vitesse volontairement réduite.
    logger.info(f"Descente verticale jusqu'au survol z={z_hover:.1f}...")
    ok = robot.move_to(x_target, y_target, z_hover, roll, pitch, yaw, wait=True,
                        speed=approach_speed, acc=approach_acc)
    if not ok:
        logger.error("Échec de la descente vers la position de survol.")
        return False

    logger.info(f"Robot positionné au-dessus de l'arc (case {slot.slot_id}).")
    return True


def descend_to_close_approach(robot, slot, cx: float, cy: float, close_margin_mm: float = 5.0,
                               speed: float = 15.0, acc: float = 50.0):
    """
    Descend PRUDEMMENT depuis la position de survol actuelle jusqu'à
    close_margin_mm au-dessus de la vraie hauteur de préhension --
    étape de vérification fine, pas encore la préhension elle-même.
    Vitesse volontairement réduite par défaut (proche du plateau).

    close_margin_mm=5.0 par défaut (pas 1mm) -- l'erreur de calibration
    en Z mesurée est de 0.57 à 0.85mm en moyenne, jusqu'à 2.67mm au
    pire cas (cf. tests/calibrate_pixel_to_robot.py) : une marge de
    1mm était donc plus petite que l'incertitude elle-même, ce qui
    pouvait mener à écraser l'arc au lieu de s'en approcher sans contact.
    """
    current_pos = robot.get_position()
    if current_pos is None:
        logger.error("Échec de lecture de la position courante.")
        return False
    _, _, _, roll, pitch, yaw = current_pos

    x_target, y_target, z_target = pixel_to_robot(cx, cy, case_id=slot.slot_id)
    z_close = z_target + close_margin_mm

    logger.info(f"Descente de vérification jusqu'à z={z_close:.1f} "
                f"(+{close_margin_mm}mm au-dessus de la préhension)...")
    ok = robot.move_to(x_target, y_target, z_close, roll, pitch, yaw, wait=True,
                        speed=speed, acc=acc)
    if not ok:
        logger.error("Échec de la descente de vérification.")
        return False

    logger.info("Descente de vérification réussie.")
    return True


def ascend_to_hover(robot, slot, cx: float, cy: float, hover_offset_mm: float = 25.0,
                     speed: float = 15.0, acc: float = 50.0):
    """
    Remonte à la hauteur de survol après une descente de vérification.
    Vitesse volontairement réduite par défaut (proche du plateau).
    """
    current_pos = robot.get_position()
    if current_pos is None:
        logger.error("Échec de lecture de la position courante.")
        return False
    _, _, _, roll, pitch, yaw = current_pos

    x_target, y_target, z_target = pixel_to_robot(cx, cy, case_id=slot.slot_id)
    z_hover = z_target + hover_offset_mm

    logger.info(f"Remontée à la hauteur de survol z={z_hover:.1f}...")
    ok = robot.move_to(x_target, y_target, z_hover, roll, pitch, yaw, wait=True,
                        speed=speed, acc=acc)
    if not ok:
        logger.error("Échec de la remontée au survol.")
        return False

    logger.info("Remontée au survol réussie.")
    return True