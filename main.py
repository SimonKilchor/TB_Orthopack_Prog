"""
Point d'entrée principal d'OrthoPack -- programme officiel de la station.

Connecte tout le matériel (ADAM-6050, control box Lite 6, robot) puis
lance le séquenceur (logic/sequencer.py) qui attend le bouton start.

Utilisation :
    python main.py

Arrêt : Ctrl+C (coupe proprement toutes les sorties avant de quitter).

Construit bloc par bloc avec Simon (juillet 2026) -- voir l'historique
des blocs dans logic/sequencer.py.
"""

import logging

from config.loader import load_config, get_active_tcp_offset_z_mm
from hardware.adam6050 import Adam6050
from hardware.lite6_io import Lite6IO
from hardware.robot_lite6 import RobotLite6
from logic.sequencer import Sequencer
from logic.taught_positions import load_taught_positions

# Mettre à False pour tester le séquenceur (boutons, lumières, stubs)
# sans le matériel correspondant -- les phases tournent alors en mode
# dégradé (stubs qui loguent). Utile pendant la mise au point ou en
# secours pour une démo sans robot/caméras.
CONNECT_ROBOT = True
CONNECT_CAMERAS = True

# Vitesse/accélération par défaut du robot (mm/s, mm/s²) -- volontairement
# réduites pendant la mise au point. Les approches près du plateau ont leur
# propre vitesse encore plus lente (logic/angled_pick.py, APPROACH_SPEED).
ROBOT_SPEED = 20
ROBOT_ACC = 50

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s %(name)s : %(message)s",
)
logger = logging.getLogger("orthopack")


def main():
    cfg = load_config()

    # ---------- ADAM-6050 : boutons, capteurs, pneumatique ----------
    adam = Adam6050(
        ip=cfg["network"]["adam6050"]["ip"],
        port=cfg["network"]["adam6050"]["port"],
        unit_id=cfg["network"]["adam6050"]["unit_id"],
        do_map=cfg["adam_digital_outputs"],
        di_map=cfg["adam_digital_inputs"],
    )
    if not adam.connect():
        logger.error("Connexion ADAM-6050 impossible -- vérifie l'IP dans "
                     "config.yaml et le câblage réseau. Abandon.")
        return

    # ---------- Control box Lite 6 : colonne lumineuse, capteurs bagger ----------
    lite6_io = Lite6IO(
        ip=cfg["network"]["robot_lite6"]["ip"],
        do_map=cfg["lite6_cgpio_outputs"],
        di_map=cfg["lite6_cgpio_inputs"],
    )
    if not lite6_io.connect():
        logger.error("Connexion control box Lite 6 impossible. Abandon.")
        adam.close()
        return

    # ---------- Robot Lite 6 : mouvements ----------
    robot = None
    if CONNECT_ROBOT:
        robot = RobotLite6(
            ip=cfg["network"]["robot_lite6"]["ip"],
            speed=ROBOT_SPEED,
            acc=ROBOT_ACC,
            tcp_offset_z_mm=get_active_tcp_offset_z_mm(cfg),
        )
        logger.info(f"Outil actif : {cfg['active_tool']} "
                    f"(TCP offset Z = {get_active_tcp_offset_z_mm(cfg)} mm), "
                    f"vitesse = {ROBOT_SPEED} mm/s")
        if not robot.connect():
            logger.error("Connexion robot Lite 6 impossible -- vérifie qu'UFactory "
                         "Studio n'est pas déjà connecté. Abandon.")
            lite6_io.close()
            adam.close()
            return
    else:
        logger.warning("CONNECT_ROBOT=False -- séquenceur lancé SANS robot "
                       "(phases en mode dégradé/stub).")

    # ---------- Caméras Daheng ----------
    cam_vision = None
    cam_ocr = None
    if CONNECT_CAMERAS:
        # Import ici : gxipy a besoin du Galaxy SDK installé -- en mode
        # dégradé sans caméras, on ne veut même pas tenter l'import.
        from hardware.camera_daheng import DahengCamera

        cam_vision = DahengCamera(sn=cfg["cameras"]["vision_position"]["sn"],
                                  name="vision_position")
        if not cam_vision.connect():
            logger.error("Connexion caméra vision_position impossible "
                         "(Galaxy Viewer ouvert ?). Abandon.")
            if robot:
                robot.close()
            lite6_io.close()
            adam.close()
            return

        cam_ocr = DahengCamera(sn=cfg["cameras"]["ocr"]["sn"], name="ocr")
        if not cam_ocr.connect():
            logger.error("Connexion caméra OCR impossible. Abandon.")
            cam_vision.close()
            if robot:
                robot.close()
            lite6_io.close()
            adam.close()
            return
        # Exposition/gain OCR depuis config.yaml (profil d'éclairage actif)
        cam_ocr.set_exposure(cfg["cameras"]["ocr"]["exposure_us"])
        cam_ocr.set_gain(cfg["cameras"]["ocr"]["gain_db"])
    else:
        logger.warning("CONNECT_CAMERAS=False -- séquenceur lancé SANS caméras "
                       "(phases en mode dégradé/stub).")

    # ---------- Positions enseignées ----------
    taught_positions = load_taught_positions()

    # ---------- Séquenceur ----------
    sequencer = Sequencer(adam, lite6_io, robot,
                          cam_vision=cam_vision, cam_ocr=cam_ocr,
                          taught_positions=taught_positions)
    try:
        sequencer.run()
    except KeyboardInterrupt:
        logger.info("Ctrl+C reçu -- arrêt demandé.")
    finally:
        sequencer.shutdown()
        if cam_vision:
            cam_vision.close()
        if cam_ocr:
            cam_ocr.close()
        if robot:
            robot.close()
        lite6_io.close()
        adam.close()
        logger.info("OrthoPack arrêté proprement.")


if __name__ == "__main__":
    main()
