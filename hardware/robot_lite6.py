"""
Driver de mouvement pour le robot UFactory Lite 6.

Basé sur xarm-python-sdk. Reprend la séquence de connexion validée
par Simon : motion_enable -> set_mode(0) -> set_state(0).

mode 0 = mode position, contrôle point à point standard.
state 0 = robot prêt / en marche.
"""

import logging
import time
from xarm.wrapper import XArmAPI

logger = logging.getLogger(__name__)


class RobotLite6:
    def __init__(self, ip: str, speed: int = 40, acc: int = 100, tcp_offset_z_mm: float = 0.0):
        self.ip = ip
        self.speed = speed
        self.acc = acc
        self.tcp_offset_z_mm = tcp_offset_z_mm
        self.arm: XArmAPI | None = None

    def connect(self) -> bool:
        try:
            self.arm = XArmAPI(self.ip)

            # Nettoyage explicite d'une éventuelle erreur/avertissement résiduel
            # (ex: après un arrêt d'urgence ou une collision) -- un simple
            # set_state(0) ne suffit pas toujours à lui seul.
            self.arm.clean_warn()
            self.arm.clean_error()

            # Configuration du TCP AVANT d'activer le mouvement (plutôt
            # qu'après) -- ordre à tester suite à un comportement anormal
            # observé quand set_tcp_offset() était appelé après set_state(0).
            if self.tcp_offset_z_mm:
                code = self.arm.set_tcp_offset(
                    [0, 0, self.tcp_offset_z_mm, 0, 0, 0], is_radian=False
                )
                if code != 0:
                    logger.error(f"Erreur de configuration du TCP (code={code})")
                else:
                    logger.info(f"TCP configuré : décalage Z de {self.tcp_offset_z_mm} mm "
                                f"(pointe de la pince, pas la bride)")

            self.arm.motion_enable(True)
            self.arm.set_mode(0)
            self.arm.set_state(0)
            time.sleep(0.3)

            logger.info(
                f"État du robot après connexion : "
                f"mode={self.arm.mode}, state={self.arm.state}, "
                f"error_code={self.arm.error_code}, warn_code={self.arm.warn_code}, "
                f"connected={self.arm.connected}"
            )

            # state=2 (READY) est le feedback NORMAL après set_state(0) --
            # confirmé par la doc officielle UFactory ("after this setting,
            # the feedback state will switch to 2(READY) automatically").
            # Seuls 0 et 2 sont acceptables ici ; state=3/4/5 indiquent
            # pause/stop/erreur.
            if self.arm.error_code != 0 or self.arm.warn_code != 0 or self.arm.state not in (0, 2):
                logger.error(
                    f"Le robot reste en erreur/pas prêt après nettoyage : "
                    f"error_code={self.arm.error_code}, warn_code={self.arm.warn_code}, "
                    f"state={self.arm.state}. Vérifie l'état du robot dans UFactory Studio."
                )
                return False

            logger.info(f"Connecté au Lite 6 ({self.ip}), mode position activé")
            return True
        except Exception as e:
            logger.error(f"Erreur de connexion/initialisation du Lite 6 : {e}")
            return False

    def close(self):
        if self.arm:
            self.arm.disconnect()

    def move_to(self, x: float, y: float, z: float,
                roll: float, pitch: float, yaw: float, wait: bool = True,
                speed: float = None, acc: float = None):
        """
        Déplace le TCP du robot vers une position cartésienne (mm / degrés).

        speed/acc : si précisés, remplacent ponctuellement la vitesse
        par défaut de l'instance pour CE mouvement uniquement (utile
        pour ralentir volontairement les manœuvres proches du plateau
        sans changer la vitesse par défaut du reste des mouvements).
        """
        code = self.arm.set_position(
            x=x, y=y, z=z, roll=roll, pitch=pitch, yaw=yaw,
            speed=speed if speed is not None else self.speed,
            mvacc=acc if acc is not None else self.acc,
            wait=wait,
        )
        if code != 0:
            logger.error(f"Erreur de mouvement (code={code})")
        return code == 0

    def move_to_joints(self, joint_position: dict, wait: bool = True,
                        speed: float = None, acc: float = None):
        """
        Déplace le robot vers une position ARTICULAIRE enseignée
        (dict avec clés j1..j6, en degrés) -- utilisé pour les 32
        positions de case (tray_slots.json), enseignées manuellement
        pour garantir des trajectoires sûres.

        speed/acc : voir move_to().
        """
        angles = [
            joint_position["j1"], joint_position["j2"], joint_position["j3"],
            joint_position["j4"], joint_position["j5"], joint_position["j6"],
        ]
        code = self.arm.set_servo_angle(
            angle=angles,
            speed=speed if speed is not None else self.speed,
            mvacc=acc if acc is not None else self.acc,
            wait=wait, is_radian=False,
        )
        if code != 0:
            logger.error(f"Erreur de mouvement articulaire (code={code})")
        return code == 0

    def get_position(self):
        """Retourne la position cartésienne actuelle du TCP."""
        code, pos = self.arm.get_position()
        if code != 0:
            logger.error(f"Erreur lecture position (code={code})")
            return None
        return pos