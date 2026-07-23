"""
Driver pour les E/S de la control box du UFactory Lite 6 (CGPIO).

Contrairement à l'ADAM-6050 (Modbus TCP), ces E/S se pilotent via
le SDK officiel xarm-python-sdk, en TCP propriétaire sur le
contrôleur du robot (même IP que le robot, port différent géré
en interne par le SDK).

Piloté ici : colonne lumineuse (sorties), capteur sachet, position
vérin linéaire, capteurs de pression des ventouses (entrées).

POur lancer le test : python -m tests.test_lite6_io 
"""

import logging
from xarm.wrapper import XArmAPI

logger = logging.getLogger(__name__)


class Lite6IO:
    def __init__(self, ip: str, do_map: dict[str, int], di_map: dict[str, int]):
        self.ip = ip
        self.do_map = do_map   # ex: {"colonne_rouge": 1, ...}
        self.di_map = di_map   # ex: {"capteur_sachet": 10, ...}
        self.arm: XArmAPI | None = None

    def connect(self) -> bool:
        try:
            self.arm = XArmAPI(self.ip)
            self.arm.connect()
            if not self.arm.connected:
                logger.error(f"Échec de connexion au Lite 6 ({self.ip})")
                return False
            logger.info(f"Connecté au Lite 6 ({self.ip})")
            return True
        except Exception as e:
            logger.error(f"Erreur de connexion au Lite 6 : {e}")
            return False

    def close(self):
        if self.arm:
            self.arm.disconnect()

    # ---------- Sorties digitales (CGPIO) ----------

    def set_output(self, name: str, state: bool) -> bool:
        """Active ou désactive une sortie CGPIO par son nom (cf. config.yaml)."""
        ionum = self.do_map[name]
        code = self.arm.set_cgpio_digital(ionum, int(state))
        if code != 0:
            logger.error(f"Erreur écriture CGPIO DO '{name}' (CD{ionum}) -> {state} (code={code})")
        else:
            logger.info(f"CGPIO DO '{name}' (CD{ionum}) -> {state}")
        return code == 0

    # ---------- Entrées digitales (CGPIO) ----------

    def read_input(self, name: str) -> bool:
        """Lit l'état d'une entrée CGPIO par son nom (cf. config.yaml)."""
        ionum = self.di_map[name]
        code, value = self.arm.get_cgpio_digital(ionum)
        if code != 0:
            logger.error(f"Erreur lecture CGPIO DI '{name}' (CD{ionum}) (code={code})")
            return False
        return bool(value)

    def read_all_inputs(self) -> dict[str, bool]:
        """Lit toutes les DI CGPIO connues et retourne un dict {nom: état}."""
        return {name: self.read_input(name) for name in self.di_map}
