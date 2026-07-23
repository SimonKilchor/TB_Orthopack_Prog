"""
Driver Modbus TCP pour le module d'E/S Advantech ADAM-6050.

Pilote les actionneurs pneumatiques (vérin linéaire, vérin rotatif,
pince Rochu, ventouses) et lit les entrées (boutons, sélecteurs,
arrêt d'urgence, capteurs de position/présence).

Les DO sont exposées comme des "coils" Modbus, les DI comme des
"discrete inputs". C'est le comportement standard Advantech.


"""

import logging
import threading
import time
from pymodbus.client import ModbusTcpClient

logger = logging.getLogger(__name__)


class Adam6050:
    def __init__(self, ip: str, port: int, unit_id: int,
                 do_map: dict[str, int], di_map: dict[str, int]):
        self.ip = ip
        self.port = port
        self.unit_id = unit_id
        self.do_map = do_map   # ex: {"verin_lineaire": 0, ...}
        self.di_map = di_map   # ex: {"start": 5, ...}
        self.client = ModbusTcpClient(host=self.ip, port=self.port)
        # Verrou : le client Modbus TCP n'est PAS thread-safe, et le
        # séquenceur lit les boutons depuis un thread de surveillance
        # pendant que le thread principal écrit les sorties -- sans
        # verrou, les trames Modbus peuvent s'entremêler.
        self._lock = threading.Lock()

    def connect(self) -> bool:
        ok = self.client.connect()
        if ok:
            logger.info(f"Connecté à l'ADAM-6050 ({self.ip}:{self.port})")
        else:
            logger.error(f"Échec de connexion à l'ADAM-6050 ({self.ip}:{self.port})")
        return ok

    def close(self):
        self.client.close()

    # ---------- Sorties digitales (DO) ----------

    def set_output(self, name: str, state: bool) -> bool:
        """Active ou désactive une sortie digitale par son nom (cf. config.yaml)."""
        index = self.do_map[name]
        with self._lock:
            result = self.client.write_coil(index, state, device_id=self.unit_id)
        if result.isError():
            logger.error(f"Erreur écriture DO '{name}' (index {index}) -> {state}")
        else:
            logger.info(f"DO '{name}' (index {index}) -> {state}")
        return not result.isError()

    def pulse_output(self, name: str, duration_s: float = 0.5):
        """Active une sortie pendant une durée donnée puis la désactive."""
        self.set_output(name, True)
        time.sleep(duration_s)
        self.set_output(name, False)

    # ---------- Entrées digitales (DI) ----------

    def read_input(self, name: str) -> bool:
        """Lit l'état d'une entrée digitale par son nom (cf. config.yaml)."""
        index = self.di_map[name]
        with self._lock:
            result = self.client.read_discrete_inputs(index, count=1, device_id=self.unit_id)
        if result.isError():
            logger.error(f"Erreur lecture DI '{name}' (index {index})")
            return False
        return result.bits[0]

    def read_all_inputs(self) -> dict[str, bool]:
        """Lit toutes les DI connues et retourne un dict {nom: état}."""
        max_index = max(self.di_map.values())
        with self._lock:
            result = self.client.read_discrete_inputs(0, count=max_index + 1, device_id=self.unit_id)
        if result.isError():
            logger.error("Erreur lecture globale des DI")
            return {name: False for name in self.di_map}
        return {name: result.bits[idx] for name, idx in self.di_map.items()}
