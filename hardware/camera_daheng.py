"""
Driver pour les caméras industrielles Daheng, via le SDK officiel gxipy.

Nécessite que le Galaxy SDK (Daheng) soit installé sur la machine, avec
les drivers de la caméra. gxipy n'est pas un simple wrapper logiciel :
il communique avec les DLL installées par le Galaxy SDK.

Se connecte par NUMÉRO DE SÉRIE (pas par index USB, qui peut changer
selon l'ordre de détection -- important puisqu'OrthoPack a deux caméras).

Gère à la fois les caméras couleur (ex: MER2-630-60U3C, station vision)
et monochromes (ex: MER2-1220-32U3M, station OCR) -- la conversion RGB
n'a de sens que pour les caméras couleur.
"""

import logging
import gxipy as gx

logger = logging.getLogger(__name__)


class DahengCamera:
    def __init__(self, sn: str, name: str = ""):
        self.sn = sn
        self.name = name or sn
        self.device_manager = gx.DeviceManager()
        self.cam = None
        self.is_color = False

    def connect(self) -> bool:
        """Se connecte à la caméra correspondant au numéro de série configuré."""
        dev_num, dev_info_list = self.device_manager.update_device_list()
        if dev_num == 0:
            logger.error(f"[{self.name}] Aucune caméra Daheng détectée sur le bus.")
            return False

        try:
            self.cam = self.device_manager.open_device_by_sn(self.sn)
        except Exception as e:
            logger.error(f"[{self.name}] Échec de connexion (SN={self.sn}) : {e}")
            return False

        self.is_color = self.cam.PixelColorFilter.is_implemented()

        # Force le mode flux continu (pas de déclenchement matériel/logiciel) --
        # si un outil externe (Galaxy Viewer) a laissé la caméra en mode
        # "trigger", get_image() reste bloqué en attente d'un déclenchement
        # qui n'arrive jamais et finit par renvoyer une image nulle.
        try:
            self.cam.TriggerMode.set(gx.GxSwitchEntry.OFF)
        except Exception as e:
            logger.warning(f"[{self.name}] Impossible de forcer TriggerMode=OFF : {e}")

        logger.info(f"[{self.name}] Connecté (SN={self.sn}), "
                    f"type = {'couleur' if self.is_color else 'monochrome'}")
        return True

    def capture_image(self):
        """Capture une seule image et la retourne en tableau numpy (RGB si couleur, niveaux de gris si monochrome)."""
        if self.cam is None:
            logger.error(f"[{self.name}] Caméra non connectée.")
            return None

        # Timeout dynamique -- le SDK a un délai d'attente par défaut
        # (autour de 1000ms) qui peut être trop court si l'exposition est
        # longue (ex. 500000µs = 500ms) une fois le temps de transfert
        # ajouté. On calcule une marge large à partir de l'exposition
        # actuelle plutôt que de garder le défaut du SDK.
        exposure_us = self.get_exposure() or 0
        timeout_ms = max(3000, int(exposure_us / 1000) + 3000)

        self.cam.stream_on()
        try:
            raw_image = self.cam.data_stream[0].get_image(timeout_ms)
        except TypeError:
            # Certaines versions de gxipy n'acceptent pas d'argument positionnel.
            raw_image = self.cam.data_stream[0].get_image()
        self.cam.stream_off()

        if raw_image is None:
            logger.error(f"[{self.name}] Échec de capture (image nulle -- vérifier l'éclairage/le déclenchement).")
            return None

        return self._process_raw(raw_image)

    def start_stream(self):
        """Démarre un flux continu (pour prévisualisation en direct, ex: calibration)."""
        if self.cam is None:
            logger.error(f"[{self.name}] Caméra non connectée.")
            return
        self.cam.stream_on()

    def stop_stream(self):
        if self.cam:
            self.cam.stream_off()

    def get_frame(self):
        """Récupère une frame pendant un flux déjà démarré (start_stream() requis avant)."""
        raw_image = self.cam.data_stream[0].get_image()
        if raw_image is None:
            return None
        return self._process_raw(raw_image)

    def _process_raw(self, raw_image):
        if self.is_color:
            rgb_image = raw_image.convert("RGB")
            if rgb_image is None:
                logger.error(f"[{self.name}] Échec de conversion RGB.")
                return None
            return rgb_image.get_numpy_array()
        else:
            return raw_image.get_numpy_array()

    def set_exposure(self, exposure_us: float = None, auto: bool = False) -> bool:
        """
        Règle le temps d'exposition (en microsecondes).

        auto=True active l'exposition automatique du capteur (utile pour
        explorer rapidement, mais pas reproductible d'une capture à l'autre --
        à éviter en usage final). auto=False (défaut) désactive l'auto et
        fixe exposure_us, qui devient obligatoire dans ce cas.
        """
        if self.cam is None:
            logger.error(f"[{self.name}] Caméra non connectée.")
            return False

        try:
            if auto:
                self.cam.ExposureAuto.set(gx.GxAutoEntry.CONTINUOUS)
                logger.info(f"[{self.name}] Exposition automatique activée.")
                return True

            if exposure_us is None:
                logger.error(f"[{self.name}] exposure_us requis quand auto=False.")
                return False

            self.cam.ExposureAuto.set(gx.GxAutoEntry.OFF)
            self.cam.ExposureTime.set(float(exposure_us))
            logger.info(f"[{self.name}] Exposition fixée à {exposure_us:.0f} µs.")
            return True
        except Exception as e:
            logger.error(f"[{self.name}] Échec de réglage de l'exposition : {e}")
            return False

    def set_gain(self, gain_db: float = None, auto: bool = False) -> bool:
        """Règle le gain (en dB). Même logique que set_exposure() pour le mode auto."""
        if self.cam is None:
            logger.error(f"[{self.name}] Caméra non connectée.")
            return False

        try:
            if auto:
                self.cam.GainAuto.set(gx.GxAutoEntry.CONTINUOUS)
                logger.info(f"[{self.name}] Gain automatique activé.")
                return True

            if gain_db is None:
                logger.error(f"[{self.name}] gain_db requis quand auto=False.")
                return False

            self.cam.GainAuto.set(gx.GxAutoEntry.OFF)
            self.cam.Gain.set(float(gain_db))
            logger.info(f"[{self.name}] Gain fixé à {gain_db:.1f} dB.")
            return True
        except Exception as e:
            logger.error(f"[{self.name}] Échec de réglage du gain : {e}")
            return False

    def get_exposure(self) -> float | None:
        """Retourne le temps d'exposition actuel (µs), ou None si indisponible."""
        if self.cam is None:
            return None
        try:
            return self.cam.ExposureTime.get()
        except Exception as e:
            logger.error(f"[{self.name}] Lecture de l'exposition impossible : {e}")
            return None

    def get_gain(self) -> float | None:
        """Retourne le gain actuel (dB), ou None si indisponible."""
        if self.cam is None:
            return None
        try:
            return self.cam.Gain.get()
        except Exception as e:
            logger.error(f"[{self.name}] Lecture du gain impossible : {e}")
            return None

    def get_exposure_range(self) -> dict | None:
        """Retourne {'min', 'max', 'inc', 'unit'} pour le temps d'exposition (µs)."""
        if self.cam is None:
            return None
        try:
            return self.cam.ExposureTime.get_range()
        except Exception as e:
            logger.error(f"[{self.name}] Lecture de la plage d'exposition impossible : {e}")
            return None

    def get_gain_range(self) -> dict | None:
        """Retourne {'min', 'max', 'inc', 'unit'} pour le gain (dB)."""
        if self.cam is None:
            return None
        try:
            return self.cam.Gain.get_range()
        except Exception as e:
            logger.error(f"[{self.name}] Lecture de la plage de gain impossible : {e}")
            return None

    def close(self):
        if self.cam:
            self.cam.close_device()
