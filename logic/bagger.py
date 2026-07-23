"""
Ensacheur ("bagger") -- cycle de préhension puis ouverture/fermeture d'un sachet.

Coordonne deux drivers matériels différents :
  - Adam6050 (DO/DI Modbus) : verin_rotatif, verin_lineaire, ventouse_1,
                               ventouse_2 (sorties) ; verin_rotatif_bas/haut,
                               quittance, stop (entrées)
  - Lite6IO  (DI CGPIO)     : capteur_sachet, verin_lineaire_bas/haut,
                               pression_1, pression_2 (entrées)

Sens des sorties (confirmé par Simon le 16/07/2026) :
  - verin_rotatif  : au repos (False) = HAUT. Activé (True) = DESCEND.
  - verin_lineaire : au repos (False) = HAUT/OUVERT. Activé (True) = BAS/FERMÉ.

Sens des entrées -- valeurs au repos relevées par Simon le 16/07/2026 :
  ADAM (bits Modbus)   : quittance=1 start=1 stop=0 arret_urgence=0
                          verin_rotatif_haut=0 verin_rotatif_bas=0 (fins de
                          course pas encore fixées, déclenchées à la main
                          pour l'instant -- polarité définitive à confirmer)
  Lite6 CGPIO          : capteur_sachet=1 verin_lineaire_bas=1
                          verin_lineaire_haut=0 pression_1=1 pression_2=1
  Le vérin linéaire est physiquement en position HAUT au repos (confirmé
  par Simon) alors que verin_lineaire_haut=0 -> ce capteur (et donc très
  probablement toute la carte CGPIO du Lite 6) est câblé en logique
  INVERSÉE : 0 = déclenché/actif, 1 = repos. Idem pour "quittance"/"start"
  côté ADAM (boutons NO : repos=1, appuyé=0). "stop"/"arret_urgence" sont
  déjà dans le bon sens (NF sécurité : repos=0, déclenché=1), pas besoin
  d'inversion. Toute cette logique est centralisée dans ACTIVE_LOW_INPUTS
  et _is_active() ci-dessous -- capteur_sachet/pression_1/pression_2 sont
  supposés suivre la même convention que verin_lineaire_bas/haut (même
  carte CGPIO) mais ce n'est pas encore vérifié avec un sachet/vide réel :
  À CONFIRMER.

  capteur_sachet est en plus un capteur CAPACITIF connu pour buguer
  (lecture instable) quand un sachet est réellement présent devant lui --
  à fiabiliser avant de s'y fier en prod (cf. bag_present()).

Séquence (décrite par Simon le 16/07/2026) :
  1. verin_rotatif ON  -> descend             [attend verin_rotatif_bas]
     -> ventouse_1 ON (prise de sachet) -- reste active EN CONTINU pour
        l'instant, jusqu'à un appui sur "stop" (pas de coupure normale
        en fin de cycle -- simplification temporaire, à revoir plus tard)
     # TODO plus tard : vérifier pression_1 (capteur de vide), si absent
     # retenter la prise (max 3 fois) avant de continuer.
  2. verin_rotatif OFF -> remonte, sachet en main   [attend verin_rotatif_haut]
  3. verin_lineaire ON -> ferme les mors            [attend verin_lineaire_bas]
  4. ventouse_2 ON (ouverture du sachet)
  5. verin_lineaire OFF -> ouvre les mors           [attend verin_lineaire_haut]
     # TODO plus tard : vérifier pression_2 (capteur de vide).
     -- sachet ouvert, prêt à recevoir l'arc --
  6. attente du bouton "quittance" (bloquant, uniquement interrompu par le
     bouton "stop") -- confirme que l'arc a été inséré dans le sachet
  7. verin_lineaire ON -> referme les mors          [attend verin_lineaire_bas]

Entre chaque étape numérotée : pause STEP_DELAY_S (3s par défaut, modifiable
librement -- cf. constante de classe ou paramètre du constructeur). Le
bouton "stop" est vérifié en continu (y compris pendant les pauses et les
attentes de capteur) et interrompt le cycle à tout moment (CycleStopped).

Pour lancer le test manuel : python -m tests.test_bagger
"""

import logging
import time

from hardware.adam6050 import Adam6050
from hardware.lite6_io import Lite6IO

logger = logging.getLogger(__name__)


class BaggerError(Exception):
    """Levée quand une étape de la séquence n'atteint pas l'état attendu (timeout capteur)."""


class CycleStopped(Exception):
    """Levée quand le bouton 'stop' est appuyé pendant le cycle."""


class Bagger:
    STEP_DELAY_S = 3.0  # pause entre chaque étape -- modifie cette valeur librement

    # Entrées câblées en logique inversée (0 = actif/déclenché, 1 = repos).
    # Modifie cette liste librement au fur et à mesure du câblage réel --
    # cf. docstring du module pour le détail des valeurs mesurées.
    ACTIVE_LOW_INPUTS = {
        "capteur_sachet", "verin_lineaire_bas", "verin_lineaire_haut",
        "pression_1", "pression_2",   # Lite6 CGPIO
        "quittance", "start",         # ADAM, boutons NO
    }

    def __init__(self, adam: Adam6050, lite6_io: Lite6IO, sensor_timeout_s: float = 10.0,
                 poll_interval_s: float = 0.05, step_delay_s: float | None = None):
        self.adam = adam
        self.io = lite6_io
        self.sensor_timeout_s = sensor_timeout_s
        self.poll_interval_s = poll_interval_s
        # step_delay_s modifiable ici à l'instanciation, sinon valeur de STEP_DELAY_S
        self.step_delay_s = self.STEP_DELAY_S if step_delay_s is None else step_delay_s

    # ---------- Lecture normalisée d'une entrée (gère la logique inversée) ----------

    def _is_active(self, source, name: str) -> bool:
        """Lit une entrée sur 'source' (self.adam ou self.io) et retourne True
        si l'événement physique attendu est bien présent, en tenant compte de
        la logique inversée de certaines entrées (cf. ACTIVE_LOW_INPUTS)."""
        raw = source.read_input(name)
        return (not raw) if name in self.ACTIVE_LOW_INPUTS else raw

    # ---------- Bouton stop (ADAM DI) ----------

    def _stop_pressed(self) -> bool:
        return self._is_active(self.adam, "stop")

    def _check_stop(self):
        if self._stop_pressed():
            raise CycleStopped("Bouton stop appuyé.")

    def _sleep_with_stop_check(self, duration_s: float):
        """Pause qui reste réactive au bouton stop, contrairement à time.sleep()."""
        deadline = time.monotonic() + duration_s
        while time.monotonic() < deadline:
            self._check_stop()
            time.sleep(min(self.poll_interval_s, max(0.0, deadline - time.monotonic())))
        self._check_stop()

    def _step_delay(self):
        self._sleep_with_stop_check(self.step_delay_s)

    # ---------- Attente générique d'une entrée (ADAM ou Lite6IO) ----------

    def _wait_for(self, source, name: str, expected: bool = True, timeout_s: float | None = None):
        """Attend que l'entrée 'name' (normalisée via _is_active) atteigne
        l'état logique attendu sur 'source' (self.adam ou self.io). Lève
        CycleStopped si stop est appuyé, BaggerError si le délai est dépassé."""
        timeout_s = self.sensor_timeout_s if timeout_s is None else timeout_s
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            self._check_stop()
            if self._is_active(source, name) == expected:
                return
            time.sleep(self.poll_interval_s)
        self._check_stop()
        raise BaggerError(f"Timeout en attendant '{name}' == {expected} ({timeout_s}s)")

    def bag_present(self) -> bool:
        # NOTE : capteur_sachet est un capteur CAPACITIF -- il bugue
        # (lecture instable/peu fiable) quand un sachet est réellement
        # présent devant lui. À surveiller/fiabiliser avant de se fier à
        # cette lecture en prod (cf. aussi l'appel dans open_bag() ci-dessous
        # qui bloque tout le cycle si elle retourne False à tort).
        return self._is_active(self.io, "capteur_sachet")

    # ---------- Ouverture du sachet (étapes 1 à 5) ----------

    def open_bag(self):
        """Prend un sachet (vérin rotatif + ventouse_1), ferme les mors, puis
        ouvre le sachet (ventouse_2 + vérin linéaire) -- prêt à recevoir l'arc."""
        logger.info("Ouverture du sachet -- début")

        # Vérification capteur_sachet DÉSACTIVÉE pour l'instant -- capteur
        # capacitif bugué (cf. bag_present()), on s'en fout pour l'instant.
        # Décommenter une fois le capteur fiabilisé.
        # if not self.bag_present():
        #     raise BaggerError("Aucun sachet détecté (capteur_sachet).")

        try:
            self._check_stop()

            # 1. Vérin rotatif descend vers le sachet
            # NOTE : fins de course verin_rotatif_bas/haut pas encore fixées
            # (Simon les déclenche à la main pour l'instant) -- polarité
            # supposée normale (1=actif) faute de mesure fiable, à confirmer
            # une fois montées, et ajouter à ACTIVE_LOW_INPUTS si besoin.
            self.adam.set_output("verin_rotatif", True)
            self._wait_for(self.adam, "verin_rotatif_bas", True)

            # Ventouse 1 : prise du sachet -- reste active en continu pour
            # l'instant (cf. docstring du module, à revoir plus tard)
            self.adam.set_output("ventouse_1", True)
            # TODO plus tard : vérifier pression_1 (self.io, actif=vide
            # présent), si absent retenter la prise (max 3 fois).
            self._step_delay()

            # 2. Vérin rotatif remonte, sachet en main
            self.adam.set_output("verin_rotatif", False)
            self._wait_for(self.adam, "verin_rotatif_haut", True)
            self._step_delay()

            # 3. Fermeture des mors (vérin linéaire)
            self.adam.set_output("verin_lineaire", True)
            self._wait_for(self.io, "verin_lineaire_bas", True)
            self._step_delay()

            # 4. Ventouse 2 : ouverture du sachet
            self.adam.set_output("ventouse_2", True)
            self._step_delay()

            # 5. Ouverture des mors (vérin linéaire) -- sachet ouvert
            self.adam.set_output("verin_lineaire", False)
            self._wait_for(self.io, "verin_lineaire_haut", True)
            # TODO plus tard : vérifier pression_2 (self.io).

        except CycleStopped:
            logger.warning("Cycle arrêté (bouton stop) pendant l'ouverture du sachet")
            self._emergency_stop()
            raise
        except BaggerError:
            logger.error("Échec de l'ouverture du sachet -- coupure des sorties par sécurité")
            self._emergency_stop()
            raise

        logger.info("Sachet ouvert -- prêt à recevoir l'arc")

    # ---------- Fermeture du sachet (étapes 6 et 7) ----------

    def close_bag(self):
        """Attend la confirmation opérateur (bouton quittance, bloquant) puis
        referme les mors du vérin linéaire."""
        logger.info("Fermeture du sachet -- en attente de la quittance")

        try:
            # 6. Attente bloquante du bouton quittance (interrompue seulement par stop)
            while not self._is_active(self.adam, "quittance"):
                self._check_stop()
                time.sleep(self.poll_interval_s)
            self._check_stop()
            self._step_delay()

            # 7. Fermeture des mors (vérin linéaire)
            self.adam.set_output("verin_lineaire", True)
            self._wait_for(self.io, "verin_lineaire_bas", True)

        except CycleStopped:
            logger.warning("Cycle arrêté (bouton stop) pendant la fermeture du sachet")
            self._emergency_stop()
            raise
        except BaggerError:
            logger.error("Échec de la fermeture du sachet -- coupure des sorties par sécurité")
            self._emergency_stop()
            raise

        logger.info("Sachet fermé")

    # ---------- Sécurité ----------

    def _emergency_stop(self):
        """Remet au repos toutes les sorties pneumatiques du bagger (appelé sur
        stop ou en cas d'erreur -- coupe aussi les ventouses malgré la
        simplification "reste actif en continu" du fonctionnement normal)."""
        self.adam.set_output("verin_rotatif", False)   # repos = haut
        self.adam.set_output("verin_lineaire", False)  # repos = haut/ouvert
        self.adam.set_output("ventouse_1", False)
        self.adam.set_output("ventouse_2", False)
