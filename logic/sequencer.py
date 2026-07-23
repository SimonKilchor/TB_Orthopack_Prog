"""
Séquenceur principal d'OrthoPack -- LE programme officiel de la station.

Orchestration complète du cycle de production :
  attente start -> vérifications de démarrage -> phase 1 : scan
  (vision + OCR de chaque arc) -> phase 2 : ensachage (bagger + carton)
  -> cycle terminé, retour en attente.

Construit bloc par bloc avec Simon (juillet 2026) :
  - Bloc 1 (CE FICHIER, version actuelle) : machine à états, colonne
    lumineuse, boutons (start/stop/quittance/arrêt d'urgence), coupure
    de sécurité. Les phases scan et ensachage sont des STUBS qui loguent
    leurs étapes -- ils seront remplis aux blocs 2 et 3.
  - Bloc 2 (à venir) : phase scan réelle (vision, prise, OCR, re-pose).
  - Bloc 3 (à venir) : phase ensachage réelle (bagger, sachets, carton).

Comportement opérateur (défini par Simon) :
  - Colonne lumineuse : VERTE = cycle en cours, ORANGE = pause/erreur
    (intervention demandée), ROUGE = arrêt d'urgence. Tout éteint = en
    attente de start.
  - start : lance un cycle complet (si les vérifications passent).
  - stop : le robot FINIT SON ÉTAPE EN COURS puis se met en pause
    (orange). quittance reprend le cycle là où il en était.
  - arrêt d'urgence : coupe le matériel (hardware) + le programme coupe
    aussi toutes les sorties ADAM par sécurité logicielle, allume le
    rouge, et AVORTE le cycle en cours. Après relâchement de l'A-U,
    quittance ramène le programme en attente de start.

Le but final : l'opérateur lance la machine et part ; il revient avec
soit le carton plein, soit la machine en pause orange qui attend lui.
"""

import logging
import threading
import time
from enum import Enum, auto

from logic.io_utils import is_active
from logic.scan_phase import ScanPhase, ScanError

logger = logging.getLogger(__name__)


class CycleAborted(Exception):
    """Levée quand le cycle doit être complètement abandonné
    (arrêt d'urgence) -- retour en attente de start."""


class State(Enum):
    """États principaux du séquenceur -- surtout utile pour les logs et,
    plus tard, pour un éventuel affichage/diagnostic."""
    IDLE = auto()        # en attente du bouton start, colonne éteinte
    RUNNING = auto()     # cycle en cours (scan ou ensachage), colonne verte
    PAUSED = auto()      # stop demandé, en attente de quittance, colonne orange
    EMERGENCY = auto()   # arrêt d'urgence actif, colonne rouge
    ERROR = auto()       # erreur du cycle (ex: arc perdu 3x), colonne orange


class Sequencer:
    POLL_S = 0.05  # période de scrutation des boutons/capteurs (s)

    # Check "carton présent" au démarrage du cycle -- passe à False pour
    # les tests sans carton (le check plateau/arcs reste actif, lui).
    CHECK_CARTON = True

    def __init__(self, adam, lite6_io, robot=None,
                 cam_vision=None, cam_ocr=None, taught_positions=None):
        """
        adam       : hardware.adam6050.Adam6050, connecté (boutons + pneumatique)
        lite6_io   : hardware.lite6_io.Lite6IO, connecté (colonne + capteurs)
        robot      : hardware.robot_lite6.RobotLite6, connecté
        cam_vision : DahengCamera vision_position, connectée
        cam_ocr    : DahengCamera ocr, connectée (exposition/gain réglés)
        taught_positions : TaughtPositions (config/taught_positions.json)

        robot/caméras/positions à None = MODE DÉGRADÉ : les phases tournent
        en stubs qui loguent (utile pour tester boutons/lumières sans le
        matériel complet, ou pour une démo de secours).
        """
        self.adam = adam
        self.io = lite6_io
        self.robot = robot
        self.cam_vision = cam_vision
        self.cam_ocr = cam_ocr
        self.tp = taught_positions
        self.state = State.IDLE

        # Résultats du dernier scan -- utilisés par la phase ensachage
        self.tray_state = None
        self.scan_errors = []

        # --- Surveillance CONTINUE des boutons stop et A-U ---
        # Les mouvements robot sont BLOQUANTS (plusieurs secondes) : sans
        # ce thread, un appui bref sur stop ou A-U pendant un mouvement
        # était perdu (le bouton était déjà relâché au checkpoint suivant).
        # Le thread scrute en continu et MÉMORISE l'appui ("latch") -- le
        # checkpoint suivant le trouve, même longtemps après.
        self._stop_latched = False
        self._emergency_latched = False
        self._watcher_running = False
        self._watcher_thread = None

    def _watch_buttons(self):
        """Boucle du thread de surveillance -- mémorise stop et A-U."""
        while self._watcher_running:
            try:
                if is_active(self.adam, "stop"):
                    if not self._stop_latched:
                        logger.info("Bouton STOP mémorisé (pris en compte "
                                    "à la fin de l'étape en cours).")
                    self._stop_latched = True
                if is_active(self.adam, "arret_urgence"):
                    self._emergency_latched = True
            except Exception:
                pass  # erreur Modbus transitoire -- on réessaie au tour suivant
            time.sleep(self.POLL_S)

    def _start_watcher(self):
        if self._watcher_thread is None or not self._watcher_thread.is_alive():
            self._watcher_running = True
            self._watcher_thread = threading.Thread(
                target=self._watch_buttons, daemon=True, name="button-watcher")
            self._watcher_thread.start()

    def _stop_watcher(self):
        self._watcher_running = False

    def _hardware_complete(self) -> bool:
        """Tout le matériel nécessaire aux phases réelles est-il présent ?"""
        return all(x is not None for x in
                   (self.robot, self.cam_vision, self.cam_ocr, self.tp))

    # ================================================================
    # Boutons (via is_active -- gère la logique inversée des NO/NF)
    # ================================================================

    def _btn(self, name: str) -> bool:
        return is_active(self.adam, name)

    # ================================================================
    # Colonne lumineuse
    # ================================================================

    def _lights(self, verte: bool = False, orange: bool = False, rouge: bool = False):
        """Positionne la colonne lumineuse -- appeler sans argument éteint tout."""
        self.io.set_output("colonne_verte", verte)
        self.io.set_output("colonne_orange", orange)
        self.io.set_output("colonne_rouge", rouge)

    def _blink_orange_refused(self):
        """Signal 'cycle refusé' : 3 clignotements orange RAPIDES --
        volontairement différent du orange FIXE (pause/erreur, quittance
        attendue) pour que l'opérateur distingue les deux situations."""
        for _ in range(3):
            self.io.set_output("colonne_orange", True)
            self._sleep_responsive(0.3)
            self.io.set_output("colonne_orange", False)
            self._sleep_responsive(0.3)

    def _sleep_responsive(self, duration_s: float):
        """Pause qui reste réactive à l'arrêt d'urgence (contrairement à
        time.sleep) -- un appui bref sur l'A-U pendant une pause interne
        n'est plus jamais raté."""
        deadline = time.monotonic() + duration_s
        while time.monotonic() < deadline:
            if self._emergency_requested():
                self._handle_emergency()  # lève CycleAborted
            time.sleep(min(self.POLL_S, max(0.0, deadline - time.monotonic())))

    # ================================================================
    # Sécurité
    # ================================================================

    def _cut_all_adam_outputs(self):
        """Coupe TOUTES les sorties ADAM (vérins, ventouses, pince) --
        sécurité logicielle en plus de la coupure hardware de l'A-U."""
        for name in self.adam.do_map:
            self.adam.set_output(name, False)

    def _emergency_requested(self) -> bool:
        """A-U mémorisé par le thread de surveillance OU actif à l'instant."""
        return self._emergency_latched or self._btn("arret_urgence")

    def _stop_requested(self) -> bool:
        """Stop mémorisé par le thread de surveillance OU actif à l'instant."""
        return self._stop_latched or self._btn("stop")

    def _handle_emergency(self):
        """Arrêt d'urgence détecté : rouge, coupe tout, attend le
        relâchement de l'A-U puis une quittance, et avorte le cycle."""
        self.state = State.EMERGENCY
        self._emergency_latched = False  # consommé
        self._stop_latched = False       # un A-U rend le stop mémorisé caduc
        logger.warning("ARRÊT D'URGENCE détecté -- coupure des sorties ADAM")
        self._lights(rouge=True)
        self._cut_all_adam_outputs()

        # Attendre le relâchement de l'A-U (rouge tant qu'il est enfoncé)
        while self._btn("arret_urgence"):
            time.sleep(self.POLL_S)
        logger.info("Arrêt d'urgence relâché -- en attente de quittance")

        # Après relâchement : orange, en attente d'une quittance pour
        # revenir en attente de start (on ne reprend PAS le cycle avorté --
        # l'état de la station après un A-U est imprévisible).
        self._lights(orange=True)
        while not self._btn("quittance"):
            if self._btn("arret_urgence"):
                # L'A-U a été réenfoncé pendant l'attente -- on recommence
                return self._handle_emergency()
            time.sleep(self.POLL_S)

        self._lights()
        raise CycleAborted("Arrêt d'urgence -- cycle abandonné, retour en attente de start.")

    def _checkpoint(self, label: str = ""):
        """À appeler ENTRE deux étapes du cycle : gère l'arrêt d'urgence
        (avorte) et le bouton stop (pause + reprise sur quittance).

        C'est ce mécanisme qui réalise le comportement 'stop = le robot
        finit sa tâche puis s'arrête' : le stop n'interrompt jamais un
        mouvement en cours -- l'appui est MÉMORISÉ par le thread de
        surveillance et pris en compte au prochain checkpoint."""
        if self._emergency_requested():
            self._handle_emergency()  # lève CycleAborted

        if self._stop_requested():
            self._stop_latched = False  # consommé
            self.state = State.PAUSED
            logger.info(f"Stop demandé -- pause après l'étape '{label}'. "
                        f"Quittance pour reprendre.")
            self._lights(orange=True)
            while not self._btn("quittance"):
                if self._emergency_requested():
                    self._handle_emergency()
                time.sleep(self.POLL_S)
            logger.info("Quittance reçue -- reprise du cycle.")
            self._stop_latched = False  # ignore un stop encore maintenu
            self.state = State.RUNNING
            self._lights(verte=True)

    def _wait_quittance(self, message: str = ""):
        """Attente bloquante d'un appui sur QUITTANCE (utilisée par la
        prise assistée : l'opérateur met l'arc dans la pince puis
        quittance). L'A-U reste géré pendant l'attente. La lumière verte
        reste allumée : ce n'est pas une pause, c'est une étape du cycle."""
        if message:
            logger.info(f"EN ATTENTE DE QUITTANCE : {message}")
        while not self._btn("quittance"):
            if self._emergency_requested():
                self._handle_emergency()
            time.sleep(self.POLL_S)
        # Attendre le relâchement pour ne pas déclencher deux fois
        while self._btn("quittance"):
            time.sleep(self.POLL_S)
        logger.info("Quittance reçue.")

    def _enter_error(self, message: str):
        """Erreur du cycle (ex: arc perdu 3 fois, matériel qui ne répond
        plus) : position de sécurité (bloc 3), orange, attente de
        quittance, puis abandon du cycle."""
        self.state = State.ERROR
        logger.error(f"ERREUR CYCLE : {message}")
        # Robot en position de sécurité (si disponible) -- safe_plateau est
        # LA position sûre de référence au-dessus du plateau.
        if self.robot is not None and self.tp is not None:
            try:
                self.robot.move_to_joints(self.tp.position("safe_plateau"))
            except Exception as e:
                logger.error(f"Impossible d'atteindre la position de sécurité : {e}")
        self._lights(orange=True)
        while not self._btn("quittance"):
            if self._emergency_requested():
                self._handle_emergency()
            time.sleep(self.POLL_S)
        self._lights()
        raise CycleAborted(f"Erreur : {message}")

    # ================================================================
    # Vérifications de démarrage
    # ================================================================

    def _start_checks(self) -> bool:
        """Vérifie que les conditions pour lancer un cycle sont réunies :
        un carton, (des sachets), (un plateau avec des arcs). Retourne
        False si quelque chose manque -- le robot ne bouge alors pas."""
        ok = True

        # Carton présent (capteur fin de course ADAM).
        # Polarité supposée normale (1 = carton présent), à confirmer au
        # premier essai avec un vrai carton -- si c'est inversé, ajouter
        # "boite_carton" à ACTIVE_LOW_INPUTS dans logic/io_utils.py.
        # CHECK_CARTON=False pour tester sans carton (mise au point).
        if self.CHECK_CARTON:
            if not is_active(self.adam, "boite_carton"):
                logger.error("Vérification démarrage : PAS DE CARTON détecté "
                             "(boite_carton) -- c'est CE check qui refuse le "
                             "cycle. Mets un carton, ou CHECK_CARTON=False "
                             "pour tester sans.")
                ok = False
        else:
            logger.warning("Vérification démarrage : check carton DÉSACTIVÉ "
                           "(CHECK_CARTON=False).")

        # Sachets présents -- DÉSACTIVÉ pour l'instant : le capteur
        # capacitif bugue quand un sachet est réellement présent
        # (cf. logic/bagger.py). Ajout pour plus tard.
        # if not is_active(self.io, "capteur_sachet"):
        #     logger.error("Vérification démarrage : pas de sachets détectés.")
        #     ok = False

        # Plateau + arcs présents : prise de vue caméra vision_position.
        # "Plateau présent" est approximé par "au moins un arc détecté" --
        # pas de détection dédiée du plateau lui-même pour l'instant.
        if self.cam_vision is not None and self.tp is not None:
            try:
                scan = ScanPhase(self.robot, self.adam, self.cam_vision,
                                 self.cam_ocr, self.tp)
                detections = scan.detect_arcs()
                nb_arcs = sum(1 for d in detections.values() if d.get("found"))
                if nb_arcs == 0:
                    logger.error("Vérification démarrage : aucun arc détecté "
                                 "(plateau absent ou vide ?).")
                    ok = False
                else:
                    logger.info(f"Vérification démarrage : {nb_arcs} arc(s) détecté(s).")
            except ScanError as e:
                logger.error(f"Vérification démarrage : problème caméra -- {e}")
                ok = False
        else:
            logger.warning("Vérification démarrage : caméra vision absente "
                           "(mode dégradé) -- check plateau/arcs sauté.")

        return ok

    # ================================================================
    # Phases du cycle -- STUBS au bloc 1, remplis aux blocs 2 et 3
    # ================================================================

    def _phase_scan(self):
        """Phase 1 : identifier le numéro de chaque arc du plateau
        (logic/scan_phase.py). En mode dégradé (matériel manquant),
        tourne en stub qui logue les étapes."""
        if not self._hardware_complete():
            logger.warning("--- PHASE 1 : SCAN (STUB -- matériel incomplet) ---")
            for etape in ["prise de vue du plateau", "détection des arcs",
                          "boucle prise -> OCR -> re-pose / Arc Out"]:
                self._checkpoint(etape)
                logger.info(f"[stub scan] {etape}")
                self._sleep_responsive(1.0)
            return

        scan = ScanPhase(self.robot, self.adam, self.cam_vision, self.cam_ocr,
                         self.tp, checkpoint=self._checkpoint,
                         wait_quittance=self._wait_quittance)
        try:
            self.tray_state, self.scan_errors = scan.run()
        except ScanError as e:
            # Erreur bloquante de la phase scan (caméra morte, Arc Out
            # plein, mouvement refusé...) : position de sécurité + orange
            # + attente quittance, puis abandon du cycle.
            self._enter_error(str(e))

    def _phase_bagging(self):
        """Phase 2 : mise en sachet des arcs dans l'ordre des cases 0->31,
        et dépose des sachets dans le carton.
        STUB bloc 1 -- logue les étapes prévues, sans bouger le robot."""
        logger.info("--- PHASE 2 : ENSACHAGE (stub bloc 1) ---")
        etapes = [
            "prise de l'arc suivant (ordre cases 0->31)",
            "cycle bagger : ouverture du sachet",
            "dépose de l'arc dans le sachet + fermeture",
            "dépose du sachet dans le carton",
        ]
        for etape in etapes:
            self._checkpoint(etape)
            logger.info(f"[stub ensachage] {etape}")
            self._sleep_responsive(1.0)

    # ================================================================
    # Cycle complet + boucle principale
    # ================================================================

    def _run_cycle(self):
        logger.info("================ DÉMARRAGE DU CYCLE ================")
        # Purge des appuis mémorisés AVANT le cycle (un stop appuyé hier
        # soir ne doit pas mettre le cycle en pause à la première étape)
        self._stop_latched = False

        if not self._start_checks():
            # Conditions pas réunies : le robot ne bouge pas. Signal
            # distinctif : 3 clignotements orange (différent du orange
            # fixe = pause/erreur qui attend une quittance).
            logger.error("Conditions de démarrage non réunies -- cycle refusé.")
            self._blink_orange_refused()
            self._lights()
            return

        self.state = State.RUNNING
        self._lights(verte=True)

        self._phase_scan()
        self._phase_bagging()

        self.state = State.IDLE
        self._lights()
        logger.info("================ CYCLE TERMINÉ ================")

    def run(self):
        """Boucle principale -- bloquante, à lancer depuis main.py.
        Ctrl+C pour quitter proprement (géré dans main.py)."""
        self.state = State.IDLE
        self._lights()
        self._start_watcher()  # surveillance continue stop/A-U
        logger.info("Séquenceur prêt -- en attente du bouton start.")

        while True:
            try:
                if self._emergency_requested():
                    self._handle_emergency()
                if self._btn("start"):
                    # Anti-rebond : attendre le RELÂCHEMENT du bouton avant
                    # de lancer -- sinon un doigt qui reste appuyé relance
                    # le cycle (ou le refus) en boucle.
                    while self._btn("start"):
                        if self._btn("arret_urgence"):
                            self._handle_emergency()
                        time.sleep(self.POLL_S)
                    self._run_cycle()
                    logger.info("En attente du bouton start.")
            except CycleAborted as e:
                logger.warning(f"Cycle abandonné : {e}")
                self.state = State.IDLE
                self._lights()
            time.sleep(self.POLL_S)

    def shutdown(self):
        """Nettoyage à la sortie du programme : tout éteindre et couper."""
        logger.info("Arrêt du séquenceur -- coupure des sorties.")
        self._stop_watcher()
        self._cut_all_adam_outputs()
        self._lights()
