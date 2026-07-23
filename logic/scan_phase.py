"""
Phase 1 du cycle officiel : SCAN du plateau -- identifier le numéro de
chaque arc présent (1 à 32) et construire la table case <-> numéro.

Pour chaque arc détecté par la caméra vision_position :
  1. prise avec la pince inclinée (logic/angled_pick.py), guidée par la
     position caméra convertie en coordonnées robot (pixel_to_robot)
  2. VÉRIFICATION de la prise : le robot se décale (position
     prise_vue_direction_ocr, hors du champ), re-photo du plateau --
     si l'arc est TOUJOURS dans sa case, la prise a échoué : nouvel
     essai, 3 tentatives max, sinon la case passe en "error" et on
     continue avec l'arc suivant (l'erreur bloquera l'ensachage plus
     tard, cf. sequencer).
  3. trajet vers la station OCR (positions enseignées, cf.
     config/taught_positions.json, route "aller_ocr")
  4. lecture du numéro (logic/arc_number_reader.read_arc_number_auto --
     segmentation auto + corrélation, le meilleur pipeline trouvé à ce
     jour, cf. son docstring pour les performances mesurées)
  5. numéro lu     -> retour au plateau, re-pose de l'arc à SA case
                      (séquence miroir), case = "scanned"
     numéro illisible -> dépose dans le plateau Arc Out (6 cases,
                      remplies 0 -> 5), case = "hs"

L'état complet (TrayState) est sauvegardé sur disque après chaque arc --
si le programme est interrompu en plein scan, on garde une trace de ce
qui a déjà été identifié.

ORDRE DES TRAJETS À VALIDER SUR MACHINE : les enchaînements de positions
enseignées (aller/retour OCR, dépose Arc Out) viennent du tableau Excel
de Simon -- les retours sont les allers inversés, à confirmer qu'aucun
raccourci ne frôle un obstacle.
"""

import logging
from pathlib import Path

from config.loader import load_config
from logic.angled_pick import (pick_arc_angled, place_arc_angled,
                                open_pince, close_pince, AngledPickError)
from logic.arc_number_reader import read_arc_number_auto, get_reference_database
from logic.camera_calibration import undistort_image
from logic.pixel_to_robot import pixel_to_robot
from logic.tray_state import TrayState, TraySlot
from logic.tray_vision import scan_full_tray

logger = logging.getLogger(__name__)

# État du plateau sauvegardé ici après chaque arc scanné -- fichier de
# DONNÉES de cycle, pas de configuration (cf. docstring logic/tray_state.py)
TRAY_STATE_PATH = Path(__file__).resolve().parent.parent / "data" / "tray_state.json"


class ScanError(Exception):
    """Levée quand la phase scan ne peut pas continuer du tout
    (caméra morte, plateau Arc Out plein, mouvement impossible...)."""


class ScanPhase:
    MAX_PICK_ATTEMPTS = 3  # tentatives de prise avant de déclarer la case en erreur

    # MODE TEST : liste de case_id à traiter EXCLUSIVEMENT (ex: [21] pour
    # ne tester qu'une case). ATTENTION : c'est la numérotation CAMÉRA
    # (plateau vu tourné à 180°, cf. config.yaml/tray_vision), pas la
    # numérotation physique. None = toutes les cases détectées.
    TEST_ONLY_CASES = None

    # Prise à 45° (logic/angled_pick.py) DÉSACTIVÉE pour l'instant
    # (18/07, décision Simon) : à la place, prise ASSISTÉE -- le robot
    # descend à HOVER_MM au-dessus du point caméra, ouvre la pince,
    # l'OPÉRATEUR met l'arc dans la pince, appuie sur QUITTANCE, la
    # pince se ferme et le cycle continue normalement.
    # Remettre à True quand la séquence à 45° sera au point.
    USE_ANGLED_PICK = False
    HOVER_MM = 10.0        # hauteur d'arrêt au-dessus du point caméra (mm)
    APPROACH_SPEED = 10.0  # vitesse de la descente finale (mm/s)
    APPROACH_ACC = 30.0

    def __init__(self, robot, adam, cam_vision, cam_ocr, tp,
                 checkpoint=None, wait_quittance=None, cfg: dict = None):
        """
        robot      : RobotLite6 connecté
        adam       : Adam6050 connecté (pince Rochu)
        cam_vision : DahengCamera vision_position connectée
        cam_ocr    : DahengCamera ocr connectée (exposition/gain déjà réglés)
        tp         : TaughtPositions (positions enseignées + angled_pick)
        checkpoint : callable(label) appelé entre les étapes -- branché sur
                     Sequencer._checkpoint pour gérer stop/quittance/A-U.
        wait_quittance : callable(message) qui bloque jusqu'à un appui sur
                     le bouton quittance (Sequencer._wait_quittance) --
                     utilisé par la prise assistée. Fallback clavier si absent
                     (test du module sans le pupitre).
        """
        self.robot = robot
        self.adam = adam
        self.cam_vision = cam_vision
        self.cam_ocr = cam_ocr
        self.tp = tp
        self.checkpoint = checkpoint if checkpoint is not None else (lambda label="": None)
        self.wait_quittance = wait_quittance if wait_quittance is not None else (
            lambda message="": input(f"{message} -- Entrée pour continuer..."))
        self.cfg = cfg if cfg is not None else load_config()
        self.ocr_roi = self._load_ocr_roi()

    # ================================================================
    # Briques vision
    # ================================================================

    @staticmethod
    def _load_ocr_roi():
        """Charge la ROI OCR cliquée (config/ocr_roi.json) si elle existe --
        sinon lecture sur l'image entière (moins fiable)."""
        import json
        roi_path = Path(__file__).resolve().parent.parent / "config" / "ocr_roi.json"
        if roi_path.exists():
            with open(roi_path, "r", encoding="utf-8") as f:
                return json.load(f)
        logger.warning("config/ocr_roi.json absent -- OCR sur l'image entière.")
        return None

    def capture_tray(self):
        """Photo du plateau (vision_position) + correction de distorsion."""
        image = self.cam_vision.capture_image()
        if image is None:
            raise ScanError("Échec de capture de la caméra vision_position.")
        return undistort_image(image)

    def detect_arcs(self, image=None) -> dict:
        """Détection des arcs dans les 32 cases -- {case_id: detection}."""
        if image is None:
            image = self.capture_tray()
        return scan_full_tray(image, self.cfg["tray_vision"])

    def cell_still_occupied(self, case_id: int) -> bool:
        """Re-photo du plateau : l'arc est-il toujours dans sa case ?
        (utilisé pour vérifier qu'une prise a réussi)."""
        detections = self.detect_arcs()
        return detections.get(case_id, {}).get("found", False)

    # ================================================================
    # Briques mouvement
    # ================================================================

    def _goto(self, position_name: str):
        """Mouvement articulaire vers une position enseignée nommée."""
        ok = self.robot.move_to_joints(self.tp.position(position_name))
        if not ok:
            raise ScanError(f"Échec du mouvement vers '{position_name}'.")

    def _goto_ocr_from_verify(self):
        """Trajet position de vérification -> station OCR.
        (Le robot est à prise_vue_direction_ocr après la vérif de prise.)"""
        for name in ("sorti_plateau_ocr", "safe_ocr_v2", "descente_ocr_v2", "devant_ocr_v2"):
            self._goto(name)

    def _return_to_tray_from_ocr(self):
        """Trajet station OCR -> au-dessus du plateau (aller inversé)."""
        for name in ("descente_ocr_v2", "safe_ocr_v2", "sorti_plateau_ocr", "safe_plateau"):
            self._goto(name)

    def _deposit_arc_out(self, hs_index: int):
        """Dépose l'arc tenu par la pince dans la case Arc Out n° hs_index
        (route 'Si arc pas bon' du tableau de Simon)."""
        if hs_index >= self.tp.nb_arc_out_slots:
            raise ScanError(f"Plateau Arc Out plein ({self.tp.nb_arc_out_slots} cases) "
                            f"-- trop d'arcs illisibles.")
        for name in self.tp.route("arc_hs_depuis_ocr"):
            self._goto(name)
        ok = self.robot.move_to_joints(self.tp.arc_out_slot(hs_index))
        if not ok:
            raise ScanError(f"Échec du mouvement vers la case Arc Out {hs_index}.")
        open_pince(self.adam)   # l'arc tombe dans la case
        close_pince(self.adam)
        # Retour vers le plateau par le même chemin (inversé)
        self._goto("safe_arc_out")
        self._goto("point_1")
        self._goto("safe_plateau")

    # ================================================================
    # Prise assistée (l'opérateur met l'arc dans la pince)
    # ================================================================

    def _pick_manual(self, case_id: int, arc_x: float, arc_y: float, arc_z: float):
        """Prise ASSISTÉE : descente à HOVER_MM au-dessus du point trouvé
        par la caméra, pince ouverte, l'opérateur insère l'arc, appuie sur
        QUITTANCE, la pince se ferme et le robot remonte.
        (Remplace temporairement la prise à 45° -- cf. USE_ANGLED_PICK.)"""
        current = self.robot.get_position()
        if current is None:
            raise ScanError("Impossible de lire la position courante du robot.")
        _, _, z_transit, roll, pitch, yaw = current

        # Transit horizontal à la hauteur courante (sûre), puis descente
        # lente jusqu'à +HOVER_MM au-dessus de la hauteur de préhension
        # calculée par la calibration (même schéma que logic/pick_sequence.py)
        if not self.robot.move_to(arc_x, arc_y, z_transit, roll, pitch, yaw, wait=True):
            raise ScanError(f"Échec du transit au-dessus de la case {case_id}.")
        z_hover = arc_z + self.HOVER_MM
        if not self.robot.move_to(arc_x, arc_y, z_hover, roll, pitch, yaw, wait=True,
                                  speed=self.APPROACH_SPEED, acc=self.APPROACH_ACC):
            raise ScanError(f"Échec de la descente au-dessus de la case {case_id}.")

        open_pince(self.adam)
        self.wait_quittance(f"Robot en position au-dessus de la case {case_id} "
                            f"(+{self.HOVER_MM:.0f}mm) -- mets l'arc dans la pince "
                            f"puis appuie sur QUITTANCE.")
        close_pince(self.adam)

        # Remontée à la hauteur de transit
        if not self.robot.move_to(arc_x, arc_y, z_transit, roll, pitch, yaw, wait=True,
                                  speed=self.APPROACH_SPEED, acc=self.APPROACH_ACC):
            raise ScanError(f"Échec de la remontée depuis la case {case_id}.")

    def _place_manual(self, case_id: int, arc_x: float, arc_y: float, arc_z: float):
        """Re-pose ASSISTÉE (miroir de _pick_manual) : descente à +HOVER_MM
        au-dessus de la case d'origine, ouverture de la pince (l'arc tombe
        de ~10mm dans sa case), remontée."""
        current = self.robot.get_position()
        if current is None:
            raise ScanError("Impossible de lire la position courante du robot.")
        _, _, z_transit, roll, pitch, yaw = current

        if not self.robot.move_to(arc_x, arc_y, z_transit, roll, pitch, yaw, wait=True):
            raise ScanError(f"Échec du transit au-dessus de la case {case_id}.")
        z_hover = arc_z + self.HOVER_MM
        if not self.robot.move_to(arc_x, arc_y, z_hover, roll, pitch, yaw, wait=True,
                                  speed=self.APPROACH_SPEED, acc=self.APPROACH_ACC):
            raise ScanError(f"Échec de la descente au-dessus de la case {case_id}.")

        open_pince(self.adam)   # l'arc retombe dans sa case
        close_pince(self.adam)

        if not self.robot.move_to(arc_x, arc_y, z_transit, roll, pitch, yaw, wait=True,
                                  speed=self.APPROACH_SPEED, acc=self.APPROACH_ACC):
            raise ScanError(f"Échec de la remontée depuis la case {case_id}.")

    # ================================================================
    # Prise avec vérification (3 tentatives)
    # ================================================================

    def _pick_with_verify(self, case_id: int, arc_x: float, arc_y: float,
                          arc_z: float) -> bool:
        """Prend l'arc de la case case_id et VÉRIFIE par re-photo que la
        case est bien vide. Retourne True si la prise est confirmée,
        False après MAX_PICK_ATTEMPTS échecs."""
        for attempt in range(1, self.MAX_PICK_ATTEMPTS + 1):
            self.checkpoint(f"prise case {case_id} (tentative {attempt})")
            self._goto("safe_plateau")
            try:
                if self.USE_ANGLED_PICK:
                    pick_arc_angled(self.robot, self.adam, self.tp, arc_x, arc_y)
                else:
                    self._pick_manual(case_id, arc_x, arc_y, arc_z)
            except AngledPickError as e:
                raise ScanError(str(e))  # échec MOUVEMENT = problème grave, pas un raté de prise

            # Se décaler hors du champ caméra et re-photographier
            self._goto("safe_plateau")
            self._goto("prise_vue_direction_ocr")
            if not self.cell_still_occupied(case_id):
                logger.info(f"Case {case_id} : prise confirmée (case vide sur la re-photo).")
                return True

            logger.warning(f"Case {case_id} : l'arc est toujours sur le plateau "
                           f"(tentative {attempt}/{self.MAX_PICK_ATTEMPTS}).")
            # Relâcher ce que la pince croit tenir avant de retenter
            open_pince(self.adam)
            close_pince(self.adam)

        logger.error(f"Case {case_id} : prise échouée {self.MAX_PICK_ATTEMPTS} fois -- "
                     f"case marquée en erreur, on continue avec l'arc suivant.")
        return False

    # ================================================================
    # Lecture OCR
    # ================================================================

    def _read_number(self) -> dict:
        """Photo caméra OCR + lecture automatique du numéro."""
        image = self.cam_ocr.capture_image()
        if image is None:
            raise ScanError("Échec de capture de la caméra OCR.")
        result = read_arc_number_auto(image, roi=self.ocr_roi)
        logger.info(f"OCR : texte='{result['text']}' valeur={result['value']} "
                    f"confiance={result['confidence']:.0f}% valide={result['valid']}")
        return result

    # ================================================================
    # Boucle principale de la phase
    # ================================================================

    def run(self) -> tuple[TrayState, list[int]]:
        """Exécute la phase scan complète. Retourne (état du plateau,
        liste des case_id en erreur de prise)."""
        logger.info("=== PHASE 1 : SCAN DU PLATEAU ===")

        # Précharge la base de référence OCR (coûteux, une fois par process)
        get_reference_database()

        # Photo initiale + détection
        self.checkpoint("prise de vue initiale du plateau")
        detections = self.detect_arcs()
        found = {cid: det for cid, det in detections.items() if det.get("found")}
        logger.info(f"{len(found)} arc(s) détecté(s) sur le plateau : {sorted(found)}")

        # Mode test : ne traiter que les cases listées dans TEST_ONLY_CASES
        if self.TEST_ONLY_CASES is not None:
            found = {cid: det for cid, det in found.items()
                     if cid in self.TEST_ONLY_CASES}
            logger.warning(f"MODE TEST ACTIF : seules les cases "
                           f"{self.TEST_ONLY_CASES} seront traitées "
                           f"-> {sorted(found)} (TEST_ONLY_CASES=None pour tout traiter).")

        if not found:
            raise ScanError("Aucun arc détecté sur le plateau"
                            + (" (dans les cases du mode test)" if self.TEST_ONLY_CASES else "")
                            + ".")

        # État du plateau (sauvegardé après chaque arc)
        slots = []
        for cid, det in sorted(found.items()):
            slots.append(TraySlot(slot_id=cid, joint_position=None,
                                  center_px=list(det["center"]), status="present"))
        state = TrayState(slots)

        hs_index = 0      # prochaine case Arc Out libre
        error_cases = []  # cases dont la prise a échoué 3x

        for cid in sorted(found):
            slot = state.get_slot(cid)
            cx, cy = slot.center_px

            # Conversion pixels -> coordonnées robot. Le z sert à la prise
            # assistée (hauteur de préhension estimée par la calibration) ;
            # la prise à 45° l'ignore (hauteurs enseignées).
            arc_x, arc_y, arc_z = pixel_to_robot(cx, cy, case_id=cid)

            # --- Prise (avec vérification, 3 tentatives) ---
            if not self._pick_with_verify(cid, arc_x, arc_y, arc_z):
                slot.status = "error"
                error_cases.append(cid)
                state.save(TRAY_STATE_PATH)
                continue

            # --- Trajet vers l'OCR + lecture ---
            self.checkpoint(f"lecture OCR case {cid}")
            self._goto_ocr_from_verify()
            result = self._read_number()

            if result["valid"]:
                # --- Numéro lu : re-pose de l'arc à sa case d'origine ---
                self.checkpoint(f"re-pose case {cid} (arc n°{result['value']})")
                self._return_to_tray_from_ocr()
                if self.USE_ANGLED_PICK:
                    place_arc_angled(self.robot, self.adam, self.tp, arc_x, arc_y)
                else:
                    self._place_manual(cid, arc_x, arc_y, arc_z)
                self._goto("safe_plateau")
                slot.arc_number = str(result["value"])
                slot.status = "scanned"
                logger.info(f"Case {cid} <-> arc n°{result['value']}")
            else:
                # --- Numéro illisible : dépose dans le plateau Arc Out ---
                self.checkpoint(f"dépose Arc Out case {cid}")
                self._deposit_arc_out(hs_index)
                slot.status = "hs"
                slot.hs_slot = hs_index
                logger.warning(f"Case {cid} : numéro illisible -> Arc Out case {hs_index}")
                hs_index += 1

            state.save(TRAY_STATE_PATH)

        scanned = sum(1 for s in state.slots.values() if s.status == "scanned")
        hs = sum(1 for s in state.slots.values() if s.status == "hs")
        logger.info(f"=== SCAN TERMINÉ : {scanned} identifié(s), {hs} en Arc Out, "
                    f"{len(error_cases)} erreur(s) de prise ===")
        return state, error_cases
