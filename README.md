# OrthoPack

Station robotisée de tri et d'ensachage d'arcs orthodontiques -- travail
de bachelor de Simon Kilchoer (2026).

Un robot UFactory Lite 6 identifie chaque arc d'un plateau de 32 cases
par vision + OCR (caméras Daheng, éclairage UV), puis les met en sachet
individuellement via un ensacheur pneumatique (ADAM-6050) et dépose les
sachets dans un carton.

## Installation

```
pip install -r requirements.txt
```

Prérequis systèmes (non fournis par pip) : Galaxy SDK Daheng (caméras,
fournit `gxipy/`), Tesseract OCR. Voir `requirements.txt` et
`docs/NETWORK_SETUP.md` pour le détail.

## Lancement

```
python main.py
```

Le cycle se pilote depuis le pupitre : **start** lance le cycle,
**stop** met en pause à la fin de l'étape en cours (quittance pour
reprendre), **arrêt d'urgence** coupe tout. Colonne lumineuse : verte =
cycle en cours, orange = pause/erreur (quittance attendue), rouge =
arrêt d'urgence.

## Structure

- `main.py` -- point d'entrée : connecte le matériel, lance le séquenceur
- `config/` -- config.yaml (matériel, E/S, vision, OCR) + positions enseignées
- `hardware/` -- drivers : robot Lite 6, ADAM-6050, E/S CGPIO, caméras Daheng
- `logic/` -- séquenceur (machine à états), phase de scan, prise d'arc,
  ensacheur, vision plateau, pipelines OCR, calibrations
- `tests/` -- scripts manuels de test matériel, calibration et mise au point
s
