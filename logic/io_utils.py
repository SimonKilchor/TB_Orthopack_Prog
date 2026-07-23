"""
Lecture normalisée des entrées digitales -- gère la logique inversée.

Certaines entrées sont câblées en logique INVERSÉE (0 = actif/déclenché,
1 = repos) -- constaté sur les valeurs de repos mesurées par Simon le
16/07/2026 (cf. logic/bagger.py pour le détail des mesures). Ce module
centralise cette connaissance pour que TOUT le programme (séquenceur,
bagger, scripts de test) lise les entrées de la même façon, via
is_active(), au lieu de dupliquer la liste des entrées inversées partout.

Convention : is_active(source, name) retourne True quand l'événement
PHYSIQUE attendu est présent (bouton appuyé, capteur déclenché, fin de
course atteinte), quel que soit le câblage électrique derrière.
"""

# Entrées câblées en logique inversée (0 = actif/déclenché, 1 = repos).
# Modifie cette liste librement au fur et à mesure du câblage réel.
ACTIVE_LOW_INPUTS = {
    # Lite6 CGPIO -- convention constatée sur verin_lineaire_bas/haut,
    # supposée identique pour les autres entrées de la même carte
    "capteur_sachet", "verin_lineaire_bas", "verin_lineaire_haut",
    "pression_1", "pression_2",
    # ADAM -- boutons NO (repos=1, appuyé=0)
    "quittance", "start",
    # NOTE : "stop" et "arret_urgence" sont déjà dans le bon sens
    # (NF sécurité : repos=0, déclenché=1) -- pas dans cette liste.
    # NOTE : polarité de verin_rotatif_bas/haut et boite_carton pas encore
    # confirmée (fins de course pas fixées / carton pas testé) -- supposée
    # normale (1=actif) pour l'instant.
}


def is_active(source, name: str) -> bool:
    """Lit l'entrée 'name' sur 'source' (Adam6050 ou Lite6IO, tout objet
    avec read_input()) et retourne True si l'événement physique attendu
    est présent, en tenant compte de la logique inversée éventuelle."""
    raw = source.read_input(name)
    return (not raw) if name in ACTIVE_LOW_INPUTS else raw
