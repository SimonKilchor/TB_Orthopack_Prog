"""
Jog manuel des sorties pneumatiques -- ADAM-6050 (prototype bagger).

Le bagger est encore un prototype : les fins de course (verin_rotatif_bas/
haut, verin_lineaire_bas/haut) ne sont pas encore fiables/montées, donc ce
script ignore complètement Lite6IO et logic/bagger.py pour l'instant. Il
sert juste à basculer chaque sortie ADAM individuellement au clavier, sans
appuyer sur Entrée, pour faire les réglages mécaniques à la main.

Touches (bascule ON/OFF à chaque appui, état affiché à l'écran) :
  r : verin_rotatif
  l : verin_lineaire
  1 : ventouse_1
  2 : ventouse_2
  q : tout couper et quitter

Utilisation :
    python -m tests.test_bagger
"""

import logging
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config.loader import load_config
from hardware.adam6050 import Adam6050

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

try:
    import msvcrt  # Windows uniquement -- lecture clavier sans Entrée
except ImportError:
    msvcrt = None

# Touche -> nom de sortie (cf. config.yaml, adam_digital_outputs)
KEY_MAP = {
    "r": "verin_rotatif",
    "l": "verin_lineaire",
    "1": "ventouse_1",
    "2": "ventouse_2",
}


def print_state(state: dict):
    line = " | ".join(f"{name}={'ON' if v else 'off'}" for name, v in state.items())
    print(f"\r{line}   ", end="", flush=True)


def main():
    if msvcrt is None:
        print("Ce script utilise msvcrt (lecture clavier sans Entrée), disponible "
              "seulement sur Windows. Dis-moi si tu es sur un autre OS pour l'adapter.")
        return

    cfg = load_config()
    adam = Adam6050(
        ip=cfg["network"]["adam6050"]["ip"],
        port=cfg["network"]["adam6050"]["port"],
        unit_id=cfg["network"]["adam6050"]["unit_id"],
        do_map=cfg["adam_digital_outputs"],
        di_map=cfg["adam_digital_inputs"],
    )

    if not adam.connect():
        print("Impossible de se connecter à l'ADAM-6050. Vérifie l'IP dans config.yaml et le câblage réseau.")
        return

    print("Connexion OK.")
    print("Touches : [r] verin_rotatif  [l] verin_lineaire  [1] ventouse_1  [2] ventouse_2  [q] quitter\n")

    state = {name: False for name in KEY_MAP.values()}
    print_state(state)

    try:
        while True:
            key = msvcrt.getch().decode(errors="ignore").lower()
            if key == "q":
                break
            name = KEY_MAP.get(key)
            if name is None:
                continue
            state[name] = not state[name]
            adam.set_output(name, state[name])
            print_state(state)
    except KeyboardInterrupt:
        pass
    finally:
        print("\nCoupure de toutes les sorties...")
        for name in KEY_MAP.values():
            adam.set_output(name, False)
        adam.close()


if __name__ == "__main__":
    main()
