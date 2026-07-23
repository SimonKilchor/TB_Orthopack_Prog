"""
Test manuel de câblage -- Control box UFactory Lite 6 (CGPIO).

Objectif : vérifier la colonne lumineuse (sorties) et les capteurs
(sachet, position vérin linéaire, pression ventouses) en entrée.

Utilisation :
    python -m tests.test_lite6_io
"""

import logging
import time
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config.loader import load_config
from hardware.lite6_io import Lite6IO

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def test_outputs(io: Lite6IO):
    print("\n=== TEST DES SORTIES (colonne lumineuse) ===")
    for name in io.do_map:
        input(f"\n>> Appuie sur Entrée pour allumer '{name}' pendant 2s...")
        io.set_output(name, True)
        time.sleep(2)
        io.set_output(name, False)
        print(f"   '{name}' éteinte. As-tu vu la bonne couleur s'allumer sur la colonne ?")


def test_inputs(io: Lite6IO):
    print("\n=== TEST DES ENTRÉES (capteurs) ===")
    print("Actionne chaque capteur physiquement, l'état s'affiche en direct.")
    print("Ctrl+C pour arrêter.\n")
    try:
        while True:
            states = io.read_all_inputs()
            line = " | ".join(f"{name}={int(state)}" for name, state in states.items())
            print(f"\r{line}", end="", flush=True)
            time.sleep(0.3)
    except KeyboardInterrupt:
        print("\nArrêt du monitoring des entrées.")


def main():
    cfg = load_config()
    io = Lite6IO(
        ip=cfg["network"]["robot_lite6"]["ip"],
        do_map=cfg["lite6_cgpio_outputs"],
        di_map=cfg["lite6_cgpio_inputs"],
    )

    if not io.connect():
        print("Impossible de se connecter au Lite 6. Vérifie l'IP dans config.yaml et le câblage réseau.")
        return

    print("Connexion OK.")
    choice = input("Tester les SORTIES (o) ou les ENTRÉES (e) ? [o/e] : ").strip().lower()

    if choice == "o":
        test_outputs(io)
    elif choice == "e":
        test_inputs(io)
    else:
        print("Choix non reconnu.")

    io.close()


if __name__ == "__main__":
    main()
