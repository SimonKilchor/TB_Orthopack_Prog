"""
Test manuel de câblage -- ADAM-6050.

Objectif : vérifier que chaque sortie (DO) active bien le bon
actionneur physique, et que chaque entrée (DI) reflète bien
l'état attendu (boutons, sélecteurs, capteurs).

Utilisation :
    python -m tests.test_adam_io
"""

import logging
import time
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config.loader import load_config
from hardware.adam6050 import Adam6050

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def test_outputs(adam: Adam6050):
    print("\n=== TEST DES SORTIES (DO) ===")
    for name in adam.do_map:
        input(f"\n>> Appuie sur Entrée pour activer '{name}' pendant 1s...")
        adam.pulse_output(name, duration_s=1.0)
        print(f"   '{name}' activé puis désactivé. As-tu vu/entendu le bon actionneur bouger ? (vérifie visuellement)")


def test_inputs(adam: Adam6050):
    print("\n=== TEST DES ENTRÉES (DI) ===")
    print("Actionne chaque bouton / capteur physiquement, l'état s'affiche en direct.")
    print("Ctrl+C pour arrêter.\n")
    try:
        while True:
            states = adam.read_all_inputs()
            line = " | ".join(f"{name}={int(state)}" for name, state in states.items())
            print(f"\r{line}", end="", flush=True)
            time.sleep(0.3)
    except KeyboardInterrupt:
        print("\nArrêt du monitoring des entrées.")


def main():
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
    choice = input("Tester les SORTIES (o) ou les ENTRÉES (e) ? [o/e] : ").strip().lower()

    if choice == "o":
        test_outputs(adam)
    elif choice == "e":
        test_inputs(adam)
    else:
        print("Choix non reconnu.")

    adam.close()


if __name__ == "__main__":
    main()
