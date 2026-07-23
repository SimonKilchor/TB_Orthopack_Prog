# Configuration réseau -- OrthoPack

Ce document explique comment configurer le réseau sur n'importe quel PC
(dev, ou le PC industriel final Neo Z100-Aero) pour que le programme
puisse dialoguer avec l'ADAM-6050 et le robot Lite 6.

## Topologie

Deux appareils, sur deux sous-réseaux différents, interconnectés
physiquement par le même switch Moxa EDS-205 (non managé -- il ne fait
que relier les câbles, aucune configuration IP nécessaire dessus) :

| Appareil        | IP            | Masque        | Sous-réseau |
|-----------------|---------------|---------------|-------------|
| ADAM-6050       | 10.0.0.1      | 255.0.0.0     | 10.x.x.x    |
| Robot Lite 6    | 192.168.1.151 | 255.255.255.0 | 192.168.1.x |

Le PC de contrôle doit donc avoir **deux adresses IP sur la même carte
réseau physique** (celle branchée sur le Moxa) pour pouvoir joindre les
deux appareils.

## Configuration à faire sur chaque nouveau PC (dev ou Neo Z100-Aero)

1. Ouvrir `ncpa.cpl` (Win+R) -- ne PAS utiliser le nouveau panneau
   "Paramètres Windows", qui ne gère pas bien le multi-IP et écrase la
   première IP au lieu d'en ajouter une deuxième.
2. Clic droit sur la carte réseau branchée au Moxa > Propriétés >
   Protocole Internet version 4 (TCP/IPv4) > Propriétés.
3. Renseigner l'IP principale (pour le robot) :
   - IP : `192.168.1.12` (ou une autre IP libre du même sous-réseau)
   - Masque : `255.255.255.0`
   - Passerelle : `192.168.1.1`
4. Cliquer sur **Avancé...** > onglet **Adresses IP** > **Ajouter** :
   - IP : `10.0.0.2` (ou une autre IP libre du même sous-réseau)
   - Masque : `255.0.0.0`
5. OK partout, puis vérifier avec `ipconfig /all` : la carte doit
   afficher les deux adresses IPv4.

## Vérification

```powershell
ping 192.168.1.151   # robot
ping 10.0.0.1         # ADAM-6050
```

Les deux doivent répondre.

## Erreurs rencontrées et solutions (journal de debug)

- **Timeout sur les deux appareils au départ** : carte réseau n'avait
  qu'une seule IP, pas de passerelle configurée. Solution : voir
  procédure ci-dessus.
- **`connect socket failed` vers le robot** : peut aussi être causé par
  UFactory Studio déjà connecté ailleurs (une seule connexion active
  autorisée à la fois sur le contrôleur).
- **`TypeError: ... unexpected keyword argument 'slave'`** : version
  récente de `pymodbus` (3.x) a renommé le paramètre `slave` en
  `device_id`. Voir `hardware/adam6050.py`.
- **Adresses Modbus des DO de l'ADAM-6050** : les coils DO commencent à
  l'adresse 16 (DO0 = adresse 16, DO1 = 17, etc.), pas 0. Les DI
  (discrete inputs) commencent bien à 0.
- **Adresses des entrées CGPIO du Lite 6** : le SDK xArm indexe les
  entrées CGPIO de 0 à 7, indépendamment des sorties. La notation
  "CD10" à "CD17" du tableau de câblage est juste un nom de pin
  (continuant après les sorties CD0-CD7), pas l'index réel attendu par
  `get_cgpio_digital()`. CD10 -> index 0, CD11 -> index 1, etc.
- **Toutes les entrées CGPIO lisent `1` en permanence** : le GND de
  l'alimentation externe des capteurs doit être relié au GND/COM du
  contrôleur du Lite 6, sinon les entrées flottent et ne reflètent pas
  l'état réel des capteurs.
