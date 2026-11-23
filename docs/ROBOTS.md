# Robot physique (AgileX LIMO)

Le contrôleur lit l'odométrie du robot (`/odom`, ou `/wheel/odom` si c'est le seul topic
publié) et pilote `/cmd_vel`. Le quai d'amarrage $(0, 0, 0^\circ)$ est **l'endroit où se
trouve le robot au démarrage du driver**.

## Les deux robots du CERV

| | **LIMO COBOT** (avec bras) | **LIMO** (standard) |
|---|---|---|
| Système | Ubuntu 20.04, Python 3.8 | Ubuntu 22.04, Python 3.10 |
| ROS 2 | Foxy | Humble |
| Workspace du driver | `~/limo_ros2_ws` | `~/agilex_ws` |
| À l'ouverture d'un terminal | le robot demande `ros: noetic(1) foxy(2) ?` : taper **`2`** | rien à faire |
| Où lancer les commandes | **sur le robot** (écran et clavier, ou SSH) : sa découverte ROS 2 est limitée à la machine locale (`ROS_LOCALHOST_ONLY=1`) | sur le robot ou depuis un PC du même réseau |

Sur le LIMO COBOT, `~/agilex_ws` existe aussi mais c'est un workspace **ROS 1** : ne pas l'utiliser.

## 1. Préparer le robot (une seule fois)

Copier le dépôt dans le dossier personnel du robot, avec `git clone` si le robot a internet,
sinon avec une clé USB :

```bash
git clone https://github.com/jupivato/limo-offline-learning.git ~/limo-offline-learning
```

PyTorch est déjà installé sur les deux robots. Vérifier simplement les dépendances, **sans
lancer `pip install -r requirements.txt`**, qui pourrait remplacer les versions du système :

```bash
python3 -c "import torch, matplotlib; print('torch', torch.__version__, '| OK')"
```

Si seul `matplotlib` manque, l'essai fonctionne quand même (le graphique final n'est pas tracé).

## 2. Lancer un amarrage (3 terminaux sur le robot)

Poser le robot (roues standard, mode différentiel) **exactement sur le quai** (cap aligné
à 0°) : l'odométrie est mise à zéro au démarrage du driver.

### Terminal 1 : driver

**LIMO COBOT** (répondre `2` à la question `ros: noetic(1) foxy(2) ?`) :

```bash
source /opt/ros/foxy/setup.bash
source ~/limo_ros2_ws/install/setup.bash
ros2 launch limo_base limo_base.launch.py
```

**LIMO** :

```bash
source /opt/ros/humble/setup.bash
source ~/agilex_ws/install/setup.bash
ros2 launch limo_base limo_base.launch.py
```

Le port série (`ttylimo`) est détecté automatiquement. Laisser ce terminal ouvert pendant
toute la séance.

### Terminal 2 : téléopération (pour éloigner le robot du quai)

```bash
source /opt/ros/foxy/setup.bash        # LIMO : /opt/ros/humble/setup.bash
ros2 run teleop_twist_keyboard teleop_twist_keyboard
```

Touches : `i` avancer, `,` reculer, `j` / `l` tourner sur place, `k` arrêt. Une fois le robot
sur sa pose de départ, appuyer sur `k`, puis quitter avec `Ctrl + C` pour libérer `/cmd_vel`.

### Terminal 3 : contrôleur PioneerNN

```bash
source /opt/ros/foxy/setup.bash        # LIMO : /opt/ros/humble/setup.bash
cd ~/limo-offline-learning
python3 src/evaluation/run_autonomous.py --real
```

Le script affiche la pose de départ lue sur l'odométrie et attend `Entrée`. Le réseau ramène
alors le robot au quai, puis vérifie 30 s d'immobilité dans l'enveloppe (8 cm, 15°). La
télémétrie, un graphique et `params.json` sont enregistrés dans
`data/evaluation/test_AAAA_MM_DD_HH_MM_SS/`.

La vitesse vient de `config.json` (`speed_scale` = 0,55, soit 0,275 m/s, la même qu'en
simulation). `--speed-scale 0.4` la réduit ponctuellement.

### En cas de problème

| Symptôme | Cause probable | Solution |
|---|---|---|
| `Package 'limo_base' not found` | workspace non sourcé, ou mauvais workspace | COBOT : `source ~/limo_ros2_ws/install/setup.bash` (pas `~/agilex_ws`) |
| `/opt/ros/humble/setup.bash: No such file` | commande Humble sur le COBOT | utiliser `/opt/ros/foxy/setup.bash` |
| `Waiting for valid odometry stream...` en boucle | driver arrêté, ou script lancé depuis un PC (COBOT) | relancer le terminal 1 ; sur le COBOT, tout lancer sur le robot |

## 3. Récupérer les résultats sans réseau commun

Les métriques ISO 18646-2 **n'ont besoin d'aucun fichier du robot** : les poses atteintes
sont mesurées au sol et notées à la main dans la feuille de mesures, directement sur le PC.
Les fichiers du robot (`data/evaluation/test_*`) ne servent qu'aux trajectoires et à la
vérification.

Sans SSH (PC et robot pas sur le même réseau), le plus simple est une **clé USB** branchée
sur le robot (clavier et écran, ou session locale) :

```bash
lsblk                                   # repérer la clé (ex. /media/agilex/CLE)
cp -r ~/limo-offline-learning/data/evaluation/test_* /media/agilex/CLE/
sync                                    # attendre la fin de l'écriture avant de retirer la clé
```

Alternatives : câble Ethernet direct entre le PC et le robot (puis `scp`), ou connexion du
PC au point d'accès Wi-Fi du robot s'il en a un. Sur le PC, copier les dossiers dans
`data/evaluation/` du dépôt, puis générer les figures avec `report_figures.py --sessions`.

## 4. Outils utiles

- **Pose en direct** : `python3 src/ros2/show_pose.py` affiche $x$, $y$ et le cap en continu.
- **Topic d'odométrie** : en mode `auto`, le premier topic disponible parmi `/odom` puis
  `/wheel/odom` est utilisé. Si le robot publie les deux, fixer `ros2_and_safety.odom_topic`
  dans `config.json` pour que tous les outils lisent la même odométrie.
- **Partir d'une pose connue** : robot replacé à la main sur une pose marquée au sol, puis
  `python3 src/evaluation/run_autonomous.py --real --teleport-to X Y THETA`
  (THETA en radians) recale l'odométrie sur cette pose. C'est la méthode utilisée pour les
  essais ISO.

## 5. Mesurer la précision sur le robot

L'odométrie ne mesure que ce que le robot *croit* : pour les métriques ISO 18646-2, la pose
d'arrivée doit être mesurée au sol :

1. Marquer au sol l'origine (0, 0), un axe X (direction 0°) et un axe Y.
2. Coller deux repères sur le robot : centre de l'avant (F) et centre de l'arrière (T).
3. Marquer au sol la position de F et T pour chaque pose de départ, et repartir **exactement
   de la même pose** à chaque répétition (robot replacé à la main, puis `--teleport-to X Y THETA`).
4. À l'arrivée, mesurer F et T : position = milieu de F et T, cap $\theta = \text{atan2}(y_F - y_T,\ x_F - x_T)$.
5. Noter une ligne par essai (10 répétitions par pose) dans une copie de la feuille
   [`iso_manual_measurements_template.csv`](iso_manual_measurements_template.csv).
6. Calculer $A_p$, $A_o$, $R_p$, $R_o$ par pose :
   ```bash
   python3 calculus/calculate_iso_metrics.py --manual ~/mes_mesures.csv
   ```
