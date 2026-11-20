# Robot physique (AgileX LIMO)

Le contrôleur lit l'odométrie du robot (`/odom`, ou `/wheel/odom` si c'est le seul topic
publié) et pilote `/cmd_vel`. Le quai d'amarrage $(0, 0, 0^\circ)$ est **l'endroit où se
trouve le robot au démarrage du driver**.

## Les deux robots du CERV

| Robot | Système | ROS 2 | Workspace du driver |
|---|---|---|---|
| LIMO (standard) | Ubuntu 22.04 | Humble | `~/agilex_ws` |
| LIMO COBOT (bras) | Ubuntu 20.04 | Foxy | `~/limo_ros2_ws` (au prompt `ros: noetic(1) foxy(2) ?`, taper `2`) |

Le dépôt doit être présent sur le robot (`git clone` ou copie) avec ses dépendances Python
(voir [`INSTALL.md`](INSTALL.md)). Dans les commandes ci-dessous, remplacer `humble` par
`foxy` et `~/agilex_ws` par `~/limo_ros2_ws` sur le LIMO COBOT.

## Lancer un amarrage (3 terminaux)

### Terminal 1 : driver

Poser le robot **exactement sur le quai** (cap aligné à 0°), puis :

```bash
source /opt/ros/humble/setup.bash
source ~/agilex_ws/install/setup.bash
ros2 launch limo_base limo_base.launch.py
```

Laisser ce terminal ouvert pendant toute la séance : l'odométrie est mise à zéro sur cette position.

### Terminal 2 : téléopération (pour éloigner le robot du quai)

```bash
source /opt/ros/humble/setup.bash
ros2 run teleop_twist_keyboard teleop_twist_keyboard
```

Touches : `i` avancer, `,` reculer, `j` / `l` tourner sur place, `k` arrêt. Une fois le robot
sur sa pose de départ, appuyer sur `k`, puis quitter avec `Ctrl + C` pour libérer `/cmd_vel`.

### Terminal 3 : contrôleur PioneerNN

```bash
source /opt/ros/humble/setup.bash
cd ~/limo-offline-learning
python3 src/evaluation/run_autonomous.py --real
```

Le script affiche la pose de départ lue sur l'odométrie et attend `Entrée`. Le réseau ramène
alors le robot au quai, puis vérifie 30 s d'immobilité dans l'enveloppe (8 cm, 15°). La
télémétrie, un graphique et `params.json` sont enregistrés dans
`data/evaluation/test_AAAA_MM_DD_HH_MM_SS/`.

La vitesse vient de `config.json` (`speed_scale` = 0,55, soit 0,275 m/s, la même qu'en
simulation). `--speed-scale 0.4` la réduit ponctuellement.

## Outils utiles

- **Pose en direct** : `python3 src/ros2/show_pose.py` affiche $x$, $y$ et le cap en continu.
- **Topic d'odométrie** : en mode `auto`, le premier topic disponible parmi `/odom` puis
  `/wheel/odom` est utilisé. Si le robot publie les deux, fixer `ros2_and_safety.odom_topic`
  dans `config.json` pour que tous les outils lisent la même odométrie.
- **Partir d'une pose connue** : robot replacé à la main sur une pose marquée au sol, puis
  `python3 src/evaluation/run_autonomous.py --real --teleport-to X Y THETA`
  (THETA en radians) recale l'odométrie sur cette pose. C'est la méthode utilisée pour les
  essais ISO.

## Mesurer la précision sur le robot

L'odométrie ne mesure que ce que le robot *croit* : pour les métriques ISO 18646-2, la pose
d'arrivée doit être mesurée au sol. La procédure complète (repère au sol, deux marques sur le
robot, feuille de mesures, `calculate_iso_metrics.py --manual`) est décrite dans
[`ISO_EVALUATION.md`](ISO_EVALUATION.md#sur-le-robot-réel--mesure-manuelle).
