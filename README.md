# LIMO Offline Learning : apprentissage hors-ligne pour l'amarrage du robot AgileX LIMO

Ce dépôt contient un contrôleur de position par réseau de neurones entraîné **hors-ligne**
(*behavioral cloning*) : un superviseur expert à base de règles génère un jeu de données,
un réseau **PioneerNN** (MLP 3 → 1000 → 2, tanh) apprend à l'imiter, puis le réseau seul
pilote le robot en boucle fermée jusqu'au quai d'amarrage $(0, 0, 0^\circ)$. La précision et
la répétabilité de pose sont évaluées avec les formules de la norme **ISO 18646-2**.

Le même pipeline existe pour deux modes de déplacement du robot, chacun dans son dépôt :

| Dépôt | Mode | Sorties du réseau | Simulation Gazebo | Évaluation |
|---|---|---|---|---|
| **`limo-offline-learning`** (ce dépôt) | Différentiel (non-holonome) | `v, ω` (2) | Oui | Gazebo + robot réel |
| [`limo-offline-learning-mecanum`](https://github.com/jupivato/limo-offline-learning-mecanum) | Mecanum (holonome) | `vx, vy, ω` (3) | Non, pas de modèle officiel | Robot réel |

Le pendant **en ligne** (apprentissage par gradient pendant la navigation) est le dépôt
[APP-Limo-ros2](https://github.com/Ysid9/APP-Limo-ros2).

## Comment ça marche

```
config.json ─► generate_dataset.py ─► data/dataset.csv ─► train_offline.py ─► models/*.json
 (paramètres)    (expert à règles)      (45 000 exemples)    (PioneerNN)          (poids)
                                                                                    │
           ISO 18646-2 : Ap, Ao, Rp, Ro  ◄── run_batch_benchmark.py  ◄──────────────┘
           (par pose commandée)               (Gazebo / robot réel / simulation cinématique)
```

1. Le réseau reçoit la cible **dans le repère du robot** : $[x_r/5,\ y_r/5,\ e_\theta/\pi]$.
2. Il renvoie $[\hat v, \hat\omega] \in [-1, 1]^2$, convertis en $v = \hat v \cdot 0.50 \cdot s$ m/s et $\omega = \hat\omega \cdot 1.00$ rad/s,
   avec $s$ = `speed_scale` = 0.55 (soit 0,275 m/s, identique en simulation et sur le robot).
3. Aucune règle géométrique n'est ajoutée à l'exécution : la politique est 100 % neuronale.

Tous les paramètres (cinématique, expert, entraînement, protocole ISO, ROS 2) sont dans
**`config.json`**, seule source de vérité : aucune valeur par défaut n'est cachée dans le code.

## Pour commencer

1. [`docs/INSTALL.md`](docs/INSTALL.md) : installer l'environnement (ROS 2, Gazebo, dépendances Python)
2. [`docs/TRAINING.md`](docs/TRAINING.md) : générer le jeu de données, entraîner le réseau, trouver les courbes d'apprentissage
3. [`docs/ISO_EVALUATION.md`](docs/ISO_EVALUATION.md) : lancer les tests selon la norme ISO 18646-2 (Gazebo et robot réel)
4. [`docs/ROBOTS.md`](docs/ROBOTS.md) : faire tourner le contrôleur sur le robot physique

En bref :

```bash
python3 src/generate_dataset.py                             # 1. jeu de données
python3 src/train_offline.py                                # 2. entraînement (courbes dans models/training_*/)

# 3. campagne ISO 18646-2 dans Gazebo, dans chaque terminal :
source /opt/ros/humble/setup.bash && source ~/ros2_ws/install/setup.bash
ros2 launch limo_description gazebo_models_diff.launch.py   # terminal 1 : simulateur
python3 src/evaluation/run_batch_benchmark.py --gazebo      # terminal 2 : campagne
```

## Structure du dépôt

```
config.json                        tous les paramètres du projet (source unique)
requirements.txt                   dépendances Python
src/
  generate_dataset.py              superviseur expert + génération du jeu de données
  train_offline.py                 entraînement supervisé de la PioneerNN
  core/config.py                   chargement strict de config.json, critères d'amarrage
  core/pioneer_nn.py               architecture PioneerNN (MLP 3 -> 1000 -> 2, tanh)
  ros2/limo_interface.py           interface ROS 2 (/odom, /cmd_vel, téléportation et vérité terrain Gazebo)
  ros2/show_pose.py                affichage de la pose en direct dans le terminal
  evaluation/run_autonomous.py     un essai d'amarrage (Gazebo ou robot réel)
  evaluation/run_batch_benchmark.py   campagne de tests (suites iso, report, canonical, ...)
  evaluation/run_report_tests.py   raccourci pour la suite « report » (8 poses à 1,5 m)
  evaluation/data_logger.py        enregistrement CSV 20 Hz et graphiques par essai
  visualization/plot_curves.py     courbes d'apprentissage
  visualization/benchmark_visualizer.py   planches de trajectoires et tableau de bord HTML
  visualization/plot_confusion_and_dataset_analysis.py   matrices de confusion, couverture du dataset
calculus/calculate_iso_metrics.py  calcul des métriques ISO 18646-2 (campagne ou mesures manuelles)
data/dataset.csv                   jeu de données (45 000 exemples, 9 classes de manœuvres)
models/                            poids entraînés et historique d'apprentissage
docs/                              documentation, modèle de feuille de mesures, extension Ackermann
```

[`docs/ACKERMANN_THEORETICAL_EXTENSION.md`](docs/ACKERMANN_THEORETICAL_EXTENSION.md) décrit,
à titre théorique, comment adapter l'approche à un robot à direction Ackermann.

## Contexte

Projet Pluridisciplinaire en Équipe (PPE),
Centre Européen de Réalité Virtuelle (CERV) / École Nationale d'Ingénieurs de Brest (ENIB).
