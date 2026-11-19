# LIMO Offline Learning : Apprentissage Hors-Ligne & Métrologie ISO 18646-2

Contrôleur neuronal autonome en boucle fermée pour le robot mobile différentiel **AgileX LIMO**, implémentant l'apprentissage par imitation hors-ligne (*Behavioral Cloning*), un repère centré sur le robot, des commandes continues saturées, et une certification métrologique rigoureuse selon la norme **ISO 18646-2**.

L'objectif strict du contrôleur est de ramener le véhicule de n'importe quelle pose initiale $(x_0, y_0, \theta_0)$ dans l'arène vers **l'unique quai d'amarrage terminal situé exactement à $(0.0, 0.0, 0.0)$ avec une orientation alignée à $0^\circ$**.

---

## Architecture du Système & Pipeline

```mermaid
flowchart TD
    subgraph Offline Dataset Generation [Génération du Jeu de Données : src/generate_dataset.py]
        Grid["Grille Spatiale : -5m ≤ x,y ≤ +5m (pas de 0.20m) & -π ≤ θ ≤ +π"]
        Dock["Sous-grille d'Amarrage Terminal (|x|, |y| ≤ 0.08m, pas fin)"]
        Funnel["Entonnoir de Décélération Progressive (D_brake = 0.45m)"]
        Sym["Symétrie Bilatérale Sagittale (Biais Gauche/Droite Nul)"]
        Wrap["Raccordement Périodique aux Limites (Couture à ±π rad)"]
        Grid --> Sym
        Dock --> Sym
        Funnel --> Sym
        Sym --> Wrap
        Wrap --> CSV["data/dataset.csv\n(x_target_robot, y_target_robot, theta_robot, v_robot, w_robot)"]
    end

    subgraph Neural Network Training [Entraînement Neuronal : PioneerNN / src/train_offline.py]
        NormIn["Normalisation des Entrées dans [-1, +1] :\n[in_0 = x_r/5.0, in_1 = y_r/5.0, in_2 = e_θ/π]"]
        MLP["Couche Cachée Dense (3 -> 1000) [Tanh]\nCouche de Sortie (1000 -> 2) [Tanh]\nuse_bias=True (Optimisation MSE < 0.08 & Ao)"]
        NormOut["Normalisation des Cibles :\nv/0.50 ∈ [-1, +1] (Croisière & Freinage), w/1.00 ∈ [-1, +1]"]
        Loss["Optimiseur AdamW (ou SGD) + Perte MSE Pondérée près du quai\n(tous les hyperparamètres dans config.json)"]
        CSV --> NormIn --> MLP --> Loss
        CSV --> NormOut --> Loss
        Loss --> Weights["models/pioneer_model_weights.json\nmodels/supervised_w_torch_diff.json"]
    end

    subgraph Closed-Loop Autonomous Control [Contrôle Autonome en Boucle Fermée : ROS 2 / src/evaluation/run_autonomous.py]
        Odom["Pose Odométrique /odom : (x_R, y_R, θ_R)"]
        Transform["Transformation Cible vers Repère Robot :\nx_tr = Δx·cos(θ) + Δy·sin(θ)\ny_tr = -Δx·sin(θ) + Δy·cos(θ)\ne_θ = wrap(θ_R - θ_cible)"]
        Inference["Inférence PioneerNN : cmd ∈ [-1, +1]²"]
        Denorm["Dénormalisation :\nv = cmd[0] · 0.50 · speed_scale m/s\nω = cmd[1] · 1.00 rad/s"]
        CmdVel["Consignes /cmd_vel (Base AgileX LIMO)"]
        
        Odom --> Transform --> Inference --> Denorm --> CmdVel
    end

    subgraph Metrology & Benchmarking [Métrologie & Évaluation : calculus/calculate_iso_metrics.py]
        DataLogger["Enregistrement Télémétrique 20 Hz\n(x, y, θ, v, ω, timestamp)"]
        ISOCalc["Calculs Norme ISO 18646-2 :\nAp (Précision de Position), Rp (Répétabilité)\nAo (Précision d'Orientation), Ro (Répétabilité)\nMaintien Stationnaire 30s (Dwell Time)"]
        CmdVel --> DataLogger --> ISOCalc
    end
```

---

## Structure Essentielle du Répertoire

Le projet a été rationalisé pour ne conserver que les scripts et modules strictement indispensables :

```text
limo-offline-learning/
├── calculus/
│   ├── __init__.py
│   └── calculate_iso_metrics.py         # Moteur de calcul métrologique officiel (ISO 18646-2)
├── config.json                          # SOURCE UNIQUE de tous les paramètres (voir section dédiée)
├── data/
│   ├── dataset.csv                      # Dataset canonique (45 000 échantillons équilibrés, 9 classes)
│   └── evaluation/                      # Télémétries, graphiques et benchmarks enregistrés
├── docs/
│   ├── docs/                            # Norme ISO 18646-2 et articles scientifiques de référence
│   └── images/                          # Graphiques diagnostiques et matrices de confusion (300 DPI)
├── models/
│   ├── pioneer_model_weights.json       # Poids neuronaux entraînés (format JSON universel)
│   ├── supervised_w_torch_diff.json     # Poids sérialisés synchronisés
│   └── training_history.json            # Historique d'apprentissage (époques, perte, taux d'apprentissage)
├── src/
│   ├── __init__.py
│   ├── generate_dataset.py              # Générateur de dataset centré robot (45 000 échantillons)
│   ├── train_offline.py                 # Pipeline d'apprentissage supervisé (PioneerNN, use_bias=True)
│   ├── core/
│   │   ├── __init__.py
│   │   └── pioneer_nn.py                # Architecture PioneerNN (MLP 3->1000->2, Tanh)
│   ├── ros2/
│   │   ├── __init__.py
│   │   ├── limo_interface.py            # Interface matérielle ROS 2 (/odom, /wheel/odom et /cmd_vel)
│   │   └── show_pose.py                 # Moniteur temps réel en console de la pose et du cap
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── data_logger.py               # Enregistreur télémétrique 20 Hz et planches 3x3
│   │   ├── run_autonomous.py            # Navigation autonome unitaire en boucle fermée
│   │   └── run_batch_benchmark.py       # Banc de test multi-scénarios (suite ISO 18646-2)
│   └── visualization/
│       ├── __init__.py
│       ├── plot_curves.py               # Courbes de convergence (perte MSE d'entraînement et validation)
│       ├── benchmark_visualizer.py      # Planches comparatives de trajectoires et dashboard HTML
│       └── plot_confusion_and_dataset_analysis.py # Matrice de confusion et distribution des manœuvres
├── requirements.txt                     # Dépendances Python
├── TUTORIAL.md                          # Guide pas-à-pas détaillé pour exécuter le projet
└── README.md                            # Documentation générale de référence
```

---

## Guide de Déploiement sur Robot Réel (AgileX LIMO)

Sur le robot physique, la navigation s'exécute via **3 terminaux distincts** (connectés en SSH ou via écran/clavier local). L'odométrie accumulée est gérée de façon entièrement automatique : **aucune saisie manuelle de coordonnées n'est requise**.

> [IMPORTANT]
> **Compatibilité des Plateformes Robotiques :**
> - **LIMO COBOT (Bras articulé, ex : `192.168.1.113`)** : Fonctionne sous **Ubuntu 20.04 + ROS 2 Foxy**. Son espace de travail matériel actif est `~/limo_ros2_ws`. Si l'invite `ros: noetic(1) foxy(2) ?` apparaît à l'ouverture du terminal, tapez **`2`**.
> - **LIMO Standard (ex : `192.168.1.111`)** : Fonctionne sous **Ubuntu 22.04 + ROS 2 Humble**. Son espace de travail est `~/agilex_ws` ou `~/ros2_ws`.

---

### Terminal 1 : Driver Matériel de la Base Mobile

Initialise la liaison série/CAN avec les actionneurs des roues et la centrale inertielle (IMU). Ce nœud initialise l'origine odométrique $(0, 0, 0)$ et publie sur `/odom` (ou `/wheel/odom`).

1. Placez le robot éteint ou immobile **exactement sur le quai d'amarrage souhaité (la cible $(0, 0, 0)$ avec un cap de $0^\circ$)**.
2. Lancez le driver :

```bash
# Pour LIMO COBOT (ROS 2 Foxy) :
source /opt/ros/foxy/setup.bash
source ~/limo_ros2_ws/install/setup.bash
ros2 launch limo_base limo_base.launch.py
```

*(Ou pour LIMO Standard sous ROS 2 Humble) :*
```bash
source /opt/ros/humble/setup.bash
source ~/agilex_ws/install/setup.bash
ros2 launch limo_base limo_base.launch.py
```

> [NOTE]
> Ce terminal doit rester ouvert et en cours d'exécution pendant toute la durée des essais.

> [TIP]
> **Topic d'odométrie :** par défaut (`ros2_and_safety.odom_topic = "auto"`), le contrôleur et `show_pose.py` utilisent le premier topic disponible dans l'ordre `/odom`, puis `/wheel/odom`. Si le robot publie les deux, fixez le topic voulu dans `config.json` (ex. `"odom_topic": "/odom"`) pour garantir que tous les outils lisent la même odométrie.

---

### Terminal 2 : Téléopération au Clavier

Permet d'éloigner manuellement le robot de la cible $(0, 0, 0)$ pour le placer sur une pose de départ arbitraire (ex : à 2 mètres avec une inclinaison angulaire).

```bash
# Sous ROS 2 Foxy :
source /opt/ros/foxy/setup.bash
ros2 run teleop_twist_keyboard teleop_twist_keyboard

# Ou sous ROS 2 Humble :
source /opt/ros/humble/setup.bash
ros2 run teleop_twist_keyboard teleop_twist_keyboard
```

#### Touches Principales de Commande :
- **`i`** : Avancer
- **`,`** : Reculer
- **`j`** : Rotation sur place vers la gauche (sens anti-horaire)
- **`l`** : Rotation sur place vers la droite (sens horaire)
- **`k`** : Arrêt d'urgence immédiat ($v=0, \omega=0$)

Une fois le robot stationné au point de départ voulu, appuyez sur **`k`** puis quittez avec **`Ctrl + C`** pour libérer le canal `/cmd_vel`.

> [TIP]
> Vous pouvez lancer à tout moment l'outil `python3 src/ros2/show_pose.py` dans un terminal pour observer en direct les coordonnées cartésiennes et le cap avec rose des vents.

---

### Terminal 3 : Contrôleur Autonome Hors-Ligne (PioneerNN)

Lance le contrôleur en boucle fermée. Le nœud lit automatiquement la pose odométrique `/odom`, effectue la projection dans le repère local du véhicule, applique l'inférence PioneerNN à 20 Hz et pilote `/cmd_vel` jusqu'à l'amarrage complet à $(0, 0, 0)$.

```bash
# Sous ROS 2 Foxy :
source /opt/ros/foxy/setup.bash
cd ~/limo-offline-learning
python3 src/evaluation/run_autonomous.py --real
```

*(La vitesse est fixée par `kinematics.speed_scale = 0.55` dans `config.json` : $V_{\max}^{\text{eff}} = 0.50 \times 0.55 = 0.275\text{ m/s}$, **identique en simulation cinématique, sous Gazebo et sur le robot réel**. L'option `--speed-scale` permet de la surcharger ponctuellement.)*

1. Le script détecte la pose de départ et l'affiche :
   ```text
   [Odometry] Current robot pose: x = 1.84 m, y = -0.92 m, theta = 34.2°
   [Ready] Press Enter to start autonomous docking...
   ```
2. Appuyez sur **`[Entrée]`** : le réseau prend les commandes, effectue la manœuvre d'approche, ralentit dans l'entonnoir des 40 cm, s'immobilise dans le cercle d'amarrage terminal ($D_{\text{stop}} = 0.08\text{ m}$), et valide les 30 secondes de maintien stationnaire sans dérive.
3. Les données télémétriques et les graphiques de la session sont automatiquement archivés dans `data/evaluation/`.

---

## Spécifications Cinématiques & Formulation Mathématique

> [!NOTE]
> **Conformité aux Standards ROS REP-103 et SI :**
> - **Vitesse linéaire ($v$)** : $\text{m/s}$ ($V_{\max} = 0.50\text{ m/s}$)
> - **Vitesse angulaire ($\omega$)** : $\text{rad/s}$ ($\Omega_{\max} = 1.00\text{ rad/s} \approx 57.30^\circ/\text{s}$, jamais en degrés/s)
> - **Angle / Orientation ($\theta$)** : $\text{rad}$ ramené dans $[-\pi, +\pi]$
> - **Coordonnées de position ($x, y$)** : $\text{m}$ ($[-5.0, +5.0]\text{ m}$)

### Tableau Récapitulatif des Paramètres

| Paramètre | Symbole | Valeur | Rôle dans le Contrôle |
| :--- | :---: | :---: | :--- |
| Domaine de l'Arène | $X_{\max}, Y_{\max}$ | **$\pm 5.0\text{ m}$** | Dimensions maximales de l'espace de navigation |
| Pas de Grille Standard | $\Delta x, \Delta y$ | **$0.20\text{ m}$** | Discrétisation spatiale du domaine d'entraînement |
| Cap Absolu du Châssis | $\theta_R$ | **$[-\pi, +\pi]\text{ rad}$** | Couverture complète du groupe $SO(2)$ |
| Vitesse Linéaire Maximale | $V_{\max}$ | **$0.50\text{ m/s}$** | Plafond de saturation de vitesse longitudinale |
| Vitesse Angulaire Maximale | $\Omega_{\max}$ | **$1.00\text{ rad/s}$** | Plafond de saturation de vitesse de rotation |
| Actions Linéaires Cibles | $v_{\text{robot}}$ | **$[-0.50, +0.50]\text{ m/s}$** | Commande continue avec rampe de décélération |
| Actions Angulaires Cibles | $w_{\text{robot}}$ | **$[-1.00, +1.00]\text{ rad/s}$** | Commande continue saturée (gain proportionnel $k_w = 2.5$) |
| Entonnoir de Décélération | $D_{\text{brake}}$ | **$0.45\text{ m}$** | Distance amorçant le ralentissement progressif |
| Rayon d'Amarrage Terminal | $D_{\text{stop}}$ | **$0.08\text{ m}$** | Rayon de capture terminale (8 cm) |
| Tolérance Angulaire Terminale | $\theta_{\text{tol}}$ | **$0.26\text{ rad } (\approx 15.0^\circ)$** | Seuil d'alignement angulaire pour l'arrêt ISO 18646-2 |
| Durée de Maintien Stationnaire | $T_{\text{dwell}}$ | **$30.0\text{ s}$** | Vérification d'immobilité stricte continue |
| Facteur de Vitesse d'Exécution | $s$ | **$0.55$** | $V_{\max}^{\text{eff}} = 0.275\text{ m/s}$ (Gazebo et robot réel) |

### `config.json` : Source Unique des Paramètres

Tous les paramètres principaux sont lus **uniquement** dans `config.json` (racine du dépôt). Aucune valeur par défaut n'est cachée dans le code : si une clé manque, le programme s'arrête avec un message explicite (`config.json: missing required key '...'`).

| Bloc | Contenu |
| :--- | :--- |
| `kinematics` | $V_{\max}$, $\Omega_{\max}$, arène, période de contrôle `dt`, `speed_scale` (identique en simulation, Gazebo et robot réel) |
| `docking_and_iso` | Tolérances d'amarrage, critères d'immobilité, durée de maintien, limites ISO, suite et répétitions par défaut |
| `expert_and_dataset` | Seuils et gains du superviseur expert (`d_brake`, `d_align`, `k_w`, `k_v_dock`, couloir de marche arrière, etc.), grille et taille du dataset |
| `network_and_training` | Architecture, optimiseur (`adamw` ou `sgd`), taux d'apprentissage et *weight decay* par groupe, batch, pondérations de la perte, graine, chemins des poids |
| `ros2_and_safety` | Topics ROS 2, watchdog odométrique, nom du modèle Gazebo |

Les options en ligne de commande (`--epochs`, `--batch-size`, `--lr`, `--speed-scale`, ...) surchargent ponctuellement ces valeurs, et les valeurs réellement utilisées sont enregistrées dans `training_params.json` / `params.json`. Pour utiliser un autre fichier : `LIMO_CONFIG_PATH=autre_config.json python3 ...`.

### Transformation Centrée sur le Robot (Robot-Centric)

Le réseau opère exclusivement dans le **repère local du véhicule**, garantissant l'invariance par rapport aux repères globaux :

$$\begin{bmatrix} x_{\text{cible}}^{\text{robot}} \\ y_{\text{cible}}^{\text{robot}} \end{bmatrix} = \begin{bmatrix} \cos\theta_R & \sin\theta_R \\ -\sin\theta_R & \cos\theta_R \end{bmatrix} \begin{bmatrix} x_{\text{cible}} - x_{\text{robot}} \\ y_{\text{cible}} - y_{\text{robot}} \end{bmatrix}$$

### Normalisation des Entrées & Sorties du Réseau

$$\text{in}_0 = \frac{x_{\text{cible}}^{\text{robot}}}{5.0} \in [-1.0, 1.0], \quad \text{in}_1 = \frac{y_{\text{cible}}^{\text{robot}}}{5.0} \in [-1.0, 1.0], \quad \text{in}_2 = \frac{\text{wrap}(\theta_{\text{robot}} - \theta_{\text{cible}})}{\pi} \in [-1.0, 1.0]$$

À l'amarrage $(0, 0, 0)$, le vecteur d'entrée s'annule rigoureusement : $[\text{in}_0, \text{in}_1, \text{in}_2]^T \to [0, 0, 0]^T$.

Lors de l'inférence en boucle fermée sur le robot :
$$v_{\text{cmd}} = \hat{y}_0 \times 0.50 \times s\text{ m/s}, \quad \omega_{\text{cmd}} = \hat{y}_1 \times 1.00\text{ rad/s}, \qquad s = \texttt{speed\_scale} = 0.55$$

Aucune règle géométrique ni amortissement externe (ancien gain $K_\theta$, retiré) n'est appliqué : la politique est 100 % neuronale.

---

## Démarrage Rapide & Simulation Gazebo

### 1. Installation de l'Environnement

```bash
git clone https://github.com/jupivato/limo-offline-learning.git
cd limo-offline-learning
pip install -r requirements.txt
```

### 2. Génération du Jeu de Données Hors-Ligne

Génère le dataset canonique de 45 000 échantillons équilibrés :
```bash
python3 src/generate_dataset.py
```

### 3. Entraînement du Contrôleur Neuronal

Entraîne l'architecture PioneerNN (`3 -> 1000 -> 2`, `use_bias=True`) avec l'optimiseur AdamW et la perte MSE pondérée. La séparation entraînement/validation (80/20) est faite **par `group_id`** : une éventuelle copie bruitée (*jitter*) d'un état reste toujours du même côté que son état d'origine, ce qui évite toute fuite vers la validation (le dataset actuel ne contient aucune copie : 45 000 états uniques) :
```bash
python3 src/train_offline.py
```

### 4. Tracé des Courbes de Convergence

Génère les graphiques d'évolution de la perte MSE et du taux d'apprentissage :
```bash
python3 src/visualization/plot_curves.py
```

### 5. Évaluation sous Gazebo 3D ou en Mode Cinématique

#### Essai Unitaire :
```bash
python3 src/evaluation/run_autonomous.py \
    --weights models/pioneer_model_weights.json \
    --teleport-to 2.0 2.0 0.0 \
    --target 0.0 0.0 0.0
```

#### Campagne de Mesure ISO 18646-2 (suite `iso` par défaut) :
```bash
# Mesure sous Gazebo 3D (pose atteinte = vérité terrain du simulateur) :
python3 src/evaluation/run_batch_benchmark.py --gazebo

# Vérification fonctionnelle rapide en simulation cinématique (sans Gazebo) :
python3 src/evaluation/run_batch_benchmark.py --repeats 1

# Autres suites disponibles : --suite canonical | extended | report | grid720
```
*(Suite `iso` : trajet droit + trajet rectangulaire (4 coins) + 8 poses canoniques, 10 répétitions chacune depuis la même pose initiale ; voir la section « Métriques ISO 18646-2 ».)*

---

## Outils d'Analyse Métrologique & Visualisation

Le module `src/visualization/` fournit l'ensemble des diagnostics scientifiques :

- **Visualiseur Comparatif & Tableaux de Bord ISO 18646-2** :
  ```bash
  python3 src/visualization/benchmark_visualizer.py --dir data/evaluation/test_2026_11_10_16_40_10
  ```
  Génère la planche récapitulative des trajectoires (`benchmark_trajectory.png`), le dashboard complet 3x3 (`benchmark_all.png`), la grille par quadrant (`benchmark_quadrants.png`), la carte vectorielle SVG (`benchmark_trajectory.svg`) et le rapport web interactif (`benchmark_dashboard.html`).

- **Matrices de Confusion & Diagnostics du Modèle** :
  ```bash
  python3 src/visualization/plot_confusion_and_dataset_analysis.py
  ```
  Calcule les matrices de confusion de classification pour les commandes linéaires et angulaires, génère la carte de densité spatiale de l'arène 2D et les histogrammes comparatifs entre le superviseur expert et la prédiction de la PioneerNN.

- **Calcul Direct des Métriques ISO 18646-2** :
  ```bash
  python3 calculus/calculate_iso_metrics.py --dir data/evaluation/test_2026_11_10_16_40_10
  ```
  Extrait et calcule directement depuis les traces CSV les métriques métrologiques normalisées ($A_p$, $R_p$, $A_o$, $R_o$).

---

## Métriques ISO 18646-2 : Formules et Protocole

Les caractéristiques de pose sont calculées **avec les formules de la norme ISO 18646-2** (*Robots de service — Navigation des robots mobiles terrestres*), pour chaque **pose commandée** atteinte $n$ fois **depuis la même pose initiale** :

- **Précision de position** : $A_p = \sqrt{(\bar{x} - x_c)^2 + (\bar{y} - y_c)^2}$, distance entre le barycentre des poses atteintes et la pose commandée.
- **Précision d'orientation** : $A_o = \bar{z}$, avec $z_j = \text{recast}(o_j - o_c)$ dans $(-180°, +180°]$. C'est la **moyenne signée** de l'écart angulaire (on rapporte $|\bar{z}|$), et **non** la moyenne des valeurs absolues : des écarts de $+5°$ et $-5°$ donnent $A_o = 0$.
- **Répétabilité de position** : $R_p = \bar{l} + 3 S_l$, où $l_j$ est la distance de chaque pose atteinte au barycentre et $S_l$ l'écart-type ($n-1$).
- **Répétabilité d'orientation** : $R_o = 3 S_o$, avec $S_o$ l'écart-type ($n-1$) des $z_j$.

### Protocole appliqué (`--suite iso`, valeurs dans `config.json` → `iso_protocol`)

| Exigence de la norme | Implémentation |
| :--- | :--- |
| Système de mesure externe | **Gazebo** : la pose atteinte est lue dans le simulateur (`gz model -p`, vérité terrain). Le contrôleur, lui, navigue avec sa propre odométrie `/odom`, comme sur le robot réel. L'odométrie est enregistrée à côté pour quantifier sa dérive. **Robot réel** : mesure manuelle (voir ci-dessous). |
| $n$ visites depuis la même pose initiale | `repeats = 10`, bruit de pose initiale `0.0` (même pose). |
| Trajet droit, rectangulaire et composite | Trajet droit de 2 m, trajet rectangulaire de 2 m × 2 m (4 poses commandées, pose mesurée à chaque coin après `waypoint_settle_time = 3 s` d'immobilité) et les 8 poses canoniques d'amarrage. Le **trajet composite n'est pas implémenté** : sa géométrie n'est pas définie dans l'extrait de la norme disponible. |
| Rapport du moyen de mesure | `measurement_source` dans `params.json` et dans `iso_measurements.csv`. |

**Limites d'acceptation.** La norme définit les formules, **pas de seuils**. Les limites $A_p < 0.25$ m et $A_o < 15°$ sont des **limites du projet** (`docking_and_iso`). Le verdict est évalué **par pose commandée** (`iso_metrics_by_scenario.csv`) ; les valeurs globales regroupent des poses différentes et restent **indicatives**.

**Simulation cinématique.** Elle est déterministe : avec la même pose initiale, toutes les répétitions sont identiques ($R_p = R_o = 0$). Elle sert de vérification fonctionnelle rapide, pas de mesure ISO.

**Validation stationnaire (projet).** 30 s d'immobilité dans l'enveloppe d'amarrage, mesurées en temps réel, à la dernière pose commandée.

### Fichiers produits

- `data/iso_measurements.csv` : une ligne par pose atteinte (pose commandée, pose mesurée, pose odométrique, pose initiale mesurée).
- `data/iso_metrics_by_scenario.csv` : $A_p$, $R_p$, $A_o$, $R_o$ par pose commandée.
- `python3 calculus/calculate_iso_metrics.py --dir data/evaluation/test_...` recalcule les métriques à partir de `iso_measurements.csv` → `calculus/iso_metrics_by_point.csv`.

### Robot réel : mesure manuelle

Remplir une copie de `docs/iso_manual_measurements_template.csv` (une ligne par essai : pose commandée `xc, yc, oc_deg`, pose mesurée au sol `x, y, theta_deg`, et facultativement la pose odométrique affichée), puis :

```bash
python3 calculus/calculate_iso_metrics.py --manual mes_mesures.csv
```

---

## Auteurs & Affiliation

- **Projet** : Projet Pluridisciplinaire en Équipe (PPE)
- **Institution** : Centre Européen de Réalité Virtuelle (CERV) / École Nationale d'Ingénieurs de Brest (ENIB)
- **Plateforme Matérielle** : AgileX Robotics LIMO (Châssis différentiel 4 roues motrices / ROS 2)
