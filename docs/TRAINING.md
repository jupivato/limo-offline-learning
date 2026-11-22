# Jeu de données et entraînement

Toutes les commandes se lancent depuis la racine du dépôt. Aucune n'a besoin de ROS 2.

## 0. Les paramètres : `config.json`

`config.json` est la **seule source** des paramètres. Si une clé manque, le programme
s'arrête avec un message explicite (`config.json: missing required key '...'`). Pour
essayer une autre configuration sans modifier le fichier :
`LIMO_CONFIG_PATH=autre_config.json python3 ...`

| Bloc | Contenu |
|---|---|
| `kinematics` | $V_{max}$ = 0,50 m/s, $\Omega_{max}$ = 1,00 rad/s, arène ±5 m, période `dt` = 0,05 s (20 Hz), `speed_scale` = 0,55 |
| `docking_and_iso` | tolérances d'amarrage (8 cm, 0,26 rad ≈ 15°), critères d'immobilité, maintien 30 s, durée max 150 s, limites du projet |
| `iso_protocol` | répétitions (10), bruit de pose initiale (0 = même pose, comme l'exige la norme) |
| `expert_and_dataset` | gains et seuils du superviseur expert, grille et taille du jeu de données |
| `network_and_training` | architecture, optimiseur, taux d'apprentissage et *weight decay* par groupe, batch, époques, pondération de la perte, graine, chemins |
| `ros2_and_safety` | topics ROS 2, watchdog odométrique, nom du modèle Gazebo |

## 1. Générer le jeu de données

```bash
python3 src/generate_dataset.py
```

Un **superviseur expert à base de règles** calcule, pour chaque état
$(x_r, y_r, e_\theta)$ (cible dans le repère du robot, écart de cap), la commande
$(v, \omega)$ à appliquer :

- **noyau d'amarrage** (distance ≤ `d_align` = 6,8 cm) : centrage et alignement du cap ;
- **couloir de marche arrière** : cible derrière le robot, cap déjà presque aligné ;
- **pivot sur place** : cible derrière ou sur les côtés ;
- **approche avant** : rampe de freinage sur `d_brake` = 0,45 m, cap stratégique.

Les états couvrent une grille de ±5 m (pas de 0,20 m, 24 caps), complétée par des grilles
fines autour du quai, un anneau proche et des couloirs avant/arrière, avec symétrie gauche/droite.
Ils sont ensuite **équilibrés** entre les 9 manœuvres canoniques (avancer, reculer, pivot
gauche/droite, virages avant/arrière gauche/droite, arrêt) : 5 000 exemples par classe.

Sortie : `data/dataset.csv` (45 000 lignes) avec les colonnes
`x_target_robot, y_target_robot, theta_robot, v_robot, w_robot, group_id`.
`group_id` identifie chaque état unique ; si une classe manquait d'états, ses copies
bruitées garderaient le même `group_id` (le terminal affiche leur nombre, 0 pour ce jeu de
données), ce qui permet une séparation entraînement/validation sans fuite.

## 2. Entraîner le réseau

```bash
python3 src/train_offline.py
```

Options utiles (elles surchargent `config.json` pour une exécution) :

```bash
python3 src/train_offline.py --epochs 50          # nombre d'époques
python3 src/train_offline.py --batch-size 128     # taille de batch
python3 src/train_offline.py --lr 0.003           # taux de la couche cachée (les autres gardent leur proportion)
python3 src/train_offline.py --sgd                # SGD avec momentum au lieu d'AdamW
python3 src/train_offline.py --output /tmp/w.json --history /tmp/h.json   # ne pas écraser le modèle publié
```

Avec les valeurs de `config.json` (35 époques, AdamW, batch 256, 80 % / 20 % séparés par
`group_id`, graine 42), l'entraînement dure environ 30 s sur CPU et **reproduit le modèle
publié** (pertes identiques à chaque époque).

Le terminal affiche, toutes les 10 époques : perte d'entraînement et de validation, erreur
quadratique séparée sur $v$ et $\omega$, et taux de décisions correctes (avancer/reculer/arrêt,
gauche/droite/tout droit).

**Fichiers produits**

| Fichier | Contenu |
|---|---|
| `models/pioneer_model_weights.json` | poids du meilleur modèle (perte de validation minimale) |
| `models/supervised_w_torch_diff.json` | copie identique, utilisée par défaut à l'exécution |
| `models/training_history.json` | historique par époque (pertes, précisions, taux d'apprentissage) |
| `models/training_AAAA_MM_DD_HH_MM_SS/` | archive de l'entraînement : poids, historique, `training_params.json`, courbes |

`training_params.json` enregistre les valeurs **réellement utilisées** (optimiseur, taux et
*weight decay* par groupe, batch, pondération de la perte, séparation, graine).

## 3. Où trouver les courbes d'apprentissage

Elles sont générées automatiquement à la fin de chaque entraînement :

- `models/training_AAAA_MM_DD_HH_MM_SS/training_curves.png` et `.svg` (une par entraînement) ;
- `data/evaluation/training_curves.png` et `.svg` (toujours le dernier entraînement).

Pour les regénérer à partir d'un historique, par exemple celui du modèle publié :

```bash
python3 src/visualization/plot_curves.py --history models/training_history.json --outdir data/evaluation
```

Graphique du haut : perte d'entraînement et de validation, avec la meilleure époque. La
« perte » est la moyenne pondérée $(\text{EQM}_v + \beta\,\text{EQM}_\omega)/(1+\beta)$ sur les
cibles normalisées ($\beta$ = 0,3).
Graphique du bas : taux d'apprentissage de la couche cachée (décroissance cosinus).

## 4. Ce que le réseau a appris : carte de la politique

```bash
python3 src/visualization/report_figures.py --policy --policy-etheta 0 90
```

Compare, dans le repère du robot, les commandes $v$ et $\omega$ de l'expert et du réseau
(et leur écart) pour une cible placée partout dans un carré de 4 m × 4 m, à écart de cap
fixé. Sortie : `docs/report_material/figures/F2_carte_politique_etheta_*.pdf` / `.png`.

## 5. Architecture et normalisation

- **Entrées** (repère du robot, normalisées dans $[-1, 1]$) :
  $in_0 = x_r / 5$, $in_1 = y_r / 5$, $in_2 = \text{wrap}(\theta_{robot} - \theta_{cible}) / \pi$, avec
  $x_r = \Delta x \cos\theta + \Delta y \sin\theta$ et $y_r = -\Delta x \sin\theta + \Delta y \cos\theta$.
- **Réseau** : couche cachée de 1 000 neurones tanh, couche de sortie de 2 neurones tanh, avec biais.
  Le biais de sortie est resynchronisé après chaque pas ($b_o = -W_o \tanh(b_h)$), ce qui garantit
  une commande exactement nulle au quai : $\text{MLP}(0, 0, 0) = (0, 0)$.
- **Cibles** : $v / 0.50$ et $\omega / 1.00$, commandes continues dans $[-1, 1]$.
- **Perte** : erreur quadratique pondérée, renforcée près du quai (`loss_weight_v`, `loss_weight_w`,
  `loss_near_dock_scale`). `beta` ne sert qu'à la perte affichée (Train/Val).
- **Exécution** : $v = \hat v \cdot 0.50 \cdot s$ et $\omega = \hat\omega \cdot 1.00$, avec $s$ = `speed_scale`.
