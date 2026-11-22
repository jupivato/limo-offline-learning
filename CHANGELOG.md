# Historique des versions

Évolution du projet, du cadre théorique au contrôleur évalué selon l'ISO 18646-2. Chaque
version correspond à une étiquette Git (`git checkout v0.5` pour revenir à cet état).
La variante Mecanum a son propre historique dans
[limo-offline-learning-mecanum](https://github.com/jupivato/limo-offline-learning-mecanum/blob/main/CHANGELOG.md).

## v1.0 : protocole ISO 18646-2 complet et documentation publique (22/11/2026)

- `config.json` devient la **source unique** de tous les paramètres (cinématique, expert,
  jeu de données, entraînement, tolérances d'amarrage, ROS 2), lus par un chargeur strict.
- Validation sans fuite : séparation entraînement / validation par trajectoire (`group_id`),
  modèle réentraîné ; chargement strict des poids ; temps de maintien mesuré sur l'horloge murale.
- Protocole ISO 18646-2 : 8 poses de départ à 1,5 m, retour au quai $(0, 0, 0^\circ)$,
  10 répétitions ; pose atteinte mesurée par la vérité terrain Gazebo (`gz model -p`) ;
  procédure de mesure manuelle pour le robot réel.
- Campagne Gazebo : 80/80 essais réussis, $A_p \le 3{,}2$ cm et $A_o \le 2{,}5^\circ$ par pose.
- Code allégé : PioneerNN sans code mort, télémétrie compacte, benchmark à cible unique,
  `report_figures.py` (courbes d'apprentissage, cartes de politique, trajectoires, ISO).
- Documentation publique : INSTALL, TRAINING, ROBOTS.

## v0.7 : répétabilité ISO unidirectionnelle (13/11/2026)

- Répétabilité calculée selon l'ISO 18646-2 (approche unidirectionnelle de chaque pose).
- Symétrie du jeu de données affinée.

## v0.6 : politique purement neuronale et robot réel (10/11/2026)

- Exécution 100 % neuronale : plus aucune règle géométrique ni zone morte pendant l'essai.
- Robot physique : flux de travail en 3 terminaux, détection automatique de `/wheel/odom`,
  affichage de la pose en direct, confirmation avant le départ.
- Entonnoir de décélération dans le jeu de données, pivot sur place, `--speed-scale`.
- Calcul ISO plus robuste ; documentation traduite en français.

## v0.5 : jeu de données équilibré et AdamW (06/11/2026)

- Jeu de données équilibré sur 9 manœuvres canoniques, échantillonnage en grille uniforme,
  continuité aux bornes périodiques du cap.
- Premiers résultats ISO 18646-2 en Gazebo (95 % de réussite).
- Entraînement AdamW avec biais : perte de validation < 0,1.

## v0.4 : première version publiable (16/10/2026)

- Dossiers de résultats horodatés avec métadonnées JSON.
- Entraînement SGD de référence (150 époques, lr 0,001) et option AdamW.
- Matrices de confusion, guide Gazebo et guide des commandes.
- Dépôt nettoyé pour publication.

## v0.3 : étude du taux d'apprentissage (13/10/2026)

- Pipeline unique simplifié (abandon des variantes V1/V2).
- Étude systématique taux d'apprentissage × nombre d'époques (5 × 4), SGD constant et AdamW,
  avec métriques ISO 18646-2 et explication de la perte MSE.

## v0.2 : cadre modulaire V1 / V2 (12/10/2026)

- Deux approches de jeu de données (branches `dataset-v1` et `dataset-v2`) réunies dans un
  cadre modulaire ; taille de la couche cachée réglable ; guide d'expérimentation.

## v0.1 : fondements (30/09/2026)

- Structure du projet et fondements théoriques de l'apprentissage hors-ligne (critère de
  coût, loi d'orientation, facteurs d'échelle).
