# Installation

## Ubuntu 22.04 + ROS 2 Humble (ou Foxy)

Le projet fonctionne sous ROS 2 Humble (Ubuntu 22.04) et Foxy (Ubuntu 20.04). Les deux
robots LIMO du CERV utilisent l'un Humble, l'autre Foxy (voir [`ROBOTS.md`](ROBOTS.md)).
L'entraînement et la simulation cinématique n'ont besoin que de Python ; ROS 2 et Gazebo
ne sont nécessaires que pour les essais en simulation 3D ou sur robot réel.

### 1. ROS 2 et Gazebo (exemple Humble, remplacer `humble` par `foxy` si besoin)

```bash
# outils nécessaires pour ajouter un dépôt apt tiers
sudo apt install software-properties-common curl

# clé de signature et dépôt apt de ROS 2
sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
  -o /usr/share/keyrings/ros-archive-keyring.gpg
echo "deb [arch=$(dpkg --print-architecture) \
  signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] \
  http://packages.ros.org/ros2/ubuntu $(lsb_release -cs) main" \
  | sudo tee /etc/apt/sources.list.d/ros2.list
sudo apt update

# ROS 2, Gazebo, téléopération clavier et colcon
sudo apt install \
  ros-humble-desktop \
  ros-humble-gazebo-ros-pkgs \
  ros-humble-joint-state-publisher-gui \
  ros-humble-teleop-twist-keyboard \
  python3-colcon-common-extensions
```

### 2. Python

```bash
sudo apt install python3 python3-pip
git clone https://github.com/jupivato/limo-offline-learning.git
cd limo-offline-learning
pip install -r requirements.txt      # torch, numpy, matplotlib
```

### 3. Workspace ROS 2 avec le modèle du LIMO (pour Gazebo)

Le modèle Gazebo du LIMO (`limo_description`) et le driver du robot (`limo_base`) viennent
du paquet `limo_ros2`, disponible par exemple dans le dépôt
[APP-Limo-ros2](https://github.com/Ysid9/APP-Limo-ros2).

```bash
mkdir -p ~/ros2_ws/src
git clone https://github.com/Ysid9/APP-Limo-ros2.git ~/APP-Limo-ros2
ln -s ~/APP-Limo-ros2/limo_ros2 ~/ros2_ws/src/limo_ros2

# dépendances système déclarées par les paquets
sudo apt install python3-rosdep
sudo rosdep init      # une seule fois par machine (ignorer l'erreur si déjà fait)
rosdep update
cd ~/ros2_ws && rosdep install --from-paths src --ignore-src -r -y

# compilation
source /opt/ros/humble/setup.bash
colcon build

# charger ROS 2 et le workspace à chaque nouveau terminal
echo "source /opt/ros/humble/setup.bash" >> ~/.bashrc
echo "source ~/ros2_ws/install/setup.bash" >> ~/.bashrc
source ~/.bashrc
```

### 4. Vérifier l'installation

```bash
# Gazebo : la fenêtre 3D s'ouvre avec le LIMO au centre de l'arène
source /opt/ros/humble/setup.bash
source ~/ros2_ws/install/setup.bash
ros2 launch limo_description gazebo_models_diff.launch.py

# Python : simulation cinématique rapide, sans ROS (doit afficher 100 % de convergence)
python3 src/evaluation/run_batch_benchmark.py --repeats 1
```

## Modèle Gazebo de référence

Tous les essais Gazebo du projet ont été faits avec **le même modèle**, `limo_four_diff`
(paquet `limo_description`), sans modification, avec le plugin `libgazebo_ros_diff_drive` :

| Paramètre (`urdf/limo_four_diff.xacro`) | Valeur |
|---|---|
| `odometry_source` | `1` (l'odométrie publiée est la pose du modèle dans le monde) |
| `wheel_separation` / `wheel_diameter` | 0,172 m / 0,09 m |
| frottement des roues `mu1` / `mu2` | 100 / 100 |

Attention : les sources actuelles de `limo_ros2` (dépôt APP-Limo-ros2) contiennent
`mu1 = 0.8` et `mu2 = 0.6`. Pour reproduire exactement les essais du projet, remplacer ces
valeurs par `100` pour les quatre roues dans `limo_description/urdf/limo_four_diff.xacro`
avant `colcon build`.

Pour vérifier le modèle réellement chargé par Gazebo (celui compilé dans `install/`) :

```bash
grep -E "odometry_source|wheel_separation|<mu1>|<mu2>" \
  ~/ros2_ws/install/limo_description/share/limo_description/urdf/limo_four_diff.xacro
```

Pour comparer des résultats, ne pas recompiler `limo_description` avec d'autres valeurs : le
modèle doit rester identique pour tous les essais. Les effets de `odometry_source` sur la
mesure sont expliqués dans [`ISO_EVALUATION.md`](ISO_EVALUATION.md#pourquoi-mesurer-la-pose-réelle-).
