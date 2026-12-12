<div align="center">

# 🎯 Better Active Learning Method — Object Detection

**Active Learning en boucle fermée par prédiction de loss multi-modale pour la détection d'objets (`RF-DETR` & `YOLOv12`) sur PASCAL VOC 2007.**

[![Python](https://img.shields.io/badge/Python-3.12+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![RF-DETR](https://img.shields.io/badge/Model-RF--DETR%20(DINOv2)-6C47FF?style=for-the-badge)](scripts/RF_DETR/README.md)
[![YOLOv12](https://img.shields.io/badge/Model-YOLOv12n-00B4D8?style=for-the-badge)](scripts/yolov12/README.md)
[![Dataset](https://img.shields.io/badge/Benchmark-PASCAL%20VOC%202007-2ECC71?style=for-the-badge)](#1-préparation-des-données-pascal-voc-2007)

[Présentation](#-vue-densemble) •
[Architecture](#-architecture-du-pipeline) •
[Résultats](#-résultats-comparatifs-voc-2007) •
[Structure](#-structure-du-dépôt) •
[Installation](#-installation) •
[Démarrage rapide](#-démarrage-rapide) •
[Guide détaillé](#-guide-pas-à-pas)

</div>

---

## 🌟 Vue d'ensemble

L'annotation d'images pour la détection d'objets est coûteuse et lente. Les stratégies naïves d'Active Learning (entropie simple ou marge de confiance) échouent souvent à capturer les **erreurs de localisation**, les **faux négatifs** et la **redondance entre images sélectionnées**.

Ce dépôt implémente un pipeline complet, reproductible et automatisé d'**Active Learning par prédiction de loss** qui :

1. **Entraîne un détecteur** (**RF-DETR** à backbone DINOv2 NMS-free ou **YOLOv12n** anchor-free) sur un petit jeu labellisé initial (`200 train / 50 val` sur **PASCAL VOC 2007**, 9 963 images, 20 classes).
2. **Extrait des features 100 % *label-free* adaptées à l'architecture** de chaque détecteur, couplées aux **losses exactes par image** (`box`, `cls`, `giou`/`dfl`, `total`).
3. **Entraîne un réseau profond multi-branches (`LossPredictorNet`)** par validation croisée (K-Fold) avec une **loss de ranking intra-split (`IntraSplitMultiTaskRankingLoss`)** qui élimine le biais de mémorisation entre `train` et `val`.
4. **Sélectionne les meilleures images du pool non labellisé (`test`)** en combinant **loss prédite** et **diversité dans l'espace latent** (mode `hybrid` / k-Center), puis les injecte automatiquement dans `train` / `val` pour le round suivant.
5. **Journalise automatiquement chaque round** dans des fichiers CSV horodatés (`mAP50-95`, `mAP50`, `mAP75`, `P/R/F1`, AP par classe, Spearman $\rho$, lift Top-10%, efficacité Oracle).

---

## 🧠 Architecture du pipeline

```mermaid
flowchart LR
    A["1. PASCAL VOC 2007<br/>download_voc2007.py"] --> B["2. Split initial<br/>split_dataset.py<br/>(200 train / 50 val / 9713 test)"]
    B --> C["3. Détecteur<br/>RF-DETR ou YOLOv12"]
    C --> D["4. Extraction Features & Loss<br/>extract_features_and_loss.py<br/>(.npz label-free + pertes exactes)"]
    D --> E["5. Loss Predictor (K-Fold)<br/>train_loss_predictor.py<br/>(Ranking intra-split + Ensemble)"]
    E --> F["6. Sélection & Dispatch<br/>dispatch_selected_test.py<br/>(Hybride: Loss + Diversité)"]
    F -- "+K images / round<br/>(80% train, 20% val)" --> C
```

### Comparaison des deux pipelines intégrés

Les deux modèles partagent **strictement le même format de dataset** (`data/data.yaml`, même split initial) et le **même protocole d'évaluation** (`DetMetrics` + CSV), permettant une comparaison scientifique équitable :

| Caractéristique | Pipeline **RF-DETR** ([docs](scripts/RF_DETR/README.md)) | Pipeline **YOLOv12** ([docs](scripts/yolov12/README.md)) |
|---|---|---|
| **Architecture détecteur** | Backbone **DINOv2** + `MultiScaleProjector` + décodeur Transformer déformable, **NMS-free** | Backbone CNN + Attention (`yolo12n`), tête découplée anchor-free + DFL + NMS |
| **Variantes supportées** | `nano` (384px, défaut), `small` (512px), `base` (560px), `medium` (576px), `large` (704px) | `yolo12n` (640px, défaut) ou tout checkpoint `.pt` |
| **Loss exacte par image** | `SetCriterion` (appariement Hongrois 1-to-1) : `box_l1` + `cls_ce` (IA-BCE) + `giou` sur **`enc` + `aux` + `final`** | `v8DetectionLoss` (Task-Aligned Assigner) : `box` (CIoU) + `cls` (BCE) + `dfl` |
| **Features *label-free*** | **141 features natives RF-DETR** (8 familles) + `P3/P4/P5` + embeddings décodeur `emb_hs` | **110 features natives YOLO** (7 familles) + embeddings Neck `P3/P4/P5` |
| **Spécificités clés** | Énergie focale IA-BCE multi-étages, drift L1/GIoU `enc→aux→final`, spectre UQ-DETR & variance Cal-DETR, TTA Hongrois (`final`+`enc`), `MSDeformAttn` & nouveauté `hs`, saillance DINOv2 | Entropie DFL native sur les 4 bords, pré-NMS gray-zone, TTA H-Flip, clusters NMS, nouveauté k-NN Neck & proxy BADGE |
| **Logs CSV** | [`performances_rf_detr.csv`](performances_rf_detr.csv) | [`scripts/yolov12/performances.csv`](scripts/yolov12/performances.csv) |

---

## 📊 Résultats comparatifs (VOC 2007)

Mesures réelles enregistrées sur le pool de test complet (~9 500 – 9 713 images PASCAL VOC 2007) :

| Modèle | Images labellisées | `mAP50-95` | `mAP50` | `F1` | Spearman $\rho$ Prédicteur (`test`) | Efficacité Oracle Top-10% |
|---|---:|---:|---:|---:|---:|---:|
| **YOLOv12n** | 250 | `0.325` | `0.525` | `0.491` | `0.500` | `64.3%` |
| **YOLOv12n** | 450 | `0.388` | `0.607` | `0.589` | `0.547` | `68.9%` |
| **YOLOv12n** | 950 | `0.458` | `0.687` | `0.645` | `0.535` | `69.9%` |
| **RF-DETR Nano** *(features v1)* | 250 | `0.612` | `0.772` | `0.733` | `0.462` | `51.3%` |
| **RF-DETR Nano** *(features v1)* | 450 | `0.669` | `0.835` | `0.786` | `0.536` | `58.4%` |
| **RF-DETR Nano** *(141 features natives v2)* | **250** | **`0.610`** | **`0.772`** | **`0.732`** | **`0.610`** *(+0.148 !)* | **`59.3%`** |

> [!TIP]
> Le passage aux **141 features natives RF-DETR** (exploitant les 3 étages `enc`/`aux`/`final` qui représentent 71,6 % de la loss `SetCriterion`, la nouveauté dans l'espace des requêtes du décodeur `emb_hs`, l'appariement Hongrois en TTA et la saillance DINOv2) fait bondir la corrélation de Spearman sur l'ensemble du test de **`0.462` à `0.610`** dès le tout premier round (`250` images labellisées).

---

## 📁 Structure du dépôt

```text
better_active_learning_method/
├── README.md                                           # Documentation principale (ce fichier)
├── .gitignore                                          # Exclut datasets/, data/, runs/, poids et .venv/
├── performances_rf_detr.csv                            # Historique des rounds Active Learning (RF-DETR)
├── performances_rf_detr_per_class.csv                  # Détail AP50-95 / P / R par classe (RF-DETR)
│
├── scripts/
│   ├── RF_DETR/                                        # 🟣 Pipeline complet RF-DETR (recommandé)
│   │   ├── README.md                                   # Documentation détaillée RF-DETR
│   │   ├── download_voc2007.py                         # Téléchargement & conversion VOC 2007 -> YOLO
│   │   ├── split_dataset.py                            # Split reproductible train / val / test
│   │   ├── run_active_learning_loop.sh                 # Boucle Active Learning automatisée
│   │   ├── training/
│   │   │   └── train_rf_detr.py                        # Entraînement RF-DETR (EMA, early stopping, best.pth)
│   │   └── active_learning/
│   │       ├── extract_features_and_loss.py            # 141 features natives RF-DETR + SetCriterion exact
│   │       ├── train_loss_predictor.py                 # LossPredictorNet K-Fold + ranking intra-split + plots
│   │       ├── dispatch_selected_test.py               # Sélection (topk/diversity/hybrid) + dispatch train/val
│   │       └── metrics_logger.py                       # Logger CSV unifié & métriques de rang
│   │
│   └── yolov12/                                        # 🔵 Pipeline complet YOLOv12n (baseline)
│       ├── README.md                                   # Documentation détaillée YOLOv12
│       ├── download_voc2007.py
│       ├── split_dataset.py
│       ├── run_active_learning_loop.sh
│       ├── performances.csv                            # Historique des rounds Active Learning (YOLOv12)
│       ├── performances_per_class.csv                  # Détail AP par classe (YOLOv12)
│       ├── training/
│       │   └── train_yolo12n.py                        # Entraînement YOLOv12n (Ultralytics)
│       └── active_learning/
│           ├── extract_features_and_loss.py            # 110 features natives YOLO + v8DetectionLoss exact
│           ├── train_loss_predictor.py
│           ├── dispatch_selected_test.py
│           └── metrics_logger.py
│
├── datasets/                                           # (généré, ignoré par Git) VOC 2007 brut
├── data/                                               # (généré, ignoré par Git) split actif + .npz
└── runs/                                               # (généré, ignoré par Git) poids, logs & graphiques
```

---

## ⚙️ Installation

### Prérequis
- **Linux** avec **Python 3.12+** (les étapes 1 et 2 n'utilisent que la bibliothèque standard Python).
- **GPU NVIDIA** recommandé avec CUDA (ex. PyTorch `cu128` pour RTX 40xx/50xx).

### Création de l'environnement virtuel (recommandé avec `uv`)

```bash
# 1. Créer et activer l'environnement Python 3.12
uv venv --python 3.12 .venv
source .venv/bin/activate

# 2. Installer PyTorch (CUDA 12.8 — adapter cu121/cu124/cu128 selon votre GPU)
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 3. Installer RF-DETR, Ultralytics (YOLOv12 + DetMetrics), et les utilitaires scientifiques
uv pip install "rfdetr[train]" ultralytics numpy scipy matplotlib pyyaml
```

> [!NOTE]
> Les scripts shell `run_active_learning_loop.sh` détectent automatiquement `.venv/bin/python` s'il est présent à la racine du dépôt.

---

## 🚀 Démarrage rapide

### 1. Préparation des données (PASCAL VOC 2007)

À exécuter **une seule fois** (le dataset `data/` est partagé à l'identique entre RF-DETR et YOLOv12) :

```bash
# Télécharger & convertir PASCAL VOC 2007 (9 963 images, 20 classes) -> datasets/voc2007/
python scripts/RF_DETR/download_voc2007.py

# Générer le split initial reproductible : 200 train / 50 val / 9 713 test -> data/
python scripts/RF_DETR/split_dataset.py --train-count 200 --val-count 50 --seed 42
```

### 2. Lancer la boucle complète d'Active Learning

#### Option A — Pipeline **RF-DETR** (recommandé)

```bash
bash scripts/RF_DETR/run_active_learning_loop.sh \
    --model nano \
    --batch 8 \
    --grad-accum 2 \
    --epochs 80 \
    --patience 15 \
    --select-count 100 \
    --strategy hybrid \
    --max-rounds 10
```

#### Option B — Pipeline **YOLOv12n**

```bash
bash scripts/yolov12/run_active_learning_loop.sh \
    --epochs 100 \
    --batch 16 \
    --select-count 100 \
    --strategy hybrid \
    --max-rounds 10
```

> **Arrêt propre :** un `Ctrl+C` (ou la suppression de `--max-rounds` pour tourner en continu) stoppe proprement la boucle en fin de round ou immédiatement sans corrompre les CSV.

#### Principales options communes de `run_active_learning_loop.sh`

| Option | Défaut (RF-DETR / YOLO) | Description |
|---|---:|---|
| `--model` | `nano` *(RF-DETR)* | Variante RF-DETR (`nano`, `small`, `base`, `medium`, `large`) |
| `--epochs` / `--patience` | `80 / 15` *(RF-DETR)* · `100 / 30` *(YOLO)* | Époques max et early stopping du détecteur |
| `--batch` / `--extract-batch` | `8 / 16` *(RF-DETR)* · `16 / 32` *(YOLO)* | Taille de batch d'entraînement et d'extraction GPU |
| `--predictor-epochs` / `--n-folds` | `120` / `5` | Époques et nombre de folds CV pour `LossPredictorNet` |
| `--select-count` | `100` | Nombre d'images sélectionnées dans `test` par round (`80% train / 20% val`) |
| `--strategy` | `hybrid` | Stratégie de sélection : `topk`, `diversity` ou `hybrid` (Top-M × k-Center) |
| `--no-tta` | *(désactivé)* | Désactive la passe TTA H-Flip lors de l'extraction (~2× plus rapide) |
| `--eval-test-labels` | *(activé)* | Évalue `mAP`, `F1` et Spearman réel sur `test` (désactiver avec `--no-eval-test-labels` en production sans labels) |
| `--max-rounds` | `0` *(infini)* | Nombre maximum de rounds d'Active Learning à exécuter |

---

## 🛠️ Guide pas à pas (exécution manuelle)

Chaque étape de la boucle peut être exécutée indépendamment pour déboguer, faire des ablations ou tester une nouvelle stratégie.

<details open>
<summary><b>🟣 Exemple complet pas à pas avec RF-DETR</b></summary>

```bash
# Étape 1 : Entraîner RF-DETR sur data/{train,val}
python scripts/RF_DETR/training/train_rf_detr.py \
    --model nano --epochs 80 --batch 8 --grad-accum 2 --patience 15 \
    --data-dir data --project runs/rf_detr/training --name rf_detr

# Étape 2a : Extraire les 141 features + pertes exactes sur train + val
python scripts/RF_DETR/active_learning/extract_features_and_loss.py \
    --weights runs/rf_detr/training/rf_detr/weights/best.pth \
    --data-dir data --splits train val \
    --out data/al_features_rf_detr_trainval.npz --no-metrics-csv

# Étape 2b : Extraire les features sur le pool non labellisé test (avec référence train)
# (Omettre --no-labels en mode benchmark pour logger mAP50-95 et Spearman réel sur test)
python scripts/RF_DETR/active_learning/extract_features_and_loss.py \
    --weights runs/rf_detr/training/rf_detr/weights/best.pth \
    --data-dir data --splits test --no-labels \
    --ref-npz data/al_features_rf_detr_trainval.npz \
    --out data/al_features_rf_detr_test.npz

# Étape 3 : Entraîner le Loss Predictor (5-fold CV + prédictions ensemble sur test)
python scripts/RF_DETR/active_learning/train_loss_predictor.py \
    --trainval-npz data/al_features_rf_detr_trainval.npz \
    --test-npz data/al_features_rf_detr_test.npz \
    --epochs 120 --n-folds 5 --out-dir runs/rf_detr/loss_predictor

# Étape 4 : Sélectionner 100 images (hybride) et les déplacer de test -> train (80) / val (20)
python scripts/RF_DETR/active_learning/dispatch_selected_test.py \
    --predictions-csv runs/rf_detr/loss_predictor/test_predictions.csv \
    --features-npz data/al_features_rf_detr_test.npz \
    --data-dir data --count 100 --train-ratio 0.8 --strategy hybrid
```

</details>

<details>
<summary><b>🔵 Exemple complet pas à pas avec YOLOv12n</b></summary>

```bash
# Étape 1 : Entraîner YOLOv12n
python scripts/yolov12/training/train_yolo12n.py \
    --data data/data.yaml --epochs 100 --batch 16 --imgsz 640

# Étape 2 : Extraire les features + pertes exactes (train+val puis test)
python scripts/yolov12/active_learning/extract_features_and_loss.py \
    --weights runs/training/yolo12n/weights/best.pt \
    --data-dir data --splits train val \
    --out data/al_features_trainval.npz --no-metrics-csv

python scripts/yolov12/active_learning/extract_features_and_loss.py \
    --weights runs/training/yolo12n/weights/best.pt \
    --data-dir data --splits test --no-labels \
    --ref-npz data/al_features_trainval.npz \
    --out data/al_features_test.npz

# Étape 3 : Entraîner le Loss Predictor
python scripts/yolov12/active_learning/train_loss_predictor.py \
    --trainval-npz data/al_features_trainval.npz \
    --test-npz data/al_features_test.npz \
    --epochs 120 --n-folds 5 --out-dir runs/active_learning/loss_predictor

# Étape 4 : Sélectionner et dispatcher 100 images de test -> train/val
python scripts/yolov12/active_learning/dispatch_selected_test.py \
    --predictions-csv runs/active_learning/loss_predictor/test_predictions.csv \
    --features-npz data/al_features_test.npz \
    --data-dir data --count 100 --train-ratio 0.8 --strategy hybrid
```

</details>

---

## 🔍 Détails techniques clés

### 1. Extraction de features natives RF-DETR (141 features, 8 familles)
Dans [`scripts/RF_DETR/active_learning/extract_features_and_loss.py`](scripts/RF_DETR/active_learning/extract_features_and_loss.py), chaque image passe en batch sur GPU (avec hooks légers sur `encoder`, `projector`, `decoder` et `MSDeformAttn`) pour produire :
- **Énergie focale IA-BCE & Surprisal multi-étages** (`enc`, `aux`, `final`) : reproduit analytiquement les termes positifs et négatifs (`-p² log(1-p)` sur les requêtes non appariées / doublons Hongrois / classes rivales) divisés par l'effectif doux estimé $\hat{N}_{\text{obj}}$.
- **Drift L1 `(cx, cy, w, h)` & GIoU inter-étages** : mesure directement les déplacements des boîtes entre propositions encodeur, couches auxiliaires et couche finale (miroir direct des termes `5 * L1 + 2 * GIoU`).
- **Trajectoires UQ-DETR & variance Cal-DETR** : écart foreground/background du spectre des 300 requêtes, masse de queue, propositions encodeur supprimées par le décodeur, variance des logits bruts et flips de classe inter-couches.
- **TTA Horizontal-Flip avec appariement Hongrois** (`scipy.optimize.linear_sum_assignment`) : résout le couplage optimal 1-to-1 entre vue originale et vue retournée sur **`final` ET `enc_outputs`** sans passe GPU supplémentaire.
- **Internes Transformer & saillance DINOv2** : norme/drift des requêtes du décodeur (`hs`), entropie & dispersion inter-têtes de la cross-attention déformable (`MSDeformAttn`), et **saillance DINOv2 hors boîtes détectées** pour repérer les faux négatifs.
- **Double nouveauté latente** : distance cosinus k-NN sur le neck (`P4+P5`) **et** dans l'espace centré-objet des requêtes du décodeur (`emb_hs`, qui triple la corrélation par rapport au GAP global).

### 2. Prédicteur de loss (`LossPredictorNet`) & Ranking Intra-Split
- **Architecture multi-branches** : encodeur attentionnel multi-échelles (`P3`/`P4`/`P5`) + MLP résiduel à porte douce sur les features tabulaires + encodeur du profil de classes → prédiction multi-tâches `(total, box, cls, giou/dfl)`.
- **`IntraSplitMultiTaskRankingLoss`** : compare uniquement les paires issues du **même split** (`train` vs `train`, `val` vs `val`) afin d'empêcher le réseau d'apprendre le décalage d'overfitting entre `train` et `val`, tout en maximisant directement la corrélation de rang de Spearman $\rho$.

### 3. Sélection & Dispatch (`dispatch_selected_test.py`)
- **`topk`** : sélectionne les $K$ images de plus haute loss prédite.
- **`diversity`** : échantillonnage k-Center (farthest-point) sur les embeddings latents normalisés.
- **`hybrid`** *(défaut)* : pré-filtre les $M = \text{ratio} \times K$ images les plus incertaines, puis applique k-Center pondéré pour garantir **haute difficulté + faible redondance**.
- Sauvegarde l'historique exact de chaque round dans `data/al_dispatch_history.jsonl` (permettant le suivi automatique du numéro de round).

---

## 📈 Artefacts & suivis générés

À chaque round, le pipeline produit automatiquement :

- **Métriques tabulaires** :
  - [`performances_rf_detr.csv`](performances_rf_detr.csv) & [`performances_rf_detr_per_class.csv`](performances_rf_detr_per_class.csv) *(RF-DETR)*
  - [`scripts/yolov12/performances.csv`](scripts/yolov12/performances.csv) & [`scripts/yolov12/performances_per_class.csv`](scripts/yolov12/performances_per_class.csv) *(YOLOv12)*
- **Visualisations diagnostiques** (dans `runs/rf_detr/loss_predictor/` ou `runs/active_learning/loss_predictor/`) :
  - `spearman_per_epoch.png` : évolution du Spearman $\rho$ par époque et par fold.
  - `moving_average_sorted_oof.png` & `moving_average_sorted_test.png` : moyenne glissante de la loss réelle triée par loss prédite vs oracle.
  - `test_predictions.csv` / `test_predictions.npz` : classement complet du pool `test` avec incertitude inter-folds.

---

## 📚 Documentations spécialisées

Pour la référence complète des arguments CLI et détails propres à chaque détecteur :
- 🟣 **[Documentation RF-DETR (`scripts/RF_DETR/README.md`)](scripts/RF_DETR/README.md)**
- 🔵 **[Documentation YOLOv12 (`scripts/yolov12/README.md`)](scripts/yolov12/README.md)**
