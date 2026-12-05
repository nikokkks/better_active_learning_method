# Better Active Learning Method — Object Detection (RF-DETR)

Pipeline d'**Active Learning pour la détection d'objets** basé sur la **prédiction de loss** à partir d'un détecteur **RF-DETR** (Roboflow, backbone **DINOv2**, NMS-free) entraîné sur **PASCAL VOC 2007**.

L'objectif est de dépasser les approches naïves d'Active Learning en combinant :
1. Un benchmark standard, rapide à entraîner et reproductible (**PASCAL VOC 2007**, 9 963 images, 20 classes), lu **nativement** par RF-DETR au format `data/data.yaml` (identique au pipeline YOLOv12 pour une comparaison à split strictement égal).
2. Un extracteur complet de **7 familles de features 100 % label-free** issues de RF-DETR (embeddings multi-échelles DINOv2 + `MultiScaleProjector` `P3/P4/P5`, incertitude IA-BCE / Sigmoid multi-label, **incertitude de localisation native inter-couches** `enc_outputs`/`aux_outputs` → `final`, consistance épistémique **TTA H-Flip**, compétition entre queries & géométrie, nouveauté cosinus k-NN / proxy BADGE, complexité image) couplées aux **losses RF-DETR exactes par image** (`SetCriterion` avec matching hongrois : `total`, `box` L1, `cls` IA-BCE, `giou`).
3. Un modèle de **Deep Learning multi-branches** (`YOLOLossPredictorNet`) entraîné sur `train + val` avec une **loss de ranking intra-split** (pour neutraliser le décalage d'overfitting entre `train` et `val`), évalué par **Spearman $\rho$ à chaque époque** et diagnostiqué par **moyenne glissante (Moving Average)** sur les images triées selon la loss prédite vs la loss réelle.

---

## Vue d'ensemble du pipeline

```mermaid
flowchart LR
    A["1. download_voc2007.py<br/>datasets/voc2007/"] --> B["2. split_dataset.py<br/>data/{train,val,test}"]
    B --> C["3. train_rf_detr.py<br/>runs/rf_detr/training/rf_detr/weights/best.pth"]
    C --> D["4. extract_features_and_loss.py<br/>data/al_features_rf_detr_*.npz"]
    D --> E["5. train_loss_predictor.py<br/>runs/rf_detr/loss_predictor/ (Spearman + MA + test_predictions.npz)"]
```

---

## Arborescence du projet

```text
better_active_learning_method/
├── .gitignore
├── scripts/
│   └── RF_DETR/
│       ├── README.md                               # Documentation du pipeline RF-DETR
│       ├── download_voc2007.py                     # Étape 1 : téléchargement & conversion VOC 2007 -> YOLO
│       ├── split_dataset.py                        # Étape 2 : reset & split reproductible (200/50/reste)
│       ├── run_active_learning_loop.sh             # Boucle continue Active Learning (étapes 3 -> 6)
│       ├── training/
│       │   └── train_rf_detr.py                    # Étape 3 : entraînement RF-DETR (EMA + best.pth)
│       └── active_learning/
│           ├── extract_features_and_loss.py        # Étape 4 : extraction features + losses SetCriterion -> .npz
│           ├── train_loss_predictor.py             # Étape 5 : prédicteur de loss DL + Spearman + graphiques MA
│           ├── dispatch_selected_test.py           # Étape 6 : sélection & dispatch test -> train/val
│           └── metrics_logger.py                   # Journalisation CSV des performances & métriques
├── datasets/                                       # (ignoré par Git) VOC 2007 brut au format YOLO
├── data/                                           # (ignoré par Git) split actif + fichiers .npz
└── runs/                                           # (ignoré par Git) poids, métriques et visualisations
```

---

## Prérequis & Environnement Python

Les étapes 1 et 2 fonctionnent avec la bibliothèque standard Python 3.  
Les étapes 3, 4 et 5 nécessitent `torch` (CUDA), `rfdetr[train]`, `ultralytics` (pour le calcul identique `DetMetrics`), `numpy` et `matplotlib`.

Exemple de création d'un environnement virtuel avec `uv` (Python 3.12 + PyTorch CUDA pour GPU NVIDIA récent) :

```bash
uv venv .venv --python 3.12
source .venv/bin/activate

# PyTorch CUDA (adapter cu128 selon votre GPU/driver, ex. RTX 5060 -> cu128)
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install "rfdetr[train]" ultralytics numpy matplotlib
```

---

## Recensement complet des commandes

### Étape 1 — Télécharger et convertir PASCAL VOC 2007 (format YOLO)

Télécharge les archives `VOCtrainval_06-Nov-2007.zip` (5 011 images) et `VOCtest_06-Nov-2007.zip` (4 952 images), convertit les annotations XML en labels normalisés (en filtrant `difficult=1`), nettoie les archives temporaires et génère les configurations YAML lues nativement par RF-DETR (`dataset_file="yolo"`).

```bash
# Téléchargement par défaut dans datasets/voc2007/
python3 scripts/RF_DETR/download_voc2007.py

# Options disponibles
python3 scripts/RF_DETR/download_voc2007.py --out datasets/voc2007 --keep-raw
```

**Sorties :** `datasets/voc2007/{images,labels}/{train,val,test}`, `datasets/voc2007/voc2007.yaml`, `datasets/voc2007/voc2007_trainval.yaml`.

---

### Étape 2 — Générer un split aléatoire reproductible (`data/train`, `data/val`, `data/test`)

Supprime intégralement les anciennes données copiées dans `data/{train,val,test}` (ainsi que les caches `*.cache`), puis copie un nouveau tirage reproductible à partir de `datasets/voc2007` (**200** `train`, **50** `val`, **9 713** `test` par défaut).

```bash
# Split par défaut (200 train, 50 val, 9 713 test, graine 42)
python3 scripts/RF_DETR/split_dataset.py --seed 42

# Changer la graine (nettoie automatiquement l'ancien split avant de recopier)
python3 scripts/RF_DETR/split_dataset.py --seed 123

# Personnaliser les tailles de split
python3 scripts/RF_DETR/split_dataset.py --seed 42 --n-train 200 --n-val 50 --source datasets/voc2007 --dest data
```

**Sorties :** `data/{train,val,test}/{images,labels}`, `data/data.yaml`, `data/split_info.json`.

---

### Étape 3 — Entraîner RF-DETR et sauvegarder la meilleure époque

Entraîne **RF-DETR** (`nano` par défaut : 384 px ; variantes disponibles : `nano`, `small`, `base`, `medium`, `large`) sur `data/train` et `data/val` via `data/data.yaml`, suit les poids standards + **EMA**, applique l'early stopping et sauvegarde automatiquement `weights/best.pth` (issu de `checkpoint_best_total.pth`) selon **`mAP50-95`**.

```bash
# Entraînement standard RF-DETR Nano (100 époques, 384px, batch=8 x grad_accum=2 -> 16, patience=15)
python scripts/RF_DETR/training/train_rf_detr.py

# Entraînement personnalisé avec copie du meilleur modèle vers un chemin fixe
python scripts/RF_DETR/training/train_rf_detr.py \
  --data data/data.yaml \
  --model nano \
  --epochs 100 \
  --batch 8 \
  --grad-accum-steps 2 \
  --lr 1e-4 \
  --lr-encoder 1.5e-4 \
  --patience 15 \
  --seed 42 \
  --project runs/rf_detr/training \
  --name rf_detr \
  --exist-ok \
  --best-out runs/rf_detr/training/best_rf_detr.pth

# Variante RF-DETR Small (512px, batch=4 x grad_accum=4 pour 8 Go VRAM)
python scripts/RF_DETR/training/train_rf_detr.py --model small --batch 4 --grad-accum-steps 4 --exist-ok
```

**Sorties :**
- `runs/rf_detr/training/rf_detr/weights/best.pth` (meilleure époque EMA/régulier selon `mAP50-95`)
- `runs/rf_detr/training/rf_detr/checkpoint_best_total.pth`
- `runs/rf_detr/training/rf_detr/metrics.csv`
- `runs/rf_detr/training/rf_detr/best_epoch_summary.json`

---

### Étape 4 — Extraire les features SOTA + losses exactes par image (`.npz`)

Extrait **110 features tabulaires label-free** (7 familles : embeddings multi-échelles DINOv2 + `MultiScaleProjector` `P3/P4/P5`, incertitude IA-BCE / Sigmoid pré/post-filtrage, incertitude de localisation native inter-couches `enc_outputs`/`aux_outputs` → `final`, consistance TTA H-Flip, compétition entre queries & géométrie, nouveauté k-NN cosinus leave-one-out / BADGE-proxy, complexité image), les embeddings `emb_p3`/`emb_p4`/`emb_p5`, `class_max_conf` et les losses exactes `SetCriterion` (`y_loss_total`, `y_loss_box` [L1], `y_loss_cls` [IA-BCE], `y_loss_giou` [GIoU, alias `y_loss_dfl`]).

```bash
# 4a. Extraire train + val AVEC les losses réelles (pour entraîner le prédicteur de loss)
python scripts/RF_DETR/active_learning/extract_features_and_loss.py \
  --weights runs/rf_detr/training/rf_detr/weights/best.pth \
  --data-dir data \
  --splits train val \
  --batch-size 16 \
  --workers 4 \
  --out data/al_features_rf_detr_trainval.npz

# 4b. Extraire le pool test SANS labels (mode Active Learning réel)
python scripts/RF_DETR/active_learning/extract_features_and_loss.py \
  --weights runs/rf_detr/training/rf_detr/weights/best.pth \
  --data-dir data \
  --splits test \
  --no-labels \
  --batch-size 16 \
  --workers 4 \
  --ref-npz data/al_features_rf_detr_trainval.npz \
  --out data/al_features_rf_detr_test.npz

# 4c. Mode benchmark : extraire test AVEC losses réelles + évaluation complète (mAP50-95, mAP50, mAP75, P/R/F1, Spearman) loguée itérativement dans performances_rf_detr.csv
python scripts/RF_DETR/active_learning/extract_features_and_loss.py \
  --weights runs/rf_detr/training/rf_detr/weights/best.pth \
  --data-dir data \
  --splits test \
  --batch-size 16 \
  --workers 4 \
  --ref-npz data/al_features_rf_detr_trainval.npz \
  --out data/al_features_rf_detr_test_eval.npz
```

> **Options de vitesse :** ajustez `--batch-size` (défaut `16`) et `--workers` (défaut `4`) selon la VRAM/CPU disponibles ; ajoutez `--no-tta` pour désactiver la passe H-Flip (inférence 2× plus rapide).
>
> **Suivi itératif des performances (`performances_rf_detr.csv`) :** lors de l'extraction sur `test` avec labels (ou sur tout split labellisé si `--metrics-csv <chemin>` est précisé), le script calcule en une seule passe l'ensemble des métriques de détection `DetMetrics` (`mAP50_95`, `mAP50`, `mAP75`, `precision`, `recall`, `f1`, `fitness`, AP par classe, P/R/F1 par image à `conf >= 0.25` — strictement comparables à YOLOv12), les statistiques de loss (`total/box/cls/giou`) et les corrélations **Spearman $\rho$**, puis ajoute une nouvelle ligne (`run_id` incrémenté automatiquement) dans `performances_rf_detr.csv` ainsi que le détail par classe dans `performances_rf_detr_per_class.csv`. Lorsque `train_loss_predictor.py` tourne ensuite sur le même `--test-npz`, il complète automatiquement la ligne correspondante dans `performances_rf_detr.csv` avec les scores `predictor_*` (Spearman $\rho$ OOF & Test, Pearson $r$, Kendall $\tau$, lift Top-10%, efficacité vs Oracle). Utilisez `--no-metrics-csv` pour désactiver l'écriture CSV.

**Contenu du `.npz` :** `X_tabular`, `feature_names`, `emb_p3`, `emb_p4`, `emb_p5`, `class_max_conf`, `y_loss_total`, `y_loss_box`, `y_loss_cls`, `y_loss_giou`, `y_loss_dfl` (alias de `y_loss_giou`), `num_gt_boxes`, `image_ids`, `splits`, `metadata_json` (incluant `evaluation_metrics` et `per_class_metrics`).

---

### Étape 5 — Entraîner le modèle Deep Learning prédicteur de loss (`train + val` → `test`)

Entraîne `YOLOLossPredictorNet` en validation croisée stratifiée (`K=5` folds par défaut) avec **ranking intra-split**, affiche le **score Spearman $\rho$ à chaque époque**, génère les **courbes de Moving Average glissante** (données triées par loss prédite vs loss réelle / Oracle) et produit les prédictions d'ensemble sur `test`.

```bash
# Entraînement 5-fold sur train+val + prédictions d'ensemble sur test
python scripts/RF_DETR/active_learning/train_loss_predictor.py \
  --trainval-npz data/al_features_rf_detr_trainval.npz \
  --test-npz data/al_features_rf_detr_test.npz \
  --epochs 120 \
  --batch-size 64 \
  --lr 1e-3 \
  --n-folds 5 \
  --seed 42 \
  --out-dir runs/rf_detr/loss_predictor

# Mode benchmark avec évaluation complète + Moving Average sur le test labellisé
python scripts/RF_DETR/active_learning/train_loss_predictor.py \
  --trainval-npz data/al_features_rf_detr_trainval.npz \
  --test-npz data/al_features_rf_detr_test_eval.npz \
  --epochs 120 \
  --n-folds 5 \
  --ma-window 200 \
  --out-dir runs/rf_detr/loss_predictor_benchmark

# Mode simple 1-fold (train -> val) sans K-fold
python scripts/RF_DETR/active_learning/train_loss_predictor.py \
  --trainval-npz data/al_features_rf_detr_trainval.npz \
  --n-folds 1 \
  --epochs 120 \
  --out-dir runs/rf_detr/loss_predictor_1fold
```

**Sorties dans `runs/rf_detr/loss_predictor/` :**
- `fold_{1..K}_best.pt` : meilleurs checkpoints par fold (sélectionnés selon Spearman $\rho$ sur validation)
- `spearman_per_epoch.png` : évolution du score Spearman $\rho$ et des losses à chaque époque
- `moving_average_sorted_oof.png` & `moving_average_sorted_yolo_val.png` : moyenne glissante de la loss réelle triée par loss prédite vs Oracle + courbe de capture Top-$K$%
- `moving_average_sorted_test.png` : même diagnostic sur `test` (si le `.npz` de test contient les losses réelles)
- `test_predictions.npz` : scores de loss prédits (`pred_loss_total`, `pred_loss_total_std`, `box/cls/dfl`), losses réelles (`y_loss_*_true`) et `sorted_desc_indices`
- `test_predictions.csv` : tableau trié par `pred_loss_total` décroissant (`rank`, `image_id`, losses prédites et réelles)
- `history_and_metrics.json` : historique complet par époque et résumé des métriques

---

### Étape 6 — Sélectionner 100 images de `test` et les dispatcher dans `data/train` et `data/val`

Sélectionne les 100 images de `data/test` les plus informatives à partir de `test_predictions.npz` (ou `test_predictions.csv`), les déplace vers `data/train` et `data/val` (par défaut **80 `train` / 20 `val`** stratifiés par loss prédite pour conserver le ratio initial 200/50), nettoie les caches `*.cache`, met à jour `data/data.yaml` et journalise le cycle dans `data/dispatch_history.json`.

```bash
# Sélection Top-100 par loss prédite -> 80 train + 20 val (stratifié par difficulté)
python scripts/RF_DETR/active_learning/dispatch_selected_test.py \
  --predictions runs/rf_detr/loss_predictor/test_predictions.csv \
  --data-dir data \
  --n-select 100 \
  --val-ratio 0.20

# Sélection hybride (Top-400 par loss prédite + diversité k-Center sur embeddings DINOv2+Projector P4+P5 -> 100 images)
python scripts/RF_DETR/active_learning/dispatch_selected_test.py \
  --predictions runs/rf_detr/loss_predictor/test_predictions.npz \
  --strategy hybrid \
  --test-features-npz data/al_features_rf_detr_test.npz \
  --data-dir data \
  --n-select 100 \
  --val-ratio 0.20

# Aperçu sans déplacer aucun fichier (--dry-run)
python scripts/RF_DETR/active_learning/dispatch_selected_test.py \
  --predictions runs/rf_detr/loss_predictor/test_predictions.csv \
  --dry-run

# Baseline aléatoire (100 images tirées au hasard -> 80 train + 20 val)
python scripts/RF_DETR/active_learning/dispatch_selected_test.py \
  --predictions runs/rf_detr/loss_predictor/test_predictions.csv \
  --strategy random --seed 42
```

**Sorties :**
- Déplacement effectif des images & labels de `data/test` vers `data/train` (+80) et `data/val` (+20)
- Suppression automatique des caches `data/**/*.cache` et mise à jour de `data/data.yaml`
- `data/dispatch_history.json` : historique complet de chaque cycle d'Active Learning (IDs ajoutés, comptages avant/après, stats de loss)

---

## Exécution rapide bout-en-bout

```bash
# 1. Dataset & split initial (200 train / 50 val / 9 713 test)
python3 scripts/RF_DETR/download_voc2007.py
python3 scripts/RF_DETR/split_dataset.py --seed 42

# 2. Entraînement RF-DETR Nano (ou --model small --batch 4 --grad-accum-steps 4)
python scripts/RF_DETR/training/train_rf_detr.py --model nano --epochs 100 --batch 8 --grad-accum-steps 2 --exist-ok

# 3. Extraction des features & losses (.npz) en batch
python scripts/RF_DETR/active_learning/extract_features_and_loss.py \
  --weights runs/rf_detr/training/rf_detr/weights/best.pth \
  --splits train val \
  --batch-size 16 --workers 4 \
  --out data/al_features_rf_detr_trainval.npz

python scripts/RF_DETR/active_learning/extract_features_and_loss.py \
  --weights runs/rf_detr/training/rf_detr/weights/best.pth \
  --splits test \
  --batch-size 16 --workers 4 \
  --ref-npz data/al_features_rf_detr_trainval.npz \
  --out data/al_features_rf_detr_test_eval.npz

# 4. Entraînement du prédicteur de loss + export test_predictions.{npz,csv} + courbes Spearman & MA
python scripts/RF_DETR/active_learning/train_loss_predictor.py \
  --trainval-npz data/al_features_rf_detr_trainval.npz \
  --test-npz data/al_features_rf_detr_test_eval.npz \
  --epochs 120 --n-folds 5 --out-dir runs/rf_detr/loss_predictor

# 5. Dispatch des 100 images sélectionnées de test -> 80 train + 20 val (prêt pour le cycle RF-DETR suivant)
python scripts/RF_DETR/active_learning/dispatch_selected_test.py \
  --predictions runs/rf_detr/loss_predictor/test_predictions.csv \
  --data-dir data --n-select 100 --val-ratio 0.20

# Ou lancer toute la boucle (étapes 2 -> 5) en continu :
./scripts/RF_DETR/run_active_learning_loop.sh --model nano --extract-batch 16 --extract-workers 10
```
