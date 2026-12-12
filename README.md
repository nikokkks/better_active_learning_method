<div align="center">

# 🎯 Better Active Learning Method — Object Detection

**Active Learning *Shift-Proof* en boucle fermée par prédiction de loss multi-modale pour la détection d'objets (`RF-DETR` & `YOLOv12`) sur PASCAL VOC 2007.**

[![Python](https://img.shields.io/badge/Python-3.12+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![RF-DETR](https://img.shields.io/badge/RF--DETR-DINOv2%20Nano-6D28D9?style=for-the-badge)](scripts/RF_DETR/README.md)
[![Dataset](https://img.shields.io/badge/PASCAL%20VOC%202007-Frozen%20Test%202000-0284C7?style=for-the-badge)](#protocole-expérimental-anti-biais-4-split-frozen-test)

[![mAP50-95](https://img.shields.io/badge/mAP50--95%20(C3)-70.44%25%20%7C%20%2B1.21%20pts%20vs%20Random-059669?style=flat-square)](#comparaison-cycle-par-cycle-active-learning-vs-random)
[![mAP75](https://img.shields.io/badge/mAP75%20(C3)-78.16%25%20%7C%20%2B1.89%20pts%20vs%20Random-0284C7?style=flat-square)](#comparaison-cycle-par-cycle-active-learning-vs-random)
[![Recall](https://img.shields.io/badge/Recall%20(C3)-80.91%25%20%7C%20%2B3.29%20pts%20vs%20Random-6D28D9?style=flat-square)](#comparaison-cycle-par-cycle-active-learning-vs-random)
[![Per-Class](https://img.shields.io/badge/Classes%20gagnées-15%2F20%20mAP50--95%20%7C%2016%2F20%20mAP75-D97706?style=flat-square)](#analyse-par-classe-20-classes-pascal-voc-2007)

<br/>

[🏆 Benchmark 3 Cycles](#-benchmark-comparatif-sur-3-cycles--active-learning-vs-random) •
[📊 Analyse par classe](#analyse-par-classe-20-classes-pascal-voc-2007) •
[🔮 Prédicteur Shift-Proof](#performances-du-prédicteur-de-loss-shift-proof-ens_c_lse) •
[🧠 Architecture](#-architecture--méthodologie-shift-proof) •
[📁 Structure](#-structure-du-dépôt) •
[🔧 Installation](#-installation) •
[🚀 Reproduction](#-reproduire-le-benchmark-3-cycles)

</div>

---

## ✨ Synthèse des résultats (Cycle 3 — 800 images labellisées)

Évaluation stricte sur un **jeu de test gelé de 2 000 images (5 024 objets, 20 classes)**, à architecture et hyperparamètres rigoureusement identiques (**RF-DETR Nano 384 px**, `seed=42`) :

<div align="center">

| 🏆 `mAP50-95` (Global) | 🎯 `mAP75` (Haute IoU) | 🔎 `Recall` & Faux Négatifs | ⚡ Classes & Coût d'annotation |
| :---: | :---: | :---: | :---: |
| **`70.44%`** vs `69.23%` | **`78.16%`** vs `76.27%` | **`80.91%`** vs `77.61%` | **`15 / 20`** classes en `mAP50-95` |
| **`+1.21 pts`** vs Random | **`+1.89 pts`** vs Random | **`+3.29 pts`** vs Random | **`16 / 20`** classes en `mAP75` |
| Gain net C1→C3 : **`+9.80`** vs `+6.92` | Gain net C1→C3 : **`+11.00`** vs `+7.67` | **`−84` objets manqués** (`518` vs `602`) | **`−4.1%` boîtes train** (`1 390` vs `1 450`) |

</div>

> [!IMPORTANT]
> **Efficacité d'annotation remarquable :** dès le **Cycle 2** (`400` images d'entraînement / `600` labellisées), l'Active Learning atteint **`68.81%` mAP50-95** — soit **99.4 %** de la performance du Random au **Cycle 3** (`69.23%`, `600` images d'entraînement / `800` labellisées) — tout en le **dépassant déjà** en Recall (`78.28%` vs `77.61%`), sur la pire classe (`48.14%` vs `43.70%`) et en réduction des faux négatifs (`553` vs `602`), avec **200 images d'entraînement en moins (−33 %)** !

---

## 🏆 Benchmark comparatif sur 3 cycles — Active Learning vs Random

### Protocole expérimental anti-biais (4-Split Frozen-Test)

Pour éliminer les biais méthodologiques classiques de l'Active Learning (*pool-shrinkage bias* sur le test et pollution de la validation par des outliers), les deux benchmarks partagent un **protocole 4-split strictement identique** sur **PASCAL VOC 2007** (`9 963` images, `20` classes, `seed=42`) :

| Paramètre du protocole | 🟣 Benchmark **Active Learning** | ⚪ Benchmark **Random (Baseline)** |
| :--- | :--- | :--- |
| **Détecteur & résolution** | `RF-DETR Nano` (DINOv2 Small, `384×384`, EMA, `lr=1e-4`, `lr_enc=1.5e-4`, `batch=8×2`, `patience=15`) | **Strictement identique** |
| **Split initial (`seed=42`)** | `200` `train` (`523` boîtes) · `200` `val` fixe (`489` boîtes) · `7 563` `pool` (`18 604` boîtes) | **Strictement identique** |
| **Jeu de test gelé (`test`)** | **`2 000` images** (`5 024` instances, 20/20 classes) — jamais touché par l'acquisition | **Strictement identique** |
| **Validation (`val_ratio=0.0`)** | **`200` images i.i.d. fixes** — garantit un early stopping et une sélection de checkpoint impartiaux | **Strictement identique** |
| **Budget d'acquisition** | **`+200` images / cycle** (`pool → train`) sur **3 cycles** (`400 → 600 → 800` images labellisées) | **Strictement identique** |
| **Stratégie de sélection** | **`ENS_C_LSE` (10-Fold) + `hybrid`** : UCB (`κ=0.5`) + densité objets (`α=0.5`) → Top-4× (`800`) → k-Center (`200`) | **Tirage uniforme aléatoire** (`strategy=random`, `200` imgs/cycle) |
| **Fichiers de logs vérifiés** | [`performances_bench_al.csv`](performances_bench_al.csv) · [par classe](performances_bench_al_per_class.csv) | [`performances_bench_random.csv`](performances_bench_random.csv) · [par classe](performances_bench_random_per_class.csv) |

---

### Courbes d'apprentissage & Gains comparés (3 cycles)

<p align="center">
  <img src="assets/benchmark_al_vs_random_curves.png" alt="Benchmark RF-DETR Nano sur 3 Cycles — Active Learning vs Random" width="100%" />
  <br/>
  <em>Comparaison complète Active Learning (violet) vs Random Baseline (gris) sur les 3 cycles (400 → 600 → 800 images labellisées), évaluée sur le frozen test de 2 000 images (5 024 objets).</em>
</p>

---

### Comparaison cycle par cycle (Active Learning vs Random)

Toutes les métriques ci-dessous sont mesurées sur le **même jeu de test gelé de 2 000 images** (`5 024` instances GT, 20 classes) :

| Cycle | Budget (`train` + `val`) | Stratégie | `mAP50-95` | `mAP50` | `mAP75` | `Recall` | `F1` | Pire classe `AP` | `FN @0.25` *(↓)* | Loss `p90` *(↓)* | Boîtes `train` |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C1** | `400` (`200+200`) | 🟣 **Active Learning** | `60.64%` | `76.35%` | `67.16%` | `69.70%` | `72.02%` | **`34.03%`** *(cow)* | `793` | `5.877` | `523` |
| **C1** | `400` (`200+200`) | ⚪ Random Baseline | `62.31%` | `77.83%` | `68.60%` | `71.43%` | `72.82%` | `31.75%` *(cow)* | `779` | `5.866` | `523` |
| | | *Écart C1 (AL − RND)* | *`−1.67 pts`* | *`−1.49 pts`* | *`−1.44 pts`* | *`−1.73 pts`* | *`−0.81 pts`* | *`+2.28 pts`* | *`+14`* | *`+0.011`* | *`0`* |
| **C2** | `600` (`400+200`) | 🟣 **Active Learning** | **`68.81%`** | **`85.17%`** | **`75.76%`** | **`78.28%`** | **`79.91%`** | **`48.14%`** *(plant)* | **`553`** | **`5.396`** | **`941`** |
| **C2** | `600` (`400+200`) | ⚪ Random Baseline | `67.64%` | `84.03%` | `74.92%` | `77.13%` | `79.69%` | `44.42%` *(plant)* | `684` | `5.483` | `953` |
| | | **Écart C2 (AL − RND)** | **`+1.17 pts`** | **`+1.14 pts`** | **`+0.85 pts`** | **`+1.16 pts`** | **`+0.21 pts`** | **`+3.72 pts`** | **`−131` (−19.2%)** | **`−0.087`** | **`−12`** |
| **C3** | `800` (`600+200`) | 🟣 **Active Learning** | **`70.44%`** | **`87.09%`** | **`78.16%`** | **`80.91%`** | **`81.50%`** | **`46.73%`** *(plant)* | **`518`** | **`5.395`** | **`1 390`** |
| **C3** | `800` (`600+200`) | ⚪ Random Baseline | `69.23%` | `86.36%` | `76.27%` | `77.61%` | `81.29%` | `43.70%` *(plant)* | `602` | `5.494` | `1 450` |
| | | **Écart C3 (AL − RND)** | **`+1.21 pts`** | **`+0.73 pts`** | **`+1.89 pts`** | **`+3.29 pts`** | **`+0.21 pts`** | **`+3.03 pts`** | **`−84` (−14.0%)** | **`−0.099`** | **`−60` (−4.1%)** |

#### Progression nette cumulée (`Cycle 1 → Cycle 3`, pour `+400` images annotées)

| Métrique | 🟣 Gain Active Learning (`C1 → C3`) | ⚪ Gain Random (`C1 → C3`) | 🚀 Avantage net de l'Active Learning |
| :--- | :---: | :---: | :---: |
| **`mAP50-95`** | **`+9.80 pts`** (`60.64% → 70.44%`) | `+6.92 pts` (`62.31% → 69.23%`) | **`+2.88 pts` (+41.6 % de gain en plus)** |
| **`mAP50`** | **`+10.74 pts`** (`76.35% → 87.09%`) | `+8.52 pts` (`77.83% → 86.36%`) | **`+2.22 pts` (+26.1 % de gain en plus)** |
| **`mAP75` (haute IoU)** | **`+11.00 pts`** (`67.16% → 78.16%`) | `+7.67 pts` (`68.60% → 76.27%`) | **`+3.33 pts` (+43.4 % de gain en plus)** |
| **`Recall`** | **`+11.21 pts`** (`69.70% → 80.91%`) | `+6.18 pts` (`71.43% → 77.61%`) | **`+5.03 pts` (+81.4 % de gain en plus)** |
| **`F1-Score`** | **`+9.48 pts`** (`72.02% → 81.50%`) | `+8.46 pts` (`72.82% → 81.29%`) | **`+1.02 pts` (+12.1 % de gain en plus)** |
| **`Loss totale moyenne` (test)** | **`−0.423`** (`3.612 → 3.189`) | `−0.291` (`3.516 → 3.225`) | **`−0.132` (−45.4 % de baisse en plus)** |
| **`Faux Négatifs @0.25`** | **`−275` objets** (`793 → 518`) | `−177` objets (`779 → 602`) | **`−98` objets sauvés en plus** |

> [!TIP]
> **Plus de performance avec *moins* de boîtes à annoter :** au terme des 3 cycles, le split `train` Active Learning contient **`1 390` boîtes** (`867` boîtes acquises sur C1→C3, soit `2.17` boîtes/image) contre **`1 450` boîtes** pour Random (`927` boîtes acquises, soit `2.32` boîtes/image). L'Active Learning surpasse Random sur toutes les métriques de détection et de localisation **tout en réduisant le nombre de boîtes à dessiner de 6.5 % sur les rounds acquis (−4.1 % au total)**.

> [!NOTE]
> **Convergence & transparence sur le Cycle 1 :**
> - Au **Cycle 1** (avant toute sélection, sur le même split initial `seed=42`), le run AL démarre légèrement en dessous du run Random (`60.64%` vs `62.31%`, variance stochastique GPU de l'entraînement initial). L'Active Learning **efface ce handicap de `1.67 pt` et prend la tête dès la toute première acquisition** (`+8.17 pts` sur C1→C2 contre `+5.33 pts` pour Random).
> - Au **Cycle 3**, AL converge également plus vite et plus haut sur la validation i.i.d. fixe (`val/ema_mAP50-95 = 75.24%` à l'époque **28**, contre `74.00%` à l'époque **40** pour Random), avec une loss de localisation `box` réduite de **−6.1 %** (`0.782` vs `0.833`) sur le test gelé.

---

### Analyse par classe (20 classes PASCAL VOC 2007)

Au Cycle 3 (`800` images labellisées), l'Active Learning domine sur **75 % des classes en `mAP50-95` (`15 / 20`)**, **80 % des classes en `mAP75` (`16 / 20`)** et **75 % des classes en `Recall` (`15 / 20`)**, avec des gains particulièrement marqués sur les classes difficiles ou ambiguës (`dog`, `cow`, `pottedplant`, `cat`, `boat`, `bird`, `diningtable`, `bottle`) :

<p align="center">
  <img src="assets/benchmark_per_class_delta.png" alt="Comparaison par classe au Cycle 3 — Active Learning vs Random" width="100%" />
  <br/>
  <em>Écarts Δ AP50-95 (gauche) et Δ AP75 (droite) entre Active Learning et Random au Cycle 3 sur les 20 classes PASCAL VOC 2007.</em>
</p>

<details>
<summary><b>📋 Voir le tableau complet des 20 classes au Cycle 3 (AL vs Random)</b></summary>

<br/>

| Classe VOC | Instances (test) | 🟣 AL `AP50-95` | ⚪ RND `AP50-95` | `Δ AP50-95` | `Δ AP75` | `Δ Recall` | Gain `C1→C3` (AL vs RND) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dog`** | 193 | **`83.89%`** | `79.03%` | **`+4.86 pts`** | **`+5.28 pts`** | `−1.17 pts` | **`+17.26`** vs `+8.02` |
| **`cow`** | 122 | **`62.29%`** | `58.98%` | **`+3.30 pts`** | **`+7.02 pts`** | **`+15.57 pts`** | **`+28.26`** vs `+27.24` |
| **`pottedplant`** *(pire classe)* | 251 | **`46.73%`** | `43.70%` | **`+3.03 pts`** | **`+4.45 pts`** | **`+3.79 pts`** | **`+3.80`** vs `+2.24` |
| **`cat`** *(meilleure classe)* | 139 | **`86.24%`** | `83.45%` | **`+2.79 pts`** | **`+2.46 pts`** | **`+3.52 pts`** | **`+10.94`** vs `+6.69` |
| **`boat`** | 110 | **`62.80%`** | `60.25%` | **`+2.55 pts`** | **`+2.20 pts`** | `−0.25 pts` | **`+17.20`** vs `+8.05` |
| **`bird`** | 206 | **`65.71%`** | `63.46%` | **`+2.25 pts`** | **`+4.90 pts`** | **`+3.88 pts`** | `+4.61` vs `+4.61` |
| **`diningtable`** | 75 | **`65.69%`** | `63.69%` | **`+1.99 pts`** | **`+2.20 pts`** | **`+7.62 pts`** | **`+10.61`** vs `+6.22` |
| **`train`** | 110 | **`78.69%`** | `76.75%` | **`+1.94 pts`** | **`+0.70 pts`** | **`+5.45 pts`** | **`+4.57`** vs `+1.03` |
| **`bottle`** | 155 | **`66.45%`** | `64.57%` | **`+1.88 pts`** | **`+5.57 pts`** | **`+5.81 pts`** | **`+5.13`** vs `+2.23` |
| **`horse`** | 142 | **`79.21%`** | `77.80%` | **`+1.41 pts`** | `−0.38 pts` | **`+0.30 pts`** | **`+11.50`** vs `+3.45` |
| **`tvmonitor`** | 119 | **`74.42%`** | `73.23%` | **`+1.19 pts`** | **`+0.41 pts`** | **`+5.04 pts`** | **`+4.80`** vs `+2.18` |
| **`bicycle`** | 144 | **`73.47%`** | `72.84%` | **`+0.63 pts`** | **`+1.30 pts`** | `−2.08 pts` | **`+10.61`** vs `+5.49` |
| **`aeroplane`** | 115 | **`77.60%`** | `77.06%` | **`+0.54 pts`** | **`+2.00 pts`** | **`+5.21 pts`** | **`+11.11`** vs `+3.94` |
| **`person`** | 1 980 | **`70.05%`** | `69.78%` | **`+0.27 pts`** | **`+1.26 pts`** | **`+0.45 pts`** | **`+0.85`** vs `+0.46` |
| **`sheep`** | 63 | **`58.35%`** | `58.32%` | **`+0.04 pts`** | **`+0.84 pts`** | **`+7.94 pts`** | `+13.73` vs `+19.09` |
| `car` | 480 | `78.96%` | **`79.08%`** | `−0.12 pts` | `−0.54 pts` | **`+0.83 pts`** | **`+3.55`** vs `+2.06` |
| `chair` | 304 | `62.10%` | **`62.32%`** | `−0.22 pts` | **`+1.54 pts`** | **`+8.47 pts`** | **`+6.53`** vs `+5.32` |
| `motorbike` | 126 | `70.67%` | **`70.97%`** | `−0.30 pts` | **`+1.14 pts`** | **`+3.97 pts`** | **`+4.55`** vs `+4.15` |
| `bus` | 90 | `78.45%` | **`79.45%`** | `−1.00 pts` | `−2.81 pts` | `−3.17 pts` | **`+24.09`** vs `+19.41` |
| `sofa` | 100 | `67.04%` | **`69.88%`** | `−2.84 pts` | `−1.82 pts` | `−5.31 pts` | `+2.26` vs `+6.48` |
| **Moyenne (20 classes)** | **5 024** | **`70.44%`** | `69.23%` | **`+1.21 pts`** | **`+1.89 pts`** | **`+3.29 pts`** | **`+9.80`** vs `+6.92` |

</details>

---

### Performances du Prédicteur de Loss Shift-Proof (`ENS_C_LSE`)

Un défi critique de l'Active Learning itératif est la **dérive de distribution (*AL covariate shift*)** : plus on injecte d'images difficiles dans `train`, plus les modèles de prédiction naïfs sur-apprennent et perdent leur pouvoir de classement sur le pool non labellisé. L'ensemble **`ENS_C_LSE`** (10-Fold CV, `ChampRank`, fusion `LogSumExp`) maintient et **améliore** sa précision sur la queue supérieure des pertes à travers les 3 cycles :

<p align="center">
  <img src="assets/benchmark_predictor_diagnostics.png" alt="Diagnostics du Prédicteur de Loss Shift-Proof sur les 3 cycles" width="100%" />
  <br/>
  <em>Évolution des corrélations de rang (gauche) et de la capture des images du vrai Top-10% (droite) sur le pool non labellisé (7 563 → 7 163 images).</em>
</p>

| Cycle (Pool évalué) | Spearman $\rho$ `total` | Spearman $\rho$ `cls` | Spearman $\rho$ `giou` | OOF Val i.i.d. $\rho$ | `NDCG@20%` (pool) | Lift Top-10% | Capture Oracle Top-20% | Top-50 ∈ vrai Top-10% | Top-200 ∈ vrai Top-10% | Loss réelle du batch sélectionné (`200` imgs) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C1** (`7 563` imgs) | `0.607` | `0.673` | `0.631` | `0.578` | `0.707` | **`1.52×`** | `75.9%` | `34.0%` | `41.5%` | **`5.54`** vs `3.64` pool (**`1.52×`**) |
| **C2** (`7 363` imgs) | **`0.620`** | `0.697` | `0.633` | `0.618` | `0.708` | **`1.57×`** | `76.5%` | `56.0%` | `47.5%` | **`5.25`** vs `3.25` pool (**`1.61×`**) |
| **C3** (`7 163` imgs) | `0.610` | **`0.704`** | **`0.659`** | **`0.647`** | **`0.717`** | **`1.63×`** | **`76.7%`** | **`80.0%`** | **`55.0%`** | *(dernier cycle — arrêt propre)* |

> [!TIP]
> Au Cycle 3, **80 % des 50 images les plus incertaines** (et **55 % du Top-200**) appartiennent véritablement au **Top-10 % des pires losses du pool de 7 163 images** — soit **5.5× à 8.0× mieux qu'un tirage aléatoire** (`10 %`), avec un `NDCG@20%` sur la validation i.i.d. qui grimpe jusqu'à **`0.769`** !

---

## 🧠 Architecture & Méthodologie Shift-Proof

```mermaid
flowchart LR
    A["1. PASCAL VOC 2007<br/>download_voc2007.py<br/>(9 963 images, 20 classes)"] --> B["2. Split 4-Way Anti-Biais<br/>split_dataset.py --n-test 2000<br/>train(200) · val fixe(200)<br/>pool(7563) · test gelé(2000)"]
    B --> C["3. Détecteur RF-DETR Nano<br/>train_rf_detr.py<br/>(DINOv2 + EMA + EarlyStop)"]
    C --> D1["4a. Éval impartiale<br/>Frozen Test (2 000 imgs)<br/>performances_bench_*.csv"]
    C --> D2["4b. Extraction 171 Features<br/>extract_features_and_loss.py<br/>(train+val + pool avec TTA)"]
    D2 --> E["5. Prédicteur Shift-Proof<br/>train_loss_predictor.py<br/>(ENS_C_LSE · 10-Fold · ChampRank)"]
    E --> F["6. Dispatch Hybride<br/>dispatch_selected_test.py<br/>(UCB + Densité + k-Center)"]
    F -- "+200 images / cycle<br/>(pool → train, val fixe)" --> C
```

### Les 3 piliers techniques qui expliquent ce gain

1. **171 features natives RF-DETR + ingénierie *Ultra-V2* sans fuite (fold-interne)** ([`extract_features_and_loss.py`](scripts/RF_DETR/active_learning/extract_features_and_loss.py) & [`shift_proof_models.py`](scripts/RF_DETR/active_learning/shift_proof_models.py))
   - **Physique exacte de `SetCriterion` sur 3 étages (`enc` / `aux` / `final`)** : énergie focale IA-BCE, surprisal multi-étages normalisé par l'effectif doux estimé $\hat{N}_{\text{obj}}$, et drifts L1 `(cx, cy, w, h)` & GIoU inter-étages.
   - **Consistance TTA duale (Flip + Scale) par appariement Hongrois** (`linear_sum_assignment`) sur `final` et `enc_outputs`, couplée aux trajectoires UQ-DETR / Cal-DETR, à la cross-attention déformable (`MSDeformAttn`) et à la **saillance DINOv2 hors boîtes** (détection des faux négatifs).
   - **Features *Ultra-V2* (G1–G7) strictement ajustées par fold** : nouveauté k-NN douce LOO et distance de **Mahalanobis OOD avec shrinkage** sur les embeddings centrés-objet du décodeur (`emb_hs`, 256-d) et du neck (`P5`, 512-d), paires de confusion sémantique VOC, et interactions multiplicatives *Physique × OOD Latent* (`Mono42`).

2. **Ensemble Shift-Proof `ENS_C_LSE` & Objectif `ChampRank`** ([`train_loss_predictor.py`](scripts/RF_DETR/active_learning/train_loss_predictor.py))
   - Fusionne **5 familles complémentaires** par **`LogSumExp(β=1.5)`** (préservant la queue haute des images difficiles) :
     1. `PhysicsPrior` (prior physique 0-paramètre à 6 piliers, 100 % immunisé au sur-apprentissage),
     2. `MonotonicRiskNet` (poids contraints $w_j = \text{softplus}(\theta_j) \ge 0$ sur `Mono42` → immunisé aux inversions de signe sous shift AL),
     3. `ResidualPriorNet` (MLP résiduel compact ancré autour de `PhysicsPrior`),
     4. `LapKRR_Win` (Laplacian Kernel Ridge winsorisé à $q_{95}$ sur `val` non vu),
     5. `LinearRankerNet` (classeur linéaire régularisé sur l'ensemble `Ultra-V2`).
   - Entraîné avec **`SplitAwareChampRankLoss`** (`0.60 × LambdaNDCG(y^1.5) + 0.40 × ListMLE_Top35`, pondération `val_w=0.85`), et sélection de checkpoint par moyenne glissante **`MA5(-LambdaLoss@val)`**.

3. **Stratégie de sélection `hybrid` corrigée de 3 biais** ([`dispatch_selected_test.py`](scripts/RF_DETR/active_learning/dispatch_selected_test.py))
   - **Exploration épistémique UCB** : $\text{score} = \hat{y} + \kappa \cdot \sigma_{\text{folds}}$ ($\kappa=0.5$).
   - **Correction du biais « 1-objet »** : pondération de densité d'objets ($\alpha=0.50$ sur $z(\log(1 + \hat{N}_{\text{obj}}))$) empêchant la sélection systématique d'images mono-objet triviales.
   - **Diversité latente k-Center** : pré-filtrage Top-4× (`800` candidates) suivi d'un k-Center glouton dans l'espace des embeddings pour sélectionner **`200` images à la fois très informatives et non redondantes**.

### Comparaison des deux pipelines du dépôt

| Caractéristique | 🟣 Pipeline **RF-DETR** *(recommandé — benchmarké ci-dessus)* | 🔵 Pipeline **YOLOv12n** *(pipeline alternatif)* |
| :--- | :--- | :--- |
| **Documentation** | [`scripts/RF_DETR/README.md`](scripts/RF_DETR/README.md) | [`scripts/yolov12/README.md`](scripts/yolov12/README.md) |
| **Architecture détecteur** | Backbone **DINOv2** + `MultiScaleProjector` + décodeur déformable, **NMS-free** (`nano`→`large`) | Backbone CNN + Attention (`yolo12n`), tête découplée anchor-free + DFL + NMS (`640px`) |
| **Loss exacte par image** | `SetCriterion` (Hongrois 1-to-1) : `box_l1` + `cls` (IA-BCE) + `giou` sur `enc`+`aux`+`final` | `v8DetectionLoss` (Task-Aligned Assigner) : `box` (CIoU) + `cls` (BCE) + `dfl` |
| **Features & Prédicteur** | **171 features natives + Ultra-V2 (`Mono42`)** + Ensemble Shift-Proof **`ENS_C_LSE`** | **110 features natives YOLO** + `LossPredictorNet` multi-branches |
| **Protocole** | **4-Split Frozen-Test** (`train` / `val` fixe / `pool` / `test` gelé) + `hybrid` UCB/Densité | 3-Split (`train` / `val` / `test`) |
| **Logs CSV** | [`performances_bench_al.csv`](performances_bench_al.csv) & [`performances_bench_random.csv`](performances_bench_random.csv) | [`scripts/yolov12/performances.csv`](scripts/yolov12/performances.csv) |

---

## 📁 Structure du dépôt

```text
better_active_learning_method/
├── README.md                                           # Documentation & benchmark 3 cycles (ce fichier)
├── .gitignore                                          # Exclut datasets/, data/, runs/, poids et .venv/
├── performances_bench_al.csv                           # Résultats 3 cycles — Active Learning (RF-DETR Nano)
├── performances_bench_al_per_class.csv                 # Détail 20 classes / 3 cycles — Active Learning
├── performances_bench_random.csv                       # Résultats 3 cycles — Random Baseline (RF-DETR Nano)
├── performances_bench_random_per_class.csv             # Détail 20 classes / 3 cycles — Random Baseline
│
├── assets/                                             # Graphiques comparatifs du benchmark (haute résolution)
│   ├── benchmark_al_vs_random_curves.png               # Dashboard 4 panneaux (mAP50-95, mAP75, Recall, Gains, FN)
│   ├── benchmark_per_class_delta.png                   # Comparaison par classe au Cycle 3 (Δ AP50-95 & Δ AP75)
│   └── benchmark_predictor_diagnostics.png             # Diagnostics du prédicteur Shift-Proof ENS_C_LSE
│
├── scripts/
│   ├── RF_DETR/                                        # 🟣 Pipeline RF-DETR Shift-Proof (principal)
│   │   ├── README.md                                   # Documentation détaillée RF-DETR
│   │   ├── download_voc2007.py                         # Téléchargement & conversion VOC 2007 -> YOLO
│   │   ├── split_dataset.py                            # Split 4-way reproductible (train / val / pool / test gelé)
│   │   ├── run_active_learning_loop.sh                 # Boucle complète automatisée (AL ou Random)
│   │   ├── training/
│   │   │   └── train_rf_detr.py                        # Entraînement RF-DETR (EMA, early stopping, best.pth)
│   │   └── active_learning/
│   │       ├── extract_features_and_loss.py            # 171 features natives RF-DETR + SetCriterion exact
│   │       ├── shift_proof_models.py                   # Ultra-V2 (G1-G7), Mono42, ENS_C_LSE, ChampRank, LSE
│   │       ├── train_loss_predictor.py                 # Entraînement K-Fold Shift-Proof + diagnostics & plots
│   │       ├── dispatch_selected_test.py               # Sélection (hybrid UCB+densité+k-Center / topk / random)
│   │       └── metrics_logger.py                       # Logger CSV unifié & métriques de rang / capture Oracle
│   │
│   └── yolov12/                                        # 🔵 Pipeline YOLOv12n (alternatif)
│       ├── README.md                                   # Documentation détaillée YOLOv12
│       ├── download_voc2007.py
│       ├── split_dataset.py
│       ├── run_active_learning_loop.sh
│       ├── training/train_yolo12n.py
│       └── active_learning/
│
├── datasets/                                           # (généré, ignoré par Git) VOC 2007 brut
├── data_bench_al/ & data_bench_random/                 # (générés) splits actifs 4-way des benchmarks
└── runs/                                               # (généré, ignoré par Git) checkpoints, logs & graphiques
```

---

## 🔧 Installation

### Prérequis
- **Linux** avec **Python 3.12+** (le téléchargement et le split n'utilisent que la bibliothèque standard).
- **GPU NVIDIA** recommandé avec CUDA (ex. PyTorch `cu128` pour RTX 40xx/50xx — testé sur RTX 5060 8 Go).

### Environnement virtuel (recommandé avec `uv`)

```bash
# 1. Créer et activer l'environnement Python 3.12
uv venv --python 3.12 .venv
source .venv/bin/activate

# 2. Installer PyTorch CUDA (adapter cu121 / cu124 / cu128 selon votre GPU)
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 3. Installer RF-DETR, Ultralytics (DetMetrics & YOLOv12) et les bibliothèques scientifiques
uv pip install "rfdetr[train]" ultralytics numpy scipy matplotlib pyyaml
```

> [!NOTE]
> Les scripts `run_active_learning_loop.sh` détectent automatiquement `.venv/bin/python` à la racine du dépôt.

---

## 🚀 Reproduire le benchmark (3 cycles)

### 1. Télécharger PASCAL VOC 2007 (une seule fois)

```bash
python scripts/RF_DETR/download_voc2007.py
```

### 2. Créer les deux splits 4-way identiques (`seed=42`, Frozen Test 2 000)

```bash
# Split pour le benchmark Active Learning
python scripts/RF_DETR/split_dataset.py \
    --n-train 200 --n-val 200 --n-test 2000 --seed 42 --dest data_bench_al

# Split strictement identique pour la baseline Random
python scripts/RF_DETR/split_dataset.py \
    --n-train 200 --n-val 200 --n-test 2000 --seed 42 --dest data_bench_random
```

### 3. Lancer les deux benchmarks sur 3 cycles (`+200` images / cycle)

#### 🟣 Benchmark A — Active Learning Shift-Proof (`ENS_C_LSE` + `hybrid`)

```bash
bash scripts/RF_DETR/run_active_learning_loop.sh \
    --data-dir data_bench_al \
    --run-name rf_detr_bench_al \
    --lp-out-dir runs/rf_detr/lp_bench_al \
    --metrics-csv performances_bench_al.csv \
    --model nano --epochs 300 --batch 8 --grad-accum 2 --patience 15 \
    --max-cycles 3 --n-select 200 --val-ratio 0.0 \
    --strategy hybrid --ucb-kappa 0.5 --density-alpha 0.50 --hybrid-pool-mult 4 \
    --lp-arch shift_proof_ens --lp-folds 10 --lp-epochs 500 --seed 42
```

#### ⚪ Benchmark B — Baseline Random (`strategy=random`)

```bash
bash scripts/RF_DETR/run_active_learning_loop.sh \
    --data-dir data_bench_random \
    --run-name rf_detr_bench_random \
    --metrics-csv performances_bench_random.csv \
    --model nano --epochs 300 --batch 8 --grad-accum 2 --patience 15 \
    --max-cycles 3 --n-select 200 --val-ratio 0.0 \
    --strategy random --seed 42
```

<details>
<summary><b>⚙️ Principales options CLI de <code>scripts/RF_DETR/run_active_learning_loop.sh</code></b></summary>

<br/>

| Option | Défaut | Description |
| :--- | :---: | :--- |
| `--data-dir` | `data` | Dossier contenant `train/val/(pool/)test` (détection auto du mode 4-split Frozen-Test) |
| `--model` | `nano` | Variante RF-DETR : `nano` (384px), `small` (512px), `base` (560px), `medium` (576px), `large` (704px) |
| `--max-cycles` | `25` | Nombre de cycles (`0` = continu jusqu'à épuisement du pool) |
| `--n-select` | `100` | Nombre d'images sélectionnées par cycle (`200` dans le benchmark 3 cycles) |
| `--val-ratio` | `0.0` | Fraction déplacée vers `val` (`0.0` conserve une validation i.i.d. fixe anti-biais) |
| `--strategy` | `hybrid` | Stratégie de dispatch : `hybrid` (UCB + densité + k-Center), `topk` ou `random` |
| `--ucb-kappa` / `--density-alpha` | `0.5` / `0.50` | Exploration épistémique UCB (`pred + κ·std`) et pondération de densité d'objets |
| `--lp-arch` / `--lp-folds` / `--lp-epochs` | `shift_proof_ens` / `10` / `500` | Architecture, K-Fold CV et époques du prédicteur de loss |
| `--metrics-csv` | `performances_rf_detr.csv` | Fichier CSV de sortie (génère aussi automatiquement `*_per_class.csv`) |

</details>

<details>
<summary><b>🛠️ Exécution manuelle pas à pas (RF-DETR & YOLOv12n)</b></summary>

<br/>

**🟣 Étapes individuelles RF-DETR :**
```bash
# 1. Entraîner RF-DETR sur train + val fixe
python scripts/RF_DETR/training/train_rf_detr.py \
    --data data_bench_al/data.yaml --model nano --epochs 300 --batch 8 --grad-accum-steps 2 \
    --patience 15 --seed 42 --project runs/rf_detr/training --name rf_detr_bench_al --exist-ok

# 2. Extraire les 171 features + losses exactes sur train + val
python scripts/RF_DETR/active_learning/extract_features_and_loss.py \
    --weights runs/rf_detr/training/rf_detr_bench_al/weights/best.pth \
    --data-dir data_bench_al --splits train val \
    --out data_bench_al/al_features_rf_detr_trainval.npz

# 3. Évaluer sur le frozen test (impartial) & extraire le pool d'acquisition (avec TTA)
python scripts/RF_DETR/active_learning/extract_features_and_loss.py \
    --weights runs/rf_detr/training/rf_detr_bench_al/weights/best.pth \
    --data-dir data_bench_al --splits test --no-tta \
    --ref-npz data_bench_al/al_features_rf_detr_trainval.npz \
    --out data_bench_al/al_features_rf_detr_test_eval.npz \
    --metrics-csv performances_bench_al.csv

python scripts/RF_DETR/active_learning/extract_features_and_loss.py \
    --weights runs/rf_detr/training/rf_detr_bench_al/weights/best.pth \
    --data-dir data_bench_al --splits pool \
    --ref-npz data_bench_al/al_features_rf_detr_trainval.npz \
    --out data_bench_al/al_features_rf_detr_pool.npz --no-metrics-csv

# 4. Entraîner le prédicteur Shift-Proof (ENS_C_LSE, 10-Fold)
python scripts/RF_DETR/active_learning/train_loss_predictor.py \
    --trainval-npz data_bench_al/al_features_rf_detr_trainval.npz \
    --test-npz data_bench_al/al_features_rf_detr_pool.npz \
    --arch shift_proof_ens --epochs 500 --n-folds 10 --fusion lse --fusion-beta 1.5 \
    --out-dir runs/rf_detr/lp_bench_al --metrics-csv performances_bench_al.csv

# 5. Sélectionner et dispatcher 200 images (pool -> train, val fixe)
python scripts/RF_DETR/active_learning/dispatch_selected_test.py \
    --predictions runs/rf_detr/lp_bench_al/test_predictions.npz \
    --test-features-npz data_bench_al/al_features_rf_detr_pool.npz \
    --data-dir data_bench_al --source-split pool --n-select 200 --val-ratio 0.0 \
    --strategy hybrid --ucb-kappa 0.5 --density-alpha 0.50 --hybrid-pool-mult 4
```

**🔵 Boucle alternative YOLOv12n :**
```bash
bash scripts/yolov12/run_active_learning_loop.sh --max-cycles 10 --n-select 100 --val-ratio 0.20 --strategy hybrid
```

</details>

---

## 📚 Ressources & Documentations

| Ressource | Description |
| :--- | :--- |
| 📊 [`performances_bench_al.csv`](performances_bench_al.csv) | Journal complet des 3 cycles Active Learning (détection + métriques prédicteur `ENS_C_LSE`) |
| 📊 [`performances_bench_random.csv`](performances_bench_random.csv) | Journal complet des 3 cycles Random Baseline sur le même frozen test |
| 📋 [`performances_bench_al_per_class.csv`](performances_bench_al_per_class.csv) & [`performances_bench_random_per_class.csv`](performances_bench_random_per_class.csv) | Détail `Precision / Recall / F1 / mAP50 / mAP75 / mAP50-95` pour chacune des 20 classes VOC |
| 🟣 [`scripts/RF_DETR/README.md`](scripts/RF_DETR/README.md) | Documentation technique complète du pipeline **RF-DETR** |
| 🔵 [`scripts/yolov12/README.md`](scripts/yolov12/README.md) | Documentation technique complète du pipeline **YOLOv12n** |
