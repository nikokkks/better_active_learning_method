<div align="center">

# 🎯 Better Active Learning Method — Object Detection

**Active Learning *Shift-Proof* en boucle fermée par prédiction de loss multi-modale pour la détection d'objets (`RF-DETR` & `YOLOv12`) sur PASCAL VOC 2007.**

[![Python](https://img.shields.io/badge/Python-3.12+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![RF-DETR](https://img.shields.io/badge/RF--DETR-DINOv2%20Nano-6D28D9?style=for-the-badge)](scripts/RF_DETR/README.md)
[![Benchmark](https://img.shields.io/badge/Benchmark-9%20Cycles%20%7C%20400→2000%20imgs-0284C7?style=for-the-badge)](#protocole-expérimental-anti-biais-4-split-frozen-test)

[![Win Rate](https://img.shields.io/badge/Cycles%20d'acquisition%20gagnés-8%2F8%20(p%3D0.0078)-059669?style=flat-square)](#comparaison-cycle-par-cycle-c1--c9)
[![Peak mAP50-95](https://img.shields.io/badge/Pic%20mAP50--95%20(C8)-74.38%25%20%7C%20%2B1.57%20pt%20vs%20Random-6D28D9?style=flat-square)](#comparaison-cycle-par-cycle-c1--c9)
[![Label Efficiency](https://img.shields.io/badge/Économie%20d'annotation-−400%20imgs%20%2F%20−26.2%25%20boîtes-0284C7?style=flat-square)](#efficacité-dannotation-label--box-efficiency)
[![Per-Class](https://img.shields.io/badge/Classes%20gagnées%20(C2→C9)-17%2F20%20mAP50--95%20%7C%2015%2F20%20mAP75-D97706?style=flat-square)](#analyse-par-classe-20-classes-pascal-voc-2007)

<br/>

[🏆 Benchmark 9 Cycles](#-benchmark-comparatif-sur-9-cycles--active-learning-vs-random) •
[⚡ Économie d'annotation](#efficacité-dannotation-label--box-efficiency) •
[📊 Analyse par classe](#analyse-par-classe-20-classes-pascal-voc-2007) •
[🔮 Prédicteur Shift-Proof](#robustesse-du-prédicteur-de-loss-shift-proof-ens_c_lse) •
[🧠 Architecture](#-architecture--méthodologie-shift-proof) •
[📁 Structure](#-structure-du-dépôt) •
[🔧 Installation](#-installation) •
[🚀 Reproduction](#-reproduire-le-benchmark)

</div>

---

## ✨ Synthèse des résultats (9 cycles — 400 → 2 000 images labellisées)

Évaluation impartiale sur un **jeu de test gelé de 2 000 images (5 024 objets, 20 classes)**, à architecture et hyperparamètres rigoureusement identiques (**RF-DETR Nano 384 px**, `seed=42`, `+200` images/cycle) :

<div align="center">

| 🏆 `mAP50-95` (Régularité & Pic) | 🎯 `mAP50` & `mAP75` (Haute IoU) | 🔎 Objets manqués & Queue difficile | ⚡ Économie & Domination par classe |
| :---: | :---: | :---: | :---: |
| **`8 / 8`** cycles d'acquisition gagnés | **`8 / 8`** gagnés sur `mAP50` & `mAP75` | **`−85` FN / cycle** en moyenne (`7/8`) | **`−400` images** (AL C7 > RND C9) |
| Pic C8 : **`74.38%`** vs `73.32%` max | Pic `mAP50` : **`90.83%`** *(seul AL > 90%)* | Min FN : **`380`** (C6) / **`392`** (C9) | **`−26.2%` boîtes** (`3 172` vs `4 301`) |
| Écart moy. C2→C9 : **`+1.11 pt`** *(p=0.0078)* | Pic `mAP75` : **`82.23%`** (**`+1.25 pt`** moy.) | **`8 / 8`** sur `Loss p90` (**`−0.23`** moy.) | **`17 / 20`** classes gagnées (`C2→C9`) |

</div>

> [!IMPORTANT]
> **Supériorité statistiquement significative sur l'intégralité de la courbe :** dès la toute première acquisition (Cycle 2) et jusqu'au Cycle 9 (`2 000` images labellisées), l'Active Learning Shift-Proof surpasse Random sur **8 cycles d'acquisition consécutifs sur 8 (100 %)** simultanément sur **`mAP50-95`**, **`mAP50`**, **`mAP75`**, **`F1`** et **`Loss p90`** (test de Wilcoxon apparié **`p = 0.0078`**, t-test apparié **`p = 0.00013`** sur `mAP50-95`).

---

## 🏆 Benchmark comparatif sur 9 cycles — Active Learning vs Random

### Protocole expérimental anti-biais (4-Split Frozen-Test)

Pour éliminer les biais méthodologiques classiques de l'Active Learning (*pool-shrinkage bias* sur le test et pollution de la validation par des outliers), les deux benchmarks partagent un **protocole 4-split strictement identique** sur **PASCAL VOC 2007** (`9 963` images, `20` classes, `seed=42`) :

| Paramètre du protocole | 🟣 Benchmark **Active Learning** | ⚪ Benchmark **Random (Baseline)** |
| :--- | :--- | :--- |
| **Détecteur & résolution** | `RF-DETR Nano` (DINOv2 Small, `384×384`, EMA, `lr=1e-4`, `lr_enc=1.5e-4`, `batch=8×2`, `patience=15`) | **Strictement identique** |
| **Split initial (`seed=42`)** | `200` `train` (`523` boîtes) · `200` `val` fixe (`489` boîtes) · `7 563` `pool` (`18 604` boîtes) | **Strictement identique** |
| **Jeu de test gelé (`test`)** | **`2 000` images** (`5 024` instances, 20/20 classes) — jamais touché par l'acquisition | **Strictement identique** |
| **Validation (`val_ratio=0.0`)** | **`200` images i.i.d. fixes** — garantit un early stopping et une sélection de checkpoint impartiaux | **Strictement identique** |
| **Horizon & budget** | **9 cycles** (`+200` images/cycle `pool → train`) : `400 → 2 000` images labellisées (`pool : 7 563 → 5 963`) | **Strictement identique** |
| **Stratégie de sélection** | **`ENS_C_LSE` (10-Fold) + `hybrid`** : UCB (`κ=0.5`) + densité objets (`α=0.5`) → Top-4× (`800`) → k-Center (`200`) | **Tirage uniforme aléatoire** (`strategy=random`, `200` imgs/cycle) |
| **Logs CSV vérifiés** | [`performances_bench_al.csv`](performances_bench_al.csv) · [par classe](performances_bench_al_per_class.csv) | [`performances_bench_random.csv`](performances_bench_random.csv) · [par classe](performances_bench_random_per_class.csv) |

---

### Courbes d'apprentissage & Gains comparés (C1 → C9)

<p align="center">
  <img src="assets/benchmark_al_vs_random_curves.png" alt="Benchmark RF-DETR Nano sur 9 Cycles — Active Learning vs Random" width="100%" />
  <br/>
  <em>Comparaison complète Active Learning (violet) vs Random Baseline (gris) sur les 9 cycles (400 → 2 000 images labellisées), évaluée sur le frozen test de 2 000 images (5 024 objets).</em>
</p>

---

### Comparaison cycle par cycle (C1 → C9)

Toutes les métriques ci-dessous sont mesurées sur le **même jeu de test gelé de 2 000 images** (`5 024` instances GT, 20 classes) :

| Cycle | Budget (`train`+`val`) | `mAP50-95` (AL vs RND) | `Δ mAP50-95` | `mAP50` (AL vs RND) | `mAP75` (AL vs RND) | `Δ mAP75` | `F1` (AL vs RND) | `FN @0.25` *(↓)* | `Loss p90` *(↓)* | Boîtes `train` (AL vs RND) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C1** *(init)* | `400` (`200+200`) | `60.64%` vs `62.31%` | *`−1.67 pt`* | `76.35%` vs `77.83%` | `67.16%` vs `68.60%` | *`−1.44 pt`* | `72.02%` vs `72.82%` | `793` vs `779` | `5.877` vs `5.866` | `523` vs `523` |
| **C2** | `600` (`400+200`) | **`68.81%`** vs `67.64%` | **`+1.17 pt`** | **`85.17%`** vs `84.03%` | **`75.76%`** vs `74.92%` | **`+0.85 pt`** | **`79.91%`** vs `79.69%` | **`553`** vs `684` | **`5.396`** vs `5.483` | **`941`** vs `953` |
| **C3** | `800` (`600+200`) | **`70.44%`** vs `69.23%` | **`+1.21 pt`** | **`87.09%`** vs `86.36%` | **`78.16%`** vs `76.27%` | **`+1.89 pt`** | **`81.50%`** vs `81.29%` | **`518`** vs `602` | **`5.395`** vs `5.494` | **`1 390`** vs `1 450` |
| **C4** | `1 000` (`800+200`) | **`72.16%`** vs `71.03%` | **`+1.13 pt`** | **`88.77%`** vs `87.91%` | **`79.46%`** vs `78.54%` | **`+0.92 pt`** | **`82.90%`** vs `82.58%` | **`467`** vs `563` | **`5.164`** vs `5.511` | **`1 831`** vs `1 931` |
| **C5** | `1 200` (`1000+200`) | **`72.60%`** vs `71.10%` | **`+1.50 pt`** | **`89.48%`** vs `88.09%` | **`80.14%`** vs `78.22%` | **`+1.92 pt`** | **`83.87%`** vs `82.84%` | **`464`** vs `585` | **`5.073`** vs `5.581` | **`2 304`** vs `2 383` |
| **C6** | `1 400` (`1200+200`) | **`72.99%`** vs `71.72%` | **`+1.26 pt`** | **`89.31%`** vs `88.19%` | **`80.91%`** vs `79.20%` | **`+1.71 pt`** | **`83.27%`** vs `82.06%` | **`380`** vs `459` | **`4.975`** vs `5.238` | **`2 732`** vs `2 852` |
| **C7** | `1 600` (`1400+200`) | **`73.60%`** vs `72.81%` | **`+0.79 pt`** | **`90.41%`** vs `89.50%` | **`80.70%`** vs `80.55%` | **`+0.16 pt`** | **`85.10%`** vs `83.77%` | `468` vs `461` | **`5.070`** vs `5.209` | **`3 172`** vs `3 338` |
| **C8** *(pic)* | `1 800` (`1600+200`) | **`74.38%`** vs `72.82%` | **`+1.57 pt`** | **`90.83%`** vs `89.47%` | **`82.23%`** vs `79.80%` | **`+2.43 pt`** | **`85.12%`** vs `84.66%` | **`398`** vs `512` | **`4.910`** vs `5.263` | **`3 665`** vs `3 831` |
| **C9** | `2 000` (`1800+200`) | **`73.59%`** vs `73.32%` | **`+0.27 pt`** | **`89.70%`** vs `89.23%` | **`81.19%`** vs `81.08%` | **`+0.11 pt`** | **`83.77%`** vs `83.64%` | **`392`** vs `455` | **`4.849`** vs `4.867` | **`4 155`** vs `4 301` |
| **Moy. C2→C9** | *8 cycles d'acq.* | **`72.32%`** vs `71.21%` | **`+1.11 pt`** | **`88.84%`** vs `87.85%` | **`79.82%`** vs `78.57%` | **`+1.25 pt`** | **`83.18%`** vs `82.57%` | **`455`** vs `540` | **`5.054`** vs `5.280` | **AL < RND (8/8)** |
| **Victoires AL** | *C2 → C9* | **`8 / 8` (100%)** | *p = 0.0078* | **`8 / 8` (100%)** | **`8 / 8` (100%)** | *p = 0.0078* | **`8 / 8` (100%)** | **`7 / 8` (−85/c)** | **`8 / 8` (−0.23)** | **`−146` boîtes (−3.4%)** |

---

### Efficacité d'annotation (Label & Box Efficiency)

L'intérêt opérationnel de l'Active Learning se mesure au **nombre d'images et de boîtes économisées pour atteindre (ou dépasser) la même performance** que l'échantillonnage aléatoire :

| Palier de performance atteint | 🟣 Active Learning | ⚪ Random Baseline (pour tenter d'égaler) | 💰 Économie réalisée par AL |
| :--- | :--- | :--- | :--- |
| **`~72.0%` mAP50-95** | **Cycle 4** : **`72.16%`** (`800` train · `1 831` boîtes) | **Cycle 6** : `71.72%` (`1 200` train · `2 852` boîtes) | **`−400` images train (−33.3 %)** · **`−1 021` boîtes (−35.8 %)** |
| **`~73.0%` mAP50-95** | **Cycle 6** : **`72.99%`** (`1 200` train · `2 732` boîtes) | **Cycle 8** : `72.82%` (`1 600` train · `3 831` boîtes) | **`−400` images train (−25.0 %)** · **`−1 099` boîtes (−28.7 %)** |
| **`> 73.3%` mAP50-95** *(fin Random)* | **Cycle 7** : **`73.60%`** (`1 400` train · `3 172` boîtes) | **Cycle 9** : `73.32%` (`1 800` train · `4 301` boîtes) | **`−400` images train (−22.2 %)** · **`−1 129` boîtes (−26.2 %)** |
| **`> 90%` mAP50 / `> 82%` mAP75** | **Cycle 8** : **`74.38%`** / **`90.83%`** / **`82.23%`** | **Jamais atteint sur les 9 cycles** (max `73.32%` / `89.50%` / `81.08%`) | **`+1.07 pt` mAP50-95 / `+1.33 pt` mAP50 / `+1.15 pt` mAP75** au-dessus du plafond Random |

> [!TIP]
> **Un gain authentique par boîte annotée (zéro biais de densité artificielle) :** à **chacun des 8 cycles d'acquisition**, le jeu `train` Active Learning contient **moins de boîtes** que le jeu Random (`4 155` vs `4 301` au Cycle 9, soit `−146` boîtes / `−3.4%`). Pour dépasser le score final de Random au Cycle 9 (`73.32%`), Active Learning au Cycle 7 (`73.60%`) économise **`400` images** et **`1 129` boîtes à annoter (−26.2 %)** !

> [!NOTE]
> **Transparence sur le démarrage (C1) et la zone asymptotique (C8 → C9) :**
> - Au **Cycle 1** (avant toute sélection, sur le même split initial `seed=42`), le run AL démarre légèrement en dessous du run Random (`60.64%` vs `62.31%`, variance stochastique GPU de l'entraînement initial). Dès la **toute première acquisition (C2)**, AL efface cet écart et prend la tête (`+8.17 pts` contre `+5.33 pts`), portant son gain cumulé `C1 → C9` à **`+12.95 pts`** (et **`+13.74 pts`** au pic C8) contre `+11.00 pts` pour Random.
> - Après le pic du **Cycle 8 (`74.38%` mAP50-95 / `90.83%` mAP50 / `82.23%` mAP75)**, le léger tassement au **Cycle 9 (`73.59%`, toujours devant Random `73.32%`)** reflète l'entrée dans le régime asymptotique de `RF-DETR Nano` (384 px) sur PASCAL VOC 2007 : à ~20 % du dataset déjà labellisé (incluant la majorité des cas informatifs) et un ratio `train/val = 9:1` (`1 800 / 200`), la variance d'early stopping sur la validation fixe devient comparable au gain marginal de `+200` images.

---

### Analyse par classe (20 classes PASCAL VOC 2007)

En moyenne sur les **8 cycles d'acquisition (`C2 → C9`)**, l'Active Learning surpasse Random sur **85 % des classes en `mAP50-95` (`17 / 20`)** et **75 % des classes en `mAP75` (`15 / 20`)** — culminant jusqu'à **`18 / 20` classes gagnées** en `mAP50-95` au Cycle 6 et **`18 / 20` en `mAP75`** au Cycle 8 :

<p align="center">
  <img src="assets/benchmark_per_class_delta.png" alt="Comparaison moyenne par classe sur les 8 cycles d'acquisition — Active Learning vs Random" width="100%" />
  <br/>
  <em>Écarts moyens Δ AP50-95 (gauche) et Δ AP75 (droite) entre Active Learning et Random sur les 8 cycles d'acquisition (C2 → C9) pour les 20 classes PASCAL VOC 2007.</em>
</p>

<details>
<summary><b>📋 Voir le tableau complet des 20 classes (Moyenne C2→C9, Pic C8 et Final C9)</b></summary>

<br/>

| Classe VOC | Instances (test) | Moy. `C2→C9` AL | Moy. `C2→C9` RND | `Δ AP50-95` *(C2→C9)* | `Δ AP75` *(C2→C9)* | Pic **C8** (AL vs RND) | Final **C9** (AL vs RND) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`sheep`** | 63 | **`68.26%`** | `64.54%` | **`+3.71 pts`** | **`+6.02 pts`** | **`76.42%`** vs `73.96%` | `71.37%` vs `73.32%` |
| **`bird`** | 206 | **`68.00%`** | `64.78%` | **`+3.22 pts`** | **`+3.53 pts`** | **`70.59%`** vs `65.01%` | **`69.99%`** vs `67.07%` |
| **`dog`** | 193 | **`83.97%`** | `81.91%` | **`+2.06 pts`** | **`+1.82 pts`** | **`84.55%`** vs `84.03%` | `84.58%` vs `84.58%` |
| **`bottle`** | 155 | **`66.14%`** | `64.20%` | **`+1.94 pts`** | **`+1.16 pts`** | **`67.23%`** vs `64.95%` | **`68.05%`** vs `66.49%` |
| **`pottedplant`** *(pire classe)* | 251 | **`49.93%`** | `48.12%` | **`+1.81 pts`** | **`+1.73 pts`** | **`51.30%`** vs `49.43%` | `50.74%` vs `52.72%` |
| **`cow`** | 122 | **`67.82%`** | `66.01%` | **`+1.81 pts`** | **`+1.72 pts`** | **`71.97%`** vs `67.26%` | `69.57%` vs `69.92%` |
| **`boat`** | 110 | **`63.92%`** | `62.15%` | **`+1.77 pts`** | **`+1.80 pts`** | **`64.90%`** vs `61.90%` | **`66.23%`** vs `63.56%` |
| **`tvmonitor`** | 119 | **`76.13%`** | `74.48%` | **`+1.65 pts`** | **`+3.10 pts`** | **`77.08%`** vs `74.67%` | `77.82%` vs `78.48%` |
| **`aeroplane`** | 115 | **`76.61%`** | `75.01%` | **`+1.61 pts`** | **`+2.27 pts`** | **`79.56%`** vs `75.19%` | **`77.94%`** vs `73.98%` |
| **`train`** | 110 | **`79.77%`** | `78.68%` | **`+1.09 pts`** | **`+1.77 pts`** | `79.25%` vs `79.89%` | **`80.93%`** vs `80.87%` |
| **`cat`** *(meilleure classe)* | 139 | **`85.53%`** | `84.52%` | **`+1.00 pts`** | **`+0.70 pts`** | **`86.31%`** vs `85.33%` | **`86.25%`** vs `85.24%` |
| **`horse`** | 142 | **`80.61%`** | `79.81%` | **`+0.80 pts`** | **`+0.21 pts`** | **`84.08%`** vs `81.51%` | `80.29%` vs `81.07%` |
| **`bicycle`** | 144 | **`74.12%`** | `73.72%` | **`+0.39 pts`** | **`+1.18 pts`** | `74.13%` vs `75.82%` | **`76.05%`** vs `74.05%` |
| **`person`** | 1 980 | **`70.85%`** | `70.52%` | **`+0.33 pts`** | **`+0.54 pts`** | **`71.34%`** vs `70.90%` | `71.69%` vs `71.75%` |
| **`car`** | 480 | **`80.58%`** | `80.27%` | **`+0.32 pts`** | `−0.11 pts` | `81.36%` vs `81.58%` | **`81.71%`** vs `81.11%` |
| **`chair`** | 304 | **`63.58%`** | `63.28%` | **`+0.30 pts`** | **`+0.82 pts`** | **`65.51%`** vs `64.02%` | `65.38%` vs `66.13%` |
| **`sofa`** | 100 | **`71.78%`** | `71.69%` | **`+0.09 pts`** | `−0.17 pts` | **`74.67%`** vs `73.73%` | **`72.99%`** vs `72.68%` |
| `diningtable` | 75 | `65.49%` | **`65.67%`** | `−0.18 pts` | `−1.36 pts` | `68.46%` vs `68.72%` | `63.74%` vs `65.14%` |
| `bus` | 90 | `80.34%` | **`80.95%`** | `−0.61 pts` | `−0.36 pts` | **`83.48%`** vs `82.41%` | `82.16%` vs `82.62%` |
| `motorbike` | 126 | `72.98%` | **`73.84%`** | `−0.86 pts` | `−1.39 pts` | `75.51%` vs `75.99%` | `74.27%` vs `75.54%` |
| **Moyenne (20 classes)** | **5 024** | **`72.32%`** | `71.21%` | **`+1.11 pts`** | **`+1.25 pts`** | **`74.38%`** vs `72.82%` | **`73.59%`** vs `73.32%` |

</details>

---

### Robustesse du Prédicteur de Loss Shift-Proof (`ENS_C_LSE`)

Un défi critique de l'Active Learning sur de longs horizons est l'**effondrement sous dérive de distribution (*AL covariate shift*)** : après 8 rounds d'extraction des images les plus difficiles (`1 600` images déplacées du pool vers `train`), un prédicteur classique sur-apprend la distribution biaisée de `train`. L'ensemble **`ENS_C_LSE`** (10-Fold CV, `ChampRank`, fusion `LogSumExp`) reste remarquablement stable sur tous les 9 cycles (`pool : 7 563 → 5 963`) :

<p align="center">
  <img src="assets/benchmark_predictor_diagnostics.png" alt="Robustesse du Prédicteur de Loss Shift-Proof sur 9 cycles" width="100%" />
  <br/>
  <em>Évolution des métriques de ranking sur le pool (gauche), et de la capture Oracle Top-20% / précision Top-10% / enrichissement réel des lots de 200 images sélectionnées (droite) sur les 9 cycles.</em>
</p>

| Cycle (Pool évalué) | Spearman $\rho$ `total` | Spearman $\rho$ `cls` | Spearman $\rho$ `giou` | OOF Val i.i.d. $\rho$ | `NDCG@20%` (pool) | Lift Top-10% | Capture Oracle Top-20% | Top-50 ∈ vrai Top-10% | Loss réelle du lot `200` vs Pool |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C1** (`7 563`) | `0.607` | `0.673` | `0.631` | `0.578` | `0.707` | `1.52×` | `75.9%` | `34%` | **`5.54`** vs `3.64` (**`1.52×`**) |
| **C2** (`7 363`) | **`0.620`** | `0.697` | `0.633` | `0.618` | `0.708` | `1.57×` | `76.5%` | `56%` | **`5.25`** vs `3.25` (**`1.61×`**) |
| **C3** (`7 163`) | `0.610` | `0.704` | `0.659` | `0.647` | `0.717` | **`1.63×`** | `76.7%` | **`80%`** | **`5.23`** vs `3.12` (**`1.68×`**) |
| **C4** (`6 963`) | `0.618` | `0.720` | `0.652` | `0.638` | `0.722` | `1.58×` | `77.5%` | `70%` | **`4.70`** vs `2.99` (**`1.57×`**) |
| **C5** (`6 763`) | `0.572` | `0.693` | `0.632` | **`0.696`** | `0.718` | `1.55×` | `76.1%` | `54%` | **`4.70`** vs `2.90` (**`1.62×`**) |
| **C6** (`6 563`) | `0.579` | `0.710` | `0.611` | `0.653` | **`0.750`** | `1.50×` | **`79.5%`** | `60%` | **`4.29`** vs `2.88` (**`1.49×`**) |
| **C7** (`6 363`) | `0.585` | `0.680` | **`0.682`** | `0.621` | `0.693` | `1.57×` | `75.6%` | `56%` | **`4.46`** vs `2.80` (**`1.59×`**) |
| **C8** (`6 163`) | `0.560` | **`0.730`** | `0.626` | `0.686` | `0.723` | `1.48×` | `77.8%` | `58%` | **`3.98`** vs `2.72` (**`1.46×`**) |
| **C9** (`5 963`) | `0.560` | `0.691` | `0.631` | `0.655` | `0.735` | `1.46×` | `78.9%` | `50%` | *(dernier cycle — arrêt propre)* |

> [!TIP]
> Même au **Cycle 9** après avoir déjà extrait **1 600 images difficiles** du pool, `ENS_C_LSE` capture encore **`78.9 %`** de l'Oracle sur le Top-20 % (`79.5 %` au Cycle 6), maintient un **`NDCG@20%` à `0.735`** (`0.849` sur `val` i.i.d. au C8) et sélectionne systématiquement des lots dont la **loss réelle moyenne est `1.46×` à `1.68×` supérieure** à celle d'un tirage aléatoire !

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

| Caractéristique | 🟣 Pipeline **RF-DETR** *(recommandé — benchmarké sur 9 cycles)* | 🔵 Pipeline **YOLOv12n** *(pipeline alternatif)* |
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
├── README.md                                           # Documentation & benchmark 9 cycles (ce fichier)
├── .gitignore                                          # Exclut datasets/, data/, runs/, poids et .venv/
├── performances_bench_al.csv                           # Résultats 9 cycles — Active Learning (RF-DETR Nano)
├── performances_bench_al_per_class.csv                 # Détail 20 classes / 9 cycles — Active Learning
├── performances_bench_random.csv                       # Résultats 9 cycles — Random Baseline (RF-DETR Nano)
├── performances_bench_random_per_class.csv             # Détail 20 classes / 9 cycles — Random Baseline
│
├── assets/                                             # Graphiques comparatifs du benchmark (haute résolution)
│   ├── benchmark_al_vs_random_curves.png               # Dashboard 4 panneaux (mAP50-95, mAP50/75, Δ/cycle, FN & p90)
│   ├── benchmark_per_class_delta.png                   # Comparaison moyenne par classe C2→C9 (Δ AP50-95 & Δ AP75)
│   └── benchmark_predictor_diagnostics.png             # Robustesse du prédicteur Shift-Proof ENS_C_LSE (9 cycles)
│
├── scripts/
│   ├── RF_DETR/                                        # 🟣 Pipeline RF-DETR Shift-Proof (principal)
│   │   ├── README.md                                   # Documentation détaillée RF-DETR
│   │   ├── download_voc2007.py                         # Téléchargement & conversion VOC 2007 -> YOLO
│   │   ├── split_dataset.py                            # Split 4-way reproductible (train / val / pool / test gelé)
│   │   ├── run_benchmark_al_vs_random.sh               # Lanceur clé en main AL vs Random (fresh / resume + résumé)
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
> Les scripts shell détectent automatiquement `.venv/bin/python` à la racine du dépôt.

---

## 🚀 Reproduire le benchmark

### 1. Télécharger PASCAL VOC 2007 (une seule fois)

```bash
python scripts/RF_DETR/download_voc2007.py
```

### 2. Lancer un benchmark complet AL vs Random en une seule commande

Le script [`scripts/RF_DETR/run_benchmark_al_vs_random.sh`](scripts/RF_DETR/run_benchmark_al_vs_random.sh) automatise la création des deux splits 4-way identiques (`seed=42`, *frozen test* `2 000`, `val` fixe `200`), l'enchaînement **Active Learning → Random**, les logs horodatés dans `runs/rf_detr/logs/` et le tableau comparatif final :

```bash
# Reproduire les 9 cycles complets from scratch (400 -> 2 000 images labellisées)
bash scripts/RF_DETR/run_benchmark_al_vs_random.sh --cycles 9 --n-select 200 --tag 9c

# Ou lancer 6 cycles par défaut (400 -> 1 400 images labellisées)
bash scripts/RF_DETR/run_benchmark_al_vs_random.sh

# Prolonger un benchmark existant de +3 cycles (dispatch en attente + 3 cycles AL puis Random)
bash scripts/RF_DETR/run_benchmark_al_vs_random.sh --mode resume --cycles 3

# Prévisualiser les commandes sans exécuter
bash scripts/RF_DETR/run_benchmark_al_vs_random.sh --cycles 9 --dry-run
```

<details>
<summary><b>⚙️ Principales options CLI de <code>run_benchmark_al_vs_random.sh</code> & <code>run_active_learning_loop.sh</code></b></summary>

<br/>

| Option | Défaut | Description |
| :--- | :---: | :--- |
| `--mode` | `fresh` | `fresh` (crée 2 splits propres `seed=42`) ou `resume` (poursuit un benchmark existant) |
| `--cycles` | `6` *(fresh)* / `3` *(resume)* | Nombre de cycles à exécuter pour AL et pour Random |
| `--tag` | `<N>c` *(fresh)* / vide *(resume)* | Suffixe des dossiers & CSV (ex. `--tag 9c` → `performances_bench_*_9c.csv`) |
| `--only` | `both` | Exécuter `both`, uniquement `al` ou uniquement `random` |
| `--model` | `nano` | Variante RF-DETR : `nano` (384px), `small` (512px), `base` (560px), `medium` (576px), `large` (704px) |
| `--n-select` / `--val-ratio` | `200` / `0.0` | Images ajoutées par cycle (`val_ratio=0.0` conserve une validation i.i.d. fixe anti-biais) |
| `--ucb-kappa` / `--density-alpha` | `0.5` / `0.50` | Exploration épistémique UCB (`pred + κ·std`) et pondération de densité d'objets |
| `--lp-arch` / `--lp-folds` / `--lp-epochs` | `shift_proof_ens` / `10` / `500` | Architecture, K-Fold CV et époques du prédicteur de loss |

</details>

<details>
<summary><b>🛠️ Exécution manuelle pas à pas (RF-DETR & YOLOv12n)</b></summary>

<br/>

**🟣 Étapes individuelles RF-DETR :**
```bash
# 0. Créer le split 4-way anti-biais (200 train / 200 val fixe / 2000 test gelé / 7563 pool)
python scripts/RF_DETR/split_dataset.py --n-train 200 --n-val 200 --n-test 2000 --seed 42 --dest data_bench_al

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
| 📊 [`performances_bench_al.csv`](performances_bench_al.csv) | Journal complet des 9 cycles Active Learning (détection + métriques prédicteur `ENS_C_LSE`) |
| 📊 [`performances_bench_random.csv`](performances_bench_random.csv) | Journal complet des 9 cycles Random Baseline sur le même frozen test |
| 📋 [`performances_bench_al_per_class.csv`](performances_bench_al_per_class.csv) & [`performances_bench_random_per_class.csv`](performances_bench_random_per_class.csv) | Détail `Precision / Recall / F1 / mAP50 / mAP75 / mAP50-95` pour les 20 classes VOC sur les 9 cycles |
| 🚀 [`scripts/RF_DETR/run_benchmark_al_vs_random.sh`](scripts/RF_DETR/run_benchmark_al_vs_random.sh) | Script automatisé pour lancer ou prolonger le benchmark AL vs Random |
| 🟣 [`scripts/RF_DETR/README.md`](scripts/RF_DETR/README.md) | Documentation technique complète du pipeline **RF-DETR** |
| 🔵 [`scripts/yolov12/README.md`](scripts/yolov12/README.md) | Documentation technique complète du pipeline **YOLOv12n** |
