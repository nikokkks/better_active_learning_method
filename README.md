<div align="center">

# 🎯 Better Active Learning Method — Object Detection

**Active Learning en boucle fermée piloté par prédiction de loss via `TabPFN v3.5` (Full-Fit unique sur `train+val`) pour la détection d'objets (`RF-DETR` & `YOLOv12`) sur PASCAL VOC 2007.**

[![Python](https://img.shields.io/badge/Python-3.12+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![RF-DETR](https://img.shields.io/badge/RF--DETR-DINOv2%20Nano-6D28D9?style=for-the-badge)](scripts/RF_DETR/README.md)
[![TabPFN](https://img.shields.io/badge/Loss%20Predictor-TabPFN%20v3.5%20Full--Fit-DC2626?style=for-the-badge)](#-comparaison-des-prédicteurs-de-loss--tabpfn-v35-vs-shift-proof-dl)
[![Benchmark](https://img.shields.io/badge/Benchmark-4%20Cycles%20appariés%20%2B%20AL%20C5-0284C7?style=for-the-badge)](#protocole-expérimental-anti-biais-4-split-frozen-test)

[![Win Rate](https://img.shields.io/badge/Cycles%20d'acquisition%20gagnés%20(C2→C4)-3%2F3%20(100%25)-059669?style=flat-square)](#comparaison-cycle-par-cycle-c1--c4-appariés--c5-al)
[![Latest AL](https://img.shields.io/badge/Dernier%20checkpoint%20AL%20(C5%20%7C%20800%20imgs)-68.83%25%20mAP50--95%20%7C%2086.78%25%20mAP50-6D28D9?style=flat-square)](#comparaison-cycle-par-cycle-c1--c4-appariés--c5-al)
[![Box Efficiency](https://img.shields.io/badge/Économie%20de%20boîtes%20(C4)-−100%20boîtes%20(−7.9%25)%20%7C%20−68%20FN-0284C7?style=flat-square)](#efficacité-par-boîte-annotée--qualité-de-convergence)
[![TabPFN Gain](https://img.shields.io/badge/TabPFN%20v3.5%20vs%20DL%20(Pool%205963)-ρ%3D0.739%20vs%200.560%20(%2B0.179)-DC2626?style=flat-square)](#-comparaison-des-prédicteurs-de-loss--tabpfn-v35-vs-shift-proof-dl)

<br/>

[🏆 Benchmark AL vs Random](#-benchmark-actuel--active-learning-tabpfn-v35-vs-random) •
[⚡ Convergence & Boîtes](#efficacité-par-boîte-annotée--qualité-de-convergence) •
[📊 Analyse par classe](#analyse-par-classe-20-classes-pascal-voc-2007) •
[🔮 TabPFN v3.5 vs DL](#-comparaison-des-prédicteurs-de-loss--tabpfn-v35-vs-shift-proof-dl) •
[🧠 Architecture](#-architecture--méthodologie) •
[📁 Structure](#-structure-du-dépôt) •
[🔧 Installation](#-installation) •
[🚀 Reproduction](#-reproduire-les-expériences)

</div>

---

## ✨ Synthèse des résultats actuels

Évaluation impartiale sur un **jeu de test gelé de 2 000 images (`5 024` objets, `20` classes PASCAL VOC 2007)**, à split initial (`seed=42`) et recette de convergence **RF-DETR Nano (`384 px`)** strictement identiques (`+100` images/cycle `pool → train`, validation i.i.d. fixe de `200` images) :

<div align="center">

| 🏆 Benchmark AL vs Random (`C2→C4`, 3 cycles d'acq.) | 🔎 Objets manqués & Queue difficile (`C2→C4`) | 🚀 Progression Active Learning (`C1 → C5`, `800` imgs) | 🔮 Prédicteur `TabPFN v3.5` (Full-Fit unique) |
| :---: | :---: | :---: | :---: |
| **`3 / 3` (100 %)** gagnés sur `mAP50-95`, `mAP50` & `F1` | **`3 / 3`** gagnés sur `FN @0.25` (**`−46.3` FN/cycle** moy.) | **`68.83%`** `mAP50-95` (**`+5.63 pts`** vs C1) | **`ρ = 0.739`** vs `0.560` DL (**`+0.179`**) sur pool `5 963` |
| Écart moy. `C2→C4` : **`+0.21 pt`** `mAP50-95` · **`+0.40 pt`** `mAP50` | **`−68` FN** à C4 (`474` vs `542`) · **`466` FN** à C5 | **`86.78%`** `mAP50` · **`75.35%`** `mAP75` · **`80.96%`** `F1` | **`ρ = 0.644 → 0.705`** & **`NDCG@20 = 0.766`** en boucle |
| **`+0.71 pt`** moy. `F1` · **`+0.29 pt`** moy. `mAP75` (`2/3`) | **`3 / 3`** gagnés sur `Loss p90` (**`−0.130`** moy.) | **`−100` boîtes `train` (`−7.9%`)** à C4 vs Random | **1 seul fit GPU (`~49 s`)** · **zéro K-Fold** · **`77.5%`** cov. `q10-q90` |

</div>

> [!IMPORTANT]
> **Résultats actuels en date du benchmark `tabpfn_4add` :**
> 1. **Benchmark apparié `C1 → C4` (`400 → 700` images labellisées, `+100`/cycle) :** l'Active Learning (`TabPFN v3.5` Full-Fit + `hybrid`) bat Random sur **100 % des cycles d'acquisition (`3/3`)** simultanément sur **`mAP50-95`**, **`mAP50`**, **`F1`**, **`FN @0.25`** et **`Loss p90`**, tout en annotant **`−100` boîtes de moins (`−7.9%`)** à budget d'images égal (`1 161` vs `1 261` boîtes au Cycle 4).
> 2. **Poursuite en cours (`--mode resume`) :** le **Cycle 5 Active Learning (`800` images labellisées, `600 train + 200 val`)** est complété et atteint **`68.83%` `mAP50-95`**, **`86.78%` `mAP50`**, **`75.35%` `mAP75`**, **`80.96%` `F1`** et **`466` FN** (`Loss p90 = 5.453`), tandis que les cycles suivants (`AL C6+` et `Random C5+`) poursuivent l'extension du benchmark.
> 3. **Saut qualitatif du prédicteur de loss :** le passage du prédicteur Deep Learning K-Fold (`train_loss_predictor.py`, `ENS_C_LSE`) à un **unique Full-Fit local de `TabPFN v3.5`** sur 100 % de `train+val` (`train_loss_predictor_tabpfn.py`) améliore massivement le ranking sur le pool non labellisé (**Spearman `ρ = 0.560 → 0.739`**, **`+0.179`** ; **Kendall `τ = 0.393 → 0.559`** ; **NDCG@20% `0.735 → 0.774`** ; **Top-100 true loss `+0.261`**).

---

## 🏆 Benchmark actuel — Active Learning (`TabPFN v3.5`) vs Random

### Protocole expérimental anti-biais (4-Split Frozen-Test)

Pour éliminer les biais méthodologiques classiques de l'Active Learning (*pool-shrinkage bias* sur le jeu de test et dérive de l'early stopping par pollution de la validation), les deux pipelines partagent un **protocole 4-split strictement identique** sur **PASCAL VOC 2007** (`9 963` images, `20` classes, `seed=42`) :

| Paramètre du protocole | 🟣 Benchmark **Active Learning** (`tabpfn_4add`) | ⚪ Benchmark **Random** (`tabpfn_4add`) |
| :--- | :--- | :--- |
| **Détecteur & résolution** | `RF-DETR Nano` (DINOv2 Windowed Small, `384×384`, EMA `0.994`, `tau=100`, `multi_scale=per-batch`) | **Strictement identique** |
| **Recette de convergence** | `epochs=100`, `batch=8×2=16`, `lr=3.2e-4`, `lr_enc=4.0e-4`, `wd=5e-4`, `cosine` (`min=0.01`, `warmup=3.0`), `vit_decay=0.80`, `comp_decay=0.70`, `drop_path=0.05`, `clip=0.1`, `aug=light`, `patience=35` (`min_delta=5e-4`) | **Strictement identique** |
| **Split initial (`seed=42`)** | `200` `train` (`523` boîtes) · `200` `val` i.i.d. fixe (`489` boîtes) · `7 563` `pool` (`18 604` boîtes) | **Strictement identique** |
| **Jeu de test gelé (`test`)** | **`2 000` images** (`5 024` instances GT, 20/20 classes) — jamais touché par l'acquisition | **Strictement identique** |
| **Validation (`val_ratio=0.0`)** | **`200` images i.i.d. fixes** — early stopping et sélection EMA totalement impartiaux | **Strictement identique** |
| **Acquisition & budget actuel** | `+100` images/cycle (`pool → train`) : **C1→C4** appariés (`400→700`) + **C5 AL** complété (`800`) | `+100` images/cycle (`pool → train`) : **C1→C4** (`400→700`, `C5+` en attente) |
| **Stratégie de sélection** | **`TabPFN v3.5` (1× Full-Fit local sur `train+val`, 263 features Ultra-V2) + `hybrid`** : UCB (`κ=0.5`, std calibré `q10–q90`) + densité (`α=0.50`) → Top-4× (`400`) → k-Center (`100`) | **Tirage uniforme aléatoire** (`strategy=random`, `100` imgs/cycle) |
| **Logs CSV vérifiés** | [`performances_bench_al_tabpfn_4add.csv`](performances_bench_al_tabpfn_4add.csv) · [par classe](performances_bench_al_tabpfn_4add_per_class.csv) | [`performances_bench_random_tabpfn_4add.csv`](performances_bench_random_tabpfn_4add.csv) · [par classe](performances_bench_random_tabpfn_4add_per_class.csv) |

---

### Courbes d'apprentissage & Gains comparés (`C1 → C4` appariés)

<p align="center">
  <img src="assets/benchmark_al_vs_random_curves.png" alt="Benchmark RF-DETR sur 4 Cycles (400 à 700 images) — Active Learning TabPFN v3.5 + Hybrid vs Random" width="100%" />
  <br/>
  <em>Comparaison Active Learning TabPFN v3.5 + Hybrid (violet) vs Random Baseline (gris) sur les 4 cycles appariés (400 → 700 images labellisées), évaluée sur le frozen test de 2 000 images (5 024 objets).</em>
</p>

---

### Comparaison cycle par cycle (`C1 → C4` appariés + `C5` AL)

Toutes les métriques ci-dessous sont mesurées sur le **même jeu de test gelé de 2 000 images** (`5 024` instances GT, 20 classes) :

| Cycle | Budget (`train`+`val`) | `mAP50-95` (AL vs RND) | `Δ mAP50-95` | `mAP50` (AL vs RND) | `mAP75` (AL vs RND) | `Δ mAP75` | `F1` (AL vs RND) | `FN @0.25` *(↓)* | `Loss p90` *(↓)* | Boîtes `train` (AL vs RND) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C1** *(init)* | `400` (`200+200`) | `63.20%` vs `62.82%` | `+0.38 pt` | `80.68%` vs `80.25%` | `69.14%` vs `68.87%` | `+0.28 pt` | `76.06%` vs `74.77%` | `812` vs `743` | `6.154` vs `6.198` | `523` vs `523` |
| **C2** | `500` (`300+200`) | **`64.22%`** vs `64.12%` | **`+0.10 pt`** | **`81.52%`** vs `80.75%` | `71.01%` vs `71.47%` | `−0.45 pt` | **`75.68%`** vs `75.00%` | **`608`** vs `634` | **`5.718`** vs `5.722` | **`726`** vs `779` |
| **C3** | `600` (`400+200`) | **`66.88%`** vs `66.40%` | **`+0.47 pt`** | **`84.50%`** vs `84.21%` | **`73.71%`** vs `72.63%` | **`+1.08 pt`** | **`79.65%`** vs `78.42%` | **`578`** vs `623` | **`5.658`** vs `5.940` | **`922`** vs `1 003` |
| **C4** | `700` (`500+200`) | **`68.21%`** vs `68.15%` | **`+0.06 pt`** | **`85.81%`** vs `85.67%` | **`74.93%`** vs `74.70%` | **`+0.23 pt`** | **`80.00%`** vs `79.77%` | **`474`** vs `542` | **`5.550`** vs `5.655` | **`1 161`** vs `1 261` |
| **Moy. C2→C4** | *3 cycles d'acq.* | **`66.44%`** vs `66.23%` | **`+0.21 pt`** | **`83.95%`** vs `83.54%` | **`73.22%`** vs `72.93%` | **`+0.29 pt`** | **`78.44%`** vs `77.73%` | **`553`** vs `600` | **`5.642`** vs `5.772` | **AL < RND (`3/3`)** |
| **Victoires AL** | *C2 → C4* | **`3 / 3` (100%)** | *+0.21 pt moy.* | **`3 / 3` (100%)** | **`2 / 3` (67%)** | *+0.29 pt moy.* | **`3 / 3` (100%)** | **`3 / 3` (−46.3/c)** | **`3 / 3` (−0.130)** | **`−100` boîtes (−7.9%)** |
| **C5** *(AL)* | `800` (`600+200`) | **`68.83%`** vs *en attente* | *—* | **`86.78%`** vs *—* | **`75.35%`** vs *—* | *—* | **`80.96%`** vs *—* | **`466`** vs *—* | **`5.453`** vs *—* | **`1 389`** vs *—* |

> [!NOTE]
> **Pourquoi le `F1` affiché peut être légèrement inférieur à `Precision` et `Recall` globaux :** les colonnes `precision`, `recall` et `f1` de `rf-detr` / `DetMetrics` sont des **moyennes macro sur les 20 classes** (`mean_c(P_c)`, `mean_c(R_c)`, `mean_c(F1_c)`). Par l'inégalité de Jensen, la moyenne des moyennes harmoniques par classe est toujours inférieure ou égale à la moyenne harmonique des moyennes macro dès que `P_c` et `R_c` varient d'une classe à l'autre.

---

### Efficacité par boîte annotée & Qualité de convergence

<p align="center">
  <img src="assets/benchmark_training_convergence.png" alt="Convergence d'entraînement RF-DETR au fil des cycles (AL C1-C5 vs Random C1-C4)" width="100%" />
  <br/>
  <em>Suivi de convergence RF-DETR Nano sur les cycles (AL plein C1→C5, Random pointillé C1→C4) : Validation EMA mAP50-95 (pic 73.4% à AL C5), train loss régulière et schedule Warmup (3 époques) + Cosine decay (lr = 3.2e-4 → 3.2e-6).</em>
</p>

| Indicateur d'efficacité (C1 → C4 / C5) | 🟣 Active Learning (`TabPFN v3.5`) | ⚪ Random Baseline | 🎯 Bénéfice observé |
| :--- | :--- | :--- | :--- |
| **Budget d'annotation boîtes à C4 (`500` imgs `train`)** | **`1 161` boîtes** (`2.32` boîtes/img) | `1 261` boîtes (`2.52` boîtes/img) | **`−100` boîtes à annoter (−7.9 %)** à performances supérieures |
| **Objets manqués `FN @0.25` sur le test (`5 024` GT)** | `812` (C1) → **`474`** (C4) → **`466`** (C5) | `743` (C1) → `542` (C4) | **`−68` objets manqués à C4 (`−12.5%`)**, **`−346` FN** sur C1→C5 (`−42.6%`) |
| **Queue d'images difficiles (`Loss p90` test)** | `6.154` (C1) → **`5.550`** (C4) → **`5.453`** (C5) | `6.198` (C1) → `5.655` (C4) | Réduction constante des cas extrêmes (`3/3` cycles gagnés) |
| **Convergence `val/ema_mAP_50_95` (pic EMA)** | `69.1%` → `70.7%` → `72.4%` → `72.6%` → **`73.4%`** (C5) | `68.1%` → `69.3%` → `73.1%` → `73.4%` (C4) | Courbe lisse, early stopping propre (`patience=35`) sans effondrement |

> [!TIP]
> **Gain authentique par boîte annotée (zéro biais vers les images surpeuplées) :** à **chaque cycle d'acquisition (`C2`, `C3`, `C4`)**, le jeu d'entraînement sélectionné par Active Learning contient **moins de boîtes** que le tirage aléatoire (`726` vs `779` à C2, `922` vs `1 003` à C3, `1 161` vs `1 261` à C4), tout en obtenant un meilleur `mAP50-95`, un meilleur `mAP50`, un meilleur `F1` et jusqu'à **`68` faux négatifs en moins** sur le jeu de test gelé.

---

### Analyse par classe (20 classes PASCAL VOC 2007)

<p align="center">
  <img src="assets/benchmark_per_class_delta.png" alt="Analyse par classe PASCAL VOC 2007 — Active Learning vs Random (C2-C4 et C4)" width="100%" />
  <br/>
  <em>Écart moyen par classe sur les 3 cycles d'acquisition appariés C2→C4 (gauche, 11/20 classes gagnées) et au Cycle 4 (droite, 10/20 classes gagnées) sur le frozen test de 2 000 images.</em>
</p>

Sur la moyenne des cycles d'acquisition appariés (`C2 → C4`), Active Learning devance Random sur **`11 / 20` classes** en `mAP50-95` et **`11 / 20` classes** en `mAP75`, avec des gains marqués sur des classes structurellement complexes ou difficiles : **`train` (`+4.57 pts`)**, **`bicycle` (`+3.24 pts`, `+5.63 pts` à C4)**, **`tvmonitor` (`+2.72 pts`)**, **`cow` (`+2.53 pts`, `65.62%` à AL C5)**, **`chair` (`+1.91 pts`)** ainsi que la classe la plus difficile du dataset **`pottedplant` (`+1.07 pt` moy., `+3.34 pts` à C4, `46.87%` à AL C5)**.

<details>
<summary><b>📋 Voir le tableau détaillé des 20 classes PASCAL VOC 2007 (moyenne C2→C4, Cycle 4 & Cycle 5 AL)</b></summary>

<br/>

| Classe | Instances (`test`) | `AP50-95` moy. C2→C4 (AL vs RND) | `Δ AP50-95` (C2→C4) | `Δ AP75` (C2→C4) | `AP50-95` C4 (AL vs RND) | `Δ AP50-95` (C4) | `AP50-95` C5 (AL) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`train`** | 110 | **`76.47%`** vs `71.90%` | **`+4.57`** | **`+6.46`** | **`75.09%`** vs `72.77%` | **`+2.33`** | **`76.80%`** |
| **`bicycle`** | 144 | **`68.72%`** vs `65.48%` | **`+3.24`** | **`+4.20`** | **`71.39%`** vs `65.76%` | **`+5.63`** | **`70.21%`** |
| **`tvmonitor`** | 119 | **`72.90%`** vs `70.19%` | **`+2.72`** | **`+1.50`** | `72.71%` vs `72.84%` | `−0.13` | **`75.37%`** |
| **`cow`** | 122 | **`55.11%`** vs `52.58%` | **`+2.53`** | **`+3.68`** | `57.44%` vs `59.03%` | `−1.59` | **`65.62%`** |
| **`chair`** | 304 | **`60.40%`** vs `58.49%` | **`+1.91`** | **`+3.27`** | **`64.39%`** vs `61.82%` | **`+2.58`** | **`60.85%`** |
| **`aeroplane`** | 115 | **`71.17%`** vs `69.80%` | **`+1.37`** | **`+2.25`** | **`73.05%`** vs `73.03%` | **`+0.01`** | **`75.24%`** |
| **`pottedplant`** *(pire)* | 251 | **`44.07%`** vs `43.00%` | **`+1.07`** | **`+2.01`** | **`46.26%`** vs `42.92%` | **`+3.34`** | **`46.87%`** |
| **`cat`** *(meilleure)* | 139 | **`81.13%`** vs `80.32%` | **`+0.80`** | `−0.34` | **`83.57%`** vs `79.68%` | **`+3.89`** | **`83.25%`** |
| **`sofa`** | 100 | **`65.17%`** vs `64.41%` | **`+0.76`** | **`+3.16`** | `64.75%` vs `66.17%` | `−1.42` | **`64.11%`** |
| **`dog`** | 193 | **`78.19%`** vs `77.44%` | **`+0.75`** | **`+2.33`** | **`81.64%`** vs `79.28%` | **`+2.36`** | **`78.61%`** |
| **`bottle`** | 155 | **`61.87%`** vs `61.75%` | **`+0.12`** | `−0.32` | `61.67%` vs `62.22%` | `−0.55` | `59.92%` |
| `diningtable` | 75 | `60.38%` vs `60.63%` | `−0.25` | **`+0.93`** | `61.17%` vs `67.50%` | `−6.33` | `57.78%` |
| `motorbike` | 126 | `68.80%` vs `69.06%` | `−0.26` | `−3.61` | `70.78%` vs `70.85%` | `−0.07` | `71.08%` |
| `car` | 480 | `77.48%` vs `78.11%` | `−0.64` | `−0.77` | `78.68%` vs `79.32%` | `−0.64` | `79.47%` |
| `person` | 1 980 | `66.87%` vs `67.51%` | `−0.64` | **`+0.17`** | **`67.79%`** vs `67.47%` | **`+0.31`** | `68.00%` |
| `bird` | 206 | `61.67%` vs `62.36%` | `−0.68` | `−1.67` | **`63.81%`** vs `62.16%` | **`+1.65`** | `64.16%` |
| `boat` | 110 | `55.38%` vs `58.11%` | `−2.73` | `−3.39` | `60.46%` vs `61.91%` | `−1.44` | `60.22%` |
| `horse` | 142 | `72.52%` vs `75.52%` | `−3.00` | `−4.07` | `74.17%` vs `78.95%` | `−4.78` | `75.85%` |
| `bus` | 90 | `76.67%` vs `79.92%` | `−3.25` | `−3.08` | `74.79%` vs `83.12%` | `−8.33` | **`81.37%`** |
| `sheep` | 63 | `53.79%` vs `57.94%` | `−4.15` | `−6.97` | **`60.65%`** vs `56.20%` | **`+4.45`** | **`61.85%`** |

</details>

---

### Robustesse du prédicteur `TabPFN v3.5` au fil des cycles (`C1 → C5`)

<p align="center">
  <img src="assets/benchmark_predictor_diagnostics.png" alt="Diagnostics du Prédicteur de Loss TabPFN v3.5 + Hybrid sur les cycles C1 à C5" width="100%" />
  <br/>
  <em>Évolution de la qualité de ranking (Spearman ρ, NDCG@20%, Pearson r, Kendall τ) et de la capture Oracle sur le pool non labellisé (7 563 → 7 163 images) au fil des 5 cycles Active Learning.</em>
</p>

À chaque cycle, **un seul fit GPU de `TabPFN v3.5`** sur 100 % des images labellisées (`train + val`, **zéro K-Fold**) prédit la loss exacte et l'incertitude calibrée sur l'intégralité du pool non labellisé (`> 7 100` images) en **moins d'une minute (`~49 s` à C5)** :

| Cycle (Pool) | `train+val` | Spearman `ρ` | Kendall `τ` | Pearson `r` | `NDCG@20%` | Lift Top-10% | Capture Oracle Top-20% | Top-100 ∈ vrai Top-10% | Loss réelle batch 100 vs pool |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C1** (`7 563`) | `400` | `0.644` | `0.470` | `0.470` | `0.684` | `1.53×` | `73.5%` | `46%` | **`5.91`** vs `3.70` (**`1.60×`**) |
| **C2** (`7 463`) | `500` | `0.671` | `0.493` | `0.538` | `0.742` | `1.44×` | `79.1%` | `41%` | **`5.68`** vs `3.65` (**`1.56×`**) |
| **C3** (`7 363`) | `600` | `0.682` | `0.502` | `0.533` | `0.731` | `1.46×` | `78.7%` | `33%` | **`5.22`** vs `3.52` (**`1.48×`**) |
| **C4** (`7 263`) | `700` | **`0.705`** | **`0.529`** | `0.572` | **`0.766`** | `1.51×` | `81.1%` | `60%` | **`5.60`** vs `3.45` (**`1.62×`**) |
| **C5** (`7 163`) | `800` | `0.696` | `0.517` | **`0.577`** | `0.764` | `1.50×` | **`81.5%`** | **`69%`** | **`5.28`** vs `3.33` (**`1.58×`**) |

> [!TIP]
> **Signal de difficulté réel confirmé sur le jeu de test gelé (`C5`) :** sur les `2 000` images du frozen test jamais vues par le détecteur ni par TabPFN, le prédicteur atteint **`ρ = 0.686`**, **`NDCG@20% = 0.736`** et **`80.4%`** de capture Oracle Top-20%. Sur les `100` images prédites comme les plus difficiles, le F1 réel de détection du modèle chute à **`47.0%`** (contre `80.6%` sur l'ensemble du test), confirmant que TabPFN v3.5 cible exactement les zones de défaillance du détecteur.

---

## 🔮 Comparaison des prédicteurs de loss : `TabPFN v3.5` vs `Shift-Proof DL`

Avant de remplacer l'ancien prédicteur Deep Learning (`scripts/RF_DETR/active_learning/train_loss_predictor.py`, ensemble 10-Fold `ENS_C_LSE`) dans la boucle d'Active Learning, nous avons réalisé un **benchmark face-à-face strictement identique** (`scripts/RF_DETR/compare_loss_predictors.sh`) sur les mêmes features extraites (`2 000` images `train+val` → prédiction sur **`N = 5 963`** images de pool non vues, mêmes `263` features `Ultra-V2 + class_max_conf`) :

<p align="center">
  <img src="assets/comparison_dl_vs_tabpfn_test.png" alt="Comparaison Test/Pool (N=5963) — Moving Average glissante et courbe de capture de loss : TabPFN v3.5 Full-Fit vs Shift-Proof DL" width="100%" />
  <br/>
  <em>Gauche : moyenne glissante (w=150) de la loss RF-DETR réelle triée par score prédit (TabPFN v3.5 rouge colle nettement mieux à l'Oracle vert que le DL bleu). Droite : courbe de capture cumulée de la loss réelle.</em>
</p>

<p align="center">
  <img src="assets/comparison_dl_vs_tabpfn_metrics.png" alt="Synthèse comparative des métriques Active Learning et accord de classement DL vs TabPFN v3.5" width="100%" />
  <br/>
  <em>Gauche : supériorité systématique de TabPFN v3.5 (1× Full-Fit) sur les 8 métriques clés. Droite : accord de rang entre DL et TabPFN (Spearman = 0.775, 48/100 Top-100 en commun, Jaccard = 31.6%).</em>
</p>

| Métrique sur le pool non vu (`N = 5 963` images) | 🔵 Shift-Proof DL (`ENS_C_LSE`, 10-Fold) | 🔴 **TabPFN v3.5** (`1× Full-Fit train+val`) | Δ (`TabPFN − DL`) |
| :--- | :---: | :---: | :---: |
| **Spearman `ρ`** *(corrélation de rang globale)* | `0.5596` | **`0.7389`** | **`+0.1794`** |
| **Kendall `τ`** *(concordance par paires)* | `0.3925` | **`0.5590`** | **`+0.1665`** |
| **Pearson `r`** *(linéarité)* | `0.4786` | **`0.6042`** | **`+0.1257`** |
| **NDCG@20%** *(qualité du classement de tête)* | `0.7346` | **`0.7738`** | **`+0.0392`** |
| **RMSE / MAE** *(calibration de la loss prédite)* | `3.000` / `2.743` | **`1.108` / `0.637`** | **`−1.892` / `−2.107`** |
| **Capture Oracle Top-5% / Top-10% / Top-20%** | `64.5%` / `71.6%` / `78.9%` | **`68.2%`** / **`75.4%`** / **`82.5%`** | **`+3.7` / `+3.8` / `+3.6 pts`** |
| **Lift Top-10% vs Random** | `1.46×` | **`1.54×`** | **`+0.08×`** |
| **Top-100 Mean True Loss** *(Oracle = `8.511`)* | `4.771` (`56.1%` Oracle) | **`5.032`** (**`59.1%`** Oracle) | **`+0.261` (`+3.1 pts`)** |
| **Top-100 dans le vrai Top-10% / vrai Top-5%** | `49%` / `39%` | **`68%`** / **`44%`** | **`+19 pts` / `+5 pts`** |
| **Calibration empirique `q10–q90` (cible 80%)** | *N/A (std inter-folds)* | **`77.5%`** sur `5 963` images | Incertitude UCB native |
| **Protocole d'entraînement** | 10-Fold × 500 époques (multi-têtes) | **1 seul fit GPU (`~79 s` sur RTX 5060)** | **Zéro K-Fold, zéro tuning** |

---

## 🧠 Architecture & Méthodologie

L'idée centrale consiste à **prédire la loss exacte (`SetCriterion` : `box_l1 + cls_ce + giou`)** que le détecteur **RF-DETR** commettrait sur chaque image non annotée du pool, à partir de signaux internes multi-couches **sans aucune vérité terrain** :

```mermaid
flowchart LR
    A["🗂️ Split 4-Way Anti-Biais<br/>(train / val fixe / pool / test gelé)"] --> B["🏋️ RF-DETR Nano<br/>Cosine + Warmup + WD<br/>DropPath + EMA + Light Aug"]
    B --> C["🔬 Extraction Native<br/>171 features TTA (train+val & pool)<br/>+ 135 features (--no-tta frozen test)<br/>+ Embeddings P3/P4/P5/HS + SetCriterion"]
    C --> D["🔮 TabPFN v3.5 Local<br/>1× Full-Fit sur 100% train+val<br/>263 features Ultra-V2 (zéro K-Fold)<br/>Prédiction mean + q10..q90"]
    D --> E["🎯 Dispatch Hybrid<br/>UCB (pred + 0.5·std_q) + Densité (α=0.50)<br/>Top-4× → k-Center (embeddings HS+P5)<br/>+100 imgs pool → train"]
    E -->|"Boucle fermée (cycle suivant)"| B
    B -.->|"Évaluation impartiale"| F["📊 Frozen Test (2 000 imgs)<br/>CSV + per-class + 4 plots"]
```

### Les 4 piliers du pipeline actuel

1. **Extraction native RF-DETR + Feature Engineering `Ultra-V2` (`263` features)** (`extract_features_and_loss.py` & `shift_proof_models.py`)
   - Capture multi-couches du décodeur DETR (**171 features natives** avec TTA 4 vues : original, flip horizontal, scales `0.85×` et `1.15×` ; **135 features** en évaluation rapide `--no-tta`) : entropie BCE pondérée par confiance, *expected IoU-aware BCE*, énergie libre, instabilité inter-couches du décodeur (`L0→L1`), cohérence géométrique TTA (`GIoU`, `L1`, `IoU`), nouveauté `k-NN` dans l'espace latent `HS` et proxy de gradient `BADGE`.
   - Enrichissement **Ultra-V2 (`G1–G7`) + `class_max_conf` (20 classes)** → matrice de **`263` features tabulaires** combinant rangs intra-distribution, ratios multi-échelles et profils de confiance par classe.
2. **Prédicteur de loss `TabPFN v3.5` (Full-Fit unique local GPU, zéro K-Fold)** (`train_loss_predictor_tabpfn.py`)
   - Utilise la bibliothèque locale `tabpfn` (`TabPFNRegressor` v3.5 sur GPU) fittée **une seule fois sur 100 % de `train+val`** (aucun découpage K-Fold, zéro perte de données de contexte).
   - Produit simultanément l'espérance de loss (`mean`) et l'écart-type prédictif calibré issu des quantiles natifs `q10` et `q90` (`σ ≈ (q90 − q10) / 2.563`), alimentant directement l'exploration épistémique UCB.
   - L'ancien prédicteur Deep Learning Shift-Proof (`train_loss_predictor.py`, `ENS_C_LSE`) reste disponible en option (`--lp-arch shift_proof_ens`) et pour le benchmarking comparatif.
3. **Acquisition `Hybrid` anti-redondance & équilibrée** (`dispatch_selected_test.py`)
   - **Score combiné :** `score = z(pred_loss + 0.5 · std_q) + 0.50 · z(log1p(rf_soft_obj_count))` pour concilier difficulté prédite, incertitude épistémique et équilibre de densité d'objets.
   - **Diversité spatiale & sémantique :** pré-filtrage `Top-4×` (`400` candidates pour `+100` sélectionnées) puis algorithme glouton **k-Center (Core-Set)** dans l'espace des embeddings concaténés `HS + P5`.
4. **Recette de convergence RF-DETR Nano & Protocole 4-Split Anti-Biais** (`train_rf_detr.py` & `split_dataset.py`)
   - Entraînement stabilisé par `CosineAnnealing` + warmup linéaire (`3.0` époques), différentiation LR encodeur/décodeur (`lr=3.2e-4`, `lr_encoder=4.0e-4`, `vit_layer_decay=0.80`, `component_decay=0.70`), régularisation (`wd=5e-4`, `drop_path=0.05`, `clip_max_norm=0.1`, `aug_preset=light`) et `EMA` (`decay=0.994`, `tau=100`, `patience=35`).
   - Validation fixe (`val_ratio=0.0`) et jeu de test gelé (`2 000` images) pour garantir des mesures comparables d'un cycle à l'autre.

---

## 📁 Structure du dépôt

```text
better_active_learning_method/
├── README.md                                                     # Documentation & résultats actuels (ce fichier)
├── .gitignore                                                    # Exclut datasets/, data*/, runs/, poids et .venv/
├── performances_bench_al_tabpfn_4add.csv                         # Logs cycles AL (TabPFN v3.5 + Hybrid, C1→C5)
├── performances_bench_al_tabpfn_4add_per_class.csv               # Détail 20 classes / cycles — Active Learning
├── performances_bench_random_tabpfn_4add.csv                     # Logs cycles Random Baseline (C1→C4)
├── performances_bench_random_tabpfn_4add_per_class.csv           # Détail 20 classes / cycles — Random Baseline
│
├── assets/                                                       # Graphiques actuels haute résolution
│   ├── benchmark_al_vs_random_curves.png                         # Dashboard 4 panneaux AL vs Random (C1→C4)
│   ├── benchmark_per_class_delta.png                             # Écarts par classe VOC 2007 (moy. C2→C4 & C4)
│   ├── benchmark_predictor_diagnostics.png                       # Diagnostics TabPFN v3.5 au fil des cycles (C1→C5)
│   ├── benchmark_training_convergence.png                        # Courbes de convergence RF-DETR (EMA mAP, loss, LR)
│   ├── comparison_dl_vs_tabpfn_test.png                          # Moving average & capture Oracle : TabPFN v3.5 vs DL
│   └── comparison_dl_vs_tabpfn_metrics.png                       # Synthèse 8 métriques & accord de rang DL ↔ TabPFN
│
├── scripts/
│   ├── RF_DETR/                                                  # 🟣 Pipeline RF-DETR + TabPFN v3.5 (principal)
│   │   ├── README.md                                             # Documentation détaillée RF-DETR
│   │   ├── download_voc2007.py                                   # Téléchargement & conversion VOC 2007 -> YOLO
│   │   ├── split_dataset.py                                      # Split 4-way reproductible (train / val / pool / test gelé)
│   │   ├── run_benchmark_al_vs_random.sh                         # Lanceur tout-en-un AL vs Random (fresh / resume + plots)
│   │   ├── run_active_learning_loop.sh                           # Boucle complète automatisée (TabPFN v3.5, DL ou Random)
│   │   ├── compare_loss_predictors.sh                            # Benchmark comparatif direct TabPFN v3.5 vs DL K-Fold
│   │   ├── plot_benchmark_results.py                             # Générateur des 4 dashboards comparatifs du benchmark
│   │   ├── run_smoke_tuning.py                                   # Smoke tests d'hyperparamètres RF-DETR
│   │   ├── training/
│   │   │   ├── train_rf_detr.py                                  # Entraînement RF-DETR (EMA, cosine, warmup, early stopping)
│   │   │   └── tv_augmentations.py                               # Presets d'augmentation Torchvision (light / medium / strong)
│   │   └── active_learning/
│   │       ├── extract_features_and_loss.py                      # 171 features natives RF-DETR (135 sans TTA) + SetCriterion
│   │       ├── shift_proof_models.py                             # Ultra-V2 (G1-G7), Mono42, ENS_C_LSE (legacy DL)
│   │       ├── train_loss_predictor_tabpfn.py                    # Prédicteur TabPFN v3.5 Full-Fit (local) + mode --compare-only
│   │       ├── train_loss_predictor.py                           # Prédicteur legacy Shift-Proof DL K-Fold (ENS_C_LSE)
│   │       ├── dispatch_selected_test.py                         # Sélection (hybrid UCB+densité+k-Center / topk / random)
│   │       └── metrics_logger.py                                 # Logger CSV unifié & métriques de rang / capture Oracle
│   │
│   └── yolov12/                                                  # 🔵 Pipeline YOLOv12n (alternatif)
│       ├── README.md
│       ├── download_voc2007.py
│       ├── split_dataset.py
│       ├── run_active_learning_loop.sh
│       ├── training/train_yolo12n.py
│       └── active_learning/
│
├── datasets/                                                     # (généré, ignoré par Git) VOC 2007 brut
├── data_bench_*_tabpfn_4add/                                     # (générés) splits actifs 4-way AL & Random
└── runs/                                                         # (généré, ignoré par Git) checkpoints, logs & graphiques
```

---

## 🔧 Installation

### Prérequis
- **Linux** avec **Python 3.12+** (le téléchargement et le split n'utilisent que la bibliothèque standard).
- **GPU NVIDIA** avec CUDA (testé sur **RTX 5060 8 Go** avec PyTorch `cu128`).

### Environnement virtuel (recommandé avec `uv`)

```bash
# 1. Créer et activer l'environnement Python 3.12
uv venv --python 3.12 .venv
source .venv/bin/activate

# 2. Installer PyTorch CUDA (adapter cu121 / cu124 / cu128 selon votre GPU)
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 3. Installer RF-DETR, TabPFN (local v3.5), Ultralytics (DetMetrics & YOLOv12) et les libs scientifiques
uv pip install "rfdetr[train]" tabpfn ultralytics numpy scipy matplotlib pyyaml
```

> [!NOTE]
> Les scripts shell détectent automatiquement `.venv/bin/python` à la racine du dépôt. Au premier lancement, `tabpfn` télécharge automatiquement le checkpoint local `tabpfn-v3.5` dans `~/.cache/tabpfn/` (aucun appel `tabpfn-client` distant n'est utilisé par défaut).

---

## 🚀 Reproduire les expériences

### 1. Télécharger PASCAL VOC 2007 (une seule fois)

```bash
python scripts/RF_DETR/download_voc2007.py
```

### 2. Lancer un benchmark complet AL (`TabPFN v3.5`) vs Random en une seule commande

Le script [`scripts/RF_DETR/run_benchmark_al_vs_random.sh`](scripts/RF_DETR/run_benchmark_al_vs_random.sh) crée deux splits 4-way strictement identiques (`seed=42`, `200 train / 200 val fixe / 2 000 test gelé / 7 563 pool`), exécute les cycles **Active Learning (`TabPFN v3.5` Full-Fit unique sur `train+val`)** puis **Random**, journalise tous les CSV et génère automatiquement les 4 graphiques comparatifs :

```bash
# Reproduire exactement le benchmark actuel : 4 cycles (+100 imgs/cycle, 400 -> 700 labellisées)
bash scripts/RF_DETR/run_benchmark_al_vs_random.sh \
    --mode fresh \
    --cycles 4 \
    --n-select 100 \
    --tag tabpfn_4add

# Prolonger ce benchmark de +3 cycles supplémentaires (C5 -> C7, 800 -> 1 000 labellisées)
bash scripts/RF_DETR/run_benchmark_al_vs_random.sh \
    --mode resume \
    --cycles 3 \
    --n-select 100 \
    --tag tabpfn_4add

# Prévisualiser les commandes exactes sans exécuter
bash scripts/RF_DETR/run_benchmark_al_vs_random.sh --cycles 4 --n-select 100 --tag tabpfn_4add --dry-run
```

### 3. Comparer directement `TabPFN v3.5` (Full-Fit) vs `Shift-Proof DL` (K-Fold)

Le script [`scripts/RF_DETR/compare_loss_predictors.sh`](scripts/RF_DETR/compare_loss_predictors.sh) lance d'abord `TabPFN v3.5` (1× Full-Fit `train+val`), puis le prédicteur DL `train_loss_predictor.py`, et génère les graphiques superposés de comparaison :

```bash
bash scripts/RF_DETR/compare_loss_predictors.sh \
    --trainval-npz data_bench_al_tabpfn_4add/al_features_rf_detr_trainval.npz \
    --test-npz data_bench_al_tabpfn_4add/al_features_rf_detr_pool.npz \
    --out-root runs/rf_detr/compare_dl_vs_tabpfn
```

### 4. Régénérer les 4 tableaux de bord comparatifs

```bash
.venv/bin/python scripts/RF_DETR/plot_benchmark_results.py \
    --al-csv performances_bench_al_tabpfn_4add.csv \
    --random-csv performances_bench_random_tabpfn_4add.csv \
    --al-train-dir runs/rf_detr/training/rf_detr_bench_al_tabpfn_4add \
    --random-train-dir runs/rf_detr/training/rf_detr_bench_random_tabpfn_4add \
    --predictor-label "TabPFN v3.5 + Hybrid" \
    --out-dir runs/rf_detr/benchmark_plots_tabpfn_4add
```

<details>
<summary><b>⚙️ Principales options CLI de <code>run_benchmark_al_vs_random.sh</code> & <code>run_active_learning_loop.sh</code></b></summary>

<br/>

| Option | Défaut | Description |
| :--- | :---: | :--- |
| `--mode` | `fresh` | `fresh` (crée 2 splits identiques `seed=42`) ou `resume` (poursuit un benchmark existant) |
| `--cycles` | `6` *(fresh)* / `3` *(resume)* | Nombre de cycles à exécuter pour AL et pour Random |
| `--tag` | `<N>c` *(fresh)* / vide *(resume)* | Suffixe des dossiers & CSV (ex. `--tag tabpfn_4add`) |
| `--only` | `both` | Exécuter `both`, uniquement `al` ou uniquement `random` |
| `--n-select` / `--val-ratio` | `200` / `0.0` | Images ajoutées par cycle (`val_ratio=0.0` conserve une validation i.i.d. fixe anti-biais) |
| `--model` / `--epochs` / `--patience` | `nano` / `100` / `35` | Variante RF-DETR, époques max et patience d'early stopping (`min_delta=0.0005`) |
| `--lr` / `--lr-encoder` / `--lr-scheduler` | `3.2e-4` / `4.0e-4` / `cosine` | Recette de convergence RF-DETR (`warmup=3.0`, `wd=5e-4`, `drop_path=0.05`, `aug=light`) |
| `--lp-arch` / `--tabpfn-version` | `tabpfn` / `v3.5` | Prédicteur : `tabpfn` (Full-Fit local unique, défaut) ou `shift_proof_ens` (DL 10-Fold legacy) |
| `--ucb-kappa` / `--density-alpha` | `0.5` / `0.50` | Bonus d'incertitude UCB (`pred + κ·std_q`) et pondération de densité d'objets |

</details>

<details>
<summary><b>🛠️ Exécution manuelle pas à pas (RF-DETR + TabPFN v3.5 & YOLOv12n)</b></summary>

<br/>

**🟣 Étapes individuelles RF-DETR + TabPFN v3.5 :**
```bash
# 0. Créer le split 4-way anti-biais (200 train / 200 val fixe / 2000 test gelé / 7563 pool)
python scripts/RF_DETR/split_dataset.py --n-train 200 --n-val 200 --n-test 2000 --seed 42 --dest data_bench_al_tabpfn_4add

# 1. Entraîner RF-DETR Nano avec la recette de convergence
python scripts/RF_DETR/training/train_rf_detr.py \
    --data data_bench_al_tabpfn_4add/data.yaml --model nano --epochs 100 --batch 8 --grad-accum-steps 2 \
    --lr 3.2e-4 --lr-encoder 4.0e-4 --weight-decay 5e-4 --lr-scheduler cosine --warmup-epochs 3.0 \
    --lr-min-factor 0.01 --lr-vit-layer-decay 0.80 --lr-component-decay 0.70 --drop-path 0.05 \
    --ema-decay 0.994 --ema-tau 100 --clip-max-norm 0.1 --aug-preset light \
    --patience 35 --min-delta 0.0005 --pin-memory --persistent-workers --seed 42 \
    --project runs/rf_detr/training --name rf_detr_bench_al_tabpfn_4add --exist-ok

# 2. Évaluer sur le frozen test (--no-tta) & extraire train+val et pool (avec TTA 4 vues)
python scripts/RF_DETR/active_learning/extract_features_and_loss.py \
    --weights runs/rf_detr/training/rf_detr_bench_al_tabpfn_4add/weights/best.pth \
    --data-dir data_bench_al_tabpfn_4add --splits test --no-tta \
    --out data_bench_al_tabpfn_4add/al_features_rf_detr_test_eval.npz \
    --metrics-csv performances_bench_al_tabpfn_4add.csv

python scripts/RF_DETR/active_learning/extract_features_and_loss.py \
    --weights runs/rf_detr/training/rf_detr_bench_al_tabpfn_4add/weights/best.pth \
    --data-dir data_bench_al_tabpfn_4add --splits train val \
    --out data_bench_al_tabpfn_4add/al_features_rf_detr_trainval.npz --no-metrics-csv

python scripts/RF_DETR/active_learning/extract_features_and_loss.py \
    --weights runs/rf_detr/training/rf_detr_bench_al_tabpfn_4add/weights/best.pth \
    --data-dir data_bench_al_tabpfn_4add --splits pool \
    --ref-npz data_bench_al_tabpfn_4add/al_features_rf_detr_trainval.npz \
    --out data_bench_al_tabpfn_4add/al_features_rf_detr_pool.npz --no-metrics-csv

# 3. Fit unique TabPFN v3.5 sur 100% train+val & prédiction sur pool + frozen test
python scripts/RF_DETR/active_learning/train_loss_predictor_tabpfn.py \
    --trainval-npz data_bench_al_tabpfn_4add/al_features_rf_detr_trainval.npz \
    --test-npz data_bench_al_tabpfn_4add/al_features_rf_detr_pool.npz \
    --extra-eval-npz data_bench_al_tabpfn_4add/al_features_rf_detr_test_eval.npz \
    --backend local --model-version v3.5 --feature-set ultra \
    --out-dir runs/rf_detr/lp_bench_al_tabpfn_4add \
    --metrics-csv performances_bench_al_tabpfn_4add.csv

# 4. Sélectionner et dispatcher 100 images (pool -> train, val fixe)
python scripts/RF_DETR/active_learning/dispatch_selected_test.py \
    --predictions runs/rf_detr/lp_bench_al_tabpfn_4add/test_predictions.npz \
    --test-features-npz data_bench_al_tabpfn_4add/al_features_rf_detr_pool.npz \
    --data-dir data_bench_al_tabpfn_4add --source-split pool --n-select 100 --val-ratio 0.0 \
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
| 📊 [`performances_bench_al_tabpfn_4add.csv`](performances_bench_al_tabpfn_4add.csv) | Journal complet des cycles Active Learning (`TabPFN v3.5 + Hybrid`, détection + ranking prédicteur) |
| 📊 [`performances_bench_random_tabpfn_4add.csv`](performances_bench_random_tabpfn_4add.csv) | Journal complet des cycles Random Baseline sur le même frozen test (`2 000` images) |
| 📋 [`performances_bench_al_tabpfn_4add_per_class.csv`](performances_bench_al_tabpfn_4add_per_class.csv) & [`performances_bench_random_tabpfn_4add_per_class.csv`](performances_bench_random_tabpfn_4add_per_class.csv) | Détail `Precision / Recall / F1 / mAP50 / mAP75 / mAP50-95` pour les 20 classes PASCAL VOC |
| 🚀 [`scripts/RF_DETR/run_benchmark_al_vs_random.sh`](scripts/RF_DETR/run_benchmark_al_vs_random.sh) | Script automatisé pour lancer ou prolonger le benchmark AL vs Random |
| 🔮 [`scripts/RF_DETR/active_learning/train_loss_predictor_tabpfn.py`](scripts/RF_DETR/active_learning/train_loss_predictor_tabpfn.py) | Prédicteur de loss `TabPFN v3.5` (Full-Fit unique local + comparateur `--compare-only`) |
| ⚔️ [`scripts/RF_DETR/compare_loss_predictors.sh`](scripts/RF_DETR/compare_loss_predictors.sh) | Script de comparaison directe `TabPFN v3.5` vs `Shift-Proof DL` |
| 📈 [`scripts/RF_DETR/plot_benchmark_results.py`](scripts/RF_DETR/plot_benchmark_results.py) | Générateur automatique des 4 tableaux de bord du benchmark |
| 🟣 [`scripts/RF_DETR/README.md`](scripts/RF_DETR/README.md) | Documentation technique du pipeline **RF-DETR** |
| 🔵 [`scripts/yolov12/README.md`](scripts/yolov12/README.md) | Documentation technique du pipeline **YOLOv12n** |
