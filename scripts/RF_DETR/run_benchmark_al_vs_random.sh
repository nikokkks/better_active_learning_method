#!/usr/bin/env bash
# Benchmark automatisé : Active Learning (ENS_Tail3_LSE15 + 382 feats ABCGFH+sharpD + Hybrid) vs Random Baseline (RF-DETR)
#
# Modes disponibles :
#   --mode fresh   (défaut) : Réinitialise 2 splits 4-way strictement identiques (train/val/pool/test gelé, seed=42),
#                             puis enchaîne N cycles Active Learning (défaut: 3, +100 imgs/cycle) et N cycles Random.
#   --mode resume           : Reprend un benchmark existant, effectue le dispatch en attente puis lance N cycles supplémentaires.
#
# Exemples d'utilisation :
#   # Réinitialiser AL & Random + lancer 3 cycles par +100 images (défaut -> *_tail_v3_3c)
#   bash scripts/RF_DETR/run_benchmark_al_vs_random.sh
#
#   # Réinitialiser même si les CSV/dossiers existent déjà
#   bash scripts/RF_DETR/run_benchmark_al_vs_random.sh --force
#
#   # Prévisualiser les commandes sans exécuter (dry-run)
#   bash scripts/RF_DETR/run_benchmark_al_vs_random.sh --dry-run
#
#   # Continuer un benchmark existant de 3 cycles supplémentaires
#   bash scripts/RF_DETR/run_benchmark_al_vs_random.sh --mode resume --tag tail_v3_3c --cycles 3

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

# Auto-détection de l'interpréteur Python (.venv prioritaire)
if [[ -n "${PYTHON_BIN:-}" ]]; then
  PYTHON="${PYTHON_BIN}"
elif [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
  PYTHON="${REPO_ROOT}/.venv/bin/python"
elif command -v python >/dev/null 2>&1; then
  PYTHON="python"
else
  PYTHON="python3"
fi

# ---------------------------------------------------------------------------
# Paramètres par défaut (identiques au protocole benchmark 3 cycles)
# ---------------------------------------------------------------------------
MODE="fresh"            # fresh | resume
CYCLES=""               # défaut auto : 3 en fresh (C1=400 -> +100 -> C2=500 -> +100 -> C3=600), 3 en resume
TAG="__AUTO__"          # défaut auto : "tail_v3_${CYCLES}c" en fresh, "" en resume
ONLY="both"             # both | al | random
FORCE=0                 # 1 = autorise l'écrasement/réinitialisation de CSV/splits existants en mode fresh
DRY_RUN=0               # 1 = affiche les commandes sans exécuter
ENABLE_LOG=1            # 1 = sauvegarde aussi toute la sortie dans runs/rf_detr/logs/
CUSTOM_LOG_FILE=""

# Protocole dataset 4-split Frozen-Test
N_TRAIN=200
N_VAL=200
N_TEST=2000
N_SELECT=100
VAL_RATIO="0.0"
SEED=42

# Hyperparamètres détecteur RF-DETR (recette convergée issue des smoke tests : Cosine + Warmup + WD + DropPath + Light Aug)
RFDETR_MODEL="nano"
RFDETR_EPOCHS=100
RFDETR_BATCH=8
RFDETR_GRAD_ACCUM=2
RFDETR_PATIENCE=35
RFDETR_MIN_DELTA="0.0005"
RFDETR_BEST_METRIC="val_loss" # val_loss (min total val/loss, défaut) | map | mar
RFDETR_LR="3.2e-4"
RFDETR_LR_ENCODER="4.0e-4"
RFDETR_WEIGHT_DECAY="5e-4"
RFDETR_LR_SCHEDULER="cosine"
RFDETR_LR_MIN_FACTOR="0.01"
RFDETR_WARMUP_EPOCHS="3.0"
RFDETR_LR_VIT_LAYER_DECAY="0.80"
RFDETR_LR_COMPONENT_DECAY="0.70"
RFDETR_DROP_PATH="0.05"
RFDETR_EMA_DECAY="0.994"
RFDETR_EMA_TAU=100
RFDETR_CLIP_MAX_NORM="0.1"
RFDETR_AUG_PRESET="light"
RFDETR_WORKERS=4

# Hyperparamètres Loss Predictor (ENS_Tail3_LSE15 + 382 features ABCGFH+sharpD par défaut) & Dispatch Hybrid
LP_ARCH="tail_ens_lse15"
TAIL_ENS_FUSION="lse15"
TAIL_ENS_TABM_SEEDS=8
TAIL_ENS_TABM_EPOCHS=20
TAIL_ENS_LGBM_SEEDS=5
USE_LIT_V3_FEATURES=1
TABPFN_VERSION="v3.5"
TABPFN_BACKEND="local"
TABPFN_FEATURE_SET="ultra"
LP_FOLDS=10
LP_EPOCHS=500
UCB_KAPPA="0.5"
DENSITY_ALPHA="0.50"
HYBRID_POOL_MULT=4

usage() {
  cat <<EOF
Usage: $0 [options]

Benchmark complet comparant Active Learning (ENS_Tail3_LSE15 + 382 feats ABCGFH+sharpD + Hybrid) vs Random Baseline.

Modes & exécution :
  --mode MODE            fresh (défaut, réinitialise les données AL & Random à l'identique) | resume (continue un benchmark existant)
  --cycles N             Nombre de cycles à exécuter (défaut: 3 en fresh, 3 en resume)
  --tag TAG              Suffixe des dossiers/CSV (défaut: "tail_v3_<N>c" en fresh, vide "" en resume)
                         Ex: --tag tail_v3_3c -> data_bench_al_tail_v3_3c, performances_bench_al_tail_v3_3c.csv
                         Ex: --tag "" -> data_bench_al, performances_bench_al.csv
  --only TARGET          Exécuter uniquement : both (défaut) | al | random
  --force                En mode fresh, autorise la réinitialisation si les CSV cibles existent déjà
  --dry-run              Affiche le plan et les commandes exactes sans rien exécuter
  --log-file PATH        Chemin personnalisé du fichier de log (tee)
  --no-log               Désactive la sauvegarde automatique des logs dans runs/rf_detr/logs/

Protocole dataset & acquisition :
  --n-train N            Images train initiales en mode fresh (défaut: 200)
  --n-val N              Images val i.i.d. fixes (défaut: 200)
  --n-test N             Images frozen test gelées (défaut: 2000)
  --n-select N           Images ajoutées par cycle (défaut: 100)
  --val-ratio R          Part envoyée vers val (défaut: 0.0 -> val fixe anti-biais)
  --seed N               Graine aléatoire partagée AL & Random (défaut: 42)

Détecteur RF-DETR (bonnes pratiques de convergence) & Prédicteur ENS_Tail3_LSE15 :
  --model NAME           Variante RF-DETR : nano | small | base | medium | large (défaut: nano)
  --epochs N             Époques max RF-DETR par cycle (défaut: 100)
  --batch N              Batch size RF-DETR (défaut: 8)
  --grad-accum N         Gradient accumulation steps (défaut: 2 -> batch effectif 16)
  --patience N           Early stopping patience (défaut: 35)
  --min-delta D          Delta min d'amélioration pour early stopping (défaut: 0.0005)
  --best-model-metric M  Critère best checkpoint & early stopping : val_loss (min val/loss totale, défaut) | map | mar
  --lr LR                Learning rate tête/décodeur (défaut: 3.2e-4)
  --lr-encoder LR        Learning rate encodeur DINOv2 (défaut: 4.0e-4)
  --weight-decay WD      Weight decay AdamW (défaut: 5e-4)
  --lr-scheduler NAME    Scheduler LR : cosine (défaut) | step
  --lr-min-factor F      Facteur LR final cosine (défaut: 0.01)
  --warmup-epochs W      Warmup linéaire en époques (défaut: 3.0)
  --lr-vit-layer-decay D Layer-wise LR decay ViT (défaut: 0.80)
  --lr-component-decay D Component LR decay (défaut: 0.70)
  --drop-path P          Stochastic depth drop_path (défaut: 0.05)
  --ema-decay D          EMA decay (défaut: 0.994)
  --ema-tau T            EMA warmup steps (défaut: 100)
  --clip-max-norm C      Gradient clipping L2 norm (défaut: 0.1)
  --aug-preset NAME      Augmentation train : light (défaut) | default | medium | medium_no_erase | strong
  --workers N            Dataloader workers (défaut: 4)
  --lp-arch NAME         Loss Predictor : tail_ens_lse15 (ENS_Tail3_LSE15 + 382 feats, défaut) | tabpfn | shift_proof_ens | residual_mlp
  --tail-ens-fusion M    Fusion ENS_Tail3 : lse15 (défaut) | mean
  --tail-ens-tabm-seeds N Nombre de seeds TabM+PLR dans ENS_Tail3 (défaut: 8)
  --tail-ens-tabm-epochs N Époques par seed TabM+PLR dans ENS_Tail3 (défaut: 20)
  --tail-ens-lgbm-seeds N Nombre de seeds LightGBM Gamma dans ENS_Tail3 (défaut: 5)
  --no-lit-v3-features   Désactive l'extraction GPU des 84 features V3 (A+B+C+G)
  --tabpfn-version VER   Version TabPFN : v3.5 (défaut) | v3.5-fast | v3 | v2.5
  --tabpfn-backend NAME  Backend TabPFN : local (défaut) | client | auto
  --tabpfn-feature-set S Features TabPFN : ultra (défaut) | raw | raw_only | mono42
  --lp-folds N           Nombre de folds CV si DL (défaut: 10)
  --lp-epochs N          Époques par fold du prédicteur (défaut: 500)
  --ucb-kappa K          Bonus épistémique UCB (défaut: 0.5)
  --density-alpha A      Pondération densité objets (défaut: 0.50)
  --hybrid-pool-mult M   Multiplicateur Top-M avant k-Center (défaut: 4)
  -h, --help             Affiche cette aide

Exemples :
  # Réinitialiser AL & Random à l'identique + 3 cycles par +100 images (ENS_Tail3_LSE15 + 382 feats) -> *_tail_v3_3c
  bash $0

  # Réinitialiser même si *_tail_v3_3c existe déjà
  bash $0 --force

  # Continuer le benchmark existant de 3 cycles supplémentaires
  bash $0 --mode resume --tag tail_v3_3c --cycles 3
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)             MODE="$2"; shift 2 ;;
    --cycles)           CYCLES="$2"; shift 2 ;;
    --tag)              TAG="$2"; shift 2 ;;
    --only)             ONLY="$2"; shift 2 ;;
    --force)            FORCE=1; shift ;;
    --dry-run)          DRY_RUN=1; shift ;;
    --log-file)         CUSTOM_LOG_FILE="$2"; ENABLE_LOG=1; shift 2 ;;
    --no-log)           ENABLE_LOG=0; shift ;;
    --n-train)          N_TRAIN="$2"; shift 2 ;;
    --n-val)            N_VAL="$2"; shift 2 ;;
    --n-test)           N_TEST="$2"; shift 2 ;;
    --n-select)         N_SELECT="$2"; shift 2 ;;
    --val-ratio)        VAL_RATIO="$2"; shift 2 ;;
    --seed)             SEED="$2"; shift 2 ;;
    --model)            RFDETR_MODEL="$2"; shift 2 ;;
    --epochs)           RFDETR_EPOCHS="$2"; shift 2 ;;
    --batch)            RFDETR_BATCH="$2"; shift 2 ;;
    --grad-accum)       RFDETR_GRAD_ACCUM="$2"; shift 2 ;;
    --patience)         RFDETR_PATIENCE="$2"; shift 2 ;;
    --min-delta)        RFDETR_MIN_DELTA="$2"; shift 2 ;;
    --best-model-metric) RFDETR_BEST_METRIC="$2"; shift 2 ;;
    --lr)               RFDETR_LR="$2"; shift 2 ;;
    --lr-encoder)       RFDETR_LR_ENCODER="$2"; shift 2 ;;
    --weight-decay)     RFDETR_WEIGHT_DECAY="$2"; shift 2 ;;
    --lr-scheduler)     RFDETR_LR_SCHEDULER="$2"; shift 2 ;;
    --lr-min-factor)    RFDETR_LR_MIN_FACTOR="$2"; shift 2 ;;
    --warmup-epochs)    RFDETR_WARMUP_EPOCHS="$2"; shift 2 ;;
    --lr-vit-layer-decay) RFDETR_LR_VIT_LAYER_DECAY="$2"; shift 2 ;;
    --lr-component-decay) RFDETR_LR_COMPONENT_DECAY="$2"; shift 2 ;;
    --drop-path)        RFDETR_DROP_PATH="$2"; shift 2 ;;
    --ema-decay)        RFDETR_EMA_DECAY="$2"; shift 2 ;;
    --ema-tau)          RFDETR_EMA_TAU="$2"; shift 2 ;;
    --clip-max-norm)    RFDETR_CLIP_MAX_NORM="$2"; shift 2 ;;
    --aug-preset)       RFDETR_AUG_PRESET="$2"; shift 2 ;;
    --workers)          RFDETR_WORKERS="$2"; shift 2 ;;
    --lp-arch)             LP_ARCH="$2"; shift 2 ;;
    --tail-ens-fusion)     TAIL_ENS_FUSION="$2"; shift 2 ;;
    --tail-ens-tabm-seeds) TAIL_ENS_TABM_SEEDS="$2"; shift 2 ;;
    --tail-ens-tabm-epochs) TAIL_ENS_TABM_EPOCHS="$2"; shift 2 ;;
    --tail-ens-lgbm-seeds) TAIL_ENS_LGBM_SEEDS="$2"; shift 2 ;;
    --no-lit-v3-features)  USE_LIT_V3_FEATURES=0; shift ;;
    --tabpfn-version)      TABPFN_VERSION="$2"; shift 2 ;;
    --tabpfn-backend)      TABPFN_BACKEND="$2"; shift 2 ;;
    --tabpfn-feature-set)  TABPFN_FEATURE_SET="$2"; shift 2 ;;
    --lp-folds)            LP_FOLDS="$2"; shift 2 ;;
    --lp-epochs)        LP_EPOCHS="$2"; shift 2 ;;
    --ucb-kappa)        UCB_KAPPA="$2"; shift 2 ;;
    --density-alpha)    DENSITY_ALPHA="$2"; shift 2 ;;
    --hybrid-pool-mult) HYBRID_POOL_MULT="$2"; shift 2 ;;
    -h|--help)          usage; exit 0 ;;
    *) echo "[ERROR] Option inconnue : $1" >&2; usage; exit 1 ;;
  esac
done

# Validation des arguments
if [[ "${MODE}" != "fresh" && "${MODE}" != "resume" ]]; then
  echo "[ERROR] --mode doit être 'fresh' ou 'resume' (reçu: '${MODE}')" >&2
  exit 1
fi
if [[ "${ONLY}" != "both" && "${ONLY}" != "al" && "${ONLY}" != "random" ]]; then
  echo "[ERROR] --only doit être 'both', 'al' ou 'random' (reçu: '${ONLY}')" >&2
  exit 1
fi

# Valeurs automatiques selon le mode
if [[ -z "${CYCLES}" ]]; then
  if [[ "${MODE}" == "fresh" ]]; then
    CYCLES=3
  else
    CYCLES=3
  fi
fi

if [[ "${TAG}" == "__AUTO__" ]]; then
  if [[ "${MODE}" == "fresh" ]]; then
    if [[ "${LP_ARCH}" == "tail_ens_lse15" ]]; then
      TAG="tail_v3_${CYCLES}c"
    else
      TAG="${CYCLES}c"
    fi
  else
    TAG=""
  fi
fi

SUFFIX=""
if [[ -n "${TAG}" ]]; then
  SUFFIX="_${TAG}"
fi

# Chemins dérivés (strictement symétriques AL vs Random)
AL_DATA_DIR="data_bench_al${SUFFIX}"
RND_DATA_DIR="data_bench_random${SUFFIX}"
AL_RUN_NAME="rf_detr_bench_al${SUFFIX}"
RND_RUN_NAME="rf_detr_bench_random${SUFFIX}"
AL_LP_OUT_DIR="runs/rf_detr/lp_bench_al${SUFFIX}"
PLOTS_OUT_DIR="runs/rf_detr/benchmark_plots${SUFFIX}"
AL_CSV="performances_bench_al${SUFFIX}.csv"
RND_CSV="performances_bench_random${SUFFIX}.csv"

timestamp() {
  date -u +"%Y-%m-%d %H:%M:%S UTC"
}

on_interrupt() {
  echo ""
  echo "[$(timestamp)] Interruption détectée (Ctrl+C / SIGTERM). Arrêt propre du benchmark."
  exit 130
}
trap on_interrupt INT TERM

run_cmd() {
  if (( DRY_RUN == 1 )); then
    printf "[DRY-RUN] "
    printf "%q " "$@"
    printf "\n"
  else
    "$@"
  fi
}

# Activation du logging automatique (hors dry-run)
LOG_FILE=""
if (( ENABLE_LOG == 1 && DRY_RUN == 0 )); then
  if [[ -n "${CUSTOM_LOG_FILE}" ]]; then
    LOG_FILE="${CUSTOM_LOG_FILE}"
  else
    mkdir -p "runs/rf_detr/logs"
    LOG_TAG="${TAG:-base}"
    LOG_FILE="runs/rf_detr/logs/benchmark_${MODE}_${LOG_TAG}_$(date -u +%Y%m%d_%H%M%S).log"
  fi
  mkdir -p "$(dirname "${LOG_FILE}")"
  exec > >(tee -a "${LOG_FILE}") 2>&1
fi

echo "============================================================================"
echo " Benchmark RF-DETR (${RFDETR_MODEL}) — Active Learning vs Random"
echo " Mode        : ${MODE} (${CYCLES} cycles à exécuter | cible: ${ONLY})"
echo " Tag         : ${TAG:-<base>}"
echo " Protocole   : train=${N_TRAIN}, val=${N_VAL} (val_ratio=${VAL_RATIO}), test=${N_TEST} (gelé), +${N_SELECT}/cycle, seed=${SEED}"
echo " Détecteur   : epochs=${RFDETR_EPOCHS}, batch=${RFDETR_BATCH}x${RFDETR_GRAD_ACCUM}, best=${RFDETR_BEST_METRIC}, patience=${RFDETR_PATIENCE} (min_delta=${RFDETR_MIN_DELTA}), lr=${RFDETR_LR}/${RFDETR_LR_ENCODER}, ${RFDETR_LR_SCHEDULER}(warmup=${RFDETR_WARMUP_EPOCHS}), wd=${RFDETR_WEIGHT_DECAY}, drop_path=${RFDETR_DROP_PATH}, ema=${RFDETR_EMA_DECAY}, aug=${RFDETR_AUG_PRESET}"
if [[ "${LP_ARCH}" == "tail_ens_lse15" ]]; then
  echo " Prédicteur  : ENS_Tail3_${TAIL_ENS_FUSION^^} (TabM-Tweedie ${TAIL_ENS_TABM_SEEDS}sx${TAIL_ENS_TABM_EPOCHS}ep + TabPFN v3.5 Unseen + LGBM-Gamma ${TAIL_ENS_LGBM_SEEDS}s, lit_v3_gpu=${USE_LIT_V3_FEATURES} -> 382 feats), hybrid(mult=${HYBRID_POOL_MULT}, ucb=${UCB_KAPPA}, density=${DENSITY_ALPHA})"
elif [[ "${LP_ARCH}" == "tabpfn" ]]; then
  echo " Prédicteur  : TabPFN ${TABPFN_VERSION} (${TABPFN_BACKEND}, 1x Full-Fit 100% train+val, feat=${TABPFN_FEATURE_SET}), hybrid(mult=${HYBRID_POOL_MULT}, ucb=${UCB_KAPPA}, density=${DENSITY_ALPHA})"
else
  echo " Prédicteur  : arch=${LP_ARCH}, ${LP_FOLDS}-fold, epochs=${LP_EPOCHS}, hybrid(mult=${HYBRID_POOL_MULT}, ucb=${UCB_KAPPA}, density=${DENSITY_ALPHA})"
fi
echo " AL  paths   : data=${AL_DATA_DIR} | csv=${AL_CSV} | lp=${AL_LP_OUT_DIR}"
echo " RND paths   : data=${RND_DATA_DIR} | csv=${RND_CSV}"
echo " Plots dir   : ${PLOTS_OUT_DIR}"
if [[ -n "${LOG_FILE}" ]]; then
  echo " Log file    : ${LOG_FILE}"
fi
if (( DRY_RUN == 1 )); then
  echo " Execution   : DRY-RUN (aucune modification ne sera effectuée)"
fi
echo "============================================================================"

# ---------------------------------------------------------------------------
# Vérifications préalables
# ---------------------------------------------------------------------------
if [[ "${MODE}" == "fresh" ]]; then
  if [[ ! -d "datasets/voc2007/images" || ! -d "datasets/voc2007/labels" ]]; then
    echo "[ERROR] Dataset source manquant : datasets/voc2007/{images,labels}." >&2
    echo "        Lancez d'abord : ${PYTHON} scripts/RF_DETR/download_voc2007.py" >&2
    exit 1
  fi

  # Protection contre l'écrasement accidentel de résultats existants
  existing_csvs=()
  if [[ "${ONLY}" == "both" || "${ONLY}" == "al" ]] && [[ -f "${AL_CSV}" ]]; then
    existing_csvs+=("${AL_CSV}")
  fi
  if [[ "${ONLY}" == "both" || "${ONLY}" == "random" ]] && [[ -f "${RND_CSV}" ]]; then
    existing_csvs+=("${RND_CSV}")
  fi
  if (( ${#existing_csvs[@]} > 0 && FORCE == 0 && DRY_RUN == 0 )); then
    echo "[ERROR] Fichier(s) de résultats déjà existant(s) : ${existing_csvs[*]}" >&2
    echo "        Utilisez un autre --tag (ex: --tag 6c_v2), --mode resume, ou --force pour réinitialiser." >&2
    exit 1
  fi
else
  # Mode resume : vérifie que les dossiers & artefacts nécessaires existent
  if [[ "${ONLY}" == "both" || "${ONLY}" == "al" ]]; then
    for req in "${AL_DATA_DIR}/pool/images" "${AL_LP_OUT_DIR}/test_predictions.npz" "${AL_DATA_DIR}/al_features_rf_detr_pool.npz"; do
      if [[ ! -e "${req}" ]]; then
        echo "[ERROR] Mode resume impossible pour AL — élément manquant : ${req}" >&2
        exit 1
      fi
    done
  fi
  if [[ "${ONLY}" == "both" || "${ONLY}" == "random" ]]; then
    if [[ ! -d "${RND_DATA_DIR}/pool/images" ]]; then
      echo "[ERROR] Mode resume impossible pour Random — dossier manquant : ${RND_DATA_DIR}/pool/images" >&2
      exit 1
    fi
  fi
fi

# ---------------------------------------------------------------------------
# Étape A — Préparation des splits (mode fresh) ou Dispatch en attente (mode resume)
# ---------------------------------------------------------------------------
if [[ "${MODE}" == "fresh" ]]; then
  echo ""
  echo "[$(timestamp)] === Préparation des splits 4-way identiques (seed=${SEED}) ==="

  if [[ "${ONLY}" == "both" || "${ONLY}" == "al" ]]; then
    # Nettoie dispatch_history, anciens CSV, caches .npz features et anciens artefacts prédicteur pour repartir à 100% de zéro
    run_cmd rm -f "${AL_DATA_DIR}/dispatch_history.json" "${AL_CSV}" "${AL_CSV%.csv}_per_class.csv" \
      "${AL_DATA_DIR}"/al_features_rf_detr_*.npz \
      "${AL_DATA_DIR}"/lit_v3_gpu_features_*.npz \
      "${AL_DATA_DIR}"/lit_extra_features_*.npz \
      "${AL_DATA_DIR}"/lit_sahi_features_*.npz
    run_cmd rm -rf "${AL_LP_OUT_DIR}"
    run_cmd "${PYTHON}" scripts/RF_DETR/split_dataset.py \
      --n-train "${N_TRAIN}" \
      --n-val "${N_VAL}" \
      --n-test "${N_TEST}" \
      --seed "${SEED}" \
      --dest "${AL_DATA_DIR}"
  fi

  if [[ "${ONLY}" == "both" || "${ONLY}" == "random" ]]; then
    run_cmd rm -f "${RND_DATA_DIR}/dispatch_history.json" "${RND_CSV}" "${RND_CSV%.csv}_per_class.csv" \
      "${RND_DATA_DIR}"/al_features_rf_detr_*.npz \
      "${RND_DATA_DIR}"/lit_v3_gpu_features_*.npz
    run_cmd "${PYTHON}" scripts/RF_DETR/split_dataset.py \
      --n-train "${N_TRAIN}" \
      --n-val "${N_VAL}" \
      --n-test "${N_TEST}" \
      --seed "${SEED}" \
      --dest "${RND_DATA_DIR}"
  fi
fi

# ---------------------------------------------------------------------------
# Étape B — Benchmark Active Learning (Shift-Proof ENS_C_LSE + Hybrid)
# ---------------------------------------------------------------------------
if [[ "${ONLY}" == "both" || "${ONLY}" == "al" ]]; then
  if [[ "${MODE}" == "resume" ]]; then
    echo ""
    echo "[$(timestamp)] === [AL] Dispatch de reprise (dernier cycle évalué -> cycle suivant, +${N_SELECT} imgs) ==="
    run_cmd "${PYTHON}" scripts/RF_DETR/active_learning/dispatch_selected_test.py \
      --data-dir "${AL_DATA_DIR}" \
      --source-split pool \
      --n-select "${N_SELECT}" \
      --val-ratio "${VAL_RATIO}" \
      --strategy hybrid \
      --predictions "${AL_LP_OUT_DIR}/test_predictions.npz" \
      --test-features-npz "${AL_DATA_DIR}/al_features_rf_detr_pool.npz" \
      --density-alpha "${DENSITY_ALPHA}" \
      --hybrid-pool-mult "${HYBRID_POOL_MULT}" \
      --ucb-kappa "${UCB_KAPPA}" \
      --seed "${SEED}"
  fi

  echo ""
  echo "[$(timestamp)] === Lancement Active Learning (${CYCLES} cycles -> ${AL_CSV}) ==="
  al_loop_args=(
    --data-dir "${AL_DATA_DIR}"
    --run-name "${AL_RUN_NAME}"
    --lp-out-dir "${AL_LP_OUT_DIR}"
    --metrics-csv "${AL_CSV}"
    --model "${RFDETR_MODEL}"
    --epochs "${RFDETR_EPOCHS}"
    --batch "${RFDETR_BATCH}"
    --grad-accum "${RFDETR_GRAD_ACCUM}"
    --patience "${RFDETR_PATIENCE}"
    --min-delta "${RFDETR_MIN_DELTA}"
    --best-model-metric "${RFDETR_BEST_METRIC}"
    --lr "${RFDETR_LR}"
    --lr-encoder "${RFDETR_LR_ENCODER}"
    --weight-decay "${RFDETR_WEIGHT_DECAY}"
    --lr-scheduler "${RFDETR_LR_SCHEDULER}"
    --lr-min-factor "${RFDETR_LR_MIN_FACTOR}"
    --warmup-epochs "${RFDETR_WARMUP_EPOCHS}"
    --lr-vit-layer-decay "${RFDETR_LR_VIT_LAYER_DECAY}"
    --lr-component-decay "${RFDETR_LR_COMPONENT_DECAY}"
    --drop-path "${RFDETR_DROP_PATH}"
    --ema-decay "${RFDETR_EMA_DECAY}"
    --ema-tau "${RFDETR_EMA_TAU}"
    --clip-max-norm "${RFDETR_CLIP_MAX_NORM}"
    --aug-preset "${RFDETR_AUG_PRESET}"
    --workers "${RFDETR_WORKERS}"
    --max-cycles "${CYCLES}"
    --n-select "${N_SELECT}"
    --val-ratio "${VAL_RATIO}"
    --strategy hybrid
    --ucb-kappa "${UCB_KAPPA}"
    --density-alpha "${DENSITY_ALPHA}"
    --hybrid-pool-mult "${HYBRID_POOL_MULT}"
    --lp-arch "${LP_ARCH}"
    --tail-ens-fusion "${TAIL_ENS_FUSION}"
    --tail-ens-tabm-seeds "${TAIL_ENS_TABM_SEEDS}"
    --tail-ens-tabm-epochs "${TAIL_ENS_TABM_EPOCHS}"
    --tail-ens-lgbm-seeds "${TAIL_ENS_LGBM_SEEDS}"
    --tabpfn-version "${TABPFN_VERSION}"
    --tabpfn-backend "${TABPFN_BACKEND}"
    --tabpfn-feature-set "${TABPFN_FEATURE_SET}"
    --lp-folds "${LP_FOLDS}"
    --lp-epochs "${LP_EPOCHS}"
    --seed "${SEED}"
  )
  if (( USE_LIT_V3_FEATURES == 0 )); then
    al_loop_args+=(--no-lit-v3-features)
  fi
  run_cmd bash scripts/RF_DETR/run_active_learning_loop.sh "${al_loop_args[@]}"
fi

# ---------------------------------------------------------------------------
# Étape C — Benchmark Random Baseline (tirage uniforme aléatoire)
# ---------------------------------------------------------------------------
if [[ "${ONLY}" == "both" || "${ONLY}" == "random" ]]; then
  if [[ "${MODE}" == "resume" ]]; then
    echo ""
    echo "[$(timestamp)] === [Random] Dispatch de reprise (dernier cycle évalué -> cycle suivant, +${N_SELECT} imgs) ==="
    run_cmd "${PYTHON}" scripts/RF_DETR/active_learning/dispatch_selected_test.py \
      --data-dir "${RND_DATA_DIR}" \
      --source-split pool \
      --n-select "${N_SELECT}" \
      --val-ratio "${VAL_RATIO}" \
      --strategy random \
      --seed "${SEED}"
  fi

  echo ""
  echo "[$(timestamp)] === Lancement Random Baseline (${CYCLES} cycles -> ${RND_CSV}) ==="
  run_cmd bash scripts/RF_DETR/run_active_learning_loop.sh \
    --data-dir "${RND_DATA_DIR}" \
    --run-name "${RND_RUN_NAME}" \
    --metrics-csv "${RND_CSV}" \
    --model "${RFDETR_MODEL}" \
    --epochs "${RFDETR_EPOCHS}" \
    --batch "${RFDETR_BATCH}" \
    --grad-accum "${RFDETR_GRAD_ACCUM}" \
    --patience "${RFDETR_PATIENCE}" \
    --min-delta "${RFDETR_MIN_DELTA}" \
    --best-model-metric "${RFDETR_BEST_METRIC}" \
    --lr "${RFDETR_LR}" \
    --lr-encoder "${RFDETR_LR_ENCODER}" \
    --weight-decay "${RFDETR_WEIGHT_DECAY}" \
    --lr-scheduler "${RFDETR_LR_SCHEDULER}" \
    --lr-min-factor "${RFDETR_LR_MIN_FACTOR}" \
    --warmup-epochs "${RFDETR_WARMUP_EPOCHS}" \
    --lr-vit-layer-decay "${RFDETR_LR_VIT_LAYER_DECAY}" \
    --lr-component-decay "${RFDETR_LR_COMPONENT_DECAY}" \
    --drop-path "${RFDETR_DROP_PATH}" \
    --ema-decay "${RFDETR_EMA_DECAY}" \
    --ema-tau "${RFDETR_EMA_TAU}" \
    --clip-max-norm "${RFDETR_CLIP_MAX_NORM}" \
    --aug-preset "${RFDETR_AUG_PRESET}" \
    --workers "${RFDETR_WORKERS}" \
    --max-cycles "${CYCLES}" \
    --n-select "${N_SELECT}" \
    --val-ratio "${VAL_RATIO}" \
    --strategy random \
    --seed "${SEED}"
fi

# ---------------------------------------------------------------------------
# Étape D — Récapitulatif comparatif automatique AL vs Random
# ---------------------------------------------------------------------------
if (( DRY_RUN == 0 )) && [[ -f "${AL_CSV}" && -f "${RND_CSV}" ]]; then
  echo ""
  echo "============================================================================"
  echo " [$(timestamp)] RÉCAPITULATIF COMPARATIF — ACTIVE LEARNING vs RANDOM"
  echo "============================================================================"
  "${PYTHON}" - "${AL_CSV}" "${RND_CSV}" <<'PYEOF'
import csv
import sys

al_path, rnd_path = sys.argv[1], sys.argv[2]
with open(al_path, encoding="utf-8") as f:
    al_rows = list(csv.DictReader(f))
with open(rnd_path, encoding="utf-8") as f:
    rnd_rows = list(csv.DictReader(f))

n = min(len(al_rows), len(rnd_rows))
header = f"{'Cycle':>5} | {'Labeled':>7} | {'AL mAP50-95':>11} | {'RND mAP50-95':>12} | {'Δ mAP50-95':>10} | {'Δ mAP75':>8} | {'Δ Recall':>9} | {'AL FN':>5} vs {'RND FN':<6}"
print(header)
print("-" * len(header))
for i in range(n):
    a, r = al_rows[i], rnd_rows[i]
    lbl = a["n_labeled_images"]
    am, rm = float(a["mAP50_95"]) * 100, float(r["mAP50_95"]) * 100
    a75, r75 = float(a["mAP75"]) * 100, float(r["mAP75"]) * 100
    arec, rrec = float(a["recall"]) * 100, float(r["recall"]) * 100
    afn, rfn = int(float(a["fn_at_025"])), int(float(r["fn_at_025"]))
    print(
        f"  C{i+1:<2d} | {lbl:>7s} | {am:10.2f}% | {rm:11.2f}% | {am-rm:+9.2f}p | {a75-r75:+7.2f}p | {arec-rrec:+8.2f}p | {afn:5d} vs {rfn:<6d}"
    )

if n >= 2:
    a_gain = (float(al_rows[n-1]["mAP50_95"]) - float(al_rows[0]["mAP50_95"])) * 100
    r_gain = (float(rnd_rows[n-1]["mAP50_95"]) - float(rnd_rows[0]["mAP50_95"])) * 100
    print("-" * len(header))
    print(f"Gain net C1 -> C{n} (mAP50-95) : AL = {a_gain:+.2f} pts | Random = {r_gain:+.2f} pts | Avantage AL = {a_gain - r_gain:+.2f} pts")
PYEOF
  echo ""
  echo "[$(timestamp)] === Génération automatique des plots comparatifs -> ${PLOTS_OUT_DIR}/ ==="
  if [[ "${LP_ARCH}" == "tail_ens_lse15" ]]; then
    PRED_LBL="ENS_Tail3_${TAIL_ENS_FUSION^^} (382 feats) + Hybrid"
  elif [[ "${LP_ARCH}" == "tabpfn" ]]; then
    PRED_LBL="TabPFN ${TABPFN_VERSION} + Hybrid"
  else
    PRED_LBL="${LP_ARCH} + Hybrid"
  fi
  if [[ -z "${MPLCONFIGDIR:-}" && ! -w "${HOME}" ]]; then
    export MPLCONFIGDIR="/tmp/matplotlib"
  fi
  run_cmd "${PYTHON}" scripts/RF_DETR/plot_benchmark_results.py \
    --al-csv "${AL_CSV}" \
    --random-csv "${RND_CSV}" \
    --al-train-dir "runs/rf_detr/training/${AL_RUN_NAME}" \
    --random-train-dir "runs/rf_detr/training/${RND_RUN_NAME}" \
    --predictor-label "${PRED_LBL}" \
    --out-dir "${PLOTS_OUT_DIR}"
fi

# En mode dry-run, affiche aussi la commande de plotting finale
if (( DRY_RUN == 1 )); then
  if [[ "${LP_ARCH}" == "tail_ens_lse15" ]]; then
    PRED_LBL="ENS_Tail3_${TAIL_ENS_FUSION^^} (382 feats) + Hybrid"
  elif [[ "${LP_ARCH}" == "tabpfn" ]]; then
    PRED_LBL="TabPFN ${TABPFN_VERSION} + Hybrid"
  else
    PRED_LBL="${LP_ARCH} + Hybrid"
  fi
  run_cmd "${PYTHON}" scripts/RF_DETR/plot_benchmark_results.py \
    --al-csv "${AL_CSV}" \
    --random-csv "${RND_CSV}" \
    --al-train-dir "runs/rf_detr/training/${AL_RUN_NAME}" \
    --random-train-dir "runs/rf_detr/training/${RND_RUN_NAME}" \
    --predictor-label "${PRED_LBL}" \
    --out-dir "${PLOTS_OUT_DIR}"
fi

echo "[$(timestamp)] Benchmark terminé avec succès !"
