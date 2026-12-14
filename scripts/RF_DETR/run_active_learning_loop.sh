#!/usr/bin/env bash
# Continuous Active Learning loop (RF-DETR):
#   1. Train RF-DETR on data/train + data/val
#   2. Extract features & exact SetCriterion losses on train + val
#   3. Extract features, losses & full evaluation metrics (mAP50-95, Spearman, ...) on test -> performances_rf_detr.csv
#   4. Train K-fold Loss Predictor & update performances_rf_detr.csv with predictor Spearman/rank metrics
#   5. Dispatch top-N selected test images into data/train & data/val, then repeat continuously
#
# Usage:
#   ./scripts/RF_DETR/run_active_learning_loop.sh
#   ./scripts/RF_DETR/run_active_learning_loop.sh --model small --max-cycles 10
#   ./scripts/RF_DETR/run_active_learning_loop.sh --n-select 100 --val-ratio 0.20 --strategy topk

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

# Auto-detect Python interpreter (.venv preferred)
if [[ -n "${PYTHON_BIN:-}" ]]; then
  PYTHON="${PYTHON_BIN}"
elif [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
  PYTHON="${REPO_ROOT}/.venv/bin/python"
elif command -v python >/dev/null 2>&1; then
  PYTHON="python"
else
  PYTHON="python3"
fi

## Default parameters (tuned for RF-DETR on RTX 5060 8 GB, Shift-Proof AL with 3 protocol fixes)
DATA_DIR="data"
RUN_NAME="rf_detr"
LP_OUT_DIR="runs/rf_detr/loss_predictor"
MAX_CYCLES=25          # 0 = run continuously until candidate pool < N_SELECT
N_SELECT=100
VAL_RATIO="0.0"        # 0.0 keeps val fixed & i.i.d. unbiased (never polluted by AL outliers)
STRATEGY="hybrid"      # hybrid (density-weighted Top-4x + k-Center diversity) | topk | random
UCB_KAPPA="0.5"        # Epistemic UCB exploration bonus: pred + kappa * pred_std
DENSITY_ALPHA="0.50"   # Weight on z(log1p(rf_soft_obj_count)) to fix 1-object bias (0.0 disables)
HYBRID_POOL_MULT=4     # Candidate multiplier before k-Center diversity (e.g. 4 -> Top-400 -> 100)
SEED=42
RFDETR_MODEL="nano"    # nano | small | base | medium | large
RFDETR_EPOCHS=100
RFDETR_BATCH=8
RFDETR_GRAD_ACCUM=2
RFDETR_PATIENCE=35
RFDETR_MIN_DELTA="0.0005"
RFDETR_BEST_METRIC="val_loss" # val_loss (min total val/loss, défaut) | map | mar
RFDETR_IMGSZ=0         # 0 = variant native resolution (384 nano, 512 small, 560 base)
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
LP_ARCH="tail_ens_lse15"   # tail_ens_lse15 (ENS_Tail3_LSE15 + 382 feats ABCGFH+sharpD, défaut) | tabpfn | shift_proof_ens | residual_mlp | ens_b_lse | legacy_bignet
# Paramètres Right-Tail Ensemble V3 (utilisés quand --lp-arch tail_ens_lse15)
TAIL_ENS_FUSION="lse15"    # lse15 (LogSumExp beta=1.5, champion queue droite) | mean
TAIL_ENS_TABM_SEEDS=8
TAIL_ENS_TABM_EPOCHS=20
TAIL_ENS_LGBM_SEEDS=5
USE_LIT_V3_FEATURES=1      # 1 = extrait les 84 features GPU V3 (A+B+C+G -> 382 feats total), 0 = fallback 288 feats
# Paramètres TabPFN v3.5 (utilisés quand --lp-arch tabpfn)
TABPFN_BACKEND="local"     # local (tabpfn GPU/CPU) | client (tabpfn-client) | auto
TABPFN_VERSION="v3.5"      # v3.5 | v3.5-fast | v3 | v2.5
TABPFN_FEATURE_SET="ultra" # ultra | raw | raw_only | mono42
TABPFN_TARGET_TRANSFORM="raw" # raw | log1p | intra_split_z
TABPFN_PRED_STAT="mean"    # mean | median
TABPFN_N_ESTIMATORS="auto"
TABPFN_FIT_MODE="fit_preprocessors"
# Paramètres prédicteur DL (utilisés si --lp-arch shift_proof_ens|residual_mlp|ens_b_lse|legacy_bignet)
LP_EPOCHS=500
LP_BATCH=64
LP_LR="1.2e-4"
LP_FOLDS=10
LP_VAL_WEIGHT="0.85"
LP_LAMBDA_WEIGHT="0.60"
LP_LISTMLE_WEIGHT="0.40"
LP_LISTMLE_TOPK="0.35"
LP_FUSION="lse"        # lse | linear | power_rank
LP_FUSION_BETA="1.5"
LP_CKPT_MA="5"
LP_MONO_L2="0.35"
# Legacy BigNet flags (used only if --lp-arch legacy_bignet)
LP_TOP_GAMMA="3.0"
LP_LISTNET_WEIGHT="0.50"
LP_LISTNET_TAU="0.60"
LP_PINBALL_WEIGHT="0.25"
LP_PINBALL_TAU="0.85"
EXTRACT_BATCH=16
EXTRACT_WORKERS=10
METRICS_CSV="performances_rf_detr.csv"

usage() {
  cat <<EOF
Usage: $0 [options]

Options:
  --data-dir DIR         Dataset directory containing train/val/(pool/)test (default: data)
  --run-name NAME        RF-DETR training run folder name under runs/rf_detr/training/ (default: rf_detr)
  --lp-out-dir DIR       Loss Predictor output directory (default: runs/rf_detr/loss_predictor)
  --model NAME           RF-DETR variant: nano | small | base | medium | large (default: nano)
  --max-cycles N         Stop after N cycles (default: 25; 0 = infinite until pool < --n-select)
  --n-select N           Images dispatched from pool per cycle (default: 100)
  --val-ratio R          Fraction of selected images moved to val (default: 0.0 -> fixed i.i.d. val)
  --strategy STR         Dispatch strategy: hybrid | topk | random (default: hybrid)
  --ucb-kappa K          Epistemic UCB exploration bonus: pred + K * std (default: 0.5)
  --density-alpha A      Object-density weight on z(log1p(rf_soft_obj_count)) (default: 0.50; 0 disables)
  --hybrid-pool-mult M   Candidate multiplier before k-Center diversity in hybrid mode (default: 4)
  --epochs N             RF-DETR max training epochs per cycle (default: 100)
  --batch N              RF-DETR per-step batch size (default: 8)
  --grad-accum N         RF-DETR gradient accumulation steps (default: 2 -> effective batch 16)
  --patience N           RF-DETR early stopping patience (default: 35)
  --min-delta D          RF-DETR minimum improvement delta to reset early stopping (default: 0.0005)
  --best-model-metric M  Best checkpoint & early stopping criterion: val_loss (min total val/loss, default) | map | mar
  --lr LR                RF-DETR decoder/head learning rate (default: 3.2e-4)
  --lr-encoder LR        RF-DETR DINOv2 encoder learning rate (default: 4.0e-4)
  --weight-decay WD      RF-DETR AdamW weight decay (default: 5e-4)
  --lr-scheduler NAME    RF-DETR LR schedule: cosine (default) | step
  --lr-min-factor F      RF-DETR cosine final LR factor (default: 0.01)
  --warmup-epochs W      RF-DETR linear warmup epochs (default: 3.0)
  --lr-vit-layer-decay D RF-DETR ViT layer-wise LR decay (default: 0.80)
  --lr-component-decay D RF-DETR component LR decay (default: 0.70)
  --drop-path P          RF-DETR stochastic depth drop path (default: 0.05)
  --ema-decay D          RF-DETR EMA decay (default: 0.994)
  --ema-tau T            RF-DETR EMA warmup steps (default: 100)
  --clip-max-norm C      RF-DETR gradient clipping max L2 norm (default: 0.1)
  --aug-preset NAME      RF-DETR train augmentation preset: default | light (default) | medium | medium_no_erase | strong
  --workers N            RF-DETR dataloader workers (default: 4)
  --imgsz N              Optional square resolution override; 0 = native (default: 0)
  --lp-arch NAME         Loss Predictor: tail_ens_lse15 (ENS_Tail3_LSE15 + 382 feats, défaut) | tabpfn | shift_proof_ens | residual_mlp | ens_b_lse | legacy_bignet
  --tail-ens-fusion M    Fusion ENS_Tail3: lse15 (défaut) | mean
  --tail-ens-tabm-seeds N Nombre de seeds TabM+PLR dans ENS_Tail3 (défaut: 8)
  --tail-ens-tabm-epochs N Époques par seed TabM+PLR dans ENS_Tail3 (défaut: 20)
  --tail-ens-lgbm-seeds N Nombre de seeds LightGBM Gamma dans ENS_Tail3 (défaut: 5)
  --no-lit-v3-features   Désactive l'extraction GPU des 84 features V3 (A+B+C+G)
  --tabpfn-version VER   TabPFN version: v3.5 (défaut) | v3.5-fast | v3 | v2.5
  --tabpfn-backend NAME  TabPFN backend: local (défaut) | client | auto
  --tabpfn-feature-set S Features TabPFN: ultra (défaut) | raw | raw_only | mono42
  --tabpfn-n-estimators N Nombre de passes TabPFN ('auto' ou entier, défaut: auto)
  --lp-epochs N          Loss Predictor DL epochs per fold (default: 500)
  --lp-batch N           Loss Predictor batch size (default: 64)
  --lp-lr LR             Loss Predictor AdamW learning rate (default: 1.2e-3)
  --lp-folds N           Loss Predictor stratified K-folds (default: 5)
  --val-weight W         ChampRank gradient weight on unseen val split (default: 0.85)
  --lambda-weight W      Weight on LambdaNDCG(y^1.5) loss (default: 0.60)
  --listmle-weight W     Weight on truncated Top-K ListMLE loss (default: 0.40)
  --listmle-topk F       Top-K fraction for ListMLE loss (default: 0.35)
  --lp-fusion MODE       Ensemble fusion mode: lse | linear | power_rank (default: lse)
  --lp-fusion-beta B     LogSumExp temperature / PowerRank exponent (default: 1.5)
  --ckpt-ma-window W     MA window for -LambdaLoss checkpoint selection on val (default: 5)
  --mono-l2 L            L2 shrinkage toward uniform positive prior in MonotonicRiskNet (default: 0.35)
  --extract-batch N      GPU batch size for feature/loss extraction (default: 16)
  --extract-workers N    CPU threads for parallel image preprocessing (default: 10)
  --seed N               Random seed (default: 42)
  --metrics-csv P        Iterative CSV output path (default: performances_rf_detr.csv)
  -h, --help             Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data-dir)        DATA_DIR="$2"; shift 2 ;;
    --run-name)        RUN_NAME="$2"; shift 2 ;;
    --lp-out-dir)      LP_OUT_DIR="$2"; shift 2 ;;
    --model)           RFDETR_MODEL="$2"; shift 2 ;;
    --max-cycles)      MAX_CYCLES="$2"; shift 2 ;;
    --n-select)        N_SELECT="$2"; shift 2 ;;
    --val-ratio)       VAL_RATIO="$2"; shift 2 ;;
    --strategy)        STRATEGY="$2"; shift 2 ;;
    --ucb-kappa)       UCB_KAPPA="$2"; shift 2 ;;
    --density-alpha)   DENSITY_ALPHA="$2"; shift 2 ;;
    --hybrid-pool-mult) HYBRID_POOL_MULT="$2"; shift 2 ;;
    --epochs)          RFDETR_EPOCHS="$2"; shift 2 ;;
    --batch)           RFDETR_BATCH="$2"; shift 2 ;;
    --grad-accum)      RFDETR_GRAD_ACCUM="$2"; shift 2 ;;
    --patience)        RFDETR_PATIENCE="$2"; shift 2 ;;
    --min-delta)       RFDETR_MIN_DELTA="$2"; shift 2 ;;
    --best-model-metric) RFDETR_BEST_METRIC="$2"; shift 2 ;;
    --lr)              RFDETR_LR="$2"; shift 2 ;;
    --lr-encoder)      RFDETR_LR_ENCODER="$2"; shift 2 ;;
    --weight-decay)    RFDETR_WEIGHT_DECAY="$2"; shift 2 ;;
    --lr-scheduler)    RFDETR_LR_SCHEDULER="$2"; shift 2 ;;
    --lr-min-factor)   RFDETR_LR_MIN_FACTOR="$2"; shift 2 ;;
    --warmup-epochs)   RFDETR_WARMUP_EPOCHS="$2"; shift 2 ;;
    --lr-vit-layer-decay) RFDETR_LR_VIT_LAYER_DECAY="$2"; shift 2 ;;
    --lr-component-decay) RFDETR_LR_COMPONENT_DECAY="$2"; shift 2 ;;
    --drop-path)       RFDETR_DROP_PATH="$2"; shift 2 ;;
    --ema-decay)       RFDETR_EMA_DECAY="$2"; shift 2 ;;
    --ema-tau)         RFDETR_EMA_TAU="$2"; shift 2 ;;
    --clip-max-norm)   RFDETR_CLIP_MAX_NORM="$2"; shift 2 ;;
    --aug-preset)      RFDETR_AUG_PRESET="$2"; shift 2 ;;
    --workers)         RFDETR_WORKERS="$2"; shift 2 ;;
    --imgsz)           RFDETR_IMGSZ="$2"; shift 2 ;;
    --lp-arch)             LP_ARCH="$2"; shift 2 ;;
    --tail-ens-fusion)     TAIL_ENS_FUSION="$2"; shift 2 ;;
    --tail-ens-tabm-seeds) TAIL_ENS_TABM_SEEDS="$2"; shift 2 ;;
    --tail-ens-tabm-epochs) TAIL_ENS_TABM_EPOCHS="$2"; shift 2 ;;
    --tail-ens-lgbm-seeds) TAIL_ENS_LGBM_SEEDS="$2"; shift 2 ;;
    --no-lit-v3-features)  USE_LIT_V3_FEATURES=0; shift ;;
    --tabpfn-version)      TABPFN_VERSION="$2"; shift 2 ;;
    --tabpfn-backend)      TABPFN_BACKEND="$2"; shift 2 ;;
    --tabpfn-feature-set)  TABPFN_FEATURE_SET="$2"; shift 2 ;;
    --tabpfn-target-transform) TABPFN_TARGET_TRANSFORM="$2"; shift 2 ;;
    --tabpfn-pred-stat)    TABPFN_PRED_STAT="$2"; shift 2 ;;
    --tabpfn-n-estimators) TABPFN_N_ESTIMATORS="$2"; shift 2 ;;
    --tabpfn-fit-mode)     TABPFN_FIT_MODE="$2"; shift 2 ;;
    --lp-epochs)           LP_EPOCHS="$2"; shift 2 ;;
    --lp-batch)        LP_BATCH="$2"; shift 2 ;;
    --lp-lr)           LP_LR="$2"; shift 2 ;;
    --lp-folds)        LP_FOLDS="$2"; shift 2 ;;
    --val-weight)      LP_VAL_WEIGHT="$2"; shift 2 ;;
    --lambda-weight)   LP_LAMBDA_WEIGHT="$2"; shift 2 ;;
    --listmle-weight)  LP_LISTMLE_WEIGHT="$2"; shift 2 ;;
    --listmle-topk)    LP_LISTMLE_TOPK="$2"; shift 2 ;;
    --lp-fusion)       LP_FUSION="$2"; shift 2 ;;
    --lp-fusion-beta)  LP_FUSION_BETA="$2"; shift 2 ;;
    --ckpt-ma-window)  LP_CKPT_MA="$2"; shift 2 ;;
    --mono-l2)         LP_MONO_L2="$2"; shift 2 ;;
    --top-gamma)       LP_TOP_GAMMA="$2"; shift 2 ;;
    --listnet-weight)  LP_LISTNET_WEIGHT="$2"; shift 2 ;;
    --listnet-tau)     LP_LISTNET_TAU="$2"; shift 2 ;;
    --pinball-weight)  LP_PINBALL_WEIGHT="$2"; shift 2 ;;
    --pinball-tau)     LP_PINBALL_TAU="$2"; shift 2 ;;
    --extract-batch)   EXTRACT_BATCH="$2"; shift 2 ;;
    --extract-workers) EXTRACT_WORKERS="$2"; shift 2 ;;
    --seed)            SEED="$2"; shift 2 ;;
    --metrics-csv)     METRICS_CSV="$2"; shift 2 ;;
    -h|--help)         usage; exit 0 ;;
    *) echo "[ERROR] Unknown argument: $1" >&2; usage; exit 1 ;;
  esac
done

count_images() {
  local dir="$1"
  if [[ -d "$dir" ]]; then
    find "$dir" -maxdepth 1 -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' -o -iname '*.bmp' -o -iname '*.webp' \) | wc -l | tr -d ' '
  else
    echo 0
  fi
}

timestamp() {
  date -u +"%Y-%m-%d %H:%M:%S UTC"
}

on_interrupt() {
  echo ""
  echo "[$(timestamp)] Interruption détectée (Ctrl+C / SIGTERM). Arrêt propre de la boucle Active Learning RF-DETR."
  exit 130
}
trap on_interrupt INT TERM

# Auto-detect 4-split frozen-test mode (pool/ separate from frozen test/) vs legacy 3-split mode
FROZEN_TEST_MODE=0
if [[ -d "${DATA_DIR}/pool/images" ]]; then
  FROZEN_TEST_MODE=1
  POOL_SPLIT="pool"
else
  POOL_SPLIT="test"
fi

TRAIN_WEIGHTS="runs/rf_detr/training/${RUN_NAME}/weights/best.pth"
TRAINVAL_NPZ="${DATA_DIR}/al_features_rf_detr_trainval.npz"
TEST_EVAL_NPZ="${DATA_DIR}/al_features_rf_detr_test_eval.npz"
if (( FROZEN_TEST_MODE == 1 )); then
  POOL_NPZ="${DATA_DIR}/al_features_rf_detr_pool.npz"
  MODE_DESC="FROZEN-TEST 4-split (eval on fixed ${DATA_DIR}/test, acquire from ${DATA_DIR}/pool)"
else
  POOL_NPZ="${TEST_EVAL_NPZ}"
  MODE_DESC="LEGACY 3-split (eval & acquire from ${DATA_DIR}/test)"
fi

echo "========================================================================"
echo " Active Learning Continuous Loop — RF-DETR (${RFDETR_MODEL})"
echo " Repo:        ${REPO_ROOT}"
echo " Data dir:    ${DATA_DIR} | Mode: ${MODE_DESC}"
echo " Run name:    ${RUN_NAME} | LP out: ${LP_OUT_DIR}"
echo " Python:      ${PYTHON}"
echo " Max cycles:  ${MAX_CYCLES} (0 = continu jusqu'à épuisement du pool ${POOL_SPLIT})"
echo " Training:    epochs=${RFDETR_EPOCHS}, batch=${RFDETR_BATCH}x${RFDETR_GRAD_ACCUM}, patience=${RFDETR_PATIENCE} (min_delta=${RFDETR_MIN_DELTA}), lr=${RFDETR_LR}/${RFDETR_LR_ENCODER}, sched=${RFDETR_LR_SCHEDULER}(warmup=${RFDETR_WARMUP_EPOCHS}, min=${RFDETR_LR_MIN_FACTOR}), wd=${RFDETR_WEIGHT_DECAY}, drop_path=${RFDETR_DROP_PATH}, ema=${RFDETR_EMA_DECAY}@${RFDETR_EMA_TAU}, aug=${RFDETR_AUG_PRESET}, imgsz=${RFDETR_IMGSZ}"
if [[ "${STRATEGY}" == "random" ]]; then
  echo " Predictor:   SKIPPED (strategy=random baseline)"
elif [[ "${LP_ARCH}" == "tail_ens_lse15" ]]; then
  echo " Predictor:   ENS_Tail3_${TAIL_ENS_FUSION^^} (TabM-Tweedie ${TAIL_ENS_TABM_SEEDS}sx${TAIL_ENS_TABM_EPOCHS}ep + TabPFN v3.5 Unseen + LGBM-Gamma ${TAIL_ENS_LGBM_SEEDS}s, lit_v3_gpu=${USE_LIT_V3_FEATURES} -> 382 feats ABCGFH+sharpD)"
elif [[ "${LP_ARCH}" == "tabpfn" ]]; then
  echo " Predictor:   TabPFN ${TABPFN_VERSION} (${TABPFN_BACKEND}, 1x Full-Fit 100% train+val, features=${TABPFN_FEATURE_SET}, target=${TABPFN_TARGET_TRANSFORM}, n_est=${TABPFN_N_ESTIMATORS})"
else
  echo " Predictor:   arch=${LP_ARCH}, ${LP_FOLDS}-fold, epochs=${LP_EPOCHS}, lr=${LP_LR}, ChampRank(lam=${LP_LAMBDA_WEIGHT}+mle=${LP_LISTMLE_WEIGHT}@top${LP_LISTMLE_TOPK}, val_w=${LP_VAL_WEIGHT}), select=MA${LP_CKPT_MA}(-Lambda@val), fusion=${LP_FUSION}@${LP_FUSION_BETA}"
fi
echo " Dispatch:    ${N_SELECT} imgs/cycle (source=${POOL_SPLIT}, val_ratio=${VAL_RATIO}, strategy=${STRATEGY}, density_alpha=${DENSITY_ALPHA}, hybrid_mult=${HYBRID_POOL_MULT}, ucb_kappa=${UCB_KAPPA})"
echo " Metrics CSV: ${METRICS_CSV}"
echo "========================================================================"

# Décalage d'archivage pour préserver cycle_1..N lors d'une reprise (--mode resume)
BASE_CYCLE_OFFSET=0
if [[ -f "${METRICS_CSV}" ]]; then
  prev_rows="$(tail -n +2 "${METRICS_CSV}" | grep -c '[^[:space:]]' || true)"
  if [[ "${prev_rows}" =~ ^[0-9]+$ ]]; then
    BASE_CYCLE_OFFSET="${prev_rows}"
  fi
fi

cycle=0
while true; do
  cycle=$((cycle + 1))
  archive_cycle=$((BASE_CYCLE_OFFSET + cycle))
  if (( MAX_CYCLES > 0 && cycle > MAX_CYCLES )); then
    echo "[$(timestamp)] Nombre maximal de cycles atteint (${MAX_CYCLES}). Fin."
    break
  fi

  n_train="$(count_images "${DATA_DIR}/train/images")"
  n_val="$(count_images "${DATA_DIR}/val/images")"
  n_test="$(count_images "${DATA_DIR}/test/images")"
  n_pool="$(count_images "${DATA_DIR}/${POOL_SPLIT}/images")"
  n_labeled=$((n_train + n_val))

  if (( n_test == 0 )); then
    echo "[$(timestamp)] Le dossier ${DATA_DIR}/test est vide. Arrêt de la boucle."
    break
  fi

  echo ""
  echo "========================================================================"
  if (( FROZEN_TEST_MODE == 1 )); then
    echo "[$(timestamp)] === CYCLE #${cycle} | labeled=${n_labeled} (train=${n_train}, val=${n_val}) | pool=${n_pool} | frozen_test=${n_test} ==="
  else
    echo "[$(timestamp)] === CYCLE #${cycle} | labeled=${n_labeled} (train=${n_train}, val=${n_val}) | test=${n_test} ==="
  fi
  echo "========================================================================"

  echo ""
  echo "[$(timestamp)] [Cycle #${cycle} - Étape 1] Entraînement RF-DETR (${RFDETR_MODEL}, ${RFDETR_LR_SCHEDULER}, aug=${RFDETR_AUG_PRESET}, best=${RFDETR_BEST_METRIC})..."
  "${PYTHON}" scripts/RF_DETR/training/train_rf_detr.py \
    --data "${DATA_DIR}/data.yaml" \
    --model "${RFDETR_MODEL}" \
    --epochs "${RFDETR_EPOCHS}" \
    --imgsz "${RFDETR_IMGSZ}" \
    --batch "${RFDETR_BATCH}" \
    --grad-accum-steps "${RFDETR_GRAD_ACCUM}" \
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
    --patience "${RFDETR_PATIENCE}" \
    --min-delta "${RFDETR_MIN_DELTA}" \
    --best-model-metric "${RFDETR_BEST_METRIC}" \
    --aug-preset "${RFDETR_AUG_PRESET}" \
    --workers "${RFDETR_WORKERS}" \
    --pin-memory \
    --persistent-workers \
    --seed "${SEED}" \
    --project runs/rf_detr/training \
    --name "${RUN_NAME}" \
    --exist-ok \
    --best-out "runs/rf_detr/training/best_${RUN_NAME}.pth"

  # Archive par cycle les courbes d'époques RF-DETR pour ne pas les écraser au cycle suivant
  if [[ -f "runs/rf_detr/training/${RUN_NAME}/metrics.csv" ]]; then
    cp -f "runs/rf_detr/training/${RUN_NAME}/metrics.csv" "runs/rf_detr/training/${RUN_NAME}/cycle_${archive_cycle}_metrics.csv"
  fi
  if [[ -f "runs/rf_detr/training/${RUN_NAME}/best_epoch_summary.json" ]]; then
    cp -f "runs/rf_detr/training/${RUN_NAME}/best_epoch_summary.json" "runs/rf_detr/training/${RUN_NAME}/cycle_${archive_cycle}_best_epoch_summary.json"
  fi

  if [[ "${STRATEGY}" == "random" ]]; then
    echo ""
    echo "[$(timestamp)] [Cycle #${cycle} - Étape 2] Évaluation rapide sur test (${DATA_DIR}/test, --no-tta)..."
    "${PYTHON}" scripts/RF_DETR/active_learning/extract_features_and_loss.py \
      --weights "${TRAIN_WEIGHTS}" \
      --data-dir "${DATA_DIR}" \
      --splits test \
      --imgsz "${RFDETR_IMGSZ}" \
      --batch-size "${EXTRACT_BATCH}" \
      --workers "${EXTRACT_WORKERS}" \
      --no-tta \
      --out "${TEST_EVAL_NPZ}" \
      --metrics-csv "${METRICS_CSV}"
  else
    echo ""
    echo "[$(timestamp)] [Cycle #${cycle} - Étape 2] Extraction features & losses (train + val)..."
    "${PYTHON}" scripts/RF_DETR/active_learning/extract_features_and_loss.py \
      --weights "${TRAIN_WEIGHTS}" \
      --data-dir "${DATA_DIR}" \
      --splits train val \
      --imgsz "${RFDETR_IMGSZ}" \
      --batch-size "${EXTRACT_BATCH}" \
      --workers "${EXTRACT_WORKERS}" \
      --out "${TRAINVAL_NPZ}"

    if (( FROZEN_TEST_MODE == 1 )); then
      echo ""
      echo "[$(timestamp)] [Cycle #${cycle} - Étape 3a] Évaluation impartiale sur FROZEN test (${DATA_DIR}/test, --no-tta)..."
      "${PYTHON}" scripts/RF_DETR/active_learning/extract_features_and_loss.py \
        --weights "${TRAIN_WEIGHTS}" \
        --data-dir "${DATA_DIR}" \
        --splits test \
        --imgsz "${RFDETR_IMGSZ}" \
        --batch-size "${EXTRACT_BATCH}" \
        --workers "${EXTRACT_WORKERS}" \
        --no-tta \
        --ref-npz "${TRAINVAL_NPZ}" \
        --out "${TEST_EVAL_NPZ}" \
        --metrics-csv "${METRICS_CSV}"

      echo ""
      echo "[$(timestamp)] [Cycle #${cycle} - Étape 3b] Extraction features & TTA sur le pool d'acquisition (${DATA_DIR}/pool)..."
      "${PYTHON}" scripts/RF_DETR/active_learning/extract_features_and_loss.py \
        --weights "${TRAIN_WEIGHTS}" \
        --data-dir "${DATA_DIR}" \
        --splits pool \
        --imgsz "${RFDETR_IMGSZ}" \
        --batch-size "${EXTRACT_BATCH}" \
        --workers "${EXTRACT_WORKERS}" \
        --ref-npz "${TRAINVAL_NPZ}" \
        --out "${POOL_NPZ}" \
        --no-metrics-csv
    else
      echo ""
      echo "[$(timestamp)] [Cycle #${cycle} - Étape 3] Extraction features, losses & métriques complètes (test)..."
      "${PYTHON}" scripts/RF_DETR/active_learning/extract_features_and_loss.py \
        --weights "${TRAIN_WEIGHTS}" \
        --data-dir "${DATA_DIR}" \
        --splits test \
        --imgsz "${RFDETR_IMGSZ}" \
        --batch-size "${EXTRACT_BATCH}" \
        --workers "${EXTRACT_WORKERS}" \
        --ref-npz "${TRAINVAL_NPZ}" \
        --out "${TEST_EVAL_NPZ}" \
        --metrics-csv "${METRICS_CSV}"
    fi

    if [[ "${LP_ARCH}" == "tail_ens_lse15" && "${USE_LIT_V3_FEATURES}" == "1" ]]; then
      echo ""
      echo "[$(timestamp)] [Cycle #${cycle} - Étape 3c] Extraction GPU unifiée des 84 features Littérature V3 (A+B+C+G: 512px, 512-Flip, 320px, SAHI 2x2, LAAL, Shift, Clutter)..."
      lit_splits=(trainval)
      if (( FROZEN_TEST_MODE == 1 )); then
        lit_splits+=(pool test_eval)
      else
        lit_splits+=(test_eval)
      fi
      "${PYTHON}" scripts/RF_DETR/active_learning/extract_literature_v3_gpu.py \
        --weights "${TRAIN_WEIGHTS}" \
        --data-dir "${DATA_DIR}" \
        --splits "${lit_splits[@]}" \
        --imgsz "${RFDETR_IMGSZ}" \
        --batch-size "${EXTRACT_BATCH}" \
        --workers "${EXTRACT_WORKERS}"
    fi

    echo ""
    if [[ "${LP_ARCH}" == "tail_ens_lse15" ]]; then
      echo "[$(timestamp)] [Cycle #${cycle} - Étape 4] Fit & prédiction ENS_Tail3_${TAIL_ENS_FUSION^^} (382 feats ABCGFH+sharpD, 100% train+val -> ${POOL_SPLIT})..."
      if [[ -z "${SKB_DATA_DIRECTORY:-}" && ! -w "${HOME}" ]]; then
        export SKB_DATA_DIRECTORY="/tmp/skrub_data"
      fi
      if [[ -z "${MPLCONFIGDIR:-}" && ! -w "${HOME}" ]]; then
        export MPLCONFIGDIR="/tmp/matplotlib"
      fi
      tail_ens_args=(
        --trainval-npz "${TRAINVAL_NPZ}"
        --test-npz "${POOL_NPZ}"
        --out-dir "${LP_OUT_DIR}"
        --fusion "${TAIL_ENS_FUSION}"
        --tabm-seeds "${TAIL_ENS_TABM_SEEDS}"
        --tabm-epochs "${TAIL_ENS_TABM_EPOCHS}"
        --lgbm-seeds "${TAIL_ENS_LGBM_SEEDS}"
        --seed "${SEED}"
        --metrics-csv "${METRICS_CSV}"
      )
      if (( FROZEN_TEST_MODE == 1 )) && [[ -f "${TEST_EVAL_NPZ}" ]]; then
        tail_ens_args+=(--extra-eval-npz "${TEST_EVAL_NPZ}")
      fi
      if (( USE_LIT_V3_FEATURES == 0 )); then
        tail_ens_args+=(--no-lit-v3-features)
      fi
      "${PYTHON}" scripts/RF_DETR/active_learning/train_loss_predictor_tail_ensemble.py "${tail_ens_args[@]}"

      # Archive par cycle les plots, CSV et métriques ENS_Tail3_LSE15
      mkdir -p "${LP_OUT_DIR}/cycle_${archive_cycle}"
      cp -f "${LP_OUT_DIR}"/*.png "${LP_OUT_DIR}"/*.csv "${LP_OUT_DIR}/history_and_metrics.json" "${LP_OUT_DIR}/cycle_${archive_cycle}/" 2>/dev/null || true
    elif [[ "${LP_ARCH}" == "tabpfn" ]]; then
      echo "[$(timestamp)] [Cycle #${cycle} - Étape 4] Fit & prédiction TabPFN ${TABPFN_VERSION} (${TABPFN_BACKEND}, 100% train+val -> ${POOL_SPLIT})..."
      if [[ -z "${SKB_DATA_DIRECTORY:-}" && ! -w "${HOME}" ]]; then
        export SKB_DATA_DIRECTORY="/tmp/skrub_data"
      fi
      if [[ -z "${MPLCONFIGDIR:-}" && ! -w "${HOME}" ]]; then
        export MPLCONFIGDIR="/tmp/matplotlib"
      fi
      tabpfn_args=(
        --trainval-npz "${TRAINVAL_NPZ}"
        --test-npz "${POOL_NPZ}"
        --out-dir "${LP_OUT_DIR}"
        --backend "${TABPFN_BACKEND}"
        --model-version "${TABPFN_VERSION}"
        --feature-set "${TABPFN_FEATURE_SET}"
        --target-transform "${TABPFN_TARGET_TRANSFORM}"
        --pred-stat "${TABPFN_PRED_STAT}"
        --n-estimators "${TABPFN_N_ESTIMATORS}"
        --fit-mode "${TABPFN_FIT_MODE}"
        --seed "${SEED}"
        --metrics-csv "${METRICS_CSV}"
      )
      if (( FROZEN_TEST_MODE == 1 )) && [[ -f "${TEST_EVAL_NPZ}" ]]; then
        tabpfn_args+=(--extra-eval-npz "${TEST_EVAL_NPZ}")
      fi
      "${PYTHON}" scripts/RF_DETR/active_learning/train_loss_predictor_tabpfn.py "${tabpfn_args[@]}"

      # Archive par cycle les plots et prédictions TabPFN v3.5
      mkdir -p "${LP_OUT_DIR}/cycle_${archive_cycle}"
      cp -f "${LP_OUT_DIR}"/*.png "${LP_OUT_DIR}"/*.csv "${LP_OUT_DIR}/history_and_metrics.json" "${LP_OUT_DIR}/cycle_${archive_cycle}/" 2>/dev/null || true
    else
      echo "[$(timestamp)] [Cycle #${cycle} - Étape 4] Entraînement du prédicteur de loss Shift-Proof (${LP_ARCH}, ${LP_FOLDS}-fold -> ${POOL_SPLIT})..."
      lp_args=(
        --trainval-npz "${TRAINVAL_NPZ}"
        --test-npz "${POOL_NPZ}"
        --arch "${LP_ARCH}"
        --epochs "${LP_EPOCHS}"
        --batch-size "${LP_BATCH}"
        --lr "${LP_LR}"
        --n-folds "${LP_FOLDS}"
        --val-weight "${LP_VAL_WEIGHT}"
        --lambda-weight "${LP_LAMBDA_WEIGHT}"
        --listmle-weight "${LP_LISTMLE_WEIGHT}"
        --listmle-topk "${LP_LISTMLE_TOPK}"
        --fusion "${LP_FUSION}"
        --fusion-beta "${LP_FUSION_BETA}"
        --ckpt-ma-window "${LP_CKPT_MA}"
        --mono-l2 "${LP_MONO_L2}"
        --seed "${SEED}"
        --out-dir "${LP_OUT_DIR}"
        --metrics-csv "${METRICS_CSV}"
      )
      if [[ "${LP_ARCH}" == "legacy_bignet" ]]; then
        lp_args+=(
          --top-gamma "${LP_TOP_GAMMA}"
          --listnet-weight "${LP_LISTNET_WEIGHT}"
          --listnet-tau "${LP_LISTNET_TAU}"
          --pinball-weight "${LP_PINBALL_WEIGHT}"
          --pinball-tau "${LP_PINBALL_TAU}"
        )
      fi
      "${PYTHON}" scripts/RF_DETR/active_learning/train_loss_predictor.py "${lp_args[@]}"
    fi
  fi

  # Si c'est le dernier cycle demandé, inutile de dispatcher des images supplémentaires après la dernière évaluation
  if (( MAX_CYCLES > 0 && cycle >= MAX_CYCLES )); then
    echo "[$(timestamp)] Dernier cycle (#${cycle}/${MAX_CYCLES}) évalué. Fin propre sans dispatch supplémentaire."
    break
  fi

  # Vérifie qu'il reste assez d'images dans le pool avant de dispatcher
  n_pool_now="$(count_images "${DATA_DIR}/${POOL_SPLIT}/images")"
  if (( n_pool_now < N_SELECT )); then
    echo "[$(timestamp)] Plus que ${n_pool_now} images dans ${DATA_DIR}/${POOL_SPLIT} (< ${N_SELECT}). Fin propre de la boucle."
    break
  fi

  echo ""
  echo "[$(timestamp)] [Cycle #${cycle} - Étape 5] Dispatch des ${N_SELECT} images (${POOL_SPLIT} -> train/val, val_ratio=${VAL_RATIO})..."
  dispatch_args=(
    --data-dir "${DATA_DIR}"
    --source-split "${POOL_SPLIT}"
    --n-select "${N_SELECT}"
    --val-ratio "${VAL_RATIO}"
    --strategy "${STRATEGY}"
    --seed "${SEED}"
  )
  if [[ "${STRATEGY}" != "random" ]]; then
    dispatch_args+=(
      --predictions "${LP_OUT_DIR}/test_predictions.npz"
      --test-features-npz "${POOL_NPZ}"
      --density-alpha "${DENSITY_ALPHA}"
      --hybrid-pool-mult "${HYBRID_POOL_MULT}"
      --ucb-kappa "${UCB_KAPPA}"
    )
  fi
  "${PYTHON}" scripts/RF_DETR/active_learning/dispatch_selected_test.py "${dispatch_args[@]}"

  echo "[$(timestamp)] === Fin du CYCLE #${cycle} ==="
done
