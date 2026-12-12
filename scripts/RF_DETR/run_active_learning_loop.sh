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

# Default parameters (tuned for RF-DETR on RTX 5060 8 GB, with Shift-Proof Loss Predictor)
MAX_CYCLES=25          # 0 = run continuously until test pool < N_SELECT
N_SELECT=100
VAL_RATIO="0.20"
STRATEGY="topk"
UCB_KAPPA="0.0"        # Optional UCB exploration bonus: pred + kappa * pred_std (e.g. 0.5)
SEED=42
RFDETR_MODEL="nano"    # nano | small | base | medium | large
RFDETR_EPOCHS=100
RFDETR_BATCH=8
RFDETR_GRAD_ACCUM=2
RFDETR_PATIENCE=15
RFDETR_IMGSZ=0         # 0 = variant native resolution (384 nano, 512 small, 560 base)
RFDETR_LR="1e-4"
RFDETR_LR_ENCODER="1.5e-4"
LP_ARCH="shift_proof_ens"  # shift_proof_ens (ENS_C_LSE) | residual_mlp | ens_b_lse | legacy_bignet
LP_EPOCHS=160
LP_BATCH=64
LP_LR="1.2e-3"
LP_FOLDS=5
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
  --model NAME           RF-DETR variant: nano | small | base | medium | large (default: nano)
  --max-cycles N         Stop after N cycles (default: 25; 0 = infinite until test pool < --n-select)
  --n-select N           Images dispatched from test per cycle (default: 100)
  --val-ratio R          Fraction of selected images moved to val (default: 0.20)
  --strategy STR         Dispatch strategy: topk | hybrid | random (default: topk)
  --ucb-kappa K          Optional UCB exploration bonus: pred + K * std (default: 0.0)
  --epochs N             RF-DETR max training epochs per cycle (default: 100)
  --batch N              RF-DETR per-step batch size (default: 8)
  --grad-accum N         RF-DETR gradient accumulation steps (default: 2)
  --patience N           RF-DETR early stopping patience (default: 15)
  --imgsz N              Optional square resolution override; 0 = native (default: 0)
  --lp-arch NAME         Loss Predictor architecture: shift_proof_ens | residual_mlp | ens_b_lse | legacy_bignet (default: shift_proof_ens)
  --lp-epochs N          Loss Predictor epochs per fold (default: 160)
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
    --model)           RFDETR_MODEL="$2"; shift 2 ;;
    --max-cycles)      MAX_CYCLES="$2"; shift 2 ;;
    --n-select)        N_SELECT="$2"; shift 2 ;;
    --val-ratio)       VAL_RATIO="$2"; shift 2 ;;
    --strategy)        STRATEGY="$2"; shift 2 ;;
    --ucb-kappa)       UCB_KAPPA="$2"; shift 2 ;;
    --epochs)          RFDETR_EPOCHS="$2"; shift 2 ;;
    --batch)           RFDETR_BATCH="$2"; shift 2 ;;
    --grad-accum)      RFDETR_GRAD_ACCUM="$2"; shift 2 ;;
    --patience)        RFDETR_PATIENCE="$2"; shift 2 ;;
    --imgsz)           RFDETR_IMGSZ="$2"; shift 2 ;;
    --lp-arch)         LP_ARCH="$2"; shift 2 ;;
    --lp-epochs)       LP_EPOCHS="$2"; shift 2 ;;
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

echo "========================================================================"
echo " Active Learning Continuous Loop — RF-DETR (${RFDETR_MODEL})"
echo " Repo:        ${REPO_ROOT}"
echo " Python:      ${PYTHON}"
echo " Max cycles:  ${MAX_CYCLES} (0 = continu jusqu'à épuisement du pool test)"
echo " Training:    epochs=${RFDETR_EPOCHS}, batch=${RFDETR_BATCH}x${RFDETR_GRAD_ACCUM}, patience=${RFDETR_PATIENCE}, imgsz=${RFDETR_IMGSZ}"
echo " Predictor:   arch=${LP_ARCH}, ${LP_FOLDS}-fold, epochs=${LP_EPOCHS}, lr=${LP_LR}, ChampRank(lam=${LP_LAMBDA_WEIGHT}+mle=${LP_LISTMLE_WEIGHT}@top${LP_LISTMLE_TOPK}, val_w=${LP_VAL_WEIGHT}), select=MA${LP_CKPT_MA}(-Lambda@val), fusion=${LP_FUSION}@${LP_FUSION_BETA}"
echo " Dispatch:    ${N_SELECT} imgs/cycle (val_ratio=${VAL_RATIO}, strategy=${STRATEGY}, ucb_kappa=${UCB_KAPPA})"
echo " Extraction:  171 RF-DETR base features -> Ultra-V2(+G1..G5+G7/Mono42), batch_size=${EXTRACT_BATCH}, workers=${EXTRACT_WORKERS}"
echo " Metrics CSV: ${METRICS_CSV}"
echo "========================================================================"

cycle=0
while true; do
  cycle=$((cycle + 1))
  if (( MAX_CYCLES > 0 && cycle > MAX_CYCLES )); then
    echo "[$(timestamp)] Nombre maximal de cycles atteint (${MAX_CYCLES}). Fin."
    break
  fi

  n_train="$(count_images "data/train/images")"
  n_val="$(count_images "data/val/images")"
  n_test="$(count_images "data/test/images")"
  n_labeled=$((n_train + n_val))

  if (( n_test == 0 )); then
    echo "[$(timestamp)] Le pool data/test est vide. Arrêt de la boucle."
    break
  fi

  echo ""
  echo "========================================================================"
  echo "[$(timestamp)] === CYCLE #${cycle} | labeled=${n_labeled} (train=${n_train}, val=${n_val}) | test=${n_test} ==="
  echo "========================================================================"

  echo ""
  echo "[$(timestamp)] [Cycle #${cycle} - Étape 1/5] Entraînement RF-DETR (${RFDETR_MODEL})..."
  "${PYTHON}" scripts/RF_DETR/training/train_rf_detr.py \
    --data data/data.yaml \
    --model "${RFDETR_MODEL}" \
    --epochs "${RFDETR_EPOCHS}" \
    --imgsz "${RFDETR_IMGSZ}" \
    --batch "${RFDETR_BATCH}" \
    --grad-accum-steps "${RFDETR_GRAD_ACCUM}" \
    --lr "${RFDETR_LR}" \
    --lr-encoder "${RFDETR_LR_ENCODER}" \
    --patience "${RFDETR_PATIENCE}" \
    --seed "${SEED}" \
    --project runs/rf_detr/training \
    --name rf_detr \
    --exist-ok \
    --best-out runs/rf_detr/training/best_rf_detr.pth

  echo ""
  echo "[$(timestamp)] [Cycle #${cycle} - Étape 2/5] Extraction features & losses (train + val)..."
  "${PYTHON}" scripts/RF_DETR/active_learning/extract_features_and_loss.py \
    --weights runs/rf_detr/training/rf_detr/weights/best.pth \
    --data-dir data \
    --splits train val \
    --imgsz "${RFDETR_IMGSZ}" \
    --batch-size "${EXTRACT_BATCH}" \
    --workers "${EXTRACT_WORKERS}" \
    --out data/al_features_rf_detr_trainval.npz

  echo ""
  echo "[$(timestamp)] [Cycle #${cycle} - Étape 3/5] Extraction features, losses & métriques complètes (test)..."
  "${PYTHON}" scripts/RF_DETR/active_learning/extract_features_and_loss.py \
    --weights runs/rf_detr/training/rf_detr/weights/best.pth \
    --data-dir data \
    --splits test \
    --imgsz "${RFDETR_IMGSZ}" \
    --batch-size "${EXTRACT_BATCH}" \
    --workers "${EXTRACT_WORKERS}" \
    --ref-npz data/al_features_rf_detr_trainval.npz \
    --out data/al_features_rf_detr_test_eval.npz \
    --metrics-csv "${METRICS_CSV}"

  echo ""
  echo "[$(timestamp)] [Cycle #${cycle} - Étape 4/5] Entraînement du prédicteur de loss Shift-Proof (${LP_ARCH}, ${LP_FOLDS}-fold)..."
  lp_args=(
    --trainval-npz data/al_features_rf_detr_trainval.npz
    --test-npz data/al_features_rf_detr_test_eval.npz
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
    --out-dir runs/rf_detr/loss_predictor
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

  # Vérifie qu'il reste assez d'images dans test avant de dispatcher
  n_test_now="$(count_images "data/test/images")"
  if (( n_test_now < N_SELECT )); then
    echo "[$(timestamp)] Plus que ${n_test_now} images dans data/test (< ${N_SELECT}). Fin propre de la boucle."
    break
  fi

  echo ""
  echo "[$(timestamp)] [Cycle #${cycle} - Étape 5/5] Dispatch des ${N_SELECT} images sélectionnées (test -> train/val)..."
  dispatch_args=(
    --predictions runs/rf_detr/loss_predictor/test_predictions.npz
    --data-dir data
    --n-select "${N_SELECT}"
    --val-ratio "${VAL_RATIO}"
    --strategy "${STRATEGY}"
    --ucb-kappa "${UCB_KAPPA}"
    --seed "${SEED}"
  )
  if [[ "${STRATEGY}" == "hybrid" ]]; then
    dispatch_args+=(--test-features-npz data/al_features_rf_detr_test_eval.npz)
  fi
  "${PYTHON}" scripts/RF_DETR/active_learning/dispatch_selected_test.py "${dispatch_args[@]}"

  echo "[$(timestamp)] === Fin du CYCLE #${cycle} ==="
done
