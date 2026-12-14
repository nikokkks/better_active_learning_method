#!/usr/bin/env bash
# Entraînement & Comparaison directe des deux prédicteurs de loss Active Learning (RF-DETR) :
#   1. Étape 1/3 (TabPFN 3.5 local via la bibliothèque `tabpfn`) :
#        scripts/RF_DETR/active_learning/train_loss_predictor_tabpfn.py
#        (Fit sur 100% train+val + prédictions toutes données + K-fold OOF) — lancé AVANT le K-fold DL/ResNet
#   2. Étape 2/3 (K-Fold DL / ResidualMLP Shift-Proof) :
#        scripts/RF_DETR/active_learning/train_loss_predictor.py
#   3. Étape 3/3 (Comparaison visuelle & métriques) :
#        Plots Moving Average superposés, Gain Curve AL, barplot métriques, accord DL vs TabPFN 3.5
#
# Exemples d'utilisation :
#   # Lancer TabPFN 3.5 (`tabpfn` local GPU) PUIS le K-fold DL/ResNet et comparer les deux
#   bash scripts/RF_DETR/compare_loss_predictors.sh
#
#   # Installer `tabpfn` dans .venv si absent puis lancer toute la comparaison
#   bash scripts/RF_DETR/compare_loss_predictors.sh --install-tabpfn
#
#   # Ne lancer que TabPFN 3.5 et comparer au run DL déjà existant (sans relancer le K-fold DL)
#   bash scripts/RF_DETR/compare_loss_predictors.sh --skip-dl --dl-dir runs/rf_detr/lp_bench_al
#
#   # Prévisualiser les commandes sans rien exécuter
#   bash scripts/RF_DETR/compare_loss_predictors.sh --dry-run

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
# Paramètres par défaut
# ---------------------------------------------------------------------------
DATA_DIR="data_bench_al"
TRAINVAL_NPZ=""
TEST_NPZ=""
EXTRA_EVAL_NPZ="__AUTO__"

OUT_ROOT="runs/rf_detr/compare_dl_vs_tabpfn"
DL_DIR=""
TABPFN_DIR=""
COMPARE_DIR=""

SKIP_TABPFN=0
SKIP_DL=0
COMPARE_ONLY=0
INSTALL_TABPFN=0
DRY_RUN=0
DEVICE=""
SEED=42
MA_WINDOW=""

# Étape 1 — TabPFN 3.5 (bibliothèque locale `tabpfn` par défaut)
TABPFN_BACKEND="local"        # local (tabpfn GPU/CPU) | client (tabpfn-client) | auto
TABPFN_VERSION="v3.5"         # v3.5 | v3.5-fast | v3 | v2.5
TABPFN_MODEL_PATH=""
TABPFN_TOKEN_ARG=""
TABPFN_INTERACTIVE_LOGIN=0
TABPFN_FEATURE_SET="ultra"    # ultra | raw | raw_only | mono42
TABPFN_TARGET_TRANSFORM="raw" # raw | log1p | intra_split_z
TABPFN_PRED_STAT="mean"       # mean | median
TABPFN_N_ESTIMATORS="auto"
TABPFN_FIT_MODE="fit_preprocessors"
TABPFN_PREDICT_BATCH=""       # vide -> auto (0 pour tabpfn-client parallèle, 1024 pour local)
TABPFN_OOF_FOLDS=5            # 0 = Full-Fit uniquement (sans OOF CV)
TABPFN_ADD_SPLIT_FEATURE=0
TABPFN_PREDICT_SUBLOSSES=0

# Étape 2 — K-Fold DL / ResidualMLP Shift-Proof (train_loss_predictor.py)
DL_ARCH="shift_proof_ens"     # shift_proof_ens | residual_mlp | ens_b_lse | legacy_bignet
DL_EPOCHS=160
DL_BATCH=64
DL_LR="1.2e-3"
DL_FOLDS=5
DL_VAL_WEIGHT="0.85"
DL_FUSION="lse"
DL_FUSION_BETA="1.5"

usage() {
  cat <<EOF
Usage: $0 [options]

Lance d'abord TabPFN 3.5 (bibliothèque locale tabpfn), puis le K-fold DL/ResNet (train_loss_predictor.py),
puis génère tous les graphiques individuels et comparatifs.

Données & sorties :
  --data-dir DIR              Dossier dataset contenant les .npz extraits (défaut: data_bench_al)
  --trainval-npz PATH         Override explicite du .npz train+val
  --test-npz PATH             Override explicite du .npz test/pool principal
  --extra-eval-npz PATH       Override explicite d'un .npz de test gelé additionnel
  --no-extra-eval             Désactive la détection automatique du test gelé additionnel
  --out-root DIR              Dossier racine des résultats (défaut: runs/rf_detr/compare_dl_vs_tabpfn)
  --tabpfn-dir DIR            Dossier sortie/existant de TabPFN 3.5 (défaut: <out-root>/tabpfn_v3_5)
  --dl-dir DIR                Dossier sortie/existant de train_loss_predictor.py (défaut: <out-root>/dl_shift_proof)
  --compare-dir DIR           Dossier des plots comparatifs (défaut: <out-root>/comparison)

Contrôle d'exécution :
  --skip-tabpfn               Saute l'étape 1 (TabPFN 3.5) et réutilise --tabpfn-dir
  --skip-dl                   Saute l'étape 2 (K-fold DL) et réutilise --dl-dir
  --compare-only              Régénère uniquement les plots comparatifs (étape 3)
  --install-tabpfn            Installe tabpfn-client (ou tabpfn si --tabpfn-backend local) si absent
  --dry-run                   Affiche les commandes exactes sans exécuter
  --device DEV                Device GPU/CPU pour DL / local TabPFN (ex: cuda, 0, cpu ; défaut: auto)
  --seed N                    Graine aléatoire partagée (défaut: 42)
  --ma-window N               Fenêtre de moyenne glissante Moving Average (défaut: auto)

Étape 1 — TabPFN 3.5 (train_loss_predictor_tabpfn.py, lancé en premier) :
  --tabpfn-backend NAME       local (tabpfn GPU/CPU, défaut) | client (tabpfn-client) | auto
  --tabpfn-version VER        v3.5 (défaut) | v3.5-fast | v3 | v2.6 | v2.5 | v4
  --tabpfn-model-path PATH    Chemin/nom explicite de modèle (ex: v3.5_default)
  --tabpfn-token TOKEN        Token API PriorLabs (sinon lit la variable d'env TABPFN_TOKEN ou le cache)
  --interactive-login         Lance tabpfn_client.interactive_login() si aucun token n'est en cache
  --feature-set SET           ultra (défaut) | raw | raw_only | mono42
  --target-transform MODE     raw (défaut) | log1p | intra_split_z
  --pred-stat STAT            mean (défaut) | median
  --n-estimators N            Nombre de passes d'ensemble ('auto' ou entier ; défaut: auto)
  --fit-mode MODE             fit_preprocessors (défaut) | fit_with_cache | low_memory
  --predict-batch-size N      Taille de chunk pour predict() (défaut: auto)
  --tabpfn-oof-folds N        Folds OOF CV pour TabPFN (défaut: 5 ; 0 = Full-Fit seul)
  --add-split-feature         Ajoute l'indicateur is_unseen_split (0=train, 1=val/pool/test)
  --predict-sublosses         Prédit aussi box/cls/giou avec TabPFN

Étape 2 — K-Fold DL / ResidualMLP Shift-Proof (train_loss_predictor.py, lancé en second) :
  --dl-arch NAME              shift_proof_ens (défaut) | residual_mlp | ens_b_lse | legacy_bignet
  --dl-epochs N               Époques par fold (défaut: 160)
  --dl-batch N                Batch size (défaut: 64)
  --dl-lr LR                  Learning rate AdamW (défaut: 1.2e-3)
  --dl-folds N                Nombre de folds CV (défaut: 5)
  --dl-val-weight W           Poids ChampRank sur val (défaut: 0.85)
  --dl-fusion MODE            Fusion ensemble : lse | linear | power_rank (défaut: lse)
  --dl-fusion-beta B          Température LogSumExp (défaut: 1.5)
  -h, --help                  Affiche cette aide
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data-dir)            DATA_DIR="$2"; shift 2 ;;
    --trainval-npz)        TRAINVAL_NPZ="$2"; shift 2 ;;
    --test-npz)            TEST_NPZ="$2"; shift 2 ;;
    --extra-eval-npz)      EXTRA_EVAL_NPZ="$2"; shift 2 ;;
    --no-extra-eval)       EXTRA_EVAL_NPZ=""; shift ;;
    --out-root)            OUT_ROOT="$2"; shift 2 ;;
    --dl-dir)              DL_DIR="$2"; shift 2 ;;
    --tabpfn-dir)          TABPFN_DIR="$2"; shift 2 ;;
    --compare-dir)         COMPARE_DIR="$2"; shift 2 ;;
    --skip-tabpfn)         SKIP_TABPFN=1; shift ;;
    --skip-dl)             SKIP_DL=1; shift ;;
    --compare-only)        COMPARE_ONLY=1; shift ;;
    --install-tabpfn)      INSTALL_TABPFN=1; shift ;;
    --dry-run)             DRY_RUN=1; shift ;;
    --device)              DEVICE="$2"; shift 2 ;;
    --seed)                SEED="$2"; shift 2 ;;
    --ma-window)           MA_WINDOW="$2"; shift 2 ;;
    --tabpfn-backend)      TABPFN_BACKEND="$2"; shift 2 ;;
    --tabpfn-version)      TABPFN_VERSION="$2"; shift 2 ;;
    --tabpfn-model-path)   TABPFN_MODEL_PATH="$2"; shift 2 ;;
    --tabpfn-token)        TABPFN_TOKEN_ARG="$2"; shift 2 ;;
    --interactive-login)   TABPFN_INTERACTIVE_LOGIN=1; shift ;;
    --feature-set)         TABPFN_FEATURE_SET="$2"; shift 2 ;;
    --target-transform)    TABPFN_TARGET_TRANSFORM="$2"; shift 2 ;;
    --pred-stat)           TABPFN_PRED_STAT="$2"; shift 2 ;;
    --n-estimators)        TABPFN_N_ESTIMATORS="$2"; shift 2 ;;
    --fit-mode)            TABPFN_FIT_MODE="$2"; shift 2 ;;
    --predict-batch-size)  TABPFN_PREDICT_BATCH="$2"; shift 2 ;;
    --tabpfn-oof-folds)    TABPFN_OOF_FOLDS="$2"; shift 2 ;;
    --add-split-feature)   TABPFN_ADD_SPLIT_FEATURE=1; shift ;;
    --predict-sublosses)   TABPFN_PREDICT_SUBLOSSES=1; shift ;;
    --dl-arch)             DL_ARCH="$2"; shift 2 ;;
    --dl-epochs)           DL_EPOCHS="$2"; shift 2 ;;
    --dl-batch)            DL_BATCH="$2"; shift 2 ;;
    --dl-lr)               DL_LR="$2"; shift 2 ;;
    --dl-folds)            DL_FOLDS="$2"; shift 2 ;;
    --dl-val-weight)       DL_VAL_WEIGHT="$2"; shift 2 ;;
    --dl-fusion)           DL_FUSION="$2"; shift 2 ;;
    --dl-fusion-beta)      DL_FUSION_BETA="$2"; shift 2 ;;
    -h|--help)             usage; exit 0 ;;
    *) echo "[ERROR] Option inconnue : $1" >&2; usage; exit 1 ;;
  esac
done

# Auto-résolution des chemins de données .npz si non fournis explicitement
if [[ -z "${TRAINVAL_NPZ}" ]]; then
  if [[ -f "${DATA_DIR}/al_features_rf_detr_trainval.npz" ]]; then
    TRAINVAL_NPZ="${DATA_DIR}/al_features_rf_detr_trainval.npz"
  elif [[ -f "data/al_features_rf_detr_trainval.npz" ]]; then
    DATA_DIR="data"
    TRAINVAL_NPZ="data/al_features_rf_detr_trainval.npz"
  fi
fi

if [[ -z "${TEST_NPZ}" ]]; then
  if [[ -f "${DATA_DIR}/al_features_rf_detr_pool.npz" ]]; then
    TEST_NPZ="${DATA_DIR}/al_features_rf_detr_pool.npz"
  elif [[ -f "${DATA_DIR}/al_features_rf_detr_test_eval.npz" ]]; then
    TEST_NPZ="${DATA_DIR}/al_features_rf_detr_test_eval.npz"
  fi
fi

if [[ "${EXTRA_EVAL_NPZ}" == "__AUTO__" ]]; then
  if [[ "${TEST_NPZ}" == *"al_features_rf_detr_pool.npz" && -f "${DATA_DIR}/al_features_rf_detr_test_eval.npz" ]]; then
    EXTRA_EVAL_NPZ="${DATA_DIR}/al_features_rf_detr_test_eval.npz"
  else
    EXTRA_EVAL_NPZ=""
  fi
fi

# Dossiers de sortie
DL_DIR="${DL_DIR:-${OUT_ROOT}/dl_shift_proof}"
TABPFN_DIR="${TABPFN_DIR:-${OUT_ROOT}/tabpfn_${TABPFN_VERSION//./_}}"
COMPARE_DIR="${COMPARE_DIR:-${OUT_ROOT}/comparison}"

timestamp() {
  date -u +"%Y-%m-%d %H:%M:%S UTC"
}

run_cmd() {
  echo ""
  echo "[$(timestamp)] CMD:"
  printf '  %q' "$@"
  echo ""
  if (( DRY_RUN == 0 )); then
    "$@"
  fi
}

echo "========================================================================"
echo " Comparaison Loss Predictors RF-DETR : TabPFN ${TABPFN_VERSION} (${TABPFN_BACKEND}) -> K-Fold DL (${DL_ARCH})"
echo "========================================================================"
echo " Python       : ${PYTHON}"
echo " Train+Val NPZ: ${TRAINVAL_NPZ:-<none>}"
echo " Test/Pool NPZ: ${TEST_NPZ:-<none>}"
echo " Extra Eval   : ${EXTRA_EVAL_NPZ:-<none>}"
echo " [1] TabPFN   : ${TABPFN_DIR} (backend=${TABPFN_BACKEND}, version=${TABPFN_VERSION})"
echo " [2] DL K-Fold: ${DL_DIR} (arch=${DL_ARCH}, folds=${DL_FOLDS})"
echo " [3] Compare  : ${COMPARE_DIR}"
echo " Seed / Device: seed=${SEED} | device=${DEVICE:-auto}"
echo "========================================================================"

if (( COMPARE_ONLY == 0 )); then
  if [[ ! -f "${TRAINVAL_NPZ}" ]]; then
    echo "[ERROR] Fichier train+val introuvable : ${TRAINVAL_NPZ}" >&2
    exit 1
  fi
  if [[ -n "${TEST_NPZ}" && ! -f "${TEST_NPZ}" ]]; then
    echo "[ERROR] Fichier test/pool introuvable : ${TEST_NPZ}" >&2
    exit 1
  fi
fi

# Fallback propre si $HOME est en lecture seule (ex. sandbox) pour skrub/matplotlib
if [[ -z "${SKB_DATA_DIRECTORY:-}" && ! -w "${HOME}" ]]; then
  export SKB_DATA_DIRECTORY="/tmp/skrub_data"
fi
if [[ -z "${MPLCONFIGDIR:-}" && ! -w "${HOME}" ]]; then
  export MPLCONFIGDIR="/tmp/matplotlib"
fi

# Vérification / installation du backend TabPFN avant de démarrer
if (( COMPARE_ONLY == 0 && SKIP_TABPFN == 0 )); then
  if [[ "${TABPFN_BACKEND}" == "client" ]]; then
    CHECK_MOD="tabpfn_client"
    PIP_PKG="tabpfn-client"
  else
    CHECK_MOD="tabpfn"
    PIP_PKG="tabpfn"
  fi
  if ! "${PYTHON}" -c "import ${CHECK_MOD}" >/dev/null 2>&1; then
    if (( INSTALL_TABPFN == 1 )); then
      echo "[$(timestamp)] Installation de '${PIP_PKG}' dans ${PYTHON}..."
      if command -v uv >/dev/null 2>&1; then
        run_cmd uv pip install --python "${PYTHON}" "${PIP_PKG}"
      else
        run_cmd "${PYTHON}" -m pip install "${PIP_PKG}"
      fi
    else
      echo "[ERROR] Le package '${PIP_PKG}' n'est pas installé dans ${PYTHON}." >&2
      echo "        Relancez avec --install-tabpfn ou exécutez :" >&2
      echo "          uv pip install --python ${PYTHON} ${PIP_PKG}" >&2
      if (( DRY_RUN == 0 )); then
        exit 1
      fi
    fi
  fi
fi

# ---------------------------------------------------------------------------
# Étape 1/3 : TabPFN 3.5 via tabpfn-client (AVANT le K-fold DL / ResNet)
# ---------------------------------------------------------------------------
if (( COMPARE_ONLY == 0 && SKIP_TABPFN == 0 )); then
  echo ""
  echo "========================================================================"
  echo "[$(timestamp)] [1/3] Entraînement & Prédiction TabPFN ${TABPFN_VERSION} (${TABPFN_BACKEND})"
  echo "========================================================================"

  TAB_CMD=(
    "${PYTHON}" scripts/RF_DETR/active_learning/train_loss_predictor_tabpfn.py
    --trainval-npz "${TRAINVAL_NPZ}"
    --out-dir "${TABPFN_DIR}"
    --backend "${TABPFN_BACKEND}"
    --model-version "${TABPFN_VERSION}"
    --feature-set "${TABPFN_FEATURE_SET}"
    --target-transform "${TABPFN_TARGET_TRANSFORM}"
    --pred-stat "${TABPFN_PRED_STAT}"
    --n-estimators "${TABPFN_N_ESTIMATORS}"
    --fit-mode "${TABPFN_FIT_MODE}"
    --oof-folds "${TABPFN_OOF_FOLDS}"
    --seed "${SEED}"
    --no-metrics-csv
  )
  if [[ -n "${TEST_NPZ}" ]]; then
    TAB_CMD+=(--test-npz "${TEST_NPZ}")
  else
    TAB_CMD+=(--test-npz none)
  fi
  if [[ -n "${EXTRA_EVAL_NPZ}" ]]; then
    TAB_CMD+=(--extra-eval-npz "${EXTRA_EVAL_NPZ}")
  fi
  if [[ -n "${TABPFN_MODEL_PATH}" ]]; then
    TAB_CMD+=(--model-path "${TABPFN_MODEL_PATH}")
  fi
  if [[ -n "${TABPFN_TOKEN_ARG}" ]]; then
    TAB_CMD+=(--tabpfn-token "${TABPFN_TOKEN_ARG}")
  fi
  if (( TABPFN_INTERACTIVE_LOGIN == 1 )); then
    TAB_CMD+=(--interactive-login)
  fi
  if [[ -n "${TABPFN_PREDICT_BATCH}" ]]; then
    TAB_CMD+=(--predict-batch-size "${TABPFN_PREDICT_BATCH}")
  fi
  if [[ -n "${DEVICE}" ]]; then
    TAB_CMD+=(--device "${DEVICE}")
  fi
  if [[ -n "${MA_WINDOW}" ]]; then
    TAB_CMD+=(--ma-window "${MA_WINDOW}")
  fi
  if (( TABPFN_ADD_SPLIT_FEATURE == 1 )); then
    TAB_CMD+=(--add-split-feature)
  fi
  if (( TABPFN_PREDICT_SUBLOSSES == 1 )); then
    TAB_CMD+=(--predict-sublosses)
  fi

  run_cmd "${TAB_CMD[@]}"
else
  echo ""
  echo "[$(timestamp)] [1/3] TabPFN ${TABPFN_VERSION} sauté — utilisation de : ${TABPFN_DIR}"
fi

# ---------------------------------------------------------------------------
# Étape 2/3 : K-Fold DL / ResidualMLP Shift-Proof (train_loss_predictor.py)
# ---------------------------------------------------------------------------
if (( COMPARE_ONLY == 0 && SKIP_DL == 0 )); then
  echo ""
  echo "========================================================================"
  echo "[$(timestamp)] [2/3] Entraînement K-Fold DL/ResNet : train_loss_predictor.py (${DL_ARCH})"
  echo "========================================================================"

  DL_CMD=(
    "${PYTHON}" scripts/RF_DETR/active_learning/train_loss_predictor.py
    --trainval-npz "${TRAINVAL_NPZ}"
    --out-dir "${DL_DIR}"
    --arch "${DL_ARCH}"
    --epochs "${DL_EPOCHS}"
    --batch-size "${DL_BATCH}"
    --lr "${DL_LR}"
    --n-folds "${DL_FOLDS}"
    --val-weight "${DL_VAL_WEIGHT}"
    --fusion "${DL_FUSION}"
    --fusion-beta "${DL_FUSION_BETA}"
    --seed "${SEED}"
    --no-metrics-csv
  )
  if [[ -n "${TEST_NPZ}" ]]; then
    DL_CMD+=(--test-npz "${TEST_NPZ}")
  fi
  if [[ -n "${DEVICE}" ]]; then
    DL_CMD+=(--device "${DEVICE}")
  fi
  if [[ -n "${MA_WINDOW}" ]]; then
    DL_CMD+=(--ma-window "${MA_WINDOW}")
  fi

  run_cmd "${DL_CMD[@]}"
else
  echo ""
  echo "[$(timestamp)] [2/3] K-Fold DL sauté — utilisation de : ${DL_DIR}"
fi

# ---------------------------------------------------------------------------
# Étape 3/3 : Plots & métriques de comparaison directe (TabPFN 3.5 vs DL)
# ---------------------------------------------------------------------------
echo ""
echo "========================================================================"
echo "[$(timestamp)] [3/3] Génération des plots & tableaux comparatifs"
echo "========================================================================"
COMP_CMD=(
  "${PYTHON}" scripts/RF_DETR/active_learning/train_loss_predictor_tabpfn.py
  --compare-only
  --backend "${TABPFN_BACKEND}"
  --model-version "${TABPFN_VERSION}"
  --out-dir "${TABPFN_DIR}"
  --compare-dir "${DL_DIR}"
  --compare-out-dir "${COMPARE_DIR}"
)
if [[ -n "${MA_WINDOW}" ]]; then
  COMP_CMD+=(--ma-window "${MA_WINDOW}")
fi
run_cmd "${COMP_CMD[@]}"

echo ""
echo "========================================================================"
echo "[$(timestamp)] Terminé !"
echo "  1. Plots TabPFN ${TABPFN_VERSION} (${TABPFN_BACKEND}) : ${TABPFN_DIR}/"
echo "     - moving_average_sorted_trainval_fullfit.png"
echo "     - moving_average_sorted_oof.png"
echo "     - moving_average_sorted_yolo_val.png"
echo "     - moving_average_sorted_test.png"
echo "     - moving_average_sorted_all_data.png"
echo "     - tabpfn_fits_overview.png"
echo "     - all_data_predictions.csv / test_predictions.csv"
echo "  2. Plots DL K-Fold (${DL_ARCH}) : ${DL_DIR}/"
echo "     - moving_average_sorted_oof.png"
echo "     - moving_average_sorted_yolo_val.png"
echo "     - moving_average_sorted_test.png"
echo "     - spearman_per_epoch.png"
echo "  3. Plots de comparaison directe : ${COMPARE_DIR}/"
echo "     - comparison_moving_average_test.png"
echo "     - comparison_moving_average_trainval_fits.png"
echo "     - comparison_metrics_and_agreement.png"
echo "     - comparison_summary.csv / comparison_summary.json"
echo "========================================================================"
