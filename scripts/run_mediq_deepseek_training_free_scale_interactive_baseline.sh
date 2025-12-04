#!/bin/bash
# Run the MediQ interactive benchmark with DeepSeek for every LLM call.
#SBATCH --job-name=run_mediq_training_free_scale_int_baseline       # Job name
#SBATCH --output=./outputs/run_mediq_training_free_scale_int_baseline.txt           # Standard output file
#SBATCH --error=./errors/run_mediq_training_free_scale_int_baseline.txt             # Standard error file
#SBATCH --gres=gpu:2
#SBATCH --partition=gpu    # Partition or queue name
#SBATCH --nodes=1                     # Number of nodes
#SBATCH --ntasks-per-node=1           # Number of tasks per node
#SBATCH --cpus-per-task=2             # Number of CPU cores per task
#SBATCH --time=36:00:00                # Maximum runtime (D-HH:MM:SS)
#SBATCH --mail-type=END               # Send email at job completion
#SBATCH --mail-user=sahil.yerawar@gmail_com    # Email address for notifications
#SBATCH --account=pi_hongyu_umass_edu
#SBATCH --mem-per-cpu=50G
#SBATCH --constraint=vram23

#Load necessary modules (if needed)
#module load module_name
module load cuda/12.6
export HF_HOME=/project/pi_hongyu_umass_edu/zonghai/clinical-llm-alignment/2_learning_from_w2s_training/syerawar_umass_edu/cache

set -euo pipefail

# SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_DIR="/project/pi_hongyu_umass_edu/zonghai/clinical-llm-alignment/2_learning_from_w2s_training/syerawar_umass_edu/rare_mediq/rare_mediq/rare_mediq_repo/mediQ"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
MEDIQ_SRC="$REPO_ROOT/mediQ/src"
DATA_DIR="${REPO_ROOT}/mediQ/data"
CONDA_ENV="ml_env"

# if command -v conda >/dev/null 2>&1; then
#     eval "$(conda shell.bash hook)"
#     echo "[INFO] Activating conda environment: ${CONDA_ENV}"
#     conda activate "${CONDA_ENV}"
# else
#     echo "[WARNING] Conda not found on PATH; proceeding without activating ${CONDA_ENV}" >&2
# fi

if [[ ! -d "$DATA_DIR" ]]; then
    echo "[ERROR] Expected data directory at ${DATA_DIR}. Update DATA_DIR in this script if your data lives elsewhere." >&2
    exit 1
fi

if [[ -z "${DEEPSEEK_API_KEY:-}" ]]; then
    echo "[INFO] DEEPSEEK_API_KEY is not set. The helper will try to load a key from mediQ/src/keys.py (api_account=deepseek)." >&2
fi

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
MODEL_NAME="${DEEPSEEK_MODEL_NAME:-deepseek-chat}"
OUTPUT_DIR="${REPO_ROOT}/outputs"
LOG_DIR="${REPO_ROOT}/logs"
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"

OUTPUT_FILE="${OUTPUT_DIR}/mediq_deepseek_${TIMESTAMP}.jsonl"
LOG_FILE="${LOG_DIR}/mediq_deepseek_${TIMESTAMP}.log"
HISTORY_LOG="${LOG_DIR}/mediq_deepseek_history_${TIMESTAMP}.log"
DETAIL_LOG="${LOG_DIR}/mediq_deepseek_detail_${TIMESTAMP}.log"
MESSAGE_LOG="${LOG_DIR}/mediq_deepseek_messages_${TIMESTAMP}.log"

python3 "$MEDIQ_SRC/mediQ_benchmark.py" \
    --expert_module expert \
    --expert_class ScaleExpert \
    --expert_model "$MODEL_NAME" \
    --expert_model_question_generator "$MODEL_NAME" \
    --experience_file "/project/pi_hongyu_umass_edu/zonghai/clinical-llm-alignment/2_learning_from_w2s_training/syerawar_umass_edu/rare_mediq/youtu-agent/data/medqa/train/MedQA_agent/step_30/experiences.json" \
    --patient_module patient \
    --patient_class InstructPatient \
    --patient_model "$MODEL_NAME" \
    --data_dir "$DATA_DIR" \
    --dev_filename all_dev_good.jsonl \
    --output_filename "$OUTPUT_FILE" \
    --log_filename "$LOG_FILE" \
    --history_log_filename "$HISTORY_LOG" \
    --detail_log_filename "$DETAIL_LOG" \
    --message_log_filename "$MESSAGE_LOG" \
    --max_questions 10 \
    --temperature 0.6 \
    --max_tokens 1500 \
    --top_p 0.9 \
    --self_consistency 3 \
    --abstain_threshold 3 \
    --use_api deepseek \
    --api_account deepseek \
    --api_base_url "https://api.deepseek.com"

echo "Run completed. Results saved to ${OUTPUT_FILE}"
