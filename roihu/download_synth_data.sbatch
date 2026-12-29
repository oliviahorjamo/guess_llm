#!/bin/bash
#SBATCH --job-name=download-guessllm
#SBATCH --account=project_2021610
#SBATCH --partition=small
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=/scratch/project_2021610/oliviahorjamo/logs/%x_%j.out
#
# Downloads one model's precomputed embeddings (Piskorz et al., Hugging Face dataset
# jpiskorz/GuessLLM: prompts, 100 samples, greedy answer, hidden states of all 33 layers)
# into the thesis data folder, in the layout the guess_llm repo expects:
#     $THESIS_DATA_DIR/guess_llm/multi_func_combined/embedded_data/<model>/
# Needs no GPU. The model folder is the first argument (default Llama-2-7b-hf); others on the
# dataset: Meta-Llama-3-8B, Llama-3.2-3B, Phi-3.5-mini-instruct, DeepSeek-R1-Distill-Llama-8B.
#     sbatch roihu/download_guessllm.sbatch                    # Llama-2-7b-hf
#     sbatch roihu/download_guessllm.sbatch Meta-Llama-3-8B
# If the job runs out of time, submit it again: files already downloaded are skipped.
# Afterwards, point the guess_llm repo at this folder once:
#     ln -s $THESIS_DATA_DIR/guess_llm <guess_llm repo>/data
set -eo pipefail

# source the data settings from the masters thesis folder so that data is stored in the same folder
source /projappl/project_2021610/oliviahorjamo/masters-thesis/roihu/settings.sh

MODEL=${1:-Llama-2-7b-hf}
DEST=$THESIS_DATA_DIR/guess_llm/multi_func_combined/embedded_data

module purge
module load "$PYTORCH_MODULE"
# settings.sh sets HF_HUB_OFFLINE=1 for experiments; this job must reach the Hub
export HF_HOME=$ROIHU_HF_HOME HF_HUB_OFFLINE=0 MODEL DEST
mkdir -p "$DEST"

echo "Job $SLURM_JOB_ID on $(hostname), started $(date)"
echo "Downloading $MODEL to $DEST/$MODEL"

python -u - <<'PY'
import os
from huggingface_hub import snapshot_download

model, dest = os.environ["MODEL"], os.environ["DEST"]
snapshot_download(
    repo_id="jpiskorz/GuessLLM",
    repo_type="dataset",
    allow_patterns=[f"{model}/*"],  # only this model's folder
    local_dir=dest,                 # files land in $DEST/<model>/
    max_workers=8,
)
PY

echo "Files:"
du -sh "$DEST/$MODEL"
ls -la "$DEST/$MODEL"

# Check that the folder opens the way guess_llm reads it (datasets.load_from_disk)
python -u - <<'PY' || echo "WARNING: load_from_disk failed; check the file list above"
import os
from datasets import load_from_disk

ds = load_from_disk(os.path.join(os.environ["DEST"], os.environ["MODEL"]))
print(ds)
print("rows with error == 1:", sum(ds["error"]))
PY

echo "Job finished $(date)"
