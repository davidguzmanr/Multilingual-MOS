#!/bin/bash
#SBATCH --job-name=tts_Japanese
#SBATCH --partition=unkillable
#SBATCH --gpus=l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=jobs/logs/tts_Japanese-%j.out
#SBATCH --mail-type=END,FAIL
# Synthesise every TTS system assigned to Japanese for the ground-truth sentences in audios/Japanese/ground-truth/metadata.csv,
# then rebuild the listening page. 9 systems: GT + Gemini, ElevenLabs, OmniVoice, VITS, EveryVoice, VoxCPM2, Fish S2-Pro, Higgs TTS 3.
# MMS has no Japanese model, so VITS and EveryVoice are our own JSUT models (davidguzmanr/VITS-JSUT-Japanese, Coqui TTS, env CoquiTTS;
# davidguzmanr/EveryVoice-JSUT-Japanese, env Multilingual-MOS-everyvoice). Both read katakana: the sentences go through
# src/synthesis/kana.py (pyopenjtalk 0.4.1), and the model input of each clip is kept in model_input.csv next to metadata.csv.
# Each system script keeps clips that already exist with the same model, voice and text, so the job can be resubmitted to
# fill gaps; pass EXTRA="--overwrite" to regenerate everything:  EXTRA="--overwrite" sbatch jobs/synthesize_Japanese.sh
# Gemini (gemini-3.8-flash-tts): Tier 1 allows 100 requests per model per day (resets midnight Pacific); the script stops cleanly at
# the quota. The 34 Japanese Gemini clips were made on 2026-12-02, so that step only checks them (no requests) unless --overwrite is passed.
set -uo pipefail
LANGUAGE="Japanese"
EXTRA="${EXTRA:-}"                                     # extra arguments passed to every system script
export FISH_PORT="${FISH_PORT:-8083}" HIGGS_PORT="${HIGGS_PORT:-8002}"   # own ports, so jobs of other languages on the same node do not collide
REPO=/network/scratch/g/guzmand/Repositories/Multilingual-MOS
cd "$REPO"
module load miniconda/3 cuda/13.1.0                     # cuda: nvcc for the Higgs / sglang-omni kernels
source ~/.bashrc
for k in GEMINI_API_KEY ELEVENLABS_API_KEY; do eval "$(grep -m1 "^\s*export $k=" ~/.bashrc)"; export $k; done   # ~/.bashrc does not export them to batch shells
echo "start $(date) on $(hostname), GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"

run_system() {                                          # run_system <conda env> <script in src/synthesis, without .py>
    local env=$1 script=$2
    echo; echo "################ $LANGUAGE / $script  ($(date +%H:%M))"
    conda activate "$env"
    python "src/synthesis/$script.py" --language "$LANGUAGE" $EXTRA 2>&1 | grep -v "Warning\|warn\|deprecated\|it/s\]\|Licensed under" | tail -8 \
        || echo "!!!! $script failed"
}

conda activate Multilingual-MOS
[ -f "audios/$LANGUAGE/reference-voices/metadata.csv" ] || python src/synthesis/references.py --language "$LANGUAGE"   # cloning references

run_system Multilingual-MOS             gemini_tts
run_system Multilingual-MOS             elevenlabs_tts
run_system Multilingual-MOS             omnivoice_tts
run_system CoquiTTS                     vits_coqui      # own VITS (JSUT), not vits.py (MMS)
run_system Multilingual-MOS-everyvoice  everyvoice_tts  # own EveryVoice (JSUT)
run_system Multilingual-MOS             voxcpm2
run_system Multilingual-MOS-fish-speech fish_s2pro
run_system Multilingual-MOS-higgs       higgs_tts3

echo; echo "################ summary"
for d in "audios/$LANGUAGE"/*/; do [ -f "$d/metadata.csv" ] && printf "%-22s %s clips\n" "$(basename "$d")" "$(($(wc -l < "$d/metadata.csv") - 1))"; done
conda activate Multilingual-MOS
python src/synthesis/make_listening_page.py --language "$LANGUAGE"
echo "end $(date)"
