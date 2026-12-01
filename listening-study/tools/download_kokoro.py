"""Download the Kokoro Speech Dataset (Japanese; public domain: Aozora Bunko texts read for LibriVox by one volunteer, 14 novels,
44,788 clips of 3-15 s at 22.05 kHz, auto-aligned by kaiidams/Kokoro-Speech-Dataset) from the Mozilla Data Collective into
data/Kokoro/. Needs the `datacollective` SDK (env Multilingual-MOS-moss-tts), MDC_API_KEY exported, and the dataset terms
accepted once in the MDC web UI (https://mozilladatacollective.com/datasets/cmmknsho4014wmf087kvq5rc6).
    module load miniconda/3 && conda activate Multilingual-MOS-moss-tts
    export MDC_API_KEY=...
    python listening-study/tools/download_kokoro.py
"""
import os, sys, time
from datacollective import download_dataset
ROOT = "/network/scratch/g/guzmand/Repositories/Multilingual-MOS/data/Kokoro"
DATASET_ID = "cmmknsho4014wmf087kvq5rc6"                        # Kokoro Speech Dataset (X Large) on the Mozilla Data Collective
if not os.environ.get("MDC_API_KEY"): sys.exit("MDC_API_KEY is not set")
os.makedirs(ROOT, exist_ok=True); t0 = time.time()
path = download_dataset(DATASET_ID, download_directory=ROOT, extract=True, show_progress=False)
print(f"== Kokoro: done in {time.time() - t0:.0f}s -> {path}")
