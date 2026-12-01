"""Download the TAPS dataset (Throat and Acoustic Paired Speech, POSTECH; yskim3271/Throat_and_Acoustic_Pairing_Speech_Dataset,
CC BY 4.0) into data/TAPS/: 16 parquet shards (train 4,000 / dev 1,000 / test 1,000 utterances, 60 Korean speakers, 7 GB) with
both the throat-microphone and the acoustic-microphone channel. Only the acoustic channel (16 kHz, 24-bit) is used as ground
truth. Not gated.
    python listening-study/tools/download_taps.py
"""
import glob, os, time
from huggingface_hub import snapshot_download
ROOT = "/network/scratch/g/guzmand/Repositories/Multilingual-MOS/data/TAPS"
t0 = time.time()
snapshot_download("yskim3271/Throat_and_Acoustic_Pairing_Speech_Dataset", repo_type="dataset", local_dir=ROOT, allow_patterns=["data/*.parquet", "README.md"], max_workers=8)
files = glob.glob(f"{ROOT}/data/*.parquet")
print(f"== TAPS: {len(files)} shards, {sum(os.path.getsize(f) for f in files) / 1e9:.1f} GB in {time.time() - t0:.0f}s -> {ROOT}")
