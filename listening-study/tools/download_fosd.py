"""Download the FPT Open Speech Dataset (FOSD, Vietnamese) into data/FOSD/: the Hugging Face mirror doof-ferb/fpt_fosd (two parquet
shards, 0.8 GB, 25,917 clips; audio.path keeps the original file names FPTOpenSpeechData_Set00X_V0.1_NNNNNN.mp3, which identify the
two sub-corpora: Set001 everyday/conversational lines, Set002 news and prose) and the transcript file of the Mendeley record of
origin (DOI 10.17632/k9sxg2twv4.4, CC BY 4.0 + FPT Public License) with the start/end times. Licence notice: Copyright 2018 FPT
Corporation, FPT Public License (use, copy, modify, publish, distribute and redistribute, even commercially; keep this notice and
state modifications).
    python listening-study/tools/download_fosd.py
"""
import os, time, urllib.request
from huggingface_hub import snapshot_download
ROOT = "/network/scratch/g/guzmand/Repositories/Multilingual-MOS/data/FOSD"
TRANSCRIPT = "https://data.mendeley.com/public-files/datasets/k9sxg2twv4/files/de1c789f-69bc-4238-a495-ec8c2dd0dc94/file_downloaded"
os.makedirs(ROOT, exist_ok=True); t0 = time.time()
snapshot_download("doof-ferb/fpt_fosd", repo_type="dataset", local_dir=f"{ROOT}/hf_mirror", allow_patterns=["data/*", "README.md"])
if not os.path.exists(f"{ROOT}/transcriptAll.txt"):                            # file|transcript|start-end, 25,921 lines
    try:                                                                       # Mendeley answers 403 to clients without a browser User-Agent
        with urllib.request.urlopen(urllib.request.Request(TRANSCRIPT, headers={"User-Agent": "Mozilla/5.0"}), timeout=120) as r:
            open(f"{ROOT}/transcriptAll.txt", "wb").write(r.read())
    except Exception as e: print(f"   transcriptAll.txt not fetched ({e}); the mirror carries the same transcripts without timings")
print(f"== FOSD: {os.listdir(f'{ROOT}/hf_mirror/data')} + transcriptAll.txt in {time.time() - t0:.0f}s -> {ROOT}")
