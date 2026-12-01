"""Download the IndicVoices-R parquet shards (ai4bharat/indicvoices_r, CC BY 4.0; gated: accept the terms once on the Hugging
Face page, the token in $HF_HOME/token is used) for the target languages into data/IndicVoices-R/<Language>/.
Hindi: 101 shards, 47 GB, 26,318 train + 376 test clips (48 kHz wav inside the parquet, 100 clips per row group).
    python listening-study/tools/download_indicvoices_r.py [Language ...]      # default: Hindi
"""
import glob, os, sys, time
from huggingface_hub import snapshot_download
ROOT = "/network/scratch/g/guzmand/Repositories/Multilingual-MOS/data/IndicVoices-R"
for lang in sys.argv[1:] or ["Hindi"]:
    t0 = time.time()
    snapshot_download("ai4bharat/indicvoices_r", repo_type="dataset", allow_patterns=[f"{lang}/*"], local_dir=ROOT, max_workers=8)
    files = glob.glob(f"{ROOT}/{lang}/*.parquet")
    print(f"== {lang}: {len(files)} shards, {sum(os.path.getsize(f) for f in files) / 1e9:.1f} GB in {time.time() - t0:.0f}s -> {ROOT}/{lang}")
