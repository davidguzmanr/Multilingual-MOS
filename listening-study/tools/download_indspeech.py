"""Download INDspeech_NEWS_TTS (Sakti et al., ATR / A-STAR; CC BY-NC-SA 4.0, no public copies without the authors' permission) from
David's private Hugging Face mirror davidguzmanr/INDspeech_NEWS_TTS into data/INDspeech/. Only the `indspeech_news_tts_120_MOS_source`
config is fetched: train = the 1,972-sentence training list (lst/Orig_trainset_120min.lst, used to train EveryVoice), test = the
40-sentence MOS list (lst/Orig_testset_MOS.lst), the only sentences the ground truth may use. One female studio speaker, 16 kHz wav.
Needs the Hugging Face token in $HF_HOME/token (private repo).
    python listening-study/tools/download_indspeech.py
"""
import glob, os, time
from huggingface_hub import snapshot_download
ROOT = "/network/scratch/g/guzmand/Repositories/Multilingual-MOS/data/INDspeech"
CONFIG = "indspeech_news_tts_120_MOS_source"
t0 = time.time()
snapshot_download("davidguzmanr/INDspeech_NEWS_TTS", repo_type="dataset", local_dir=ROOT, allow_patterns=[f"{CONFIG}/*", "README.md"])
files = glob.glob(f"{ROOT}/{CONFIG}/*.parquet")
print(f"== INDspeech: {len(files)} parquet files, {sum(os.path.getsize(f) for f in files) / 1e6:.0f} MB in {time.time() - t0:.0f}s -> {ROOT}/{CONFIG}")
