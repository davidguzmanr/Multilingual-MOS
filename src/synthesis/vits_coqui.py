"""VITS trained by us with Coqui TTS, for languages without an MMS checkpoint: Japanese = davidguzmanr/VITS-JSUT-Japanese
(JSUT 1.1, one female speaker, 22.05 kHz, research / non-commercial). Follows the model card: the text goes through the same
katakana front end as the training transcripts (kana.py, pyopenjtalk 0.4.1), Coqui Synthesizer with sentence splitting, seed 0
before every clip (the duration predictor samples noise). The model input of every clip is written to model_input.csv next to
metadata.csv. Writes the "VITS" system, like vits.py does for the MMS checkpoints. Env: CoquiTTS (TTS 0.22.0, the version that
trained the model, + pyopenjtalk 0.4.1).
    python src/synthesis/vits_coqui.py --language Japanese
    python src/synthesis/vits_coqui.py --language Japanese --dry-run      # prints the kana the model will read, no GPU needed
"""
import os, sys, torch
import numpy as np
sys.path.insert(0, os.path.dirname(__file__)); from common import *
from frontends import frontend, frontend_name

REPOS = {"Japanese": "davidguzmanr/VITS-JSUT-Japanese"}
GENDER = {"Japanese": "female"}                                  # JSUT: one female speaker
SEED = 0

args = parse_args(__doc__.split("\n")[0], lambda p: (p.add_argument("--repo-id", help="HF repo with model_last.pth and config.json; default per language"),
                                                     p.add_argument("--system", default="VITS", help="output folder under audios/<Language>/")))
repo_id = args.repo_id or REPOS.get(args.language) or sys.exit("no own VITS checkpoint for this language: pass --repo-id (MMS languages use vits.py)")
to_input = frontend(args.language); inputs = {}
sents = load_sentences(args.language, args.limit)
voice = dict(voice_id=repo_id.split("/")[-1], gender=GENDER.get(args.language, "unknown"))

if args.dry_run:                                                 # the front end on every sentence, without loading the model
    for r in sents.itertuples():
        kana, lost = to_input(r.text)
        print(f"{r.clip_id}  {r.text[:40]:40s} -> {kana}" + (f"   !! unreadable, dropped: {''.join(lost)}" if lost else ""))
    print(f"\n{len(sents)} sentences, voice {voice}, model {repo_id}"); sys.exit()

from huggingface_hub import hf_hub_download
from TTS.utils.synthesizer import Synthesizer
synthesizer = Synthesizer(tts_checkpoint=hf_hub_download(repo_id, "model_last.pth"), tts_config_path=hf_hub_download(repo_id, "config.json"),
                          use_cuda=torch.cuda.is_available())
cfg = synthesizer.tts_config


def synth(text, voice):
    model_input, lost = to_input(text)
    if lost: print(f"   WARNING: pyopenjtalk could not read {''.join(lost)}, dropped from: {text[:50]}")
    inputs[text] = model_input
    torch.manual_seed(SEED)
    wav = synthesizer.tts(text=model_input, split_sentences=True)
    return np.asarray(wav, dtype=np.float32), synthesizer.output_sample_rate


ma = getattr(cfg, "model_args", cfg)                            # VitsConfig keeps the inference settings in model_args (VitsArgs)
params = dict(toolkit="Coqui TTS 0.22.0 VITS", seed=SEED, split_sentences=True,
              **{k: getattr(ma, k, None) for k in ("inference_noise_scale", "inference_noise_scale_dp", "length_scale")},
              text_frontend=frontend_name(args.language))
meta = run(args.system, repo_id, args.language, synth, [voice], params, limit=args.limit, overwrite=args.overwrite)
write_model_input(args.language, args.system, meta, inputs)
