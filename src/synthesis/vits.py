"""VITS: Meta MMS-TTS checkpoints (facebook/mms-tts-<iso3>, single speaker, 16 kHz, CC-BY-NC-4.0). Checkpoints whose tokenizer
is flagged is_uroman (Korean: a vocabulary of 25 Latin letters) were trained on romanised text, so the sentences go through uroman
first and the model input of every clip is written to model_input.csv next to metadata.csv; the other checkpoints read the text
as is. Japanese has no MMS model: its own VITS is vits_coqui.py. Env: Multilingual-MOS (+ uroman).
    python src/synthesis/vits.py --language Yoruba
    python src/synthesis/vits.py --language Korean --dry-run      # prints the romanisation the model will read
"""
import os, sys, torch
from importlib.metadata import version
sys.path.insert(0, os.path.dirname(__file__)); from common import *

MMS = {"Arabic": "ara", "French": "fra", "German": "deu", "Haitian Creole": "hat", "Hausa": "hau", "Hindi": "hin", "Indonesian": "ind",
       "Korean": "kor", "Spanish": "spa", "Swahili": "swh", "Turkish": "tur", "Vietnamese": "vie", "Yoruba": "yor"}   # no Japanese
SEED = 0

args = parse_args(__doc__.split("\n")[0], lambda p: p.add_argument("--model-id", help="HF id or path; default facebook/mms-tts-<iso3>"))
model_id = args.model_id or (f"facebook/mms-tts-{MMS[args.language]}" if args.language in MMS else sys.exit("no MMS model for this language; pass --model-id"))

from transformers import VitsModel, AutoTokenizer
device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(model_id); model = VitsModel.from_pretrained(model_id).to(device).eval()
if getattr(tok, "is_uroman", False):                             # trained on uroman romanisations: the script is not in the vocabulary
    import uroman
    romanizer, lcode = uroman.Uroman(), MMS.get(args.language)
    to_input, frontend_name = (lambda t: romanizer.romanize_string(t, lcode=lcode)), f"uroman {version('uroman')} romanisation (lcode {lcode})"
    print(f"NOTE: {model_id} expects romanised input: sentences go through {frontend_name}, model input saved in model_input.csv")
else: to_input, frontend_name = (lambda t: t), "none"
inputs = {}                                                      # text -> model input, for model_input.csv

def synth(text, voice):
    model_input = to_input(text); inputs[text] = model_input
    ids = tok(model_input, return_tensors="pt")
    n_unk = int((ids["input_ids"] == tok.unk_token_id).sum()) if tok.unk_token_id is not None else 0
    if n_unk: print(f"   WARNING: {n_unk} unknown character(s) in: {model_input[:60]}")
    torch.manual_seed(SEED)
    with torch.no_grad(): wav = model(**{k: v.to(device) for k, v in ids.items()}).waveform[0].cpu().numpy()
    return wav, model.config.sampling_rate

if args.dry_run and frontend_name != "none":
    for r in load_sentences(args.language, args.limit).itertuples(): print(f"{r.clip_id}  {r.text[:40]:40s} -> {to_input(r.text)}")
meta = run("VITS", model_id, args.language, synth, [dict(voice_id=model_id.split("/")[-1], gender="unknown")],
           dict(seed=SEED, noise_scale=model.config.noise_scale, speaking_rate=model.config.speaking_rate, text_frontend=frontend_name),
           limit=args.limit, overwrite=args.overwrite, dry_run=args.dry_run)
if frontend_name != "none": write_model_input(args.language, "VITS", meta, inputs)
