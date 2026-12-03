"""EveryVoice models (FastSpeech2 + HiFi-GAN, 22.05 kHz, single speaker): the OpenBible fine-tunes
multilingual-tts/EveryVoice-OpenBible-<Language> (CC-BY-SA-4.0) and our own davidguzmanr/EveryVoice-JSUT-Japanese (JSUT 1.1,
research / non-commercial), davidguzmanr/EveryVoice-KSS-Korean (KSS, CC-BY-NC-SA-4.0) and davidguzmanr/EveryVoice-INDspeech-Indonesian
(INDspeech_NEWS_TTS train, 1.9 h), one female speaker each. The checkpoints are model version 1.2 and need everyvoice 0.3.1-0.4.x
(0.5.0 rebuilds the symbol table wrongly and speaks gibberish). Follows the model-card snippets; all sentences go through one
synthesize_helper call, then the wavs are moved into the common layout. For our own models the text goes through the same front
end as the training transcripts (frontends.py: katakana via pyopenjtalk 0.4.1, conjoining jamo via NFD, Indonesian as written),
symbols the model was not trained on are dropped with a warning, and the model input of every clip is written to model_input.csv.
Env: Multilingual-MOS-everyvoice (everyvoice 0.4.1, torch 2.7.1, pyopenjtalk 0.4.1).
    python src/synthesis/everyvoice_tts.py --language Yoruba
    python src/synthesis/everyvoice_tts.py --language Japanese --dry-run      # prints the model input of every sentence
"""
import inspect, os, shutil, sys, tempfile, torch
from importlib.metadata import version
from pathlib import Path
from packaging.version import Version
sys.path.insert(0, os.path.dirname(__file__)); from common import *
from frontends import FRONTENDS, frontend, frontend_name, trained_punctuation

assert Version(version("everyvoice")) < Version("0.5"), "these checkpoints need everyvoice 0.3.1-0.4.x: 0.5.0 converts them wrongly"
REPO_IDS = {"Arabic": "multilingual-tts/EveryVoice-OpenBible-Arabic-Standard",            # others: ...-<Language>
            "Japanese": "davidguzmanr/EveryVoice-JSUT-Japanese", "Korean": "davidguzmanr/EveryVoice-KSS-Korean",
            "Indonesian": "davidguzmanr/EveryVoice-INDspeech-Indonesian"}
GENDER = {"Japanese": "female", "Korean": "female", "Indonesian": "female"}                # JSUT, KSS, INDspeech; the Open Bible narrators are not stated
args = parse_args(__doc__.split("\n")[0], lambda p: p.add_argument("--repo-id"))
repo_id = args.repo_id or REPO_IDS.get(args.language, f"multilingual-tts/EveryVoice-OpenBible-{args.language.replace(' ', '-')}")
to_input = frontend(args.language)

from huggingface_hub import snapshot_download
from everyvoice.config.type_definitions import DatasetTextRepresentation
from everyvoice.model.feature_prediction.FastSpeech2_lightning.fs2.type_definitions import SynthesizeOutputFormats
from everyvoice.model.feature_prediction.FastSpeech2_lightning.fs2.cli.synthesize import get_global_step, synthesize_helper
from everyvoice.model.feature_prediction.FastSpeech2_lightning.fs2.model import FastSpeech2
from everyvoice.model.vocoder.HiFiGAN_iSTFT_lightning.hfgl.utils import load_hifigan_from_checkpoint

local = Path(snapshot_download(repo_id)); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ckpt, voc_ckpt = local / "feature_prediction.ckpt", local / "vocoder.ckpt"
model = FastSpeech2.load_from_checkpoint(str(ckpt), map_location=device).to(device).eval()
vocoder_model, vocoder_config = load_hifigan_from_checkpoint(torch.load(str(voc_ckpt), map_location=device, weights_only=True), device)
speaker, language = next(iter(model.speaker2id)), next(iter(model.lang2id))
print(f"{repo_id}: speakers {list(model.speaker2id)} languages {list(model.lang2id)} -> using {speaker}/{language}")

sents = load_sentences(args.language, args.limit)
inputs = {}                                                      # text -> model input (the text itself without a front end)
if args.language in FRONTENDS:                                   # model-card snippet: keep only symbols seen in training
    symbols = model.config.text.symbols.model_dump()
    trained = {s for name, values in symbols.items() if name.endswith("_characters") for s in values} | trained_punctuation(args.language)
    for r in sents.itertuples():
        model_input, lost = to_input(r.text)
        unknown = "".join(sorted({ch for ch in model_input if ch not in trained and ch != " "}))
        if lost or unknown: print(f"   WARNING {r.clip_id}: " + (f"front end could not convert {''.join(lost)}; " if lost else "")
                                  + (f"not in the training symbols, dropped: {unknown}" if unknown else ""))
        inputs[r.text] = "".join(ch for ch in model_input if ch in trained or ch == " ")
        if args.dry_run: print(f"{r.clip_id}  {r.text[:40]:40s} -> {inputs[r.text]}")
else:
    inputs = {r.text: r.text for r in sents.itertuples()}

tmp = Path(tempfile.mkdtemp(prefix="everyvoice_", dir="/network/scratch/g/guzmand/tmp"))
if not args.dry_run:
    synthesize_helper(model=model, texts=None, style_reference=None, language=None, speaker=None, duration_control=1.0,
                      global_step=get_global_step(ckpt), output_type=[SynthesizeOutputFormats.wav],
                      text_representation=DatasetTextRepresentation.characters, accelerator=("gpu" if device.type == "cuda" else "cpu"),
                      devices="auto", device=device, batch_size=1, num_workers=1, filelist=None,
                      filelist_data=[dict(basename=r.clip_id, characters=inputs[r.text], language=language, speaker=speaker, duration_control=1.0, is_last_input_chunk=True)
                                     for r in sents.itertuples()],
                      output_dir=tmp, teacher_forcing_directory=None, vocoder_model=vocoder_model, vocoder_config=vocoder_config,
                      vocoder_global_step=get_global_step(voc_ckpt),
                      **({'simple_filenames': True} if 'simple_filenames' in inspect.signature(synthesize_helper).parameters else {}))
# the wav writer names files truncate_basename(slugify(model input))--speaker--language--...; map them back to clip ids
from everyvoice.utils import slugify
from everyvoice.model.feature_prediction.FastSpeech2_lightning.fs2.utils import truncate_basename
produced = {r.clip_id: next((q for q in (tmp / "wav").glob("*.wav") if q.name.startswith(truncate_basename(slugify(inputs[r.text])) + "--")), None)
            for r in sents.itertuples()} if not args.dry_run else {}
missing = [k for k, q in produced.items() if q is None]
if missing: sys.exit(f"EveryVoice produced no wav for {missing}; files: {[q.name for q in (tmp / 'wav').glob('*.wav')][:5]}")

def synth(text, voice):
    clip_id = sents.loc[sents.text == text, "clip_id"].iloc[0]
    wav, sr = sf.read(produced[clip_id], dtype="int16"); return wav, sr

meta = run("EveryVoice", repo_id, args.language, synth, [dict(voice_id=f"{speaker}", gender=GENDER.get(args.language, "unknown"))],
           dict(duration_control=1.0, vocoder="HiFi-GAN (repo vocoder.ckpt)", text_frontend=frontend_name(args.language)),
           limit=args.limit, overwrite=True, dry_run=args.dry_run)
if args.language in FRONTENDS and not args.dry_run: write_model_input(args.language, "EveryVoice", meta, inputs)
shutil.rmtree(tmp, ignore_errors=True)
