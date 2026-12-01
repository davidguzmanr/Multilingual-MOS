"""Synthesise the listening-test sentences with a VITS checkpoint trained by vits/train_Japanese.sh (Coqui TTS), into
audios/<Language>/<System>/ with the same layout and metadata as every other system: the loop, voice assignment and
keep-unchanged-clips logic are those of src/synthesis/common.py. Inference follows open-bible-models
utils/inference-test-VITS.py (Coqui Synthesizer, sentence splitting on, the same spline patch). Japanese text goes through
vits/kana.py first, exactly as the training transcripts did; the model input of every clip is written to model_input.csv
next to metadata.csv. A fixed seed per clip makes the stochastic duration predictor reproducible.
Env: CoquiTTS (the TTS version that trained the model).
    python vits/synthesize.py --language Japanese --checkpoint checkpoints/VITS-Japanese/<run>/checkpoint_250000.pth
    python vits/synthesize.py --language Japanese --checkpoint ... --system VITS-test --limit 3     # quick listen
"""
import importlib.util, os, sys
import numpy as np, pandas as pd, torch

REPO = "/network/scratch/g/guzmand/Repositories/Multilingual-MOS"
_spec = importlib.util.spec_from_file_location("synthesis_common", f"{REPO}/src/synthesis/common.py")
common = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(common)
SEED = 0
GENDER = {"Japanese": "female"}                     # JSUT: one female speaker


def frontend(language):
    """Text -> model input, the same transform as the training transcripts. Only Japanese has one (kana)."""
    if language != "Japanese": return lambda t: (t, [])
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from kana import convert
    return convert


def add_args(p):
    p.add_argument("--checkpoint", required=True, help="checkpoint_<step>.pth; config.json and speakers.pth are read from its folder")
    p.add_argument("--system", default="VITS", help="output folder under audios/<Language>/ (default VITS)")
    p.add_argument("--speaker", help="speaker name in speakers.pth (default: the only / first one)")


args = common.parse_args(__doc__.split("\n")[0], add_args)
ckpt = os.path.abspath(args.checkpoint); run_dir = os.path.dirname(ckpt)
to_input = frontend(args.language); inputs = {}
state = {}


def load():
    """Coqui Synthesizer, loaded on the first clip (so --dry-run needs no GPU)."""
    if state: return state
    import TTS.tts.layers.vits.transforms as tr                      # same guard as train_vits.py / inference-test-VITS.py:
    _rqs = tr.rational_quadratic_spline                              # an all-outside-interval batch gives an empty tensor

    def _patched_rqs(inputs, *a, **k):                               # called with inputs= as a keyword: keep the parameter name
        return (inputs, torch.zeros_like(inputs)) if inputs.numel() == 0 else _rqs(inputs, *a, **k)
    tr.rational_quadratic_spline = _patched_rqs
    from TTS.tts.utils.speakers import SpeakerManager
    from TTS.utils.synthesizer import Synthesizer
    spk = f"{run_dir}/speakers.pth"
    s = Synthesizer(tts_checkpoint=ckpt, tts_config_path=f"{run_dir}/config.json", tts_speakers_file=spk, use_cuda=torch.cuda.is_available())
    if s.tts_model.speaker_manager is None: s.tts_model.speaker_manager = SpeakerManager(speaker_id_file_path=spk)   # Synthesizer does not
    names = sorted(s.tts_model.speaker_manager.speaker_names)                                                       # load it on its own
    state.update(synth=s, speaker=args.speaker or names[0])
    if state["speaker"] not in names: sys.exit(f"speaker {state['speaker']} not in {names}")
    return state


def synth(text, voice):
    st = load(); model_input, lost = to_input(text)
    if lost: print(f"   WARNING: dropped unreadable characters {''.join(lost)} in: {text[:50]}")
    inputs[text] = model_input
    torch.manual_seed(SEED)
    wav = st["synth"].tts(text=model_input, speaker_name=st["speaker"], split_sentences=True)
    return np.asarray(wav, dtype=np.float32), st["synth"].output_sample_rate


model_id = os.path.relpath(ckpt, REPO)                                # run folder + step: a new checkpoint regenerates every clip
params = dict(toolkit="Coqui TTS VITS (open-bible-models recipe)", training_data="JSUT 1.1" if args.language == "Japanese" else "",
              text_frontend="pyopenjtalk 0.4.1 g2p kana (vits/kana.py)" if args.language == "Japanese" else "none",
              seed=SEED, split_sentences=True)
meta = common.run(args.system, model_id, args.language, synth, [dict(voice_id="SPEAKER_00_" + args.language, gender=GENDER.get(args.language, "unknown"))],
                  params, limit=args.limit, overwrite=args.overwrite, dry_run=args.dry_run)
if meta is not None and inputs:                                       # model input of the clips made in this run (kept clips keep their row)
    path = f"{common.REPO}/audios/{args.language}/{args.system}/model_input.csv"
    old = pd.read_csv(path, dtype=str) if os.path.exists(path) else pd.DataFrame(columns=["clip_id", "text", "model_input"])
    new = meta[meta.text.isin(inputs)][["clip_id", "text"]].assign(model_input=lambda d: d.text.map(inputs))
    pd.concat([old[~old.clip_id.isin(new.clip_id)], new]).sort_values("clip_id").to_csv(path, index=False)
