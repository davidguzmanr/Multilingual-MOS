"""Upload the Japanese VITS checkpoint (JSUT) to the Hugging Face Hub with its model card, adapted from open-bible-models
utils/upload_vits.py. Not that script, because its card names the Open Bible data and CC BY-SA and leaves out the kana front
end, without which the model cannot be used. Uploads, in one commit:
    model_last.pth   the checkpoint as written by the trainer (weights + optimizer state)
    config.json      the run's config, made valid JSON (Infinity -> null) and without the unused speakers_file paths
    code/            kana.py, prepare_jsut.py, preprocess_open_bible_audio.py, train_vits.py, train_Japanese.sh
    README.md        the model card below, with the data statistics read from data/JSUT-VITS/transcripts.csv
speakers.pth is not uploaded: the run has one speaker and no speaker embedding (use_speaker_embedding false), so inference
never reads it. The card states the training settings in words; check_config() stops the upload if config.json disagrees.
Env: CoquiTTS (any env with huggingface_hub and pandas), logged in to the Hub with write access to --repo_id.
    python vits/upload_hf.py --checkpoint checkpoints/VITS-Japanese/<run>/checkpoint_250000.pth --dry_run   # card -> --out
    python vits/upload_hf.py --checkpoint checkpoints/VITS-Japanese/<run>/checkpoint_250000.pth
"""
import argparse, json, math, os, re, subprocess, sys
import pandas as pd

REPO = "/network/scratch/g/guzmand/Repositories/Multilingual-MOS"
CODE = ["kana.py", "prepare_jsut.py", "preprocess_open_bible_audio.py", "train_vits.py", "train_Japanese.sh"]
GITHUB = "https://github.com/davidguzmanr/Multilingual-MOS"

# what the card says about training, as (config key path, value); the upload stops if the run's config.json differs
CARD_SETTINGS = [
    ("model", "vits"), ("use_phonemes", False), ("text_cleaner", "basic_cleaners"), ("add_blank", True),
    ("use_speaker_embedding", False), ("model_args.use_speaker_embedding", False), ("model_args.use_sdp", True),
    ("audio.sample_rate", 22050), ("audio.fft_size", 1024), ("audio.win_length", 1024), ("audio.hop_length", 256),
    ("audio.num_mels", 80), ("batch_size", 32), ("precision", "fp16"), ("mixed_precision", True), ("optimizer", "AdamW"),
    ("optimizer_params.betas", [0.8, 0.99]), ("optimizer_params.eps", 1e-9), ("optimizer_params.weight_decay", 0.01),
    ("lr_gen", 2e-4), ("lr_disc", 2e-4), ("lr_scheduler_gen_params.gamma", 0.999875), ("grad_clip", [1.0, 1.0]),
    ("mel_loss_alpha", 45.0), ("run_eval", False), ("characters.punctuations", "!\"'(),-.:;? "),
    ("model_args.inference_noise_scale", 0.667), ("model_args.inference_noise_scale_dp", 1.0), ("model_args.length_scale", 1),
]

CARD = r"""---
language:
  - ja
license: other
license_name: jsut-non-commercial
license_link: https://sites.google.com/site/shinnosuketakamichi/publication/jsut
library_name: coqui-tts
pipeline_tag: text-to-speech
tags:
  - text-to-speech
  - tts
  - vits
  - jsut
  - japanese
inference: false
---

# VITS JSUT (Japanese)

A single-speaker Japanese text-to-speech model: [VITS](https://arxiv.org/abs/2106.06103) trained from scratch for
{{steps}} steps on the [JSUT 1.1](https://sites.google.com/site/shinnosuketakamichi/publication/jsut) corpus (one native
female speaker, {{h_kept}} hours of read speech) with [Coqui TTS](https://github.com/coqui-ai/TTS). Output: 22,050 Hz mono.

> **The model reads katakana, not ordinary Japanese text.** Its training transcripts were converted to their katakana
> pronunciation with [pyopenjtalk](https://github.com/r9y9/pyopenjtalk), and the input text must go through the same
> conversion (`to_kana` below). Kanji and hiragana are not in the model's vocabulary: Coqui TTS drops them with a
> warning, and the output is wrong or empty.

## Files

| File | Contents |
|---|---|
| `model_last.pth` | Coqui TTS checkpoint at step {{steps}}: weights and optimizer state (training can be resumed from it) |
| `config.json` | Coqui TTS `VitsConfig` of the run |
| `code/kana.py` | text front end: Japanese text -> katakana, used for the training transcripts and for inference |
| `code/prepare_jsut.py` | JSUT -> training list (kana conversion, filtering) |
| `code/preprocess_open_bible_audio.py` | resampling of the training audio to 22,050 Hz mono |
| `code/train_vits.py`, `code/train_Japanese.sh` | training script and the Slurm job that ran it |

## How to use

### Install

```bash
pip install torch torchaudio "coqui-tts[codec]" "pyopenjtalk==0.4.1" huggingface_hub six
```

{{tested}} `coqui-tts` is the maintained fork of Coqui TTS. Since version 0.27.4 it no
longer installs PyTorch, and PyTorch 2.9+ needs `torchcodec` (the `codec` extra). `six` is listed because coqui-tts
0.28.0 imports it without declaring it. For a specific CUDA or CPU build of
PyTorch, install it first with the [official instructions](https://pytorch.org/get-started/locally/). The model was
trained with the original `TTS==0.22.0`, which runs the same code. `pyopenjtalk` builds from source, so it needs CMake
and a C++ compiler, and its first call downloads the Open JTalk dictionary. Use pyopenjtalk 0.4.1, the version the
training transcripts were converted with: forks such as `pyopenjtalk-plus` use other dictionaries and read some words
differently.

### Synthesize

```python
import re
import unicodedata

import pyopenjtalk
import torch
from huggingface_hub import hf_hub_download
from TTS.utils.synthesizer import Synthesizer

# Text front end, the same as code/kana.py, which converted the training transcripts
PUNCT = {"、": ",", "，": ",", "。": ".", "．": ".", "？": "?", "！": "!", "…": ",", "―": ",", "—": ","}
KEEP = re.compile(r"[ァ-ヺー,.?!]")


def to_kana(text):  # Japanese text -> katakana as pronounced, with 、。？！ written as , . ? !
    raw = "".join(PUNCT.get(ch, ch) for ch in pyopenjtalk.g2p(text, kana=True))
    unread = [ch for ch in raw if not KEEP.match(ch) and unicodedata.category(ch)[0] in "LN"]
    if unread:
        print(f"pyopenjtalk could not read {''.join(unread)}: skipped")
    return "".join(ch for ch in raw if KEEP.match(ch))


repo_id = "{{repo_id}}"
synthesizer = Synthesizer(
    tts_checkpoint=hf_hub_download(repo_id, "model_last.pth"),
    tts_config_path=hf_hub_download(repo_id, "config.json"),
    use_cuda=torch.cuda.is_available(),
)

text = "{{example_text}}"
kana = to_kana(text)  # {{example_kana}}
torch.manual_seed(0)  # the duration predictor samples noise: fix the seed for repeatable output
wav = synthesizer.tts(text=kana, split_sentences=True)
synthesizer.save_wav(wav, "output.wav")  # 22,050 Hz mono
```

Speed: `synthesizer.tts_model.length_scale = 1.2` makes speech slower (durations x 1.2), values below 1 faster. Different
seeds give different rhythm and pauses. Inference uses `inference_noise_scale` 0.667 and `inference_noise_scale_dp` 1.0
from `config.json`.

### The text front end

`to_kana` writes the text as it is pronounced, not as it is spelled:

| Input | Model input |
|---|---|
{{examples}}

- Particles は and へ become ワ and エ, long vowels become ー, and numbers, dates and Latin letters are read out.
- `、` `。` `？` `！` become `,` `.` `?` `!` (`…` and dashes become `,`). Japanese has no spaces, so these marks are the
  only phrase boundaries the model sees: keep them in the input.
- Everything else is dropped: brackets, quotes, spaces, symbols, and any character pyopenjtalk cannot read (a rare kanji
  missing from its dictionary; `to_kana` prints it).
- The readings come from the Open JTalk dictionary. Names, rare words and words with several readings can be misread.
  Check the katakana, and fix a reading by writing that part in katakana yourself: katakana passes through unchanged.
- The model's vocabulary is {{vocab_size}} katakana symbols plus the punctuation `{{punct}}` (only `, . ? !` occur in
  training): `{{vocab}}`. Katakana carries no pitch accent; the model infers it from context and can get it wrong.

## Training data

[JSUT 1.1](https://sites.google.com/site/shinnosuketakamichi/publication/jsut) (Sonobe, Takamichi and Saruwatari, 2017):
{{n_total}} utterances ({{h_total}} h) of one native Japanese female speaker reading Japanese sentences, recorded in an
anechoic room at 48 kHz, in nine subsets (basic5000, utparaphrase512, onomatopee300, countersuffix26, loanword128,
voiceactress100, travel1000, precedent130, repeat500). All nine were used. `code/prepare_jsut.py` converts every
transcript with `code/kana.py` and keeps {{n_kept}} utterances ({{h_kept}} h): it drops {{n_long}} longer than 15 s and
{{n_unread}} containing characters pyopenjtalk could not read (rare kanji, lone Latin letters).
`code/preprocess_open_bible_audio.py` downmixes to mono and resamples to 22,050 Hz (torchaudio). There was no validation
split: every kept utterance was used for training. The JSUT audio is not included here.

## Training procedure

- Coqui TTS 0.22.0 VITS with the recipe of the Open Bible VITS models
  ([open-bible-models](https://github.com/davidguzmanr/open-bible-models), `VITS-TTS/`), trained from scratch. The only
  change for Japanese is the input text: katakana instead of the original script (the recipe reads characters and has no
  phonemizer, and JSUT's kanji would give a vocabulary of 2,723 characters, half of them seen fewer than 10 times).
- Character input (`Graphemes`, `basic_cleaners`, blank token between characters), stochastic duration predictor,
  HiFi-GAN decoder, multi-period discriminator (periods 2, 3, 5, 7, 11) plus a scale discriminator (`config.json` has
  every setting).
- {{steps}} steps ({{epochs}} epochs), global batch 64 (32 on each of 2 NVIDIA L40S, DDP), fp16 mixed precision,
  24 h 37 min.
- AdamW (betas 0.8 and 0.99, eps 1e-9, weight decay 0.01), learning rate 2e-4 for the generator and the discriminator
  with exponential decay (gamma 0.999875 per epoch), gradient clipping at 1.0, mel loss weight 45.
- Audio features: 1,024-point FFT, window 1,024, hop 256, 80 mel bands.

To retrain (the scripts carry the cluster paths of the original run; source: [`vits/` in
Multilingual-MOS]({{github}}/tree/{{commit}}/vits)):

```bash
python code/prepare_jsut.py --jsut jsut_ver1.1 --out JSUT-VITS        # needs pyopenjtalk 0.4.1
python code/preprocess_open_bible_audio.py --metadata JSUT-VITS/metadata.csv --output-dir JSUT-VITS-22k
python code/train_vits.py --metadata JSUT-VITS-22k/metadata.csv --language ja --output_path runs \
    --global_batch_size 64 --num_gpus 2 --target_steps 250000 --sample_rate 22050 --win_length 1024 \
    --hop_length 256 --num_mels 80 --save_step 5000 --print_step 5000 --no_eval --run_name vits_japanese
```

With 2 GPUs, `train_Japanese.sh` launches the last command through `python -m trainer.distribute --script
code/train_vits.py --gpus 0,1`.

## Evaluation

An intelligibility check, not a listening test: 34 Japanese sentences that are not in JSUT (11 from Common Voice, 11 from
FLEURS, 12 from the Kokoro audiobook corpus) were synthesized with seed 0 and transcribed with Meta's omniASR
(`omniASR_LLM_1B_v2`). Character error rate is computed on katakana (reference and transcript both converted with
`to_kana`), so the ASR's choice between homophone kanji does not count as an error. Median 2.9% (mean 4.1%), against
1.9% (mean 3.7%) for the human recordings of the same sentences.

## Limitations

- One voice and one style: neutral read speech at JSUT's pace. No control of emotion or speaking style.
- Pronunciation is only as good as pyopenjtalk's reading of the text; pitch accent is not in the input.
- Trained on about 10 hours from a single speaker: rare katakana sequences and very long sentences are less reliable.
- The voice is a real person's: do not use it to impersonate her or to pass synthetic speech off as hers.

## License

Research and non-commercial use only, following the terms of the JSUT audio: research at academic institutions,
non-commercial research (including within commercial organizations) and personal use. Commercial use needs permission
from the JSUT rights holders (University of Tokyo); see the
[JSUT page](https://sites.google.com/site/shinnosuketakamichi/publication/jsut). The JSUT transcripts are CC BY-SA 4.0.
The scripts in `code/` come from [open-bible-models](https://github.com/davidguzmanr/open-bible-models) (MIT;
`train_vits.py`, `preprocess_open_bible_audio.py`) and [Multilingual-MOS]({{github}}) (Apache 2.0; the rest).

## Citation

```bibtex
@article{sonobe2017jsut,
  title   = {{JSUT} corpus: free large-scale {Japanese} speech corpus for end-to-end speech synthesis},
  author  = {Sonobe, Ryosuke and Takamichi, Shinnosuke and Saruwatari, Hiroshi},
  journal = {arXiv preprint arXiv:1711.00354},
  year    = {2017}
}

@inproceedings{kim2021vits,
  title     = {Conditional Variational Autoencoder with Adversarial Learning for End-to-End Text-to-Speech},
  author    = {Kim, Jaehyeon and Kong, Jungil and Son, Juhee},
  booktitle = {Proceedings of the 38th International Conference on Machine Learning},
  pages     = {5530--5540},
  year      = {2021}
}
```
"""

EXAMPLES = ["吾輩は猫である。名前はまだ無い。", "今日は2026年12月2日です。東京の天気は晴れ、気温は15度でしょう。", "NHKのニュースを見ましたか？"]
# Version line for the install section: the environment the snippet was last run in from a clean install
TESTED = ("Tested from a clean install (Linux, Python 3.11) with coqui-tts 0.28.0, torch 2.15.0, torchaudio 2.11.1, "
          "torchcodec 1.0.0 and pyopenjtalk 0.4.1.")


def clean_config(path):
    """The run's config.json, ready for the Hub: Infinity (written by Coqui, not valid JSON; the Hub rejects it) -> null,
    and speakers_file -> null (it points at the training machine; with no speaker embedding inference never reads it)."""
    def fix(o):
        if isinstance(o, dict): return {k: fix(v) for k, v in o.items()}
        if isinstance(o, list): return [fix(v) for v in o]
        return None if isinstance(o, float) and math.isinf(o) else o
    cfg = fix(json.load(open(path, encoding="utf-8")))
    cfg["speakers_file"] = cfg["model_args"]["speakers_file"] = None
    return cfg


def check_config(cfg):
    """Stop if the config disagrees with what the card says about training."""
    def get(key):
        o = cfg
        for k in key.split("."): o = o[k]
        return o
    bad = [f"{k}: config {get(k)!r}, card {v!r}" for k, v in CARD_SETTINGS if get(k) != v]
    if bad: sys.exit("config.json does not match the model card:\n  " + "\n  ".join(bad))


def code_commit():
    """Last commit of the uploaded scripts, for the GitHub link; it must be pushed and match the files uploaded."""
    files = [f"vits/{f}" for f in CODE]
    run = lambda *a: subprocess.run(["git", "-C", REPO, *a], capture_output=True, text=True, check=True).stdout.strip()
    if run("status", "--porcelain", "--", *files): sys.exit(f"uncommitted changes in {files}: commit and push them first")
    commit = run("log", "-1", "--format=%h", "--", *files)
    if not run("branch", "-r", "--contains", commit): sys.exit(f"commit {commit} is not on GitHub: push it first")
    return commit


def build_card(args, cfg):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from kana import to_kana
    t = pd.read_csv(args.transcripts)
    kept, why = t[t.kept], t[~t.kept].why.fillna("")
    vocab = cfg["characters"]["characters"]
    steps = int(re.search(r"(\d+)\.pth$", args.checkpoint).group(1))
    fields = dict(
        repo_id=args.repo_id, steps=f"{steps:,}", epochs=f"{cfg['epochs']:,}", tested=TESTED,
        n_total=f"{len(t):,}", h_total=f"{t.duration_s.sum() / 3600:.1f}", n_kept=f"{len(kept):,}",
        h_kept=f"{kept.duration_s.sum() / 3600:.2f}", n_long=str(why.str.contains("longer than").sum()),
        n_unread=str(why.str.contains("unconverted").sum()), vocab_size=str(len(vocab)), vocab=vocab,
        punct=cfg["characters"]["punctuations"], example_text=EXAMPLES[0], example_kana=to_kana(EXAMPLES[0]),
        examples="\n".join(f"| {e} | {to_kana(e)} |" for e in EXAMPLES), github=GITHUB, commit=code_commit())
    card = re.sub(r"\{\{(\w+)\}\}", lambda m: fields[m.group(1)], CARD)
    assert not re.search(r"\{\{\w+\}\}", card)
    return card, steps


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint", required=True, help="checkpoint_<step>.pth; config.json is read from its folder")
    ap.add_argument("--repo_id", default="davidguzmanr/VITS-JSUT-Japanese")
    ap.add_argument("--transcripts", default=f"{REPO}/data/JSUT-VITS/transcripts.csv", help="written by prepare_jsut.py")
    ap.add_argument("--private", action="store_true", help="create the repo as private")
    ap.add_argument("--dry_run", action="store_true", help="write README.md and config.json to --out, upload nothing")
    ap.add_argument("--out", default=f"{REPO}/checkpoints/hf-VITS-JSUT-Japanese", help="--dry_run output folder")
    args = ap.parse_args()

    run_dir = os.path.dirname(os.path.abspath(args.checkpoint))
    cfg = clean_config(f"{run_dir}/config.json"); check_config(cfg)
    config_bytes = (json.dumps(cfg, indent=4, ensure_ascii=False) + "\n").encode("utf-8")
    card, steps = build_card(args, cfg)
    code_dir = os.path.dirname(os.path.abspath(__file__))
    files = [(os.path.abspath(args.checkpoint), "model_last.pth")] + [(f"{code_dir}/{f}", f"code/{f}") for f in CODE]
    print(f"repo {args.repo_id}\n  README.md, config.json (from {run_dir})\n" + "\n".join(f"  {d} <- {s}" for s, d in files))

    if args.dry_run:
        os.makedirs(args.out, exist_ok=True)
        open(f"{args.out}/README.md", "w", encoding="utf-8").write(card)
        open(f"{args.out}/config.json", "wb").write(config_bytes)
        print(f"dry run: nothing uploaded; card and config in {args.out}")
        return

    from huggingface_hub import CommitOperationAdd, HfApi
    api = HfApi()
    url = api.create_repo(args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    ops = [CommitOperationAdd("README.md", card.encode("utf-8")), CommitOperationAdd("config.json", config_bytes)]
    ops += [CommitOperationAdd(dst, src) for src, dst in files]
    info = api.create_commit(args.repo_id, ops, commit_message=f"VITS JSUT Japanese, checkpoint at step {steps:,}")
    print(f"uploaded: {url} (commit {info.oid[:7]})")


if __name__ == "__main__":
    main()
