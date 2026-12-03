"""Upload the EveryVoice (FastSpeech2 + HiFi-GAN) checkpoints trained here to the Hugging Face Hub, with model cards that carry
everything needed to run them, above all the text front end of each language. Adapted from open-bible-models
utils/upload_everyvoice.py, not that script, because its card names the Open Bible data, CC BY-SA and a multispeaker model and
has no front end. Uploads, in one commit per language:
    feature_prediction.ckpt   FastSpeech2 (text -> mel), logs_and_checkpoints/FeaturePredictionExperiment/base/checkpoints/last.ckpt
    vocoder.ckpt              HiFi-GAN (mel -> wav), logs_and_checkpoints/VocoderExperiment/base/checkpoints/last.ckpt
    config/*.yaml             the EveryVoice project's configs, as trained
    code/                     prepare_data.py, the Slurm job (its #SBATCH --mail-* lines removed), kana.py for Japanese
    README.md                 the model card below, with the data statistics read from data/EveryVoice/<Language>/
The training filelists are not uploaded: they hold the corpus transcripts (JSUT and KSS are non-commercial, and INDspeech may not
be copied publicly). The card states the training settings in words; check_run() stops the upload if the checkpoints disagree.
Env: EveryVoice-env (torch, pandas, huggingface_hub, pyopenjtalk for the Japanese examples), logged in to the Hub with write
access to the repos. Run it on a compute node (srun --jobid=<job> --overlap ...): it reads the checkpoints.
    python everyvoice-tts/upload_hf.py --language Japanese Korean Indonesian --dry_run    # cards -> checkpoints/hf-<repo name>
    python everyvoice-tts/upload_hf.py --language Japanese Korean Indonesian
"""
import argparse, re, subprocess, sys, unicodedata
from pathlib import Path
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
GITHUB = "https://github.com/davidguzmanr/Multilingual-MOS"
EVERYVOICE_VERSION = "0.3.1"        # the training env (EveryVoice-env); its checkpoints are FastSpeech2 1.2 / HiFi-GAN 1.0
# Version line for the install section: the environments the card's snippet was last run in, from download to wav
TESTED = ("Tested from a clean install (Linux, Python 3.11, everyvoice 0.4.1, torch 2.7.1, pyopenjtalk 0.4.1) and in the "
          "training environment (Python 3.10, everyvoice 0.3.1, torch 2.3.1), on GPU and CPU; they give the same audio (on CPU up to floating-point differences).")

LANGS = {
    "Japanese": dict(
        repo_id="davidguzmanr/EveryVoice-JSUT-Japanese", code="ja", corpus="JSUT", speaker="native female speaker",
        job_time="18 h 17 min", tags=["jsut", "japanese"],
        license="license: other\nlicense_name: jsut-non-commercial\n"
                "license_link: https://sites.google.com/site/shinnosuketakamichi/publication/jsut",
        extra_code=[("vits/kana.py", "code/kana.py")], pip=' "pyopenjtalk==0.4.1"',
        examples=["吾輩は猫である。名前はまだ無い。", "今日は2026年12月2日です。東京の天気は晴れ、気温は15度でしょう。",
                  "NHKのニュースを見ましたか？"]),
    "Korean": dict(
        repo_id="davidguzmanr/EveryVoice-KSS-Korean", code="ko", corpus="KSS", speaker="professional female voice actress",
        job_time="12 h 22 min", tags=["kss", "korean"], license="license: cc-by-nc-sa-4.0", extra_code=[], pip="",
        examples=["오늘은 날씨가 정말 좋네요!", "저는 매일 아침 커피를 마셔요.", "2026년 12월 2일입니다."]),
    "Indonesian": dict(
        repo_id="davidguzmanr/EveryVoice-INDspeech-Indonesian", code="id", corpus="INDspeech", speaker="female speaker",
        job_time="13 h 34 min", tags=["indspeech", "indonesian"], license="license: cc-by-nc-sa-4.0", extra_code=[], pip="",
        examples=["Selamat pagi, apa kabar?", "Pemerintah akan membangun jalan tol baru di Jakarta tahun depan.",
                  "Harga beras naik 5 persen."]),
}

# ---------------------------------------------------------------- per-language parts of the card

FRONT_END = {
    "Japanese": r'''import re

import pyopenjtalk

# Text front end, the same as code/kana.py, which converted the training transcripts
PUNCT = {"、": ",", "，": ",", "。": ".", "．": ".", "？": "?", "！": "!", "…": ",", "―": ",", "—": ","}
KEEP = re.compile(r"[ァ-ヺー,.?!]")


def front_end(text):  # Japanese text -> katakana as pronounced, with 、。？！ written as , . ? !
    raw = "".join(PUNCT.get(ch, ch) for ch in pyopenjtalk.g2p(text, kana=True))
    unread = [ch for ch in raw if not KEEP.match(ch) and unicodedata.category(ch)[0] in "LN"]
    if unread:
        print(f"pyopenjtalk could not read {''.join(unread)}: skipped")
    return "".join(ch for ch in raw if KEEP.match(ch))''',
    "Korean": r'''def front_end(text):  # Korean text -> conjoining jamo (Unicode NFD), as the training transcripts
    return unicodedata.normalize("NFD", " ".join(text.split()))''',
    "Indonesian": r'''def front_end(text):  # the training transcripts were used as they are: only whitespace is collapsed
    return " ".join(text.split())''',
}

BANNER = {
    "Japanese": """> **The model reads katakana, not ordinary Japanese text.** Its training transcripts were converted to their katakana
> pronunciation with [pyopenjtalk](https://github.com/r9y9/pyopenjtalk), and the input text must go through the same
> conversion (`front_end` below). Kanji and hiragana are not in the model's vocabulary.""",
    "Korean": """> **The model reads Korean as conjoining jamo (Unicode NFD), with numbers and Latin letters written out in Hangul.**
> Each syllable of the training transcripts was decomposed into its letters (각 = ᄀ + ᅡ + ᆨ), and the input text must be
> decomposed the same way (`front_end` below). Precomposed syllables (NFC, the usual form of Korean text) are not in the
> model's vocabulary. NFD text looks the same on screen, so check the length: `len(front_end("안녕")) == 6`.""",
    "Indonesian": """> **Write numbers out in words.** The training transcripts contain no digits, so the model has no symbol for them: write
> `5 persen` as `lima persen`. The text is otherwise read as it is written (case kept, no other front end).""",
}

FRONT_END_NOTES = {
    "Japanese": """- Particles は and へ become ワ and エ, long vowels become ー, and numbers, dates and Latin letters are read out.
- `、` `。` `？` `！` become `,` `.` `?` `!` (`…` and dashes become `,`). Japanese has no spaces, so these marks are the
  only phrase boundaries the model sees: keep them in the input.
- Everything else is dropped: brackets, quotes, spaces, symbols, and any character pyopenjtalk cannot read (a rare kanji
  missing from its dictionary; `front_end` prints it).
- The readings come from the Open JTalk dictionary. Names, rare words and words with several readings can be misread.
  Check the katakana, and fix a reading by writing that part in katakana yourself: katakana passes through unchanged.
  Katakana carries no pitch accent; the model infers it from context and can get it wrong.
- Use pyopenjtalk 0.4.1, the version the training transcripts were converted with: forks such as `pyopenjtalk-plus` use
  other dictionaries and read some words differently.""",
    "Korean": """- The table shows each jamo separately and the spaces between words as `|`; `front_end` returns them joined, which
  displays exactly like the original syllables.
- KSS's transcripts have numbers and Latin acronyms written out in Hangul (its `expanded_script`: IMF -> 아이엠에프), so
  the model has never seen a digit or a Latin letter. Write them out before synthesis (`2026년` -> `이천이십육 년`);
  `synthesize` drops them with a warning otherwise.
- Do not apply NFC normalization after `front_end`: it recomposes the jamo into syllables.
- Initial and final consonants are different symbols (ᄀ U+1100 vs ᆨ U+11A8), as Unicode NFD writes them. Hangul
  Compatibility Jamo (ㄱ U+3131, as typed on its own) are not in the vocabulary.""",
    "Indonesian": """- Case is kept, as in the training transcripts (both cases are in the vocabulary).
- Digits and symbols such as `%` or `/` are not in the vocabulary: write them out (`5%` -> `lima persen`). `synthesize`
  drops them with a warning otherwise.""",
}


def data_section(lang, s):
    if lang == "Japanese":
        return f"""[JSUT 1.1](https://sites.google.com/site/shinnosuketakamichi/publication/jsut) (Sonobe, Takamichi and Saruwatari, 2017):
{s['n_total']} utterances ({s['h_total']} h) of one native Japanese female speaker reading Japanese sentences, recorded in an
anechoic room at 48 kHz, in nine subsets (basic5000, utparaphrase512, onomatopee300, countersuffix26, loanword128,
voiceactress100, travel1000, precedent130, repeat500). All nine were used. `code/prepare_data.py` converts every
transcript with `code/kana.py` and keeps {s['n_kept']} utterances ({s['h_kept']} h, {s['dur_range']} s): it drops
{s['n_long']} longer than 15 s and {s['n_unread']} containing characters pyopenjtalk could not read (rare kanji, lone Latin
letters). These are the same utterances as [VITS-JSUT-Japanese](https://huggingface.co/davidguzmanr/VITS-JSUT-Japanese)."""
    if lang == "Korean":
        return f"""[KSS](https://www.kaggle.com/datasets/bryanpark/korean-single-speaker-speech-dataset) (Park, 2018), from the Hugging Face
copy [Bingsu/KSS_Dataset](https://huggingface.co/datasets/Bingsu/KSS_Dataset): {s['n_total']} utterances ({s['h_total']} h)
of one professional female voice actress reading sentences from Korean books, 44.1 kHz. All of them were used
({s['dur_range']} s, none longer than 15 s). The text is the dataset's `expanded_script` (numbers and Latin acronyms
written out in Hangul) with whitespace collapsed, decomposed into jamo with Unicode NFD. The dataset's own
`decomposed_script` column was not used: 22 of its rows are broken (e.g. 의미ᅡᆸ니까). One recording is stereo with
different channels and was downmixed to mono."""
    return f"""[INDspeech_NEWS_TTS](https://github.com/s-sakti/data_indsp_news_tts) (Sakti et al., 2008, 2010), as distributed by
[SEACrowd](https://huggingface.co/datasets/SEACrowd/indspeech_news_tts): phonetically balanced Indonesian news and travel
sentences read by one female speaker of standard Indonesian, 16 kHz. The training list is the corpus' own TTS setup, the
`train` split of config `indspeech_news_tts_120_MOS` (the 120-minute list): {s['n_kept']} utterances ({s['h_kept']} h,
{s['dur_range']} s), all used, text as it is (no digits). The corpus' 40-sentence MOS test list was not used. The ZeroSpeech
configs of the same corpus were avoided because their training split contains 38 of those 40 test sentences."""


LICENSE = {
    "Japanese": """Research and non-commercial use only, following the terms of the JSUT audio: research at academic institutions,
non-commercial research (including within commercial organizations) and personal use. Commercial use needs permission
from the JSUT rights holders (University of Tokyo); see the
[JSUT page](https://sites.google.com/site/shinnosuketakamichi/publication/jsut). The JSUT transcripts are CC BY-SA 4.0.""",
    "Korean": """[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), the licence of the KSS dataset: non-commercial
use, with attribution, and adaptations shared under the same licence.""",
    "Indonesian": """[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), the licence set by the INDspeech_NEWS_TTS authors:
non-commercial use, with citation of their papers (below), and adaptations shared under the same licence. The corpus
itself is not included here; its authors do not allow public copies of it.""",
}

CITATION = {
    "Japanese": """@article{sonobe2017jsut,
  title   = {{JSUT} corpus: free large-scale {Japanese} speech corpus for end-to-end speech synthesis},
  author  = {Sonobe, Ryosuke and Takamichi, Shinnosuke and Saruwatari, Hiroshi},
  journal = {arXiv preprint arXiv:1711.00354},
  year    = {2017}
}""",
    "Korean": """@misc{park2018kss,
  title        = {{KSS} Dataset: {Korean} Single speaker Speech Dataset},
  author       = {Park, Kyubyong},
  howpublished = {\\url{https://kaggle.com/bryanpark/korean-single-speaker-speech-dataset}},
  year         = {2018}
}""",
    "Indonesian": """@inproceedings{sakti-tts-cocosda-2008,
  title     = {Development of {HMM}-based {Indonesian} Speech Synthesis},
  author    = {Sakti, Sakriani and Maia, Ranniery and Sakai, Shinsuke and Nakamura, Satoshi},
  booktitle = {Proc. Oriental COCOSDA},
  pages     = {215--220},
  year      = {2008}
}

@inproceedings{sakti-tts-malindo-2010,
  title     = {Quality and Intelligibility Assessment of {Indonesian} {HMM}-Based Speech Synthesis System},
  author    = {Sakti, Sakriani and Sakai, Shinsuke and Isotani, Ryosuke and Kawai, Hisashi and Nakamura, Satoshi},
  booktitle = {Proc. MALINDO},
  year      = {2010}
}""",
}

EVALUATION = {   # Whisper check of the listening-test sentences, run with this card's snippet (everyvoice-tts/test_card.py)
    "Japanese": ("katakana (reference and transcript both converted with `front_end`, so the choice between homophone kanji "
                 "does not count as an error)", "median 3.2% (mean 5.3%)", ""),
    "Korean": ("Hangul syllables", "median 13.2% (mean 17.9%)",
               " On 20 of its own training sentences the model's CER is 0% (median; mean 5.4%), as for the real KSS "
               "recordings: the errors come from sentences longer than KSS's and unlike them, not from the front end."),
    "Indonesian": ("letters", "median 1.7% (mean 7.7%)",
                   " Most of the larger errors are Whisper writing spelled-out numbers as digits (`sembilan` -> `9`); without "
                   "the 5 transcripts that contain digits: median 0.9% (mean 3.3%)."),
}

LIMITATION = {
    "Japanese": "- Pronunciation is only as good as pyopenjtalk's reading of the text; pitch accent is not in the input.",
    "Korean": "- Trained on short sentences (0.8-9.0 s, 3.6 s on average): long sentences and words unlike KSS's are "
              "less reliable (see Evaluation). Pronunciation rules (liaison, tensification, nasalization) are learned from "
              "the data, not given by a front end.",
    "Indonesian": "- Trained on under 2 hours of speech recorded at 16 kHz: less robust than models trained on 10+ hours, and the "
                  "output has no content above 8 kHz although it is written at 22,050 Hz.",
}

# ---------------------------------------------------------------- the card

CARD = r"""---
language:
  - {{code}}
{{license}}
library_name: everyvoice
pipeline_tag: text-to-speech
tags:
  - text-to-speech
  - tts
  - everyvoice
  - fastspeech2
  - hifigan
{{tags}}
inference: false
---

# EveryVoice {{corpus}} ({{language}})

A single-speaker {{language}} text-to-speech model trained with [EveryVoice](https://github.com/EveryVoiceTTS/EveryVoice)
{{ev_version}}: a [FastSpeech2](https://arxiv.org/abs/2006.04558) acoustic model trained from scratch for {{steps}} steps
on {{corpus}} (one {{speaker}}, {{h_kept}} hours of read speech), and a [HiFi-GAN](https://arxiv.org/abs/2010.05646)
vocoder fine-tuned on its output for {{voc_steps}} steps. Output: 22,050 Hz mono.

{{banner}}

## Files

| File | Contents |
|---|---|
| `feature_prediction.ckpt` | FastSpeech2 (text -> mel spectrogram), EveryVoice checkpoint at step {{steps}}: weights and optimizer state |
| `vocoder.ckpt` | HiFi-GAN (mel spectrogram -> waveform), EveryVoice checkpoint at step {{voc_steps}}: generator, discriminators and optimizer state |
| `config/` | the EveryVoice project's configs (`everyvoice-*.yaml`), as trained; the data paths are those of the training cluster |
{{code_rows}}

## How to use

### Install

```bash
pip install "everyvoice>=0.3.1,<0.5" huggingface_hub{{pip}}
```

{{tested}} everyvoice 0.4.1 needs torch 2.7.1 and Python 3.10-3.12; for a specific CUDA or
CPU build of PyTorch, install torch 2.7.1 first.{{pip_note}}

> **Do not use everyvoice 0.5.0.** The checkpoints were written by everyvoice {{ev_version}} (FastSpeech2 model
> version 1.2), which puts 12 built-in symbols (padding, space, punctuation classes) at the start of the symbol table.
> When 0.5.0 converts a 1.2 checkpoint to its format, it rebuilds the old table without them, so every row of the
> embedding table is attributed to the wrong symbol: the Japanese and Korean models load without error but speak
> gibberish, and the Indonesian one fails to load. 0.4.1 reads the checkpoints as they are (no conversion) and gives
> the same audio as {{ev_version}}. The snippet below stops on 0.5.

### Synthesize

```python
import shutil
import tempfile
import unicodedata
from importlib.metadata import version
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from packaging.version import Version

# everyvoice 0.5 converts these checkpoints wrongly (see Install): stop rather than synthesize gibberish
assert Version(version("everyvoice")) < Version("0.5"), "this model needs everyvoice 0.3.1-0.4.1: pip install 'everyvoice<0.5'"

from everyvoice.config.type_definitions import DatasetTextRepresentation
from everyvoice.model.feature_prediction.FastSpeech2_lightning.fs2.cli.synthesize import get_global_step, synthesize_helper
from everyvoice.model.feature_prediction.FastSpeech2_lightning.fs2.model import FastSpeech2
from everyvoice.model.feature_prediction.FastSpeech2_lightning.fs2.type_definitions import SynthesizeOutputFormats
from everyvoice.model.vocoder.HiFiGAN_iSTFT_lightning.hfgl.utils import load_hifigan_from_checkpoint

{{front_end_code}}


repo_id = "{{repo_id}}"
local = Path(snapshot_download(repo_id, allow_patterns=["*.ckpt"]))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = FastSpeech2.load_from_checkpoint(str(local / "feature_prediction.ckpt"), map_location=device).to(device).eval()
model_step = get_global_step(local / "feature_prediction.ckpt")
vocoder_ckpt = torch.load(str(local / "vocoder.ckpt"), map_location=device, weights_only=True)
vocoder, vocoder_config = load_hifigan_from_checkpoint(vocoder_ckpt, device)
vocoder_step = vocoder_ckpt["global_step"]

# Symbols seen in training: the characters of the transcripts and the punctuation {{punct_md}}
symbols = model.config.text.symbols.model_dump()
TRAINED = {s for name, values in symbols.items() if name.endswith("_characters") for s in values} | set("{{punct}}")


def synthesize(text, wav_path, duration_control=1.0):
    # Write `text` to `wav_path` (22,050 Hz mono). duration_control > 1 makes speech slower, < 1 faster.
    model_text = front_end(text)
    unknown = "".join(sorted({ch for ch in model_text if ch not in TRAINED and ch != " "}))
    if unknown:
        print(f"not in the training transcripts, dropped: {unknown}")
        model_text = "".join(ch for ch in model_text if ch in TRAINED or ch == " ")
    with tempfile.TemporaryDirectory() as tmp:
        synthesize_helper(
            model=model, texts=None, style_reference=None, language=None, speaker=None,
            duration_control=duration_control, global_step=model_step,
            output_type=[SynthesizeOutputFormats.wav], text_representation=DatasetTextRepresentation.characters,
            accelerator="gpu" if device.type == "cuda" else "cpu", devices=1, device=device,
            batch_size=1, num_workers=0, filelist=None,
            filelist_data=[dict(basename="utt", characters=model_text, language="und", speaker="speaker_0",
                                duration_control=duration_control, is_last_input_chunk=True)],
            output_dir=Path(tmp), teacher_forcing_directory=None, vocoder_model=vocoder,
            vocoder_config=vocoder_config, vocoder_global_step=vocoder_step,
        )
        (wav,) = Path(tmp).glob("**/*.wav")  # EveryVoice names the file after the text; move it to wav_path
        shutil.move(wav, wav_path)
    return model_text


print(synthesize("{{example_text}}", "output.wav"))  # {{example_model}}
```

The model has one speaker (`speaker_0`) and one language (`und`, EveryVoice's "undetermined"); both are fixed in
`filelist_data`. Call `synthesize` once per sentence: the models are loaded once, and each call writes one wav. EveryVoice
prints a progress bar and some logs on every call. Synthesis is deterministic: the same text gives the same audio.

### The text front end

`front_end` turns the text into the symbols the model was trained on:

| Input | Model input |
|---|---|
{{examples}}

{{front_end_notes}}
- The model's vocabulary is {{n_chars}} characters: `{{chars}}`, plus the punctuation `{{punct}}`{{space}}.
  `synthesize` drops anything else, with a warning.

## Training data

{{data_section}}

EveryVoice's preprocessing resampled the audio to 22,050 Hz. No sentence of the Multilingual-MOS listening test is in the
training data. The audio and the training filelists are not included here.

## Training procedure

- EveryVoice {{ev_version}} with the recipe of the Open Bible EveryVoice models
  ([open-bible-models](https://github.com/davidguzmanr/open-bible-models), `jobs/FastSpeech/`): character input, all
  utterances for training (`train_split` 1.0), validation on the first 511 training utterances. Changes: the corpus and
  its text front end, `max_epochs` 10,000 (so that the step budget, not the epoch limit, ends training) and a checkpoint
  every 5,000 steps.
- Audio features: 22,050 Hz, 80 mel bands up to 8 kHz, FFT and window 1,024, hop 256; utterances of 0.4-15 s.
- FastSpeech2 with Conformer encoder and decoder (4 layers each, dimension 256, 2 heads), duration, pitch and energy
  predictors (pitch and energy averaged per input symbol), alignment learned jointly (no external aligner), and a postnet;
  18.2 M parameters. Trained {{steps}} steps ({{epochs}} epochs), batch 32 on each of 2 NVIDIA L40S (DDP, global batch 64),
  Noam schedule with learning rate 1e-3 and 1,000 warm-up steps.
- Vocoder: HiFi-GAN V1 (512 initial channels, upsampling 8 x 8 x 2 x 2), initialized from EveryVoice's universal
  checkpoint (`hifigan_universal_v1_everyvoice.ckpt`) and fine-tuned {{voc_steps}} steps ({{voc_epochs}} epochs) on the
  mel spectrograms this FastSpeech2 predicts for the training utterances with their true durations (teacher forcing), so
  the vocoder learns the acoustic model's output. Batch 32 on each of 2 GPUs, AdamW with learning rate 1e-5.
- The whole job (preprocessing, both trainings, spectrogram generation) took {{job_time}} on 2 NVIDIA L40S.

To retrain (source: [`everyvoice-tts/` in Multilingual-MOS]({{github}}/tree/{{commit}}/everyvoice-tts)):

```bash
{{retrain}}
```
{{wizard_note}}
## Evaluation

An intelligibility check, not a listening test: the 34 {{language}} sentences of the Multilingual-MOS listening test (from
Common Voice, FLEURS and {{third_source}}; none is in the training data) were synthesized with the snippet above and
transcribed with Whisper (`openai/whisper-large-v3-turbo`, language set). Character error rate on {{eval_unit}}:
{{eval_cer}}.{{eval_note}}

## Limitations

- One voice and one style: neutral read speech. No control of emotion or speaking style; `duration_control` sets the
  speed.
{{limitation}}
- The voice is a real person's: do not use it to impersonate her or to pass synthetic speech off as hers.

## License

{{license_text}} The scripts in `code/` come from [Multilingual-MOS]({{github}}) (Apache 2.0); the Slurm job follows
[open-bible-models](https://github.com/davidguzmanr/open-bible-models) (MIT).

## Citation

```bibtex
{{citation}}

@inproceedings{ren2021fastspeech2,
  title     = {{FastSpeech} 2: Fast and High-Quality End-to-End Text to Speech},
  author    = {Ren, Yi and Hu, Chenxu and Tan, Xu and Qin, Tao and Zhao, Sheng and Zhao, Zhou and Liu, Tie-Yan},
  booktitle = {International Conference on Learning Representations},
  year      = {2021}
}

@inproceedings{kong2020hifigan,
  title     = {{HiFi-GAN}: Generative Adversarial Networks for Efficient and High Fidelity Speech Synthesis},
  author    = {Kong, Jungil and Kim, Jaehyeon and Bae, Jaekyoung},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {33},
  pages     = {17022--17033},
  year      = {2020}
}
```
"""

WIZARD_NOTE = {
    "Korean": "After the wizard, replace `KSS_characters` in `config/everyvoice-shared-text.yaml` with the jamo: the wizard groups "
              "the NFD text into Unicode grapheme clusters, i.e. whole syllables again. `config/` here has the corrected list.",
}

# what the card says about training, as (checkpoint, key path in its config, value); the upload stops if the run differs
CARD_SETTINGS = [
    ("fp", "model.target_text_representation_level", "characters"), ("fp", "model.multispeaker", True),
    ("fp", "model.multilingual", False), ("fp", "model.learn_alignment", True), ("fp", "model.use_postnet", True),
    ("fp", "model.encoder.layers", 4), ("fp", "model.decoder.layers", 4), ("fp", "model.encoder.input_dim", 256),
    ("fp", "model.encoder.heads", 2), ("fp", "model.variance_predictors.pitch.level", "phone"),
    ("fp", "training.batch_size", 32), ("fp", "training.max_steps", 250000), ("fp", "training.max_epochs", 10000),
    ("fp", "training.ckpt_steps", 5000), ("fp", "training.optimizer.name", "noam"),
    ("fp", "training.optimizer.learning_rate", 0.001), ("fp", "training.optimizer.warmup_steps", 1000),
    ("fp", "text.cleaners", ["everyvoice.utils.collapse_whitespace", "everyvoice.utils.strip_text"]),
    ("fp", "preprocessing.audio.input_sampling_rate", 22050), ("fp", "preprocessing.audio.output_sampling_rate", 22050),
    ("fp", "preprocessing.audio.n_mels", 80), ("fp", "preprocessing.audio.f_max", 8000),
    ("fp", "preprocessing.audio.n_fft", 1024), ("fp", "preprocessing.audio.fft_window_size", 1024),
    ("fp", "preprocessing.audio.fft_hop_size", 256), ("fp", "preprocessing.audio.min_audio_length", 0.4),
    ("voc", "training.batch_size", 32), ("voc", "training.max_steps", 100000), ("voc", "training.finetune", True),
    ("voc", "training.optimizer.name", "adamw"), ("voc", "training.optimizer.learning_rate", 1e-05),
    ("voc", "model.istft_layer", False), ("voc", "model.upsample_initial_channel", 512),
    ("voc", "model.upsample_rates", [8, 8, 2, 2]), ("voc", "preprocessing.audio.output_sampling_rate", 22050),
]


def project(lang):
    return REPO / "everyvoice-tts" / f"EveryVoice-{lang}"


def ckpt_paths(lang):
    base = project(lang) / "logs_and_checkpoints"
    return (base / "FeaturePredictionExperiment/base/checkpoints/last.ckpt", base / "VocoderExperiment/base/checkpoints/last.ckpt")


def check_run(lang):
    """Load both checkpoints; stop if they disagree with the card or with the uploaded config/. Returns (fp, voc) checkpoints."""
    import torch, yaml
    def meta(path):   # memory-mapped, keeping only the metadata: the weights and optimizer state are not read
        c = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        return {k: c[k] for k in ("global_step", "epoch", "model_info", "hyper_parameters")}
    ck = dict(zip(("fp", "voc"), map(meta, ckpt_paths(lang))))
    def get(which, key):
        o = ck[which]["hyper_parameters"]["config"]
        for k in key.split("."): o = o[k] if isinstance(o, dict) else getattr(o, k)
        return o.value if hasattr(o, "value") else o
    bad = [f"{w} {k}: checkpoint {get(w, k)!r}, card {v!r}" for w, k, v in CARD_SETTINGS if get(w, k) != v]
    bad += [f"{w} step {ck[w]['global_step']}, card {s}" for w, s in (("fp", 250000), ("voc", 100000)) if ck[w]["global_step"] != s]
    bad += [f"{w} model_info {ck[w]['model_info']}" for w, v in (("fp", "1.2"), ("voc", "1.0")) if ck[w]["model_info"]["version"] != v]
    hp = ck["fp"]["hyper_parameters"]
    if hp["speaker2id"] != {"speaker_0": 0} or hp["lang2id"] != {"und": 0}:
        bad.append(f"speakers {hp['speaker2id']} languages {hp['lang2id']}, card speaker_0 / und")
    # the uploaded config/ must be the one trained: same symbol table as in the checkpoint
    symbols = get("fp", "text.symbols")
    symbols = symbols if isinstance(symbols, dict) else symbols.model_dump()
    yaml_symbols = yaml.safe_load(open(project(lang) / "config/everyvoice-shared-text.yaml", encoding="utf-8"))["symbols"]
    if symbols != yaml_symbols: bad.append("config/everyvoice-shared-text.yaml symbols differ from the checkpoint's")
    if bad: sys.exit(f"{lang}: the run does not match the model card:\n  " + "\n  ".join(bad))
    return ck["fp"], ck["voc"], symbols


def code_commit(files):
    """Last commit of the uploaded scripts, for the GitHub link; it must be pushed and match the files uploaded."""
    run = lambda *a: subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True, check=True).stdout.strip()
    if run("status", "--porcelain", "--", *files): sys.exit(f"uncommitted changes in {files}: commit and push them first")
    commit = run("log", "-1", "--format=%h", "--", *files)
    if not run("branch", "-r", "--contains", commit): sys.exit(f"commit {commit} is not on GitHub: push it first")
    return commit


def code_files(lang):
    """(source path relative to the repo, path in the Hub repo, bytes) of the scripts in code/."""
    job = f"everyvoice-tts/jobs/EveryVoice-Open-Bible-{lang}.sh"
    files = [("everyvoice-tts/prepare_data.py", "code/prepare_data.py"), (job, f"code/EveryVoice-Open-Bible-{lang}.sh")]
    files += LANGS[lang]["extra_code"]
    out = []
    for src, dst in files:
        data = (REPO / src).read_bytes()
        if src == job:   # the Slurm job: drop the e-mail notification lines (a personal address)
            data = re.sub(rb"^#SBATCH --mail-[^\n]*\n", b"", data, flags=re.M)
            assert b"@" not in data, f"{src}: an address is left"
        out.append((src, dst, data))
    return out


def third_source(lang):
    """The listening-test sources other than Common Voice and FLEURS, from the ground-truth metadata."""
    gt = pd.read_csv(REPO / "audios" / lang / "ground-truth" / "metadata.csv", dtype=str)
    names = {"TAPS": "the TAPS corpus", "Kokoro": "the Kokoro audiobook corpus", "INDspeech": "INDspeech's MOS test list"}
    others = sorted(set(gt.dataset) - {"Common Voice", "FLEURS"})
    assert len(gt) == 34 and len(others) == 1, f"{lang}: {len(gt)} sentences, sources {sorted(set(gt.dataset))}"
    return names.get(others[0], others[0])


def retrain_commands(lang):
    cmds = [(f"python code/prepare_data.py --language {lang}",
             f"writes data/EveryVoice/{lang}/ (wavs/, metadata.psv)" + (": needs pyopenjtalk 0.4.1, ../vits/kana.py"
                                                                         if lang == "Japanese" else "")),
            ("everyvoice new-project", "wavs/ and metadata.psv: psv, characters, no text transformation"),
            (f"sbatch code/EveryVoice-Open-Bible-{lang}.sh", "preprocess, text-to-spec, vocoder matching, vocoder")]
    width = max(len(c) for c, _ in cmds) + 2
    return "\n".join(f"{c:<{width}}# {note}" for c, note in cmds)


def build_card(lang, fp, voc, symbols, commit):
    L = LANGS[lang]
    data = REPO / "data" / "EveryVoice" / lang
    t = pd.read_csv(data / "transcripts.csv")
    kept, why = t[t.kept], t[~t.kept].why.fillna("").astype(str)
    meta = pd.read_csv(data / "metadata.psv", sep="|", quoting=3, dtype=str, keep_default_na=False)
    chars = sorted(next(v for k, v in symbols.items() if k.endswith("_characters")))
    seen = {c for txt in meta.text for c in txt}
    assert seen - set(chars) - {" "} <= set(",.?!-"), f"{lang}: unexpected training symbols {seen - set(chars)}"
    punct = "".join(c for c in ",.?!-" if c in seen)
    stats = dict(n_total=f"{len(t):,}", h_total=f"{t.duration_s.sum() / 3600:.1f}", n_kept=f"{len(kept):,}",
                 h_kept=f"{kept.duration_s.sum() / 3600:.2f}", n_long=str(why.str.contains("longer than").sum()),
                 n_unread=str(why.str.contains("unconverted").sum()),
                 dur_range=f"{kept.duration_s.min():.1f}-{kept.duration_s.max():.1f}")
    assert len(kept) == len(meta)

    ns = {"unicodedata": unicodedata}; exec(FRONT_END[lang], ns); front_end = ns["front_end"]
    def show(x):   # NFD Korean looks like NFC on screen: in the table, show each jamo on its own, words split by "|"
        return " ".join("|" if c == " " else c for c in x).replace("|", "\\|") if lang == "Korean" else x
    def model_in(x):
        y = front_end(x)
        bad = "".join(sorted({c for c in y if c not in set(chars) | set(punct) | {" "}}))
        return y, bad
    rows = []
    for e in L["examples"]:
        y, bad = model_in(e)
        rows.append(f"| {e} | {show(y)}" + (f" (`synthesize` drops `{bad}`)" if bad else "") + " |")
    ex_text = L["examples"][0]
    code_rows = [f"| `{dst}` | " + {"code/prepare_data.py": "corpus -> EveryVoice training data (front end, filtering, wav + metadata.psv)",
                                     "code/kana.py": "text front end: Japanese text -> katakana (pyopenjtalk); used for training and inference"}
                 .get(dst, "the Slurm job that trained the model (EveryVoice preprocess, both trainings, vocoder matching)") + " |"
                 for _, dst, _ in code_files(lang)]
    fields = dict(
        code=L["code"], license=L["license"], tags="\n".join(f"  - {x}" for x in L["tags"]), corpus=L["corpus"], language=lang,
        ev_version=EVERYVOICE_VERSION, steps=f"{fp['global_step']:,}", voc_steps=f"{voc['global_step']:,}",
        epochs=f"{fp['epoch']:,}", voc_epochs=f"{voc['epoch']:,}", speaker=L["speaker"], h_kept=stats["h_kept"],
        banner=BANNER[lang], code_rows="\n".join(code_rows), pip=L["pip"], tested=TESTED,
        pip_note=(" `pyopenjtalk` builds from source, so it needs CMake and a C++ compiler, and its first call downloads the "
                  "Open JTalk dictionary." if lang == "Japanese" else ""),
        front_end_code=FRONT_END[lang], repo_id=L["repo_id"], punct=punct,
        punct_md=" ".join(f"`{c}`" for c in punct), example_text=ex_text, example_model=front_end(ex_text),
        examples="\n".join(rows), front_end_notes=FRONT_END_NOTES[lang], n_chars=str(len(chars)),
        chars=" ".join(chars) if lang == "Korean" else "".join(chars),
        space="" if lang == "Japanese" else " and the space",   # JSUT's katakana has no spaces     # separated, or adjacent jamo display as syllables
        data_section=data_section(lang, stats), job_time=L["job_time"], github=GITHUB, commit=commit,
        retrain=retrain_commands(lang), wizard_note=f"\n{WIZARD_NOTE[lang]}\n" if lang in WIZARD_NOTE else "",
        limitation=LIMITATION[lang], license_text=LICENSE[lang], third_source=third_source(lang),
        eval_unit=EVALUATION[lang][0], eval_cer=EVALUATION[lang][1], eval_note=EVALUATION[lang][2],
        citation=CITATION[lang])
    card = re.sub(r"\{\{(\w+)\}\}", lambda m: fields[m.group(1)], CARD)
    assert not re.search(r"\{\{\w+\}\}", card)
    return card


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--language", nargs="+", required=True, choices=sorted(LANGS))
    ap.add_argument("--private", action="store_true", help="create the repos as private")
    ap.add_argument("--dry_run", action="store_true", help="write each card to checkpoints/hf-<repo name>/, upload nothing")
    args = ap.parse_args()

    for lang in args.language:
        L = LANGS[lang]
        fp, voc, symbols = check_run(lang)
        code = code_files(lang)
        commit = code_commit([src for src, _, _ in code])
        card = build_card(lang, fp, voc, symbols, commit)
        fp_path, voc_path = ckpt_paths(lang)
        configs = sorted((project(lang) / "config").glob("everyvoice-*.yaml"))
        files = [(fp_path, "feature_prediction.ckpt"), (voc_path, "vocoder.ckpt")] + [(c, f"config/{c.name}") for c in configs]
        print(f"== {L['repo_id']}  (code at {commit})\n  README.md\n" + "\n".join(f"  {d} <- {s}" for s, d in files)
              + "\n" + "\n".join(f"  {d} <- {s}" for s, d, _ in code))

        if args.dry_run:
            out = REPO / "checkpoints" / f"hf-{L['repo_id'].split('/')[1]}"
            out.mkdir(parents=True, exist_ok=True)
            (out / "README.md").write_text(card, encoding="utf-8")
            print(f"  dry run: nothing uploaded; card in {out}/README.md")
            continue

        from huggingface_hub import CommitOperationAdd, HfApi
        api = HfApi()
        url = api.create_repo(L["repo_id"], repo_type="model", private=args.private, exist_ok=True)
        ops = [CommitOperationAdd("README.md", card.encode("utf-8"))]
        ops += [CommitOperationAdd(dst, str(src)) for src, dst in files]
        ops += [CommitOperationAdd(dst, data) for _, dst, data in code]
        info = api.create_commit(L["repo_id"], ops, commit_message=f"EveryVoice {L['corpus']} {lang}: FastSpeech2 at step "
                                 f"{fp['global_step']:,}, HiFi-GAN at step {voc['global_step']:,}")
        print(f"  uploaded: {url} (commit {info.oid[:7]})")


if __name__ == "__main__":
    main()
