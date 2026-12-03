# EveryVoice for languages without an Open Bible checkpoint

The EveryVoice system of the listening test is a FastSpeech2 + HiFi-GAN model trained per language. For the Open Bible
languages the checkpoints exist (`multilingual-tts/EveryVoice-OpenBible-<Language>`); Japanese, Korean and Indonesian have
no Open Bible audio, so they are trained here on a single-speaker studio corpus each, with the recipe of the Open Bible
models ([open-bible-models](https://github.com/davidguzmanr/open-bible-models), `jobs/FastSpeech/`, commit `0b334b0`).

| Language | Corpus | Speaker | Kept | Hours | Rate | Text given to EveryVoice | Licence |
|---|---|---|---:|---:|---:|---|---|
| Japanese | JSUT 1.1 (`data/jsut_ver1.1.zip`) | 1 female | 7,661 / 7,696 | 10.18 | 48 kHz | katakana from `vits/kana.py` (82 symbols) | research / non-commercial |
| Korean | KSS (`Bingsu/KSS_Dataset`) | 1 female | 12,854 / 12,854 | 12.86 | 44.1 kHz | `expanded_script` as jamo, NFD (65 symbols) | CC BY-NC-SA 4.0 |
| Indonesian | INDspeech_NEWS_TTS, `indspeech_news_tts_120_MOS_source`, train | 1 female | 1,972 / 1,972 | 1.89 | 16 kHz | transcript as is (51 letters) | CC BY-NC-SA 4.0 |

None of the 34 listening-test sentences per language (`audios/<Language>/ground-truth/metadata.csv`) occurs in its training
corpus; `prepare_data.py` checks this on every run and would drop any that did. None of the corpora may be redistributed, so
the audio and the prepared data stay out of git.

## Corpus notes

**Japanese (JSUT).** All nine subsets. Drops the same 35 utterances as the Japanese VITS (4 over 15 s, 31 with characters
pyopenjtalk cannot read), so both Japanese systems train on the same 7,661 utterances.

**Korean (KSS).** The text is `expanded_script`, where numbers and Latin acronyms are already spelled out in Hangul
(IMF -> 아이엠에프); `original_script` keeps them as digits and letters. The dataset's own `decomposed_script` column is not
used: 22 of its rows are broken (e.g. 의미ᅡᆸ니까), so the jamo are computed with NFD instead. 12,853 files are mono; one
is stereo with different channels and is downmixed.

**Indonesian (INDspeech).** All ten configs on the Hub are the same speaker and the same 16 kHz recordings (byte-identical
audio); they differ only in which utterances they hold:

| Config | Train | Test | Use |
|---|---:|---:|---|
| `indspeech_news_tts_120_MOS_*` | 1,972 (120-minute list, 1.89 h) | 40 (MOS list) | **this one**: the corpus' TTS setup; the test split is where the Indonesian ground truth comes from, so only train is used |
| `indspeech_news_tts_{12,30,60}_MOS_*` | 200 / 500 / 1,000 | same 40 | subsets of the 120-minute list |
| `indspeech_news_tts_ZR_ZR_*` | 1,860 | 150 | ZeroSpeech split; its train has 38 of the 40 MOS sentences and would leak the ground truth into training |

`_source` and `_seacrowd_sptext` hold identical audio and text in two schemas. The text has no digits.

## Text front ends

EveryVoice is trained on characters, as in the Open Bible models, and builds its vocabulary from the symbols in the
transcripts. That works for alphabetic scripts but not for the raw Japanese and Korean text:

- **Japanese:** JSUT has 2,723 distinct kanji/kana, half of them seen fewer than 10 times, and a kanji is read differently
  from word to word (学生 ガクセー, 出生率 シュッショーリツ). `vits/kana.py` (pyopenjtalk) writes the katakana pronunciation
  instead, with `、。？！` mapped to `,.?!`: 82 symbols.
- **Korean:** KSS uses 1,226 distinct syllables, 488 of them seen fewer than 10 times, and a test sentence can contain a
  syllable never seen in training. Decomposing into conjoining jamo (Unicode NFD) leaves 65 symbols, and initial and final
  consonants stay distinct (ᄀ vs ᆨ). EveryVoice's tokenizer is a regex over the symbol list, so each jamo is one token
  (checked: a 47-code-point sentence gives 47 tokens), provided the symbol list holds the jamo and not the syllables the
  wizard writes (see below). **NFC normalization undoes this**, so it must stay off in the wizard.
- **Indonesian:** none; case is kept, as in the pilot models.

## Prepare the data

Env `EveryVoice-env` (everyvoice 0.3.1, torch 2.3.1) plus `pyopenjtalk==0.4.1` for Japanese. pyopenjtalk has no Alliance
wheel, so pip builds it from source; nothing else in the env changes. Its first call downloads the dictionary, so run the
Japanese preparation on a login node.

```bash
module load python/3.10.13
module load StdEnv/2023 scipy-stack/2023b
module load gcc arrow/23.0.1
module load cuda/12.2
module load rust/1.85.0
source /home/davidguz/scratch/environments/EveryVoice-env/bin/activate
pip install pyopenjtalk==0.4.1                                         # once, for Japanese

python everyvoice-tts/prepare_data.py --language Japanese Korean Indonesian
```

Writes `data/EveryVoice/<Language>/` (git-ignored): `wavs/` (mono 16-bit wav at the corpus' rate; JSUT files are hard links
to `data/jsut_ver1.1/`), `metadata.psv` (`basename|text|speaker|language`) and `transcripts.csv` (every utterance with its
source text, training text, duration, kept or why not). JSUT must be unzipped into `data/jsut_ver1.1/` first. KSS and
INDspeech are downloaded into `data/KSS/` and `data/INDspeech/` if missing (INDspeech is private: `hf auth login` first, with
`HF_HOME` pointing at the token). Existing wavs are kept on a rerun unless `--overwrite` is given. Run time: about 1.5 min for
Korean, 40 s for Japanese, 10 s for Indonesian.

## Wizard projects (`everyvoice new-project`)

`EveryVoice-<Language>/` are the wizard's projects, made from `data/EveryVoice/<Language>/wavs` and `metadata.psv` (psv,
characters, no text transformation). They are git-ignored, so the config changes below exist only on disk, and rerunning
the wizard would undo them. The wizard rewrites the filelist as `<Corpus>-filelist.psv`
(`basename|language|speaker|characters|phones`, speaker `speaker_0`, language `und`). The `phones` column is an `und` g2p guess and is not used, since the models train on characters. The sample rate the
wizard asks for is not written into the config: preprocessing reads each file's own rate and resamples it to 22,050 Hz,
as for the pilot. Apart from the paths, the configs are byte-identical to the pilot's (checked against
`multilingual-tts/EveryVoice-OpenBible-Yoruba`), except for two changes made after the wizard:

- **Korean symbol list.** The wizard builds the symbol list from Unicode grapheme clusters, and in NFD text a cluster is a
  whole syllable (ᄀ+ᅡ = 가), so `KSS_characters` came out as 1,226 syllables. The tokenizer matches symbols longest
  first, so the text would have been tokenized into syllables again. `KSS_characters` is now the 65 jamo of the filelist
  (the wizard's version is not kept). Every filelist line now tokenizes into one token per code point, with no unknown
  symbols, for all three languages.
- **Checkpointing** (`everyvoice-text-to-spec.yaml`, `everyvoice-spec-to-wav.yaml`, all three): `ckpt_steps: 5000`,
  `ckpt_epochs: null` instead of a checkpoint every epoch. See below.

Indonesian keeps upper case. Lowercase is not needed: the pilot models kept case too (e.g. Yoruba and Vietnamese have
upper-case symbols).

## Training (`jobs/EveryVoice-Open-Bible-<Language>.sh`)

These are the pilot's job scripts with the Killarney env and paths: 2 L40S, DDP, preprocess with `max_audio_length=15` and
`train_split=1.0`, validation = the first 511 training utterances, 250k text-to-spec steps (batch 32 per GPU), vocoder
matching, and 100k HiFi-GAN fine-tuning steps from `checkpoints/hifigan_universal_v1_everyvoice.ckpt`. Every pilot
checkpoint on the Hub is at exactly 250k / 100k steps; Lingala, the smallest pilot dataset (12.9k utterances), got there
with `max_epochs=2000`.

- **`max_epochs=10000`** for both stages. Lightning stops at whichever of `max_steps` / `max_epochs` comes first, and one
  epoch is about N/64 steps. With the configs' `max_epochs: 1000`, training would stop at ~120k steps for JSUT, ~200k for
  KSS and ~31k for INDspeech, and the INDspeech vocoder at ~31k.
- **Checkpoint every 5,000 steps.** Saving every epoch would mean ~8,000 text-to-spec saves (219 MB each) and ~3,200
  vocoder saves (988 MB each) for INDspeech. This changes only how often weights are saved, not training; `last.ckpt` is
  still written at 250k / 100k.
- Epoch-based settings still scale with corpus size: `attn_bin_loss_warmup_epochs: 100` is ~38k steps for Yoruba, ~20k for
  KSS and Lingala, ~12k for JSUT and ~3k for INDspeech. This difference was already present among the pilot languages,
  so it was left as is.
- The script is not resumable: if it hits the 2-day limit, the rerun preprocesses again and trains from step 0.

Runs (December 2026, Killarney): all three reached 250k / 100k steps; whole jobs 18 h 17 min (JSUT), 12 h 22 min (KSS),
13 h 34 min (INDspeech).

## Models on the Hub (`upload_hf.py`, `test_card.py`)

| Language | Repo |
|---|---|
| Japanese | [davidguzmanr/EveryVoice-JSUT-Japanese](https://huggingface.co/davidguzmanr/EveryVoice-JSUT-Japanese) |
| Korean | [davidguzmanr/EveryVoice-KSS-Korean](https://huggingface.co/davidguzmanr/EveryVoice-KSS-Korean) |
| Indonesian | [davidguzmanr/EveryVoice-INDspeech-Indonesian](https://huggingface.co/davidguzmanr/EveryVoice-INDspeech-Indonesian) |

Each repo has `feature_prediction.ckpt` and `vocoder.ckpt` (the two `last.ckpt`), `config/`, `code/` (`prepare_data.py`,
the Slurm job without its `#SBATCH --mail-*` lines, and `kana.py` for Japanese) and a model card whose Python snippet is
complete: download, the language's text front end, a check against the training vocabulary, and synthesis. The training
filelists are not uploaded (corpus transcripts). `upload_hf.py` stops if the checkpoints disagree with what the card says
(steps, batch, learning rates, audio features, symbol table) or if the code in `code/` is not committed and pushed.

```bash
python everyvoice-tts/upload_hf.py --language Japanese Korean Indonesian --dry_run   # cards in checkpoints/hf-<repo>/
python everyvoice-tts/upload_hf.py --language Japanese Korean Indonesian             # one commit per repo
# run a card's snippet as written: before upload from local checkpoints, afterwards from the Hub
python everyvoice-tts/test_card.py --card checkpoints/hf-EveryVoice-KSS-Korean/README.md --local everyvoice-tts/EveryVoice-Korean --out /tmp/kss "저는 학생입니다."
python everyvoice-tts/test_card.py --repo_id davidguzmanr/EveryVoice-KSS-Korean --out /tmp/kss "저는 학생입니다."
```

Run both on a compute node (they load the checkpoints). Intelligibility of the 34 listening-test sentences (the cards'
snippet, Whisper large-v3-turbo, CER): Japanese median 3.2% (katakana), Korean 13.2% (syllables), Indonesian 1.7%
(letters; 0.9% without the transcripts where Whisper writes numbers as digits). Korean is the weak one, and not because
of the front end: on 20 KSS training sentences its median CER is 0%, as for the real recordings. KSS's sentences are short
(0.8-9 s, 3.6 s on average) and the test sentences are longer news and FLEURS sentences.

## Open issues before synthesis

- **Synthesis front end.** The listening-test sentences must go through the same front end as the training text:
  `vits/kana.py` for Japanese, NFD for Korean. `src/synthesis/everyvoice_tts.py` passes the text as is, so it needs this
  added (the cards' `front_end` and `synthesize` are the reference), and `--repo-id` pointing at the new repos (its
  default `multilingual-tts/EveryVoice-OpenBible-<Language>` does not exist for these languages). In the listening-test
  sentences the front ends leave out only quotation marks, middle dots and parentheses (Korean, Indonesian): no digits or
  Latin letters.
- **EveryVoice version: use 0.3.1-0.4.1, not 0.5.0.** EveryVoice 0.3.1 in this env writes FastSpeech2 model version 1.2
  and HiFi-GAN 1.0, the same versions as the pilot checkpoints (read from their `model_info`). 0.4.1 (the Mila synthesis
  env `Multilingual-MOS-everyvoice`) also has model version 1.2: it reads the checkpoints as they are, builds the same
  symbol table, and gives the same audio (checked for all three, waveform correlation 0.999-1.000 on GPU). 0.5.0 (model
  version 1.3) converts 1.2 checkpoints by rebuilding their symbol table without the 12 built-in symbols that 0.3.1
  puts first (`\x80`, space, `<SEMICOL>`, `<HYPHEN>`, `<PERIOD>`, `<COLON>`, `<COMMA>`, `<PAREN>`, `<QUOTE>`, `<EXCL>`,
  `<QINT>`, `<EPS>`), so every embedding row is attributed to the wrong symbol: Japanese and Korean load but are
  gibberish (Whisper: ぜいわほゆるぜやおもむせきぜ for 東京の天気は晴れです), Indonesian fails to load (its letters are in both
  the characters and the unused phones lists, so the rebuilt table is longer than the embedding). The cards pin
  `everyvoice>=0.3.1,<0.5` and their snippet stops on 0.5. The `except ImportError` 0.5.0 branch in
  `src/synthesis/everyvoice_tts.py` should become the same guard. This is probably an EveryVoice bug worth reporting
  upstream (the 1.2 -> 1.3 conversion assumes 0.4.x-style symbol tables).
- **Indonesian is small and narrow-band.** 1.9 h, against 10-13 h for Japanese and Korean, and 16 kHz, below the 22,050 Hz
  the Open Bible EveryVoice models used, so its output has no content above 8 kHz whatever the output rate. Expect a weaker
  model; for the listening test that is not a problem in itself, but it should be noted with the results.
- **Licences.** JSUT: research and non-commercial use, no redistribution. KSS and INDspeech: CC BY-NC-SA 4.0 (INDspeech
  public copies only with the authors' permission). The model cards state these licences, not the CC BY-SA of the Open
  Bible EveryVoice cards, and no corpus audio or text is uploaded.
