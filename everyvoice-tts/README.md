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
  (checked: a 47-code-point sentence gives 47 tokens). **NFC normalization undoes this**, so it must stay off in the wizard.
- **Indonesian:** none; lowercase in the wizard.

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

## Wizard answers (`everyvoice new-project`)

| Question | Japanese | Korean | Indonesian |
|---|---|---|---|
| wavs directory | `data/EveryVoice/Japanese/wavs` | `data/EveryVoice/Korean/wavs` | `data/EveryVoice/Indonesian/wavs` |
| filelist / format | `data/EveryVoice/Japanese/metadata.psv`, psv | `.../Korean/metadata.psv`, psv | `.../Indonesian/metadata.psv`, psv |
| sample rate | 48000 | 44100 | 16000 |
| text representation | characters | characters | characters |
| speaker / language column | yes: `speaker`, `language` | same | same |
| text transformations | none needed | **none: not NFC** (it recomposes the jamo into syllables) | Lowercase |

All three filelists were read back with EveryVoice's own readers (`generic_psv_filelist_reader` and the wizard's
`read_unknown_tabular_filelist`): headers as above, every listed wav present, Korean jamo intact.

## Open issues before training and synthesis

- **Synthesis front end.** The listening-test sentences must go through the same front end as the training text:
  `vits/kana.py` for Japanese, NFD for Korean. `src/synthesis/everyvoice_tts.py` passes the text as is, so it needs this
  added, and `--repo-id` pointing at the new checkpoints (its default `multilingual-tts/EveryVoice-OpenBible-<Language>`
  does not exist for these languages).
- **EveryVoice version.** This env has everyvoice 0.3.1; the Open Bible checkpoints were trained with 0.4.x (FastSpeech2
  model version 1.2) and the Mila synthesis env `Multilingual-MOS-everyvoice` runs 0.4.1. 0.4.1 upgrades older checkpoints
  automatically when it loads them, so a 0.3.1 checkpoint should synthesize there, but the recipe then differs from the
  pilot models in the EveryVoice version. 0.4.1 needs torch 2.7.1, which the Alliance wheelhouse has for Python 3.11-3.13
  (not 3.10), so matching the pilot would mean a new Python 3.11 env.
- **Indonesian is small and narrow-band.** 1.9 h, against 10-13 h for Japanese and Korean, and 16 kHz, below the 22,050 Hz
  the Open Bible EveryVoice models used, so its output has no content above 8 kHz whatever the output rate. Expect a weaker
  model; for the listening test that is not a problem in itself, but it should be noted with the results.
- **Licences.** JSUT: research and non-commercial use, no redistribution. KSS and INDspeech: CC BY-NC-SA 4.0 (INDspeech
  public copies only with the authors' permission). If the checkpoints are uploaded, their model cards must state these
  licences, not the CC BY-SA of the Open Bible EveryVoice cards.
