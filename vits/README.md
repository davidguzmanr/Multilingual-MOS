# VITS for languages without an MMS checkpoint

Meta's MMS-TTS has no Japanese model, so the Japanese VITS system of the listening test is trained here on
[JSUT 1.1](https://sites.google.com/site/shinnosuketakamichi/publication/jsut) (one female speaker, studio, 48 kHz,
7,696 utterances, 10.3 h) with the recipe of the Open Bible VITS models
([open-bible-models](https://github.com/davidguzmanr/open-bible-models), `VITS-TTS/` and `jobs/VITS/`, commit `0b334b0`).

| File | What it does |
|---|---|
| `train_vits.py`, `preprocess_open_bible_audio.py` | copies of the open-bible-models scripts (Coqui TTS VITS, character input, speaker table; resampling to 22,050 Hz mono); `train_vits.py` has one fix, for resuming (below) |
| `kana.py` | Japanese text front end: kanji/kana -> katakana as pronounced (pyopenjtalk), `、。？！` -> `,.?!` |
| `prepare_jsut.py` | JSUT -> `data/JSUT-VITS/metadata.csv` (`audio_file\|text\|speaker_id`) and `transcripts.csv` for review |
| `train_Japanese.sh` | Slurm job: resample into `$SLURM_TMPDIR`, then train (2 x L40S, global batch 64, 250k steps, fp16, no eval) |
| `synthesize.py` | listening-test sentences -> `audios/<Language>/<System>/`, same layout and metadata as `src/synthesis/` |
| `upload_hf.py` | checkpoint + model card + this code -> [davidguzmanr/VITS-JSUT-Japanese](https://huggingface.co/davidguzmanr/VITS-JSUT-Japanese) |

## What differs from the Open Bible recipe

Only the input text. `train_vits.py` builds its vocabulary from every letter in the transcripts. For the Open Bible languages
that is 38-92 symbols, each seen thousands of times (Devanagari writes its vowels, the Arabic text is fully vowelled). JSUT
has 2,723 distinct characters, half of them seen fewer than 10 times, and a kanji is read differently from word to word
(学生 ガクセー, 出生率 シュッショーリツ, 実行 ジッコー, 行儀 ギョーギ). `kana.py` converts every transcript to its katakana
pronunciation (82 symbols), and `synthesize.py` converts the listening-test sentences with the same function.
`、` and `。` become `,` and `.`, because the recipe's punctuation list is ASCII and Japanese has no spaces, so these marks are
the only phrase boundaries.

One fix in `train_vits.py`, for resuming only. On a resume, trainer 0.0.36 restores the step counter, but it reloads
`config.json` from the run folder and loops over all the epochs again. A requeued job therefore trained another full
`--target_steps`, and with 5 checkpoints kept the one at the target step was deleted. The smoke test showed it: target 400,
resumed at 240, stopped at 720. The copy now sets the epoch count after a resume to what is left of `--target_steps`. A run
that is never interrupted trains exactly as before. The Open Bible runs had the same problem whenever they were requeued.

`prepare_jsut.py` keeps 7,661 of the 7,696 utterances (10.18 h): 4 are longer than 15 s (the Open Bible data were capped at
15 s) and 31 contain characters pyopenjtalk cannot read (rare kanji, lone letters such as Ａ君). None of the 34 Japanese
listening-test sentences occurs in JSUT.

## Setup

Env `CoquiTTS` (Coqui TTS 0.22.0, editable from `open-bible-models/VITS-TTS/TTS`; trainer 0.0.36; torch 2.10; numpy 1.22.0)
plus pyopenjtalk. Use `pyopenjtalk` 0.4.1, not `pyopenjtalk-plus` (which needs numpy >= 1.24 and would upgrade numpy past what
TTS 0.22 pins). It builds from source; compile with GCC 8.4, since the env's `libstdc++` stops at GLIBCXX_3.4.26 and the
system GCC 11 produces an extension that fails to import:

```bash
G=/cvmfs/ai.mila.quebec/apps/arch/distro/gcc/8.4.0
PATH=$G/bin:$PATH CC=$G/bin/gcc CXX=$G/bin/g++ ~/scratch/.conda/envs/CoquiTTS/bin/pip install --no-cache-dir pyopenjtalk==0.4.1
python vits/kana.py "木曜日、停戦会談は、何の進展もないまま終了しました。"   # first call downloads the dictionary (needs internet)
```

## Run

```bash
conda activate CoquiTTS
python vits/prepare_jsut.py                                   # data/jsut_ver1.1 (unzipped) -> data/JSUT-VITS/
sbatch vits/train_Japanese.sh                                 # checkpoints/VITS-Japanese/vits_japanese-<date>-<hash>/
tensorboard --logdir checkpoints/VITS-Japanese
python vits/synthesize.py --language Japanese --checkpoint checkpoints/VITS-Japanese/<run>/checkpoint_250000.pth
python vits/upload_hf.py --checkpoint checkpoints/VITS-Japanese/<run>/checkpoint_250000.pth --dry_run   # then without
```

The released model is [davidguzmanr/VITS-JSUT-Japanese](https://huggingface.co/davidguzmanr/VITS-JSUT-Japanese)
(`checkpoint_250000.pth` of run `vits_japanese-December-01-2026_03+03AM-28397a5`, uploaded 2026-12-02). Its card has
inference code that includes the kana front end, tested from a clean install. It reproduces the clips in
`audios/Japanese/VITS/`: identical with TTS 0.22.0, correlation 0.9999 with coqui-tts 0.28.0.

The job resumes from the newest checkpoint under its output folder when resubmitted after a preemption or the 2-day limit.
Smoke test on one GPU (separate output folder, so the full run does not resume from it):

```bash
TARGET_STEPS=400 GLOBAL_BATCH=32 SAVE_STEP=200 PRINT_STEP=50 OUT=checkpoints/VITS-Japanese-smoke bash vits/train_Japanese.sh
```

## Licence

JSUT audio may be used for research and non-commercial purposes and may not be redistributed. `data/jsut_ver1.1/`,
`data/JSUT-VITS/` and `checkpoints/` stay out of git. Upload the checkpoint with `upload_hf.py`, not open-bible-models'
`upload_vits.py` (its card names the Open Bible data and CC BY-SA and leaves out the kana front end). The Hub card
releases the model for research and non-commercial use only (`license: other`). The synthesized clips are model output,
released under the study's terms.
