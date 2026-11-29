# Multilingual MOS

An open listener-rated MOS corpus for TTS in low-resource and non-English languages, meant to train
multilingual MOS predictors and to seed a multilingual track at VoiceMOS 2027. Each clip gets two 1-5
ratings, **naturalness** and **intelligibility** (does the audio say exactly the shown text), from 5
listeners recruited on Upwork and working in HumanSignal (Label Studio).

Study plan, candidate languages, sources and budget: [listening-study/README.md](listening-study/README.md).
Survey of existing MOS datasets: [mos-datasets/](mos-datasets/).

## Status

| Language | Clips | Sentences | Systems (incl. ground truth) | Ground-truth datasets |
|---|---:|---:|---:|---|
| Hausa | 304 | 38 | 8 | Common Voice, FLEURS, WaxalNLP |
| Swahili | 306 | 34 | 9 | Common Voice, FLEURS, WaxalNLP |
| Yoruba | 306 | 34 | 9 | Common Voice, FLEURS, WaxalNLP |

These three are being annotated (November 2026); the rest of the 14 planned languages follow. Systems are
fully crossed with sentences, and every listener rates every clip of their language. The TTS systems are
ElevenLabs, Gemini, OmniVoice, VITS (MMS-TTS) and EveryVoice in every language, plus language-specific
ones (Fish S2-Pro, Higgs TTS 3, VoxCPM2, Sunbird Orpheus).

Audio lives on Hugging Face at
[davidguzmanr/multilingual-mos-listening-test](https://huggingface.co/datasets/davidguzmanr/multilingual-mos-listening-test);
survey URLs are pinned to commit `a6ea421b`. This repo tracks code and metadata only (`audios/**/metadata.csv`).

## Pipeline

| Step | Script |
|---|---|
| Download source corpora (Common Voice, FLEURS, Open Bible) | [listening-study/tools/](listening-study/tools/) |
| Pick reference voices for the voice-cloning systems | [src/synthesis/references.py](src/synthesis/references.py) |
| Sample sentences + ground-truth audio behind quality gates (level, noise, DNSMOS, ASR match) | `src/<Language>/sampler.py` |
| Synthesize with each system | [src/synthesis/](src/synthesis/), Slurm jobs in [jobs/](jobs/) |
| Listen to everything side by side | [src/synthesis/make_listening_page.py](src/synthesis/make_listening_page.py) |
| Proxy scores before the survey (UTMOS, omniASR CER) | [src/proxy_scores.py](src/proxy_scores.py), [src/plot_proxy_distributions.py](src/plot_proxy_distributions.py) |
| Upload audio to Hugging Face | [src/hf_upload.py](src/hf_upload.py) |
| Build the HumanSignal projects and the annotator tutorial | [listening-study/surveys/](listening-study/surveys/), [listening-study/tutorial/](listening-study/tutorial/) |
| Per-annotator quality control of the exports | [src/annotation_qc.py](src/annotation_qc.py) |
| Send annotations back to an annotator (reject + requeue) or reset an annotator | [src/humansignal_reject.py](src/humansignal_reject.py), [src/humansignal_reset_annotator.py](src/humansignal_reset_annotator.py) |

Conda envs for the TTS systems: [listening-study/environments/](listening-study/environments/). HumanSignal
exports (`data/annotations/`) and QC outputs (`data/annotation-qc/`) are not tracked, since they still hold
annotator emails; ratings will be released with hashed rater IDs.

```bash
python src/annotation_qc.py --language Hausa    # per-annotator report + data/figures/annotation-qc/Hausa.png
```
