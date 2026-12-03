# HumanSignal surveys per language

One HumanSignal (Label Studio) project per language. Each task is one clip: the reference text, the audio player and
the two 1-5 questions (naturalness, intelligibility). Instructions, question wording and hover hints are exactly those
of the annotator tutorial in [../tutorial/](../tutorial/): both builders import them from
[../survey_text.py](../survey_text.py), so there is one place to change them.

The Yoruba, Swahili and Hausa folders are the surveys as deployed in November 2026 and are kept exactly as they were:
shorter instructions and the earlier intelligibility labels (`1 - Hardly any` ... `5 - Every word`), which 4 of 14
annotators read backwards as "hardly any problems". Starting with three languages was meant to surface issues like
this one. Languages added later get the current text: labels that carry their own direction (`1 - Mostly wrong` ...
`5 - Every word correct`) and instructions that say 5 is the best score and 1 the worst and repeat the definition of
each score. `build_surveys.py` does not overwrite an existing language folder unless `--overwrite` is given.

| Language | Wording | Tasks | Sentences | Systems (incl. ground truth) | Audio | Datasets |
|---|---|---:|---:|---:|---:|---|
| Yoruba | November 2026 | 306 | 34 | 9 | 35 min | Common Voice, FLEURS, WaxalNLP |
| Swahili | November 2026 | 306 | 34 | 9 | 38 min | Common Voice, FLEURS, WaxalNLP |
| Hausa | November 2026 | 304 | 38 | 8 | 37 min | Common Voice, FLEURS, WaxalNLP |
| Hindi | current | 306 | 34 | 9 | 38 min | Common Voice, FLEURS, IndicVoices-R |
| Vietnamese | current | 306 | 34 | 9 | 34 min | Common Voice, FLEURS, FOSD |
| Japanese | current | 306 | 34 | 9 | 33 min | Common Voice, FLEURS, Kokoro |
| Korean | current | 306 | 34 | 9 | 41 min | Common Voice, FLEURS, TAPS |
| Indonesian | current | 306 | 34 | 9 | 33 min | Common Voice, FLEURS, INDspeech |

Every sentence is read by every system of its language, so systems are fully crossed with sentences. Audio is served
from the Hugging Face dataset [davidguzmanr/multilingual-mos-listening-test](https://huggingface.co/datasets/davidguzmanr/multilingual-mos-listening-test),
with every URL pinned to the commit that holds that language's audio (`resolve/<sha>/...`: `a6ea421b` for Yoruba, Swahili
and Hausa, `846c3046` for the five languages added in December 2026), so regenerating clips under the same names later
cannot change what annotators hear. Ground-truth clips from Common Voice, WaxalNLP and FOSD are mp3, Kokoro flac, the
rest wav. At about 25-30 s per clip plus the second question, one annotator needs roughly 2.5-3.5 hours per language.

## Files

- `build_surveys.py` builds everything below from `clips.csv` (the dataset's root file, one row per clip with its pinned
  URL; `--refresh` downloads it again from the pinned commit `3c299c17`). Checks: every URL pinned to its language's
  audio commit, every sentence present for every system, identical reference text across systems, no empty text. Tasks
  are shuffled with seed 42, the same for all annotators of a language; `task_uid` is `<lang code>-<0001...>` in that order.
- `<Language>/labeling_config.xml`: the labeling interface (identical for the languages of a wave; the December
  languages have the same file as [../tutorial/labeling_config.xml](../tutorial/labeling_config.xml)).
- `<Language>/tasks.json`: the tasks to import. Task data holds only `task_uid`, `instructions_html`, `reference_text`
  and `audio_url`; the system name never appears in what annotators see in the labeling view. It is part of the
  audio URL, which is visible in the Data Manager, so give annotators the Annotator role only.
- `<Language>/tracking.csv`: `task_uid` -> `clip_id`, `dataset`, `system`, `duration_s`, `audio_url`. Join it with the
  exported annotations on `task_uid` (the export's `data.task_uid`).

```
python listening-study/surveys/build_surveys.py                     # every language without a folder yet
python listening-study/surveys/build_surveys.py --languages Hindi Vietnamese Japanese Korean Indonesian --refresh
python listening-study/surveys/build_surveys.py --api-key TOKEN     # also create the projects and import the tasks
python listening-study/surveys/build_surveys.py --languages Hausa --overwrite   # rebuild a deployed folder (changes the record)
```

## Setting up a project by hand

1. Create a project named after the language and paste `<Language>/labeling_config.xml` into Settings > Labeling
   Interface (Code view). Check in the preview that the options show no hotkey superscripts and that hovering an option
   shows its hint.
2. Import `<Language>/tasks.json` (Import > Upload files). Open one task and play the audio; the first task of each
   language is a quick check that the pinned URLs load.
3. Settings > Quality: overlap of annotations = 5 annotations per task, for 100% of tasks, so all five annotators
   rate every clip. Settings > Annotation: task sampling "Sequential" keeps the shuffled order identical for all
   annotators; "Uniform" gives each annotator a different random order, which averages out order effects. Either is
   fine; pick one and note it.
4. Add the five annotators with the Annotator role, after they have completed the tutorial project.
5. Export as CSV or JSON when done and join with `tracking.csv` on `task_uid`.
