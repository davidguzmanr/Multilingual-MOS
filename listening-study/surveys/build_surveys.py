"""Build the HumanSignal (Label Studio) survey for each language of the listening study.

One project per language. Every task is one clip: the reference text, the audio and the two 1-5 questions
(naturalness, intelligibility) with the instructions, question wording and hover hints of the annotator
tutorial: both builders import them from listening-study/survey_text.py, so there is one place to change them.
The instructions at the top of every task say that 5 is the best score and 1 the worst and repeat the
definition of each score.

The Yoruba, Swahili and Hausa folders are the surveys as deployed in November 2026, with shorter instructions and
the earlier intelligibility labels ("1 - Hardly any" ... "5 - Every word", read backwards by some annotators).
They are the record of what those annotators saw, so an existing <Language>/ folder is not overwritten unless
--overwrite is given. Languages added later get the current wording from survey_text.py.

Stimuli come from the Hugging Face dataset davidguzmanr/multilingual-mos-listening-test. Its root clips.csv
has one row per clip (language, system, dataset, clip_id, text, duration, URL) with URLs pinned to the commit
that holds that language's audio (AUDIO_SHAS: one commit per upload wave), so the surveys keep working if clips
are regenerated later under the same names. A copy is kept here as clips.csv; --refresh downloads it again from
the pinned commit CLIPS_SHA.

Per language this writes surveys/<Language>/:
    labeling_config.xml   paste into the project's labeling interface (same for every language of a wave)
    tasks.json            import into the project; blind (no system name in what annotators see)
    tracking.csv          task_uid -> clip_id, dataset, system, URL; join with the exported annotations

    python listening-study/surveys/build_surveys.py                       # every language without a folder yet
    python listening-study/surveys/build_surveys.py --languages Hindi Vietnamese Japanese Korean Indonesian --refresh
    python listening-study/surveys/build_surveys.py --refresh             # re-download clips.csv first
    python listening-study/surveys/build_surveys.py --api-key TOKEN       # also create the projects and import the tasks
    python listening-study/surveys/build_surveys.py --languages Hausa --overwrite   # rebuild a deployed folder (changes the record)
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import urllib.request
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # listening-study/, for survey_text
from survey_text import LABELING_CONFIG, instructions_html  # noqa: E402

HERE = Path(__file__).resolve().parent
HF_REPO = "davidguzmanr/multilingual-mos-listening-test"
WAVE1 = "a6ea421b24215d966c5e596673c4d45898938175"       # 2026-11-25: Yoruba, Swahili, Hausa audio
WAVE2 = "846c304677c48f30853fccf666cd3da0b6aa2512"       # 2026-12-03: Hindi, Vietnamese, Japanese, Korean, Indonesian audio
AUDIO_SHAS = {"Yoruba": WAVE1, "Swahili": WAVE1, "Hausa": WAVE1,
              "Hindi": WAVE2, "Vietnamese": WAVE2, "Japanese": WAVE2, "Korean": WAVE2, "Indonesian": WAVE2}   # every URL of a language must point at its commit
CLIPS_SHA = "3c299c175a0608a52a7bc53221b39d21d28621cf"   # commit whose clips.csv holds all languages, pinned as in AUDIO_SHAS
CLIPS_URL = f"https://huggingface.co/datasets/{HF_REPO}/resolve/{CLIPS_SHA}/clips.csv"
LANGUAGES = {"Yoruba": "yo", "Swahili": "sw", "Hausa": "ha", "Hindi": "hi", "Vietnamese": "vi", "Japanese": "ja", "Korean": "ko", "Indonesian": "id"}
SEED = 42
DEFAULT_BASE_URL = "https://app.humansignal.com"

def load_clips(refresh: bool) -> list[dict]:
    """Read clips.csv (download it from the pinned commit if missing or --refresh) and check it."""
    path = HERE / "clips.csv"
    if refresh or not path.exists():
        print(f"downloading {CLIPS_URL}")
        with urllib.request.urlopen(CLIPS_URL, timeout=60) as r:
            path.write_bytes(r.read())
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    need = {"language", "system", "dataset", "clip_id", "text", "duration_s", "url"}
    assert need <= set(rows[0]), f"clips.csv is missing columns: {need - set(rows[0])}"
    bad = [r["url"] for r in rows if f"/resolve/{AUDIO_SHAS.get(r['language'], '?')}/" not in r["url"]]
    assert not bad, f"{len(bad)} URLs are not pinned to their language's audio commit, e.g. {bad[0]}"
    assert all(r["text"].strip() for r in rows), "empty reference text"
    for lang in LANGUAGES:
        sub = [r for r in rows if r["language"] == lang]
        per_sentence = Counter(r["clip_id"] for r in sub)
        n_sys = len({r["system"] for r in sub})
        assert set(per_sentence.values()) == {n_sys}, f"{lang}: not every sentence has all {n_sys} systems"
        texts = {}
        for r in sub:
            assert texts.setdefault(r["clip_id"], r["text"]) == r["text"], f"{lang} {r['clip_id']}: text differs between systems"
    return rows


def build_language(lang: str, rows: list[dict], out_dir: Path) -> list[dict]:
    """Shuffle this language's clips with a fixed seed and write config, tasks and tracking CSV."""
    code = LANGUAGES[lang]
    clips = sorted((r for r in rows if r["language"] == lang), key=lambda r: (r["clip_id"], r["system"]))
    random.Random(SEED).shuffle(clips)
    instructions = instructions_html(lang)
    tasks, tracking = [], []
    for i, r in enumerate(clips, 1):
        uid = f"{code}-{i:04d}"
        tasks.append({"data": {"task_uid": uid, "instructions_html": instructions,
                               "reference_text": r["text"], "audio_url": r["url"]}})
        tracking.append({"task_uid": uid, "clip_id": r["clip_id"], "dataset": r["dataset"], "system": r["system"],
                         "duration_s": r["duration_s"], "audio_url": r["url"]})
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "labeling_config.xml").write_text(LABELING_CONFIG, encoding="utf-8")
    (out_dir / "tasks.json").write_text(json.dumps(tasks, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(out_dir / "tracking.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(tracking[0]))
        w.writeheader()
        w.writerows(tracking)
    systems = Counter(r["system"] for r in clips)
    minutes = sum(float(r["duration_s"]) for r in clips) / 60
    print(f"{lang}: {len(tasks)} tasks, {len({r['clip_id'] for r in clips})} sentences x {len(systems)} systems, "
          f"{minutes:.0f} min of audio -> {out_dir.relative_to(HERE.parent.parent)}/")
    return tasks


def create_project_and_import(lang: str, tasks: list[dict], api_key: str, base_url: str) -> None:
    """Create a HumanSignal project with the labeling config and import the tasks (same API as the pilot)."""
    import requests

    base = base_url.rstrip("/")
    headers = {"Authorization": f"Token {api_key}", "Content-Type": "application/json"}
    r = requests.post(f"{base}/api/projects", headers=headers, timeout=30,
                      json={"title": f"Multilingual MOS - {lang}", "label_config": LABELING_CONFIG,
                            "description": f"Blind two-question MOS listening test, {lang}. {len(tasks)} clips, "
                                           f"audio pinned to {HF_REPO}@{AUDIO_SHAS[lang][:8]}, shuffle seed {SEED}."})
    r.raise_for_status()
    pid = r.json()["id"]
    r = requests.post(f"{base}/api/projects/{pid}/import", headers=headers, json=tasks, timeout=300)
    r.raise_for_status()
    print(f"  {lang}: project {base}/projects/{pid}/ created, {r.json().get('task_count', len(tasks))} tasks imported")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--languages", nargs="+", choices=list(LANGUAGES), default=list(LANGUAGES))
    ap.add_argument("--refresh", action="store_true", help="re-download clips.csv from the pinned commit")
    ap.add_argument("--api-key", help="HumanSignal API token: also create one project per language and import the tasks")
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--overwrite", action="store_true",
                    help="rebuild a <Language>/ folder that already exists (the deployed surveys are kept as a record)")
    a = ap.parse_args()
    rows = load_clips(a.refresh)
    print(f"clips.csv: {len(rows)} stimuli ({CLIPS_SHA[:8]}), audio pinned per language to {HF_REPO}@{{{', '.join(sorted({s[:8] for s in AUDIO_SHAS.values()}))}}}")
    for lang in a.languages:
        if (HERE / lang).exists() and not a.overwrite:
            print(f"{lang}: {(HERE / lang).relative_to(HERE.parent.parent)}/ exists (deployed survey, kept as a record); skipping, pass --overwrite to rebuild")
            continue
        tasks = build_language(lang, rows, HERE / lang)
        if a.api_key:
            create_project_and_import(lang, tasks, a.api_key, a.base_url)


if __name__ == "__main__":
    sys.exit(main())
