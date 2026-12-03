"""Run the Python snippet of an EveryVoice model card (upload_hf.py) as it is written, then synthesize more sentences with its
synthesize(), and report each wav. Checks a card before upload (--local: the checkpoints from disk instead of the Hub) and the
uploaded repo afterwards (the card is read from the Hub, and the snippet downloads the checkpoints itself).
Env: any env with everyvoice (0.3.1-0.5.0), huggingface_hub, soundfile, and pyopenjtalk 0.4.1 for Japanese.
    python everyvoice-tts/test_card.py --card checkpoints/hf-EveryVoice-KSS-Korean/README.md \
        --local everyvoice-tts/EveryVoice-Korean --out /tmp/kss "저는 학생입니다."
    python everyvoice-tts/test_card.py --repo_id davidguzmanr/EveryVoice-KSS-Korean --out /tmp/kss "저는 학생입니다."
"""
import argparse, os, re, sys, tempfile
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--card", help="README.md written by upload_hf.py --dry_run")
    src.add_argument("--repo_id", help="read README.md from this Hub repo")
    ap.add_argument("--local", help="EveryVoice project dir: use its last.ckpt files instead of downloading")
    ap.add_argument("--out", required=True, help="folder for the wavs")
    ap.add_argument("texts", nargs="*", help="more sentences to synthesize after the card's example")
    a = ap.parse_args()

    if a.repo_id:
        from huggingface_hub import hf_hub_download
        a.card = hf_hub_download(a.repo_id, "README.md")
    card = Path(a.card).read_text(encoding="utf-8")
    (code,) = re.findall(r"```python\n(.*?)```", card, flags=re.S)
    if a.local:   # stage the two checkpoints under the names the card downloads
        stage = Path(tempfile.mkdtemp(prefix="evcard_"))
        logs = Path(a.local).resolve() / "logs_and_checkpoints"
        (stage / "feature_prediction.ckpt").symlink_to(logs / "FeaturePredictionExperiment/base/checkpoints/last.ckpt")
        (stage / "vocoder.ckpt").symlink_to(logs / "VocoderExperiment/base/checkpoints/last.ckpt")
        pattern = r'Path\(snapshot_download\(repo_id, allow_patterns=\["\*\.ckpt"\]\)\)'
        assert len(re.findall(pattern, code)) == 1, "the card no longer downloads the checkpoints with snapshot_download"
        code = re.sub(pattern, f'Path("{stage}")', code)

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    os.chdir(out)                 # the snippet writes output.wav to the working directory
    ns = {"__name__": "card"}
    exec(compile(code, "<card>", "exec"), ns)   # the card, start to end: imports, front end, model loading, example
    import soundfile as sf
    report = [("output.wav", "(card example)", None)]
    for i, text in enumerate(a.texts):
        name = f"sentence_{i:02d}.wav"
        model_text = ns["synthesize"](text, name)
        report.append((name, text, model_text))
    print(f"\n== {len(report)} wavs in {out}")
    for name, text, model_text in report:
        y, sr = sf.read(name)
        print(f"{name}: {len(y) / sr:5.2f} s, {sr} Hz, rms {(y ** 2).mean() ** 0.5:.3f}, peak {abs(y).max():.2f} | {text}"
              + (f" -> {model_text!r}" if model_text is not None and model_text != text else ""))
        if sr != 22050 or len(y) < sr * 0.3 or abs(y).max() < 0.01: sys.exit(f"{name}: empty, silent or wrong rate")


if __name__ == "__main__":
    main()
