"""Ground-truth sampler for Japanese (ja): picks the listening-test sentences with their human recordings from each
dataset (Kokoro Speech Dataset literature, FLEURS test, Common Voice), copies the audio **unchanged** (original format) to
audios/Japanese/ground-truth/<dataset>/ and writes one metadata.csv per dataset plus a merged one. Deterministic (SEED); list
orig_ids or texts in audios/Japanese/ground-truth/exclude.txt to swap out bad clips without reshuffling the rest.
Quality gates (skip, never modify): level, silence, stationary noise, DNSMOS P.835, ASR text match; thresholds per language.
Third domain: Kokoro Speech Dataset (kaiidams/Kokoro-Speech-Dataset, public domain: Aozora Bunko novels read for LibriVox by
one volunteer, "ekzemplaro", a male voice by pitch; 14 books, 44,788 clips of 3-15 s at 22.05 kHz, auto-aligned; local copy from
listening-study/tools/download_kokoro.py). Clips are cut at pauses, so only clips whose text is a complete sentence are
candidates (sentence-final punctuation, no leading particle or stray closing quote, balanced quotes). The metadata text is
MeCab-tokenised; the spaces are removed to restore the written sentence, nothing else is changed.
Contamination rule: the Japanese VITS and EveryVoice are trained on JSUT, and Common Voice ja contains JSUT sentences as one of
its sources, so Common Voice picks come from the sentence-collector source only (colloquial sentences).
Run AFTER the reference voices (their speakers and sentences are excluded from the Common Voice picks):
    python src/synthesis/references.py --language Japanese --relax --max-s 8 --min-chars 20 --cv-sources sentence-collector \
        --gate min_speech_ratio=0.7 --gate min_dnsmos_ovrl=3.2 --gate min_dnsmos_bak=4.1
    python "src/Japanese/sampler.py"
"""
import glob, hashlib, os, re, shutil, subprocess, sys, tempfile, unicodedata
import pandas as pd, soundfile as sf

LANG, CODE = "Japanese", "ja"
REPO = "/network/scratch/g/guzmand/Repositories/Multilingual-MOS"
OUT = f"{REPO}/audios/{LANG}/ground-truth"
SEED = 0
MIN_S, MAX_S = 5.0, 20.0                      # clip duration in seconds
QUALITY = dict(min_loudness_lufs=-30.0, min_peak_dbfs=-12.0,
               min_snr_db=22.0, max_noise_floor_dbfs=-48.0,      # frame-RMS noise floor
               max_edge_silence_s=1.0, max_total_edge_s=1.5,     # leading / trailing silence
               min_speech_ratio=0.45, max_clip_ratio=0.001,
               max_band_floor_db=-35.0,                          # stationary background per band vs speech (src/audio_quality.py)
               min_dnsmos_bak=3.8, min_dnsmos_ovrl=3.0,          # DNSMOS P.835 (src/dnsmos.py); None = check disabled
               max_cer_plain=0.30)                               # ASR text match, omniASR_LLM_1B_v2, CER over characters
ASR_PYTHON = "/home/mila/g/guzmand/scratch/.conda/envs/Multilingual-MOS-asr/bin/python"
QUALITY_OVERRIDES = {}                                           # FLEURS ja: 66 male sentences pass the defaults; Kokoro: 88% pass.
# The 52 "female" FLEURS ja readings were recorded 35-40 dB too quiet (-58 to -63 LUFS, peaks near -40 dBFS) and, by ear and by
# pitch, are a male voice despite the label; a female-only override was tried on 2026-11-30 and reverted. FLEURS ja is male only.
N_KOKORO, N_FLEURS, N_COMMON_VOICE = 12, 11, 11          # 34 sentences for 9 systems
KOKORO_DIR = f"{REPO}/data/Kokoro/kokoro-speech-dataset-74e9c24b"   # metadata.csv (id|tokenised text|reading) + wavs/*.flac
KOKORO_GENDER, KOKORO_BOOKS_IN_ROTATION = "male", 6      # one reader; sentences spread over the 6 books with most candidates
KOKORO_MIN_CHARS, KOKORO_MAX_CHARS = 15, 60
FLEURS_CONFIG = "ja_jp"                                  # FLEURS ja test: 321 sentences, 571 male + 79 female readings
CV_DOMAIN = {"sentence-collector": "general"}            # colloquial lines and essay prose; the JSUT and Aozora Bunko sources are excluded
                                                         # (JSUT = training text of the Japanese VITS/EveryVoice, Aozora = Kokoro's domain)
CV_SPEAKERS_PER_GENDER, CV_MIN_CHARS, CV_MAX_CHARS = 3, 15, 60   # CV ja: 375 female / 766 male sentence-collector speakers

ALLOWED_PUNCT = set(".,;:!?'’‘\"“”«»-–—()。、「」『』！？・（）〜…―：；")   # everything else that is not a letter, mark or space is rejected
SENTENCE_END = ("。", "！", "？", "」", "』")
# sentence-final predicates for unpunctuated Common Voice lines: copula/polite endings, plain verb/adjective endings, final particles
JA_FINAL = re.compile(r"(です|ます|ました|でした|ません|ない|たい|だ|た|る|い|う|か|ね|よ|な|ぞ|ぜ|わ|の|ん)$")
JA_PARTICLES = {"は", "が", "を", "に", "で", "と", "も", "の", "へ", "て", "た", "だ", "から", "ので", "けれど", "けれども", "しかし", "ば", "や",
                "か", "な", "ね", "よ", "し", "まで", "より", "では", "には", "とは", "ない", "う", "ます", "です"}   # a clip starting here is a fragment
# vulgar and sexual terms seen in crowd-sourced Japanese text; annotators must not see them
OBSCENE = re.compile(r"まんこ|ちんこ|ちんぽ|おっぱい|セックス|レイプ|強姦|売春|売女|淫乱|痴漢|ファック|くそったれ|死ね|殺す")


def text_ok(text):
    if OBSCENE.search(text): return False                     # no obscenities
    if any(ch.isdigit() for ch in text): return False          # no digits (full-width included): every TTS reads numbers differently
    if re.search(r"[A-Za-zＡ-Ｚａ-ｚ]", text): return False     # no Latin letters in Japanese text (acronyms, brand names)
    if any(unicodedata.category(ch)[0] not in "LM" and not ch.isspace() and ch not in ALLOWED_PUNCT for ch in text): return False   # no symbols/units
    return True


def looks_complete(text):
    """Common Voice lines are often unpunctuated: accept a final punctuation mark or a sentence-final predicate ending."""
    t = text.strip()
    return t.endswith(SENTENCE_END) or bool(JA_FINAL.search(t))


def kokoro_complete(text_tok):
    """Kokoro clips are cut at pauses: keep only clips that read as a whole sentence."""
    toks = text_tok.split(); text = "".join(toks)
    if not toks or toks[0] in JA_PARTICLES or text[0] in "、」』。" : return False
    if not text.endswith(SENTENCE_END): return False
    if text.count("「") != text.count("」") or text.count("『") != text.count("』"): return False   # quote opened or closed in another clip
    return True


COLUMNS = ["clip_id", "language", "lang_code", "dataset", "domain", "source", "text", "speaker_id", "gender", "age",
           "duration_s", "sample_rate", "orig_id", "licence", "audio_path"]
LICENCE = {"Kokoro": "Public domain (LibriVox recording, Aozora Bunko text; kaiidams/Kokoro-Speech-Dataset via Mozilla Data Collective)",
           "FLEURS": "CC BY 4.0", "Common Voice": "CC0 1.0 (Mozilla Common Voice 27.0; do not re-identify speakers)"}
DATA = f"{REPO}/data"
sys.path.insert(0, f"{REPO}/src"); from audio_quality import measure, passes, METRIC_COLUMNS, DNSMOS_COLUMNS   # noqa: E402
from dnsmos import DNSMOS   # noqa: E402
ASR_COLUMNS = ["asr_hyp", "wer", "cer", "cer_plain"]
_dnsmos = DNSMOS()
CACHE = f"{DATA}/quality-cache/{CODE}.csv"                        # measured clips (keyed by dataset + orig_id), reused across runs
_cache = pd.read_csv(CACHE, dtype={"key": str}).set_index("key").to_dict("index") if os.path.exists(CACHE) else {}
_rejected = []


def quality(row, audio_of, dataset):
    """Metrics for one candidate (cached). Returns the metrics dict plus _ok / _why."""
    key = f"{dataset}|{row.orig_id}"
    if key not in _cache or any(c not in _cache[key] for c in METRIC_COLUMNS + DNSMOS_COLUMNS):
        src = audio_of(row); m = {**measure(src), **_dnsmos.score(src)}
        _cache[key] = {c: m[c] for c in METRIC_COLUMNS + DNSMOS_COLUMNS}
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        pd.DataFrame.from_dict(_cache, orient="index").rename_axis("key").to_csv(CACHE)
    thresholds = {**QUALITY, **QUALITY_OVERRIDES.get(dataset, {}), **QUALITY_OVERRIDES.get(f"{dataset}/{getattr(row, 'gender', '')}", {})}
    m = dict(_cache[key]); ok, why = passes(m, thresholds)       # thresholds re-applied every run, only metrics cached
    m["ok"], m["why"] = ok, "; ".join(why)
    if not ok: _rejected.append((dataset, row.orig_id, m["why"]))
    return m


def excluded():
    """orig_ids or exact texts listed in exclude.txt (one per line) are skipped; re-running then fills the gap."""
    p = f"{OUT}/exclude.txt"
    return set(l.strip() for l in open(p) if l.strip() and not l.startswith("#")) if os.path.exists(p) else set()


def shuffled(df):
    """Deterministic order from hash(SEED, orig_id): removing a clip (exclude.txt) leaves every other clip's rank unchanged."""
    key = df.orig_id.map(lambda x: hashlib.md5(f"{SEED}:{x}".encode()).hexdigest())
    return df.assign(_key=key).sort_values("_key").drop(columns="_key")


_picked_sentences = set()                                          # sentence_ids already picked in the current select() (Common Voice)


def spread(df, n, by, k, audio_of, dataset, quiet=False):
    """Take n rows spread over up to k values of `by` (the ones with most rows), round-robin, in `shuffled` order.
    Each candidate is measured lazily; clips failing QUALITY are skipped and the next one of that group is tried.
    Rows with a `sentence_id` already in _picked_sentences are skipped (one clip per sentence across speakers)."""
    if len(df) == 0: return pd.DataFrame(columns=list(df.columns) + METRIC_COLUMNS + DNSMOS_COLUMNS)
    df = shuffled(df)
    queue = [g for _, g in sorted(df.groupby(by), key=lambda kv: (-len(kv[1]), kv[0]))]
    active = queue[:k]; queue = queue[k:]                     # k groups in rotation; a group whose clips all fail the
    picked, i = [], 0                                         # gates is replaced by the next largest group
    while len(picked) < n and active:
        j = i % len(active); g = active[j]
        if len(g) == 0:
            active.pop(j)
            if queue: active.insert(j, queue.pop(0))
            continue
        row = g.iloc[0]; active[j] = g.iloc[1:]
        if "sentence_id" in df.columns and row.sentence_id in _picked_sentences: continue
        m = quality(row, audio_of, dataset)
        if m["ok"]:
            picked.append(pd.concat([row, pd.Series({c: m[c] for c in METRIC_COLUMNS + DNSMOS_COLUMNS})])); i += 1
            if "sentence_id" in df.columns: _picked_sentences.add(row.sentence_id)
        # a rejected clip gives the same group the next turn: i is not advanced
    if len(picked) < n and not quiet: print(f"   WARNING: only {len(picked)} of {n} available")
    return pd.DataFrame(picked, columns=list(df.columns) + METRIC_COLUMNS + DNSMOS_COLUMNS)


def gender_balanced(df, n, by, k, audio_of, dataset):
    """Half female / half male when both genders have enough clips; whatever is missing is filled from the rest of the pool."""
    f = spread(df[df.gender == "female"], n // 2, by, k, audio_of, dataset, quiet=True)
    m = spread(df[df.gender == "male"], n - n // 2, by, k, audio_of, dataset, quiet=True)
    picked = pd.concat([x for x in (f, m) if len(x)], ignore_index=True) if len(f) + len(m) else f
    if len(picked) < n:                                                        # FLEURS ja female readings fail the gates; Kokoro is one male reader
        rest = df[~df.orig_id.isin(picked.orig_id)] if len(picked) else df
        picked = pd.concat([picked, spread(rest, n - len(picked), by, k, audio_of, dataset)], ignore_index=True)
    return picked


ASR_CACHE = f"{DATA}/quality-cache/{CODE}-asr.csv"
_asr = pd.read_csv(ASR_CACHE, dtype={"key": str}).set_index("key").to_dict("index") if os.path.exists(ASR_CACHE) else {}
_asr_bad = set()                                                   # orig_ids rejected by the text match in this run


def asr_verify(picks, audio_of, dataset):
    """Transcribe the picked clips (batched, in the Multilingual-MOS-asr env) and cache hyp / wer / cer / cer_plain."""
    todo = [r for r in picks.itertuples() if f"{dataset}|{r.orig_id}" not in _asr]
    if todo:
        tmp = tempfile.mkdtemp(prefix="asr_", dir="/network/scratch/g/guzmand/tmp"); rows = []
        for i, r in enumerate(todo):
            src = audio_of(r)
            if isinstance(src, bytes):                                       # keep the source container
                path = f"{tmp}/{i}{os.path.splitext(r.orig_id)[1] or '.wav'}"; open(path, "wb").write(src)
            else: path = src
            rows.append(dict(key=f"{dataset}|{r.orig_id}", path=path, text=r.text))
        pd.DataFrame(rows).to_csv(f"{tmp}/in.csv", index=False)
        subprocess.run([ASR_PYTHON, f"{REPO}/src/asr_check.py", "--language", LANG, "--in", f"{tmp}/in.csv", "--out", f"{tmp}/out.csv"],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for r in pd.read_csv(f"{tmp}/out.csv", dtype=str).itertuples():
            _asr[r.key] = dict(asr_hyp=r.asr_hyp, wer=float(r.wer), cer=float(r.cer), cer_plain=float(r.cer_plain))
        pd.DataFrame.from_dict(_asr, orient="index").rename_axis("key").to_csv(ASR_CACHE); shutil.rmtree(tmp, ignore_errors=True)
    return {r.orig_id: _asr[f"{dataset}|{r.orig_id}"] for r in picks.itertuples()}


def with_asr(select, audio_of, dataset, rounds=6):
    """select() -> picks passing the signal/DNSMOS gates. Verify the text with ASR; clips above max_cer_plain are
    rejected and select() is re-run (it excludes _asr_bad) until every pick is verified."""
    max_cer = {**QUALITY, **QUALITY_OVERRIDES.get(dataset, {})}.get("max_cer_plain")
    for _ in range(rounds):
        _picked_sentences.clear(); picks = select()                        # one clip per sentence, counted afresh every round
        if max_cer is None or len(picks) == 0: break
        res = asr_verify(picks, audio_of, dataset)
        bad = [o for o in picks.orig_id if res[o]["cer_plain"] > max_cer]
        for o in bad: _asr_bad.add(o); _rejected.append((dataset, o, f"text mismatch: CER {res[o]['cer_plain']:.2f} ({res[o]['asr_hyp'][:50]})"))
        if not bad: break
    else: print(f"   WARNING: ASR verification did not converge for {dataset}")
    if max_cer is not None and len(picks):
        res = asr_verify(picks, audio_of, dataset)
        for c in ASR_COLUMNS: picks[c] = [res[o][c] for o in picks.orig_id]
    return picks


def write(dataset, picks, audio_of):
    """picks: DataFrame with the COLUMNS except clip_id/audio_path/sample_rate; audio_of(row) -> bytes or source path."""
    d = f"{OUT}/{dataset}"; shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    tag = {"Kokoro": "ko", "FLEURS": "fl", "Common Voice": "cv"}[dataset]
    rows = []
    for i, (_, r) in enumerate(picks.iterrows(), 1):
        a = audio_of(r)
        ext = os.path.splitext(r.orig_id.split("/")[-1])[1] or ".wav"
        clip_id = f"{CODE}-{tag}-{i:03d}"; path = f"{d}/{clip_id}{ext}"
        if isinstance(a, bytes): open(path, "wb").write(a)
        else: shutil.copyfile(a, path)
        row = {c: r.get(c, "") for c in COLUMNS + METRIC_COLUMNS + DNSMOS_COLUMNS + ASR_COLUMNS}
        row.update(clip_id=clip_id, language=LANG, lang_code=CODE, dataset=dataset, licence=LICENCE[dataset],
                   sample_rate=sf.info(path).samplerate, audio_path=os.path.relpath(path, REPO), duration_s=round(float(r.duration_s), 2))
        rows.append(row)
    out = pd.DataFrame(rows, columns=COLUMNS + METRIC_COLUMNS + DNSMOS_COLUMNS + ASR_COLUMNS); out.to_csv(f"{d}/metadata.csv", index=False)
    print(f"== {dataset}: {len(out)} clips | speakers {out.speaker_id.value_counts().to_dict()} | gender {out.gender.value_counts().to_dict()} "
          f"| {out.duration_s.mean():.1f} s mean | {out.loudness_lufs.median():.1f} LUFS median | BAK median {out.dnsmos_bak.median():.2f}"
          + (f" | CER(plain) max {pd.to_numeric(out.cer_plain).max():.2f}" if "cer_plain" in out and out.cer_plain.notna().any() else ""))
    return out


def kokoro_index():
    """One row per Kokoro clip: id, book, tokenised and joined text, reading, duration (cached in data/Kokoro/kokoro_meta.csv)."""
    p = f"{KOKORO_DIR}/../kokoro_meta.csv"
    if not os.path.exists(p):
        rows = []
        for line in open(f"{KOKORO_DIR}/metadata.csv", encoding="utf-8"):
            parts = line.rstrip("\n").split("|")
            if len(parts) < 3: continue
            info = sf.info(f"{KOKORO_DIR}/wavs/{parts[0]}.flac")
            rows.append(dict(clip_id=parts[0], book=parts[0].rsplit("-", 1)[0], text_tok=parts[1], text="".join(parts[1].split()), reading=parts[2],
                             duration_s=round(info.duration, 3), sample_rate=info.samplerate))
        if not rows: sys.exit(f"no Kokoro metadata in {KOKORO_DIR}: run listening-study/tools/download_kokoro.py")
        pd.DataFrame(rows).to_csv(p, index=False)
    return pd.read_csv(p, dtype={"clip_id": str, "book": str, "text_tok": str, "text": str, "reading": str})


def sample_kokoro(n):
    """Kokoro Speech Dataset: one LibriVox reader, 14 Aozora Bunko novels. Sentences are spread over the books."""
    df = kokoro_index()
    df = df.assign(text=df.text.str.strip(), duration_s=df.duration_s.astype(float), speaker_id="kokoro-ekzemplaro", gender=KOKORO_GENDER, age="",
                   domain="literature", source="Kokoro Speech Dataset: " + df.book, orig_id="wavs/" + df.clip_id + ".flac")
    df = df[df.duration_s.between(MIN_S, MAX_S) & df.text_tok.map(kokoro_complete) & df.text.map(text_ok)
            & df.text.str.len().between(KOKORO_MIN_CHARS, KOKORO_MAX_CHARS)].drop_duplicates("text")
    df = df[~df.orig_id.isin(excluded()) & ~df.text.isin(excluded())]
    print(f"   Kokoro: {len(df)} candidate clips over {df.book.nunique()} books")
    audio_of = lambda r: f"{KOKORO_DIR}/{r.orig_id}"
    picks = with_asr(lambda: spread(df[~df.orig_id.isin(_asr_bad)], n, "book", KOKORO_BOOKS_IN_ROTATION, audio_of, "Kokoro"), audio_of, "Kokoro")
    return write("Kokoro", picks, audio_of)


def sample_fleurs(n):
    d = f"{DATA}/FLEURS/{FLEURS_CONFIG}"
    df = pd.read_csv(f"{d}/test.tsv", sep="\t", quoting=3, dtype=str, header=None,
                     names=["sentence_id", "path", "raw", "transcription", "chars", "num_samples", "gender"])
    df = df.assign(text=df.raw.str.replace(r'^"(.*)"$', r"\1", regex=True).str.replace('""', '"').str.strip(),
                   duration_s=df.num_samples.astype(int) / 16000, speaker_id="unknown", gender=df.gender.str.lower(), age="",
                   domain="encyclopedic", source="FLORES-101 (Wikipedia)", orig_id=df.sentence_id + "/" + df.path)
    df = df[df.duration_s.between(MIN_S, MAX_S) & df.text.map(text_ok)]
    df = df[~df.orig_id.isin(excluded()) & ~df.text.isin(excluded())]
    df = shuffled(df).drop_duplicates("sentence_id")                             # one reading per sentence
    audio_of = lambda r: f"{d}/test/{r.path}"
    picks = with_asr(lambda: gender_balanced(df[~df.orig_id.isin(_asr_bad)], n, "gender", 2, audio_of, "FLEURS"), audio_of, "FLEURS")   # no speaker ids: gender only
    return write("FLEURS", picks, audio_of)


def sample_common_voice(n):
    d = glob.glob(f"{DATA}/Common-Voice/{CODE}/*/cv-corpus-*/{CODE}")[0]
    v = pd.read_csv(f"{d}/validated.tsv", sep="\t", quoting=3, dtype=str, on_bad_lines="skip")
    s = pd.read_csv(f"{d}/validated_sentences.tsv", sep="\t", quoting=3, dtype=str, on_bad_lines="skip", usecols=["sentence_id", "source"])
    dur = pd.read_csv(f"{d}/clip_durations.tsv", sep="\t", dtype=str, names=["path", "ms"], header=0)
    df = v.merge(s, on="sentence_id", how="left").merge(dur, on="path", how="left")
    df = df.assign(text=df.sentence.str.strip(), duration_s=df.ms.astype(float) / 1000, speaker_id=df.client_id.str[:12],
                   gender=df.gender.map({"female_feminine": "female", "male_masculine": "male"}).fillna("unknown"),
                   age=df.age.fillna(""), domain=df.source.map(CV_DOMAIN), source="Common Voice: " + df.source.fillna(""), orig_id=df.path)
    df = df[df.source.isin("Common Voice: " + pd.Series(list(CV_DOMAIN))) & df.duration_s.between(MIN_S, MAX_S)
            & (df.up_votes.astype(int) >= 2) & (df.down_votes.astype(int) == 0) & df.text.map(text_ok)
            & df.text.str.len().between(CV_MIN_CHARS, CV_MAX_CHARS) & df.text.map(looks_complete)]   # place names and titles are short noun phrases
    df = df[~df.orig_id.isin(excluded()) & ~df.text.isin(excluded())]
    refs_path = f"{OUT}/../reference-voices/metadata.csv"                       # references are picked first (src/synthesis/references.py):
    if os.path.exists(refs_path):                                                # their speakers and sentences stay out of the ground truth
        refs = pd.read_csv(refs_path, dtype=str); df = df[~df.speaker_id.isin(set(refs.speaker_id)) & ~df.text.isin(set(refs.text))]
    df = shuffled(df)                                                            # every reading stays a candidate; one clip per sentence is
    print(f"   Common Voice: {len(df)} candidate clips of {df.sentence_id.nunique()} sentences from {df.speaker_id.nunique()} speakers ({df.gender.value_counts().to_dict()})")
    audio_of = lambda r: f"{d}/clips/{r.path}"                                   # enforced at pick time (spread)
    def select():                                                                  # n split evenly over the sources
        out = []
        for i, src in enumerate(CV_DOMAIN):
            n_src = n // len(CV_DOMAIN) + (i < n % len(CV_DOMAIN))
            k = CV_SPEAKERS_PER_GENDER[src] if isinstance(CV_SPEAKERS_PER_GENDER, dict) else CV_SPEAKERS_PER_GENDER
            pool = df[(df.source == "Common Voice: " + src) & ~df.orig_id.isin(_asr_bad)]
            out.append(gender_balanced(pool, n_src, "speaker_id", k, audio_of, "Common Voice"))
        return pd.concat(out, ignore_index=True)
    picks = with_asr(select, audio_of, "Common Voice")
    return write("Common Voice", picks, audio_of)


def main():
    os.makedirs(OUT, exist_ok=True)
    parts = [sample_kokoro(N_KOKORO)] if N_KOKORO else []
    parts += [sample_fleurs(N_FLEURS)] if N_FLEURS else []
    parts += [sample_common_voice(N_COMMON_VOICE)] if N_COMMON_VOICE else []
    all_ = pd.concat(parts, ignore_index=True); all_.to_csv(f"{OUT}/metadata.csv", index=False)
    if _rejected:
        rej = pd.DataFrame(_rejected, columns=["dataset", "orig_id", "why"]).drop_duplicates()
        print(f"\nskipped {len(rej)} candidate clips on quality: " + ", ".join(f"{k} {v}" for k, v in rej.dataset.value_counts().items()))
        rej.to_csv(f"{OUT}/quality-rejected.csv", index=False)
    print(f"\n{LANG}: {len(all_)} ground-truth clips -> {OUT}/metadata.csv")
    print(all_.groupby("dataset").agg(clips=("clip_id", "size"), speakers=("speaker_id", "nunique"), mean_s=("duration_s", "mean")).round(1).to_string())


if __name__ == "__main__":
    main()
