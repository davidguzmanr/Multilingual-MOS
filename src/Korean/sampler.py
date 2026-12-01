"""Ground-truth sampler for Korean (ko): picks the listening-test sentences with their human recordings from each
dataset (TAPS news sentences, FLEURS test, Common Voice), copies the audio **unchanged** (original format) to
audios/Korean/ground-truth/<dataset>/ and writes one metadata.csv per dataset plus a merged one. Deterministic (SEED); list
orig_ids or texts in audios/Korean/ground-truth/exclude.txt to swap out bad clips without reshuffling the rest.
Quality gates (skip, never modify): level, silence, stationary noise, DNSMOS P.835, ASR text match; thresholds per language.
Third domain: TAPS, the Throat and Acoustic Paired Speech dataset (POSTECH, yskim3271/Throat_and_Acoustic_Pairing_Speech_Dataset,
CC BY 4.0; local copy from listening-study/tools/download_taps.py): 60 native speakers (30 f / 30 m) each reading the same 100 news
sentences of 2022 into a throat microphone and an acoustic microphone 30 cm away in a semi-soundproof room. Only the acoustic
channel (16 kHz, 24-bit) is used, and only the test split (10 speakers: p24, p26, p32, p41, p56 female) is sampled, as for FLEURS.
100 sentences in total, 60 readings each, so one clip per sentence is enforced at pick time and
the sentences without digits or Latin letters (about 36) are the whole pool. The `text` column is used as written (trailing space
stripped); `normalized_text` spells numbers out and drops punctuation and is not used.
Run AFTER the reference voices (their speakers and sentences are excluded from the Common Voice picks). Common Voice ko has 23
female speakers; only two of them (c6ea915bc157, 7cfa275c1a90) have clean recordings that meet the reference gates with the
background score pinned at 4.1 and the band floor at the strict -45 dB (a BAK 4.01 clip had audible noise at its start), so both
are references, and the ground truth takes its female Common Voice clips from the rest (9042ad11a5f9 is reserved for it). Three
speakers with noise-gated recordings (digital silence between words: 91a2bd6f0461, 4655483fdfe8, male 11de7650ea15) are kept
out of the references:
    python src/synthesis/references.py --language Korean --relax --max-s 8 --min-chars 20 --gate min_speech_ratio=0.65 \
        --gate min_dnsmos_ovrl=3.2 --gate min_dnsmos_bak=4.1 --gate max_band_floor_db=-45 \
        --exclude-speakers 9042ad11a5f9,91a2bd6f0461,4655483fdfe8,11de7650ea15
    python "src/Korean/sampler.py"
"""
import glob, hashlib, io, os, re, shutil, subprocess, sys, tempfile, unicodedata
import pandas as pd, pyarrow.parquet as pq, soundfile as sf

LANG, CODE = "Korean", "ko"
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
QUALITY_OVERRIDES = {"FLEURS": dict(min_loudness_lufs=-34.0, min_peak_dbfs=-16.0, max_band_floor_db=-30.0),
                     "TAPS": dict(min_loudness_lufs=-38.0, min_peak_dbfs=-20.0),
                     # TAPS test women (p24, p26, p32, p41, p56) are quieter still (median -39 to -43 LUFS, otherwise clean: BAK 4.0-4.2);
                     # at -38 LUFS only p24 and p56 pass, so female clips get -40 LUFS / -22 dBFS to reach a third speaker.
                     "TAPS/female": dict(min_loudness_lufs=-40.0, min_peak_dbfs=-22.0)}
# TAPS (all 2,111 clean clips measured 2026-11-30) is recorded uniformly quiet by its MEMS microphone 30 cm from the speaker: median
# -40 LUFS for the women and -37 for the men, peaks -22/-19 dBFS, while SNR (~31 dB), DNSMOS BAK (4.0-4.2) and OVRL (3.1-3.3) are
# fine. With the default level gates only 12 male clips from 3 speakers pass; at -38 LUFS / -20 dBFS, 619 clips from 41 speakers
# (147 female) pass, i.e. the loudest fifth of the corpus. Audio is never modified, so these clips play about 10 dB quieter than the
# Common Voice ones.
# FLEURS ko (all 245 clean readings measured 2026-11-30): the female readings are quiet (median -32 LUFS) with some low-band rumble
# and pass with the Swahili/Hindi override (25 sentences, all female); the male readings were recorded far too quiet (median -50 LUFS,
# peaks near -30 dBFS, OVRL 2.7) and pass nothing short of admitting near-silent audio. Gender labels verified by pitch. FLEURS ko is
# therefore female only, as FLEURS ja is male only.
N_TAPS, N_FLEURS, N_COMMON_VOICE = 12, 11, 11            # 34 sentences for 9 systems
TAPS_DIR = f"{REPO}/data/TAPS"                           # data/{train,dev,test}-*.parquet
TAPS_SPEAKERS_PER_GENDER = 3                             # 12 sentences over up to 3 female + 3 male speakers
TAPS_SPLITS = ("test",)                                  # ground truth from the test split only (10 speakers, 1,000 utterances), as for FLEURS
FLEURS_CONFIG = "ko_kr"                                  # FLEURS ko test: 270 sentences, 263 male + 119 female readings
CV_DOMAIN = {"sentence-collector": "literature"}         # Korean fiction in the public domain; 1,703 of the 1,773 validated clips
CV_SPEAKERS_PER_GENDER, CV_MIN_CHARS, CV_MAX_CHARS = 3, 15, 80   # CV ko: 23 female / 29 male / 70 untagged speakers

ALLOWED_PUNCT = set(".,;:!?'’‘\"“”«»-–—()·…")       # everything else that is not a letter, mark or space is rejected by text_ok
# sentence-final predicates (declarative, polite, interrogative) for lines without final punctuation
KO_FINAL = re.compile(r"(다|요|까|죠|네|지|죠|니다|습니다|세요|어요|아요|데|라|자|냐|구나|군요)$")
# vulgar, sexual and violent-crime terms; news-register sources (TAPS) carry crime items that annotators should not have to read
OBSCENE = re.compile(r"씨발|시발|좆|병신|개새끼|지랄|염병|섹스|강간|성폭행|성추행|자지|보지|창녀|살해|시신|사망|숨졌|자살|성매매")


def text_ok(text):
    if OBSCENE.search(text): return False                     # no obscenities or violent-crime vocabulary
    if any(ch.isdigit() for ch in text): return False          # no digits: every TTS reads numbers differently
    if re.search(r"[A-Za-z]", text): return False              # no Latin letters in Hangul text (acronyms, brand names)
    if re.search(r"[一-鿿]", text): return False       # no Hanja
    if any(unicodedata.category(ch)[0] not in "LM" and not ch.isspace() and ch not in ALLOWED_PUNCT for ch in text): return False   # no symbols/units
    return True


def looks_complete(text):
    """Accept a final punctuation mark or a sentence-final predicate ending."""
    t = text.strip().rstrip("\"’”)")
    return t.endswith((".", "!", "?")) or bool(KO_FINAL.search(t))


COLUMNS = ["clip_id", "language", "lang_code", "dataset", "domain", "source", "text", "speaker_id", "gender", "age",
           "duration_s", "sample_rate", "orig_id", "licence", "audio_path"]
LICENCE = {"TAPS": "CC BY 4.0 (yskim3271/Throat_and_Acoustic_Pairing_Speech_Dataset, POSTECH; acoustic-microphone channel)",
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


_picked_sentences = set()                                          # sentence_ids already picked in the current select() round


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
    if len(picked) < n:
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
    tag = {"TAPS": "ta", "FLEURS": "fl", "Common Voice": "cv"}[dataset]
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


TAPS_META = ["gender", "speaker_id", "sentence_id", "text", "duration"]
TAPS_AUDIO = "audio.acoustic_microphone"                          # the throat-microphone channel is never used
_taps_audio_cache = {}                                            # (shard, row group) -> list of audio structs


def taps_index():
    """One row per TAPS utterance (all three splits; sample_taps keeps TAPS_SPLITS): metadata columns plus shard / row group / index for the audio."""
    frames = []
    for f in sorted(glob.glob(f"{TAPS_DIR}/data/*.parquet")):
        pf = pq.ParquetFile(f)
        for rg in range(pf.metadata.num_row_groups):
            t = pf.read_row_group(rg, columns=TAPS_META).to_pandas()
            frames.append(t.assign(taps_file=f, taps_rg=rg, taps_idx=range(len(t)), split=os.path.basename(f).split("-")[0]))
    if not frames: sys.exit(f"no TAPS shards in {TAPS_DIR}/data: run listening-study/tools/download_taps.py")
    return pd.concat(frames, ignore_index=True)


def taps_audio(row):
    """Acoustic-microphone bytes of one utterance (the row group's column is read once and kept while its clips are measured)."""
    key = (row.taps_file, row.taps_rg)
    if key not in _taps_audio_cache:
        if len(_taps_audio_cache) >= 3: _taps_audio_cache.pop(next(iter(_taps_audio_cache)))
        _taps_audio_cache[key] = pq.ParquetFile(row.taps_file).read_row_group(row.taps_rg, columns=[TAPS_AUDIO]).column(0).to_pylist()
    return _taps_audio_cache[key][row.taps_idx]["bytes"]                      # 16 kHz float WAV, e.g. p59_u00_am.wav


def sample_taps(n):
    """TAPS test split: 100 news sentences read by 10 speakers; one clip per sentence, spread over speakers of each gender."""
    df = taps_index()
    df = df.assign(text=df.text.str.strip(), duration_s=df.duration.astype(float), speaker_id="taps-" + df.speaker_id.astype(str),
                   gender=df.gender.str.lower(), age="", domain="news", source="TAPS " + df.split + " (acoustic microphone)",
                   orig_id=df.split + "/" + df.speaker_id.astype(str) + "_" + df.sentence_id.astype(str) + "_am.wav")   # TAPS file name, e.g. train/p59_u00_am.wav
    df = df[df.split.isin(TAPS_SPLITS) & df.duration_s.between(MIN_S, MAX_S) & df.text.map(text_ok) & df.text.map(looks_complete)]
    df = df[~df.orig_id.isin(excluded()) & ~df.text.isin(excluded())]
    print(f"   TAPS: {len(df)} candidate clips of {df.sentence_id.nunique()} sentences from {df.speaker_id.nunique()} speakers ({df.gender.value_counts().to_dict()})")
    picks = with_asr(lambda: gender_balanced(df[~df.orig_id.isin(_asr_bad)], n, "speaker_id", TAPS_SPEAKERS_PER_GENDER, taps_audio, "TAPS"), taps_audio, "TAPS")
    return write("TAPS", picks, taps_audio)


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
            & df.text.str.len().between(CV_MIN_CHARS, CV_MAX_CHARS) & df.text.map(looks_complete)]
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
    parts = [sample_taps(N_TAPS)] if N_TAPS else []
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
