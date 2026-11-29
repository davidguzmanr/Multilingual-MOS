"""Quality checks on the HumanSignal (Label Studio) annotation export of one language, per annotator.
Joins the export with the pinned clips table (duration, system, dataset) and the proxy scores (UTMOS, omniASR CER), then reports
for every annotator: time spent per clip vs clip duration (did they listen to the whole clip?), rating distributions (do they
use the whole 1-5 scale?), whether the two scales are kept apart, agreement with the other annotators (leave-one-out
Spearman, Krippendorff's alpha with/without them), and sanity checks against external signals (ground truth should be
intelligible; naturalness should track UTMOS; intelligibility should track ASR CER). Ratings are NOT anonymised here.

    python src/annotation_qc.py --language Hausa
Writes data/annotation-qc/<Language>_annotators.csv, <Language>_system_means.csv and data/figures/annotation-qc/<Language>.png
"""
import argparse, os, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr

REPO = "/network/scratch/g/guzmand/Repositories/Multilingual-MOS"
CLIPS = f"{REPO}/data/hf-upload/clips_a6ea421b.csv"
SESSION_BREAK_S = 600          # a gap longer than this between two submissions is a break, not time spent on the clip
FLAGS = dict(short_listen=0.10, loo_rho=0.40, mode_share=0.60, same_rating=0.80, gt_intell=3.5)


def krippendorff_alpha(wide):
    """Interval-metric Krippendorff's alpha; wide = DataFrame tasks x annotators with NaN for missing."""
    v = wide.to_numpy(dtype=float); m = (~np.isnan(v)).sum(1); v = v[m >= 2]; m = m[m >= 2]
    Do = sum(np.nansum((row[:, None] - row[None, :]) ** 2) / (mu - 1) for row, mu in zip(v, m))
    allv = v[~np.isnan(v)]; n = len(allv)
    De = np.sum((allv[:, None] - allv[None, :]) ** 2) / (n - 1)
    return 1 - Do / De if De else np.nan


def runs(x):
    """Longest run of identical consecutive values and the share of consecutive pairs that repeat."""
    x = np.asarray(x); same = x[1:] == x[:-1]
    best = cur = 1
    for s in same: cur = cur + 1 if s else 1; best = max(best, cur)
    return best, same.mean() if len(same) else np.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("--language", required=True)
    ap.add_argument("--exclude", nargs="*", default=[], help="annotators (emails) to drop entirely, e.g. work that was rejected and is being redone"); a = ap.parse_args()
    L = a.language
    d = pd.read_csv(f"{REPO}/data/annotations/{L}.csv")
    if a.exclude: print(f"excluding {a.exclude}: {d.annotator.isin(a.exclude).sum()} annotations"); d = d[~d.annotator.isin(a.exclude)]
    for c in ["naturalness", "intelligibility"]: d[c] = d[c].str.extract(r"^(\d)").astype(int)
    clips = pd.read_csv(CLIPS, dtype={"clip_id": str}); clips = clips[clips.language == L]
    d = d.merge(clips[["url", "system", "dataset", "clip_id", "duration_s"]], left_on="audio_url", right_on="url", how="left")
    px = pd.read_csv(f"{REPO}/data/proxy/{L}_scores.csv")[["system", "clip_id", "utmos", "cer_plain"]]
    d = d.merge(px, on=["system", "clip_id"], how="left")
    assert d.duration_s.notna().all(), "some audio_url not found in the pinned clips table"
    d["created_at"] = pd.to_datetime(d.created_at); d = d.sort_values(["annotator", "created_at"])
    d["gap_s"] = d.groupby("annotator").created_at.diff().dt.total_seconds()        # time since the annotator's previous submission
    d["lead_ratio"] = d.lead_time / d.duration_s
    d["gap_ratio"] = np.where(d.gap_s < SESSION_BREAK_S, d.gap_s / d.duration_s, np.nan)
    n_tasks = clips.shape[0]; annotators = sorted(d.annotator.unique())
    print(f"{L}: {len(d)} annotations, {len(annotators)} annotators, {d.id.nunique()}/{n_tasks} tasks, "
          f"{d.groupby('id').size().mean():.2f} ratings per task; duplicates (annotator, task): {d.duplicated(['annotator', 'id']).sum()}")

    # overall agreement
    wide = {c: d.pivot_table(index="id", columns="annotator", values=c) for c in ["naturalness", "intelligibility"]}
    alpha = {c: krippendorff_alpha(w) for c, w in wide.items()}
    print(f"Krippendorff alpha (interval), all annotators: naturalness {alpha['naturalness']:.3f}, intelligibility {alpha['intelligibility']:.3f}")
    for c in wide:
        print(f"\npairwise Spearman, {c}:"); print(wide[c].corr(method="spearman").round(2).to_string())

    sys_mean = d.groupby("system").naturalness.mean(); trivial = {"ground-truth", *sys_mean[sys_mean < 1.6].index}
    order = d.assign(rank=d.groupby("annotator").created_at.rank()).pivot_table(index="id", columns="annotator", values="rank").corr(method="spearman")
    print(f"task order: min pairwise Spearman of submission order between annotators {order.to_numpy().min():.2f} (1.00 = everyone saw the tasks in the same order)")
    rows = []
    for ann in annotators:
        g = d[d.annotator == ann]; o = d[d.annotator != ann]; gs = g[g.system != "ground-truth"]
        others = o.groupby("id")[["naturalness", "intelligibility"]].mean()
        gg = g.set_index("id").join(others, rsuffix="_others"); gm = gg[~gg.system.isin(trivial)]
        r = dict(annotator=ann, n=len(g), first=g.created_at.min().strftime("%m-%d %H:%M"), last=g.created_at.max().strftime("%m-%d %H:%M"),
                 active_h=g.gap_s[g.gap_s < SESSION_BREAK_S].sum() / 3600,
                 lead_med_s=g.lead_time.median(), lead_ratio_med=g.lead_ratio.median(), short_lead=(g.lead_time < g.duration_s).mean(),
                 n_short_lead=int((g.lead_time < g.duration_s).sum()), n_short_lead3=int((g.lead_time < g.duration_s + 3).sum()),
                 short_lead3=(g.lead_time < g.duration_s + 3).mean(), gap_ratio_med=g.gap_ratio.median(), short_gap=(g.gap_ratio < 1).mean(),
                 nat_mean=g.naturalness.mean(), nat_std=g.naturalness.std(), int_mean=g.intelligibility.mean(), int_std=g.intelligibility.std(),
                 nat_hist="/".join(str((g.naturalness == k).sum()) for k in range(1, 6)), int_hist="/".join(str((g.intelligibility == k).sum()) for k in range(1, 6)),
                 nat_mode_share=g.naturalness.value_counts(normalize=True).iloc[0], int_mode_share=g.intelligibility.value_counts(normalize=True).iloc[0],
                 same_rating=(g.naturalness == g.intelligibility).mean(), nat_int_rho=spearmanr(g.naturalness, g.intelligibility).statistic,
                 loo_rho_nat=spearmanr(gg.naturalness, gg.naturalness_others, nan_policy="omit").statistic,
                 loo_rho_int=spearmanr(gg.intelligibility, gg.intelligibility_others, nan_policy="omit").statistic,
                 loo_mid_nat=spearmanr(gm.naturalness, gm.naturalness_others, nan_policy="omit").statistic,       # without ground truth and floor systems,
                 loo_mid_int=spearmanr(gm.intelligibility, gm.intelligibility_others, nan_policy="omit").statistic,  # where agreement is trivial
                 alpha_drop_nat=krippendorff_alpha(wide["naturalness"].drop(columns=ann)) - alpha["naturalness"],
                 alpha_drop_int=krippendorff_alpha(wide["intelligibility"].drop(columns=ann)) - alpha["intelligibility"],
                 utmos_rho=spearmanr(gs.naturalness, gs.utmos, nan_policy="omit").statistic, cer_rho=spearmanr(gs.intelligibility, -gs.cer_plain, nan_policy="omit").statistic,
                 drift_nat=g.naturalness.iloc[len(g) // 2:].mean() - g.naturalness.iloc[:len(g) // 2].mean(), drift_int=g.intelligibility.iloc[len(g) // 2:].mean() - g.intelligibility.iloc[:len(g) // 2].mean(),
                 gt_nat=g[g.system == "ground-truth"].naturalness.mean(), gt_int=g[g.system == "ground-truth"].intelligibility.mean(),
                 nat_longest_run=runs(g.naturalness)[0], nat_repeat_share=runs(g.naturalness)[1], int_longest_run=runs(g.intelligibility)[0])
        flags = []
        if r["short_lead"] > FLAGS["short_listen"] / 2: flags.append(f"submitted before the clip could finish on {r['n_short_lead']} clips ({r['short_lead']:.0%})")
        if r["short_lead3"] > FLAGS["short_listen"]: flags.append(f"lead_time < clip + 3 s on {r['short_lead3']:.0%}")
        if r["loo_mid_nat"] < FLAGS["loo_rho"]: flags.append(f"weak agreement among the mid-range systems (rho nat {r['loo_mid_nat']:.2f})")
        if min(r["loo_rho_nat"], r["loo_rho_int"]) < FLAGS["loo_rho"]: flags.append(f"low agreement with others (rho nat {r['loo_rho_nat']:.2f}, int {r['loo_rho_int']:.2f})")
        if max(r["nat_mode_share"], r["int_mode_share"]) > FLAGS["mode_share"]: flags.append(f"one rating used {max(r['nat_mode_share'], r['int_mode_share']):.0%} of the time")
        if r["same_rating"] > FLAGS["same_rating"]: flags.append(f"naturalness == intelligibility on {r['same_rating']:.0%}")
        if r["gt_int"] < FLAGS["gt_intell"]: flags.append(f"ground truth rated unintelligible ({r['gt_int']:.2f})")
        r["qc_flags"] = "; ".join(flags); rows.append(r)
    res = pd.DataFrame(rows).set_index("annotator")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
    print("\n== time per clip (lead_time = seconds the task was open in the editor; gap = seconds since previous submission, breaks > 10 min excluded) ==")
    print(res[["n", "first", "last", "active_h", "lead_med_s", "lead_ratio_med", "n_short_lead", "short_lead", "n_short_lead3", "short_lead3", "gap_ratio_med", "short_gap"]].round(2).to_string())
    print("\n== scale usage (hist = counts of 1/2/3/4/5) ==")
    print(res[["nat_hist", "nat_mean", "nat_std", "nat_mode_share", "int_hist", "int_mean", "int_std", "int_mode_share", "same_rating", "nat_int_rho", "nat_longest_run", "nat_repeat_share"]].round(2).to_string())
    print("\n== agreement and validity (loo = Spearman vs mean of the other annotators; alpha_drop = change in Krippendorff alpha when this annotator is removed; "
          f"loo_mid = same without ground truth and floor systems {sorted(trivial)}; utmos_rho = naturalness vs UTMOS and cer_rho = intelligibility vs -CER on synthesized clips only; gt_* = mean rating given to ground truth; drift = 2nd half mean - 1st half mean) ==")
    print(res[["loo_rho_nat", "loo_rho_int", "loo_mid_nat", "loo_mid_int", "alpha_drop_nat", "alpha_drop_int", "utmos_rho", "cer_rho", "gt_nat", "gt_int", "drift_nat", "drift_int"]].round(2).to_string())
    short = d[d.lead_time < d.duration_s]
    if len(short): print("\n== annotations with lead_time shorter than the clip =="); print(short[["annotator", "clip_id", "system", "duration_s", "lead_time", "gap_s", "naturalness", "intelligibility"]].round(1).to_string(index=False))
    print("\n== flags =="); [print(f"  {ann}: {f or 'none'}") for ann, f in res.qc_flags.items()]

    sm = d.pivot_table(index="system", columns="annotator", values=["naturalness", "intelligibility"], aggfunc="mean")
    sm[("naturalness", "ALL")] = d.groupby("system").naturalness.mean(); sm[("intelligibility", "ALL")] = d.groupby("system").intelligibility.mean()
    sm = sm.sort_values(("naturalness", "ALL"), ascending=False)
    proxy = d.drop_duplicates(["system", "clip_id"]).groupby("system")[["utmos", "cer_plain"]].mean()
    sm[("naturalness", "UTMOS")] = proxy.utmos; sm[("intelligibility", "CER")] = proxy.cer_plain
    print("\n== mean rating per system and annotator ==")
    for c in ["naturalness", "intelligibility"]: print(f"-- {c}"); print(sm[c].round(2).to_string())

    os.makedirs(f"{REPO}/data/annotation-qc", exist_ok=True); os.makedirs(f"{REPO}/data/figures/annotation-qc", exist_ok=True)
    res.to_csv(f"{REPO}/data/annotation-qc/{L}_annotators.csv"); sm.round(3).to_csv(f"{REPO}/data/annotation-qc/{L}_system_means.csv")
    d.drop(columns=["instructions_html", "url"]).to_csv(f"{REPO}/data/annotation-qc/{L}_annotations_joined.csv", index=False)

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(len(annotators), 4, figsize=(16, 2.6 * len(annotators)), squeeze=False)
    for i, ann in enumerate(annotators):
        g = d[d.annotator == ann]
        for j, c in enumerate(["naturalness", "intelligibility"]):
            ax[i, j].bar(range(1, 6), [(g[c] == k).sum() for k in range(1, 6)], color="#4c72b0" if j == 0 else "#55a868")
            ax[i, j].set_xticks(range(1, 6)); ax[i, j].set_title(f"{ann.split('@')[0]}: {c}", fontsize=9)
        ax[i, 2].scatter(g.duration_s, g.lead_time.clip(upper=120), s=8, alpha=0.6); ax[i, 2].plot([0, 25], [0, 25], "r--", lw=1)
        ax[i, 2].set_xlabel("clip duration (s)"); ax[i, 2].set_ylabel("lead_time (s, capped 120)"); ax[i, 2].set_title("time on task vs clip length", fontsize=9)
        ax[i, 3].scatter(g.utmos, g.naturalness + np.random.uniform(-0.15, 0.15, len(g)), s=8, alpha=0.6)
        ax[i, 3].set_xlabel("UTMOS"); ax[i, 3].set_ylabel("naturalness"); ax[i, 3].set_title(f"naturalness vs UTMOS (rho {res.loc[ann, 'utmos_rho']:.2f})", fontsize=9)
    fig.suptitle(f"{L}: annotator checks"); fig.tight_layout(); fig.savefig(f"{REPO}/data/figures/annotation-qc/{L}.png", dpi=120)
    print(f"\nwrote data/annotation-qc/{L}_annotators.csv, {L}_system_means.csv, {L}_annotations_joined.csv and data/figures/annotation-qc/{L}.png")


if __name__ == "__main__":
    main()
