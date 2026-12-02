"""Vision extension (proposal §2.6): the tables and figures behind docs/vision.md and the report.

    python scripts/vision_report.py

Kept is the group's measure: of the questions the dense model answers correctly, the share a run still gets right.
Vision kept is the mean over POPE, MMBench and TextVQA (300 questions each; "correct" for TextVQA = VQA accuracy 1);
text kept is the mean over the 7 capabilities of the 1,000-question suite. Intervals are 95% bootstrap intervals over
the dense-correct questions (2,000 resamples within each task or capability); differences between two runs of the
same model (recovery, calibration) use paired resamples, so they are tighter than the two intervals suggest.

Reads results/vision/<model>/ and results/vision_image/<model>/ (vision_eval.py), results/eval/ (text, bf16 on the
4090), results/eval_t4*/ (text on the Kaggle T4 in float16, for the calibration comparison) and results/recovery/
(text after recovery). Writes results/vision/summary.md, results/vision/summary.json and results/figures/vision_*.png.
"""
import json
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kdcore.eval.damage import categories, suite  # noqa: E402

MODELS = {"3B": "mistralai/Ministral-3-3B-Instruct-2512-BF16", "8B": "mistralai/Ministral-3-8B-Instruct-2512-BF16"}
SETTINGS = ["width_0.2", "width_0.3", "width_0.4", "depth_0.1", "depth_0.2", "depth_0.3", "24"]
LABEL = {"width_0.2": "width 20%", "width_0.3": "width 30%", "width_0.4": "width 40%", "depth_0.1": "depth 10%",
         "depth_0.2": "depth 20%", "depth_0.3": "depth 30%", "24": "2:4"}
TASKS = ("pope", "mmbench", "textvqa")
TASK_LABEL = {"pope": "POPE (objects)", "mmbench": "MMBench (perception)", "textvqa": "TextVQA (reading)"}
RECOVERY = {"3B": "width_0.2", "8B": "width_0.3"}  # the settings the group recovered with text-only LoRA
BUDGETS = (1000, 2000, 4000)
REPS = 2000
TEXT_C, VISION_C = "#9e9e9e", "#1D7874"
TASK_C = {"pope": "#7fb8b4", "mmbench": "#3f948f", "textvqa": "#0b4f4c"}
FIG = ROOT / "results" / "figures"
plt.rcParams.update({"font.size": 12, "axes.titlesize": 14, "axes.titleweight": "bold", "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight"})


def slug(model):
    return model.replace("/", "__")


def load(path):
    """Per-item records {id: record} of one run, or None."""
    path = Path(path)
    if not path.exists():
        return None
    items = json.loads(path.read_text(encoding="utf-8"))["items"]
    return items if isinstance(items, dict) else {r["id"]: r for r in items}


def vision_path(model, cfg, calib=""):
    return ROOT / "results" / f"vision{calib}" / slug(model) / f"{cfg}.json"


def text_path(model, cfg, eval_dir="eval"):
    base, _, run = cfg.partition("+")
    if run:
        return ROOT / "results" / "recovery" / slug(model) / base / f"{run}.json"
    return ROOT / "results" / eval_dir / slug(model) / f"{cfg}.json"


def run_name(budget):
    return f"proportional_{budget}_kd0.5"


# ------------------------------------------------------------------------------------------- kept + bootstrap
def vision_groups(dense):
    return {t: [i for i, r in dense.items() if r["task"] == t and r["score"] >= 0.999] for t in TASKS}


def text_groups(dense):
    """{capability: ids of the suite items the dense model answers correctly}, as kdcore.eval.damage.kept."""
    out = {c: [] for c in categories()}
    for it in suite():
        if dense[it["id"]]["correct"]:
            out[it["category"]].append(it["id"])
    return out


def vision_value(run, ids, field="score"):
    return sum(float(run[i].get(field, 0.0)) for i in ids) / len(ids)


def text_value(run, ids):
    return sum(bool(run[i]["correct"]) for i in ids) / len(ids)


def group_means(run, groups, value):
    return {g: value(run, ids) for g, ids in groups.items() if ids}


def resamples(groups, seed=0):
    rng = random.Random(seed)
    for _ in range(REPS):
        yield {g: [ids[rng.randrange(len(ids))] for _ in ids] for g, ids in groups.items() if ids}


def ci(xs):
    xs = sorted(xs)
    return [xs[int(0.025 * len(xs))], xs[int(0.975 * len(xs)) - 1]]


def interval(runs, groups, value, combine=np.mean):
    """95% interval of combine(per-group kept) for one run, or of the difference runs[1] - runs[0] (paired)."""
    vals = []
    for s in resamples(groups):
        v = [combine(list(group_means(r, s, value).values())) for r in runs]
        vals.append(v[0] if len(v) == 1 else v[1] - v[0])
    return ci(vals)


def vision_row(model, cfg, dense, groups, calib=""):
    run = load(vision_path(model, cfg, calib))
    if run is None:
        return None
    per = group_means(run, groups, vision_value)
    tv = groups["textvqa"]
    row = {"config": cfg, "vision": float(np.mean(list(per.values()))), **per,
           "vision_ci": interval([run], groups, vision_value)}
    if all("contains" in run[i] for i in tv):
        row["textvqa_contains"] = vision_value(run, tv, "contains")
        row["textvqa_short"] = sum(bool(run[i]["short"]) for i in tv) / len(tv)
    return row


def text_kept(model, cfg, eval_dir="eval", dense_dir=None):
    dense = load(text_path(model, "dense", dense_dir or eval_dir))
    run = load(text_path(model, cfg, eval_dir))
    if dense is None or run is None:
        return None, None
    groups = text_groups(dense)
    return float(np.mean(list(group_means(run, groups, text_value).values()))), groups


# -------------------------------------------------------------------------------------------------- tables
def pct(x, signed=False):
    if x is None or x != x:
        return "–"
    return f"{100 * x:+.0f}" if signed else f"{100 * x:.0f}"


def pct_ci(c, signed=False):
    return f"[{pct(c[0], signed)}, {pct(c[1], signed)}]" if c else ""


def damage_map(model):
    dense = load(vision_path(model, "dense"))
    groups = vision_groups(dense)
    rows = []
    for cfg in SETTINGS:
        r = vision_row(model, cfg, dense, groups)
        if r is None:
            continue
        r["text"], _ = text_kept(model, cfg)
        rows.append(r)
    return rows


def recovery(model, setting):
    dense = load(vision_path(model, "dense"))
    vg = vision_groups(dense)
    tdense = load(text_path(model, "dense"))
    tg = text_groups(tdense)
    base_v, base_t = load(vision_path(model, setting)), load(text_path(model, setting))
    rows = []
    for budget in (0, *BUDGETS):
        cfg = setting if budget == 0 else f"{setting}+{run_name(budget)}"
        v, t = load(vision_path(model, cfg)), load(text_path(model, cfg))
        if v is None:
            continue
        per = group_means(v, vg, vision_value)
        row = {"budget": budget, "config": cfg, "vision": float(np.mean(list(per.values()))), **per,
               "vision_ci": interval([v], vg, vision_value),
               "text": float(np.mean(list(group_means(t, tg, text_value).values()))) if t else None,
               "text_ci": interval([t], tg, text_value) if t else None}
        if budget:
            row["d_vision_ci"] = interval([base_v, v], vg, vision_value)
            row["d_textvqa_ci"] = interval([base_v, v], {"textvqa": vg["textvqa"]}, vision_value)
            row["d_text_ci"] = interval([base_t, t], tg, text_value) if t and base_t else None
        rows.append(row)
    return rows


def calibration(model):
    """Chat (the group's) vs. image-text calibration at the same width settings; text from the T4 runs."""
    dense = load(vision_path(model, "dense"))
    vg = vision_groups(dense)
    tdense = load(text_path(model, "dense", "eval_t4"))
    rows = []
    if tdense is None:
        return rows
    tg = text_groups(tdense)
    for cfg in ("width_0.2", "width_0.3"):
        runs = {}
        for calib, vdir, tdir in (("chat", "", "eval_t4"), ("image", "_image", "eval_t4_image")):
            v, t = load(vision_path(model, cfg, vdir)), load(text_path(model, cfg, tdir))
            if v is None or t is None:
                continue
            per = group_means(v, vg, vision_value)
            runs[calib] = (v, t)
            rows.append({"config": cfg, "calib": calib, "vision": float(np.mean(list(per.values()))), **per,
                         "vision_ci": interval([v], vg, vision_value),
                         "text": float(np.mean(list(group_means(t, tg, text_value).values()))),
                         "text_ci": interval([t], tg, text_value)})
        if len(runs) == 2:
            rows[-1]["d_vision_ci"] = interval([runs["chat"][0], runs["image"][0]], vg, vision_value)
            rows[-1]["d_text_ci"] = interval([runs["chat"][1], runs["image"][1]], tg, text_value)
            rows[-1]["d_textvqa_ci"] = interval([runs["chat"][0], runs["image"][0]], {"textvqa": vg["textvqa"]},
                                                vision_value)
    return rows


# ------------------------------------------------------------------------------------------------- figures
def fig_text_vs_vision(maps):
    fig, axs = plt.subplots(1, len(maps), figsize=(6.2 * len(maps), 4.2), sharey=True)
    for ax, (name, rows) in zip(np.atleast_1d(axs), maps.items()):
        by = {r["config"]: r for r in rows}
        x = np.arange(len(SETTINGS))
        for k, (key, lab, col) in enumerate([("text", "text (7 capabilities)", TEXT_C),
                                             ("vision", "vision (3 image tasks)", VISION_C)]):
            vals = [by[c][key] if c in by and by[c].get(key) is not None else np.nan for c in SETTINGS]
            pos = x + (k - 0.5) * 0.38
            ax.bar(pos, vals, 0.36, color=col, label=lab, edgecolor="white", linewidth=2)
            tops = list(vals)
            if key == "vision":
                lo = [by[c]["vision"] - by[c]["vision_ci"][0] if c in by else 0 for c in SETTINGS]
                hi = [by[c]["vision_ci"][1] - by[c]["vision"] if c in by else 0 for c in SETTINGS]
                ax.errorbar(pos, vals, yerr=[lo, hi], fmt="none", ecolor="#333333", elinewidth=1, capsize=2)
                tops = [v + h for v, h in zip(vals, hi)]
            for p, v, top in zip(pos, vals, tops):
                if v == v:
                    ax.text(p, top + 0.015, f"{100 * v:.0f}", ha="center", fontsize=8.5, color="#555555")
            if key == "text":
                for p, v, c in zip(pos, vals, SETTINGS):
                    if v != v and c in by:
                        ax.text(p, 0.015, "skipped", ha="center", va="bottom", fontsize=8, color="#888888", rotation=90)
        ax.set_xticks(x, [LABEL[c] for c in SETTINGS], rotation=30, ha="right")
        ax.set_ylim(0, 1.08)
        ax.axhline(1, color="#bbbbbb", ls=":", lw=1)
        ax.set_title(f"Ministral 3 {name}")
        ax.grid(axis="y", color="#eeeeee")
        ax.set_axisbelow(True)
    np.atleast_1d(axs)[0].set_ylabel("kept (share of dense-correct answers)")
    h, lab = np.atleast_1d(axs)[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=2, frameon=False, fontsize=11, bbox_to_anchor=(0.5, 1.06))
    fig.savefig(FIG / "vision_1_text_vs_vision.png")
    plt.close(fig)


def fig_skills(maps):
    """Heat table: rows = the 3 vision tasks and the 7 text capabilities, columns = settings."""
    caps = categories()
    fig, axs = plt.subplots(1, len(maps), figsize=(5.2 * len(maps) + 1.8, 4.8), sharey=True,
                            gridspec_kw={"wspace": 0.06})
    for ax, (name, rows) in zip(np.atleast_1d(axs), maps.items()):
        model = MODELS[name]
        tdense = load(text_path(model, "dense"))
        tg = text_groups(tdense) if tdense else {}
        by = {r["config"]: r for r in rows}
        M = np.full((len(TASKS) + len(caps), len(SETTINGS)), np.nan)
        for j, cfg in enumerate(SETTINGS):
            if cfg in by:
                for i, t in enumerate(TASKS):
                    M[i, j] = by[cfg][t]
            t = load(text_path(model, cfg))
            if t is not None and tg:
                per = group_means(t, tg, text_value)
                for i, c in enumerate(caps):
                    M[len(TASKS) + i, j] = per.get(c, np.nan)
        im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M[i, j]
                ax.text(j, i, "–" if v != v else f"{100 * v:.0f}", ha="center", va="center", fontsize=9,
                        color="white" if v == v and v > 0.6 else "#222222")
        ax.axhline(len(TASKS) - 0.5, color="white", lw=4)
        ax.set_xticks(range(len(SETTINGS)), [LABEL[c] for c in SETTINGS], rotation=30, ha="right")
        ax.set_yticks(range(M.shape[0]), [TASK_LABEL[t] for t in TASKS] + caps)
        ax.tick_params(axis="y", length=0)
        ax.set_title(f"Ministral 3 {name}: kept by skill")
        for s in ax.spines.values():
            s.set_visible(False)
    fig.colorbar(im, ax=axs, fraction=0.02, label="kept")
    fig.savefig(FIG / "vision_2_skills.png")
    plt.close(fig)


def fig_recovery(recs):
    fig, axs = plt.subplots(1, len(recs), figsize=(5.6 * len(recs), 4.2), sharey=True)
    for ax, (name, rows) in zip(np.atleast_1d(axs), recs.items()):
        x = [r["budget"] / 1000 for r in rows]
        ax.plot(x, [r["text"] for r in rows], "s--", color=TEXT_C, lw=2, ms=6, label="text")
        ax.plot(x, [r["vision"] for r in rows], "o-", color=VISION_C, lw=2.8, ms=7, label="vision (mean)")
        ax.fill_between(x, [r["vision_ci"][0] for r in rows], [r["vision_ci"][1] for r in rows], color=VISION_C,
                        alpha=0.12, lw=0)
        for t, m in zip(TASKS, ("^", "v", "D")):
            ax.plot(x, [r[t] for r in rows], m + ":", color=TASK_C[t], lw=1.5, ms=5, label=TASK_LABEL[t])
        ax.set_xticks([0, 1, 2, 4], ["none", "1k", "2k", "4k"])
        ax.set_xlabel("text-only LoRA recovery (examples)")
        ax.set_title(f"Ministral 3 {name}, {LABEL[RECOVERY[name]]}")
        ax.grid(axis="y", color="#eeeeee")
        ax.set_ylim(0.3, 1.0)
    np.atleast_1d(axs)[0].set_ylabel("kept")
    np.atleast_1d(axs)[-1].legend(loc="lower right", fontsize=9, frameon=False)
    fig.savefig(FIG / "vision_3_recovery.png")
    plt.close(fig)


def fig_calibration(rows):
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(7.2, 4))
    groups = [(cfg, key) for cfg in ("width_0.2", "width_0.3") for key in ("text", "vision", "textvqa")]
    lab = {"text": "text", "vision": "vision", "textvqa": "TextVQA"}
    x = np.arange(len(groups))
    for k, (calib, col, name) in enumerate([("chat", "#bdbdbd", "chat text (group default)"),
                                            ("image", VISION_C, "image + caption")]):
        by = {r["config"]: r for r in rows if r["calib"] == calib}
        vals = [by[c][key] if c in by else np.nan for c, key in groups]
        bars = ax.bar(x + (k - 0.5) * 0.38, vals, 0.36, color=col, label=name, edgecolor="white", linewidth=2)
        ax.bar_label(bars, labels=["" if v != v else f"{100 * v:.0f}" for v in vals], fontsize=9, color="#555555")
    ax.set_xticks(x, [f"{lab[key]}\n{LABEL[c]}" for c, key in groups])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("kept")
    ax.set_title("Ministral 3 3B: calibration data for width pruning")
    ax.legend(fontsize=10, frameon=False, loc="upper right", title="calibrated on", title_fontsize=10)
    ax.grid(axis="y", color="#eeeeee")
    ax.set_axisbelow(True)
    fig.savefig(FIG / "vision_4_calibration.png")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------- main
def main():
    FIG.mkdir(parents=True, exist_ok=True)
    maps = {name: damage_map(m) for name, m in MODELS.items() if load(vision_path(m, "dense"))}
    recs = {name: recovery(MODELS[name], RECOVERY[name]) for name in maps}
    recs = {k: v for k, v in recs.items() if len(v) > 1}
    calib = calibration(MODELS["3B"])

    out = ["# Vision extension: summary", "",
           "Generated by `scripts/vision_report.py`. Kept in %; 95% bootstrap intervals in brackets; Δ = change "
           "with a paired 95% interval.", ""]
    for name, rows in maps.items():
        out += [f"## Damage map, Ministral 3 {name}", "",
                "| setting | text kept | vision kept | POPE | MMBench | TextVQA | TextVQA contains | short answers |",
                "|---|---|---|---|---|---|---|---|"]
        for r in rows:
            out.append(f"| {LABEL[r['config']]} | {pct(r.get('text'))} | {pct(r['vision'])} {pct_ci(r['vision_ci'])} | "
                       f"{pct(r['pope'])} | {pct(r['mmbench'])} | {pct(r['textvqa'])} | "
                       f"{pct(r.get('textvqa_contains'))} | {pct(r.get('textvqa_short'))} |")
        out.append("")
    for name, rows in recs.items():
        out += [f"## Text-only recovery, Ministral 3 {name} {LABEL[RECOVERY[name]]}", "",
                "| recovery | text kept | Δ text | vision kept | Δ vision | TextVQA | Δ TextVQA | MMBench | POPE |",
                "|---|---|---|---|---|---|---|---|---|"]
        base = rows[0]
        for r in rows:
            d = lambda k: r[k] - base[k] if r.get(k) is not None and base.get(k) is not None else None  # noqa: E731
            out.append(f"| {'none' if not r['budget'] else str(r['budget'] // 1000) + 'k'} | {pct(r['text'])} | "
                       f"{pct(d('text'), True) if r['budget'] else ''} {pct_ci(r.get('d_text_ci'), True)} | "
                       f"{pct(r['vision'])} | {pct(d('vision'), True) if r['budget'] else ''} "
                       f"{pct_ci(r.get('d_vision_ci'), True)} | {pct(r['textvqa'])} | "
                       f"{pct(d('textvqa'), True) if r['budget'] else ''} {pct_ci(r.get('d_textvqa_ci'), True)} | "
                       f"{pct(r['mmbench'])} | {pct(r['pope'])} |")
        out.append("")
    if calib:
        out += ["## Calibration data for width pruning, Ministral 3 3B (text and vision on the Kaggle T4, float16)", "",
                "| setting | calibration | text kept | vision kept | POPE | MMBench | TextVQA |",
                "|---|---|---|---|---|---|---|"]
        for r in calib:
            extra = ""
            if "d_vision_ci" in r:
                extra = (f" (image − chat: text {pct_ci(r['d_text_ci'], True)}, vision {pct_ci(r['d_vision_ci'], True)}"
                         f", TextVQA {pct_ci(r['d_textvqa_ci'], True)})")
            out.append(f"| {LABEL[r['config']]} | {r['calib']}{extra} | {pct(r['text'])} {pct_ci(r['text_ci'])} | "
                       f"{pct(r['vision'])} {pct_ci(r['vision_ci'])} | {pct(r['pope'])} | {pct(r['mmbench'])} | "
                       f"{pct(r['textvqa'])} |")
        out.append("")
    (ROOT / "results" / "vision" / "summary.md").write_text("\n".join(out), encoding="utf-8")
    (ROOT / "results" / "vision" / "summary.json").write_text(
        json.dumps({"damage_map": maps, "recovery": recs, "calibration": calib}, indent=1), encoding="utf-8")
    fig_text_vs_vision(maps)
    fig_skills(maps)
    if recs:
        fig_recovery(recs)
    fig_calibration(calib)
    print("\n".join(out))


if __name__ == "__main__":
    main()
