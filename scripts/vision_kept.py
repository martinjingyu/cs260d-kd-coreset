"""Vision vs. text damage on the group's `kept` measure, with 95% bootstrap intervals.

kept (per task) = of the questions the dense model gets right, the mean score the run still gets (POPE and MMBench
are 0/1; TextVQA uses VQA accuracy, and "right" for the dense model means accuracy 1). Vision kept is the mean of the
three tasks; text kept is the mean over the 7 capabilities of the 1,000-question suite (kdcore.eval.damage.kept),
read from results/eval/ for pruned settings and from results/recovery/ for <setting>+<run> configs.

    python scripts/vision_kept.py --model mistralai/Ministral-3-3B-Instruct-2512-BF16

Writes results/vision/<model>/kept.md and kept.json.
"""
import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kdcore.eval.damage import kept as text_kept_by_cap, load_items as load_text_items, mean  # noqa: E402

TASKS = ("pope", "mmbench", "textvqa")
ORDER = ["width_0.2", "width_0.3", "width_0.4", "depth_0.1", "depth_0.2", "depth_0.3", "24"]


def vision_rows(path):
    return {r["id"]: r for r in json.loads(path.read_text(encoding="utf-8"))["items"]}


def task_kept(dense, run, task, field="score", ids=None):
    ids = ids if ids is not None else [i for i, r in dense.items() if r["task"] == task and r["score"] >= 0.999]
    return sum(run[i].get(field, 0.0) for i in ids) / len(ids) if ids else float("nan")


def bootstrap(dense, run, reps=2000, seed=0):
    """95% intervals for each task's kept and for the vision mean, resampling dense-correct items within tasks."""
    rng = random.Random(seed)
    solved = {t: [i for i, r in dense.items() if r["task"] == t and r["score"] >= 0.999] for t in TASKS}
    per_task = {t: [] for t in TASKS}
    means = []
    for _ in range(reps):
        vals = []
        for t in TASKS:
            s = solved[t]
            v = task_kept(dense, run, t, ids=[s[rng.randrange(len(s))] for _ in s]) if s else float("nan")
            per_task[t].append(v)
            vals.append(v)
        means.append(sum(vals) / len(vals))

    def ci(xs):
        xs = sorted(x for x in xs if x == x)
        return [round(xs[int(0.025 * len(xs))], 4), round(xs[int(0.975 * len(xs)) - 1], 4)] if xs else None
    return {t: ci(v) for t, v in per_task.items()}, ci(means)


def text_kept(model, cfg, text_dir=None, dense_dir=None):
    """Text kept of `cfg` against the dense model: pruned runs from `text_dir` (default results/eval), the dense
    run from `dense_dir` (default: `text_dir`), recovered runs from results/recovery/."""
    slug = model.replace("/", "__")
    text_dir = Path(text_dir or ROOT / "results" / "eval")
    dense = load_text_items(Path(dense_dir or text_dir) / slug / "dense.json")
    if dense is None:
        return None
    base, _, run = cfg.partition("+")
    path = (ROOT / "results" / "recovery" / slug / base / f"{run}.json") if run else (text_dir / slug / f"{cfg}.json")
    items = load_text_items(path)
    return mean(text_kept_by_cap(dense, items)) if items is not None else None


def sort_key(cfg):
    base, _, run = cfg.partition("+")
    budget = next((int(x) for x in run.split("_") if x.isdigit()), 0)
    return (ORDER.index(base) if base in ORDER else len(ORDER), budget, cfg)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="mistralai/Ministral-3-3B-Instruct-2512-BF16")
    p.add_argument("--vision_dir", default=None, help="default results/vision")
    p.add_argument("--text_dir", default=None, help="text suite runs of the pruned models; default results/eval")
    p.add_argument("--text_dense_dir", default=None, help="text suite run of the dense model; default --text_dir")
    p.add_argument("--reps", type=int, default=2000)
    args = p.parse_args()
    vdir = Path(args.vision_dir or ROOT / "results" / "vision") / args.model.replace("/", "__")
    dense_path = vdir / "dense.json"
    if not dense_path.exists():  # e.g. results/vision_image/: the dense model does not depend on calibration
        dense_path = ROOT / "results" / "vision" / args.model.replace("/", "__") / "dense.json"
    dense = vision_rows(dense_path)
    cfgs = sorted((f.stem for f in vdir.glob("*.json") if f.stem not in ("dense", "kept", "results_summary")),
                  key=sort_key)

    rows = []
    for cfg in cfgs:
        run = vision_rows(vdir / f"{cfg}.json")
        tasks = {t: task_kept(dense, run, t) for t in TASKS}
        ci_task, ci_mean = bootstrap(dense, run, args.reps)
        tv_dense_ok = [i for i, r in dense.items() if r["task"] == "textvqa" and r["score"] >= 0.999]
        rows.append({"config": cfg, "text_kept": text_kept(args.model, cfg, args.text_dir, args.text_dense_dir),
                     "vision_kept": sum(tasks.values()) / len(tasks), "vision_ci": ci_mean,
                     **tasks, "ci": ci_task,
                     "textvqa_contains": task_kept(dense, run, "textvqa", "contains", tv_dense_ok)
                     if tv_dense_ok and all("contains" in run[i] for i in tv_dense_ok) else None,
                     "textvqa_short": sum(run[i].get("short", False) for i in tv_dense_ok) / len(tv_dense_ok)
                     if tv_dense_ok and all("short" in run[i] for i in tv_dense_ok) else None})

    pct = lambda x: "–" if x is None or x != x else f"{100 * x:.0f}"  # noqa: E731
    lines = [f"# Vision vs. text kept: {args.model}", "",
             "Kept = of the questions the dense model gets right, the share the run still gets right; 95% bootstrap "
             "interval over those questions. TextVQA contains = the right text in any phrasing; short = answers of "
             "four words or fewer.", "",
             "| config | text kept | vision kept [95% CI] | POPE | MMBench | TextVQA | TextVQA contains | short |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        ci = r["vision_ci"] or (None, None)
        lines.append(f"| {r['config']} | {pct(r['text_kept'])} | {pct(r['vision_kept'])} "
                     f"[{pct(ci[0])}–{pct(ci[1])}] | {pct(r['pope'])} | {pct(r['mmbench'])} | {pct(r['textvqa'])} | "
                     f"{pct(r['textvqa_contains'])} | {pct(r['textvqa_short'])} |")
    (vdir / "kept.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (vdir / "kept.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
