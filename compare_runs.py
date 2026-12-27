"""Сравнение прогонов: base / whole / completion.

Читает metrics.json и predictions.jsonl из директорий прогонов,
считает mean ± std по seed'ам и McNemar-тест между whole и completion
на одних и тех же примерах (alignment по idx).
"""
import argparse
import json
import re
from pathlib import Path

try:
    from scipy.stats import binomtest
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False


def detect_mode(metrics):
    adapter = metrics.get("adapter")
    if adapter is None:
        return "base"
    a = str(adapter).lower()
    if "completion" in a:
        return "completion"
    if "whole" in a:
        return "whole"
    return "unknown"


def extract_seed(path):
    m = re.search(r"seed[-_]?(\d+)", str(path))
    return int(m.group(1)) if m else None


def load_run(run_dir):
    run_dir = Path(run_dir)
    metrics_path = run_dir / "metrics.json"
    preds_path = run_dir / "predictions.jsonl"
    if not metrics_path.is_file():
        metrics_path = run_dir / "eval" / "metrics.json"
        preds_path = run_dir / "eval" / "predictions.jsonl"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"metrics.json не найден в {run_dir}")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    preds = []
    if preds_path.is_file():
        with preds_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    preds.append(json.loads(line))
    return {"dir": str(run_dir), "metrics": metrics, "preds": preds}


def mcnemar(preds_a, preds_b):
    """Точный McNemar (two-sided binomial). Возвращает b, c, p-value."""
    map_b = {p["idx"]: p for p in preds_b}
    b = c = n = 0
    for pa in preds_a:
        idx = pa["idx"]
        if idx not in map_b:
            continue
        pb = map_b[idx]
        ca = bool(pa.get("exact", False))
        cb = bool(pb.get("exact", False))
        if ca and not cb:
            b += 1
        elif cb and not ca:
            c += 1
        n += 1
    if b + c == 0:
        p = 1.0
    elif HAVE_SCIPY:
        p = min(1.0, binomtest(min(b, c), b + c, 0.5).pvalue * 2)
    else:
        p = None
    return {"n": n, "b": b, "c": c, "p_value": p}


def aggregate(runs, keys):
    out = {}
    for k in keys:
        vals = [r["metrics"].get(k) for r in runs
                if r["metrics"].get(k) is not None]
        if not vals:
            continue
        mean = sum(vals) / len(vals)
        if len(vals) > 1:
            var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
            std = var ** 0.5
        else:
            std = 0.0
        out[k] = {"mean": mean, "std": std, "n": len(vals), "values": vals}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="+",
                    help="Директории прогонов (содержат metrics.json и predictions.jsonl).")
    ap.add_argument("--out", type=Path, default=Path("runs/comparison.json"))
    ap.add_argument("--primary-seed", type=int, default=42,
                    help="Seed для парного McNemar (whole vs completion).")
    ap.add_argument("--keys", nargs="+",
                    default=["accuracy", "parse_rate", "empty_generations",
                             "mae_parsed", "mse_parsed",
                             "mae_excluding_extremes", "mse_excluding_extremes",
                             "extreme_errors_count"])
    args = ap.parse_args()

    runs = []
    for d in args.runs:
        try:
            r = load_run(d)
        except FileNotFoundError as e:
            print(f"[skip] {e}")
            continue
        r["mode"] = detect_mode(r["metrics"])
        r["seed"] = extract_seed(r["dir"])
        runs.append(r)

    if not runs:
        raise SystemExit("Не найдено ни одного прогона с metrics.json.")

    by_mode = {}
    for r in runs:
        by_mode.setdefault(r["mode"], []).append(r)

    summary = {mode: aggregate(mruns, args.keys) for mode, mruns in by_mode.items()}

    # McNemar для primary seed
    mcnemar_result = None
    whole_by_seed = {r["seed"]: r for r in by_mode.get("whole", []) if r["seed"] is not None}
    comp_by_seed = {r["seed"]: r for r in by_mode.get("completion", []) if r["seed"] is not None}
    if args.primary_seed in whole_by_seed and args.primary_seed in comp_by_seed:
        wr, cr = whole_by_seed[args.primary_seed], comp_by_seed[args.primary_seed]
        if wr["preds"] and cr["preds"]:
            mcnemar_result = mcnemar(wr["preds"], cr["preds"])
            mcnemar_result.update({
                "seed": args.primary_seed,
                "whole_dir": wr["dir"],
                "completion_dir": cr["dir"],
            })

    print("\n=== Сводка по режимам (mean ± std по seed'ам) ===")
    for mode in ("base", "whole", "completion"):
        if mode not in summary:
            continue
        print(f"\n[{mode}]  прогонов: {len(by_mode[mode])}")
        for k, v in summary[mode].items():
            print(f"  {k:26s}: {v['mean']:.4f} ± {v['std']:.4f}  "
                  f"(n={v['n']}, values={[round(x, 4) for x in v['values']]})")

    if mcnemar_result:
        p = mcnemar_result["p_value"]
        print(f"\n=== McNemar (seed {mcnemar_result['seed']}, n={mcnemar_result['n']}) ===")
        print(f"  whole correct, completion wrong (b) = {mcnemar_result['b']}")
        print(f"  whole wrong, completion correct (c) = {mcnemar_result['c']}")
        print(f"  p-value = {p if p is None else round(p, 6)}")
        if p is not None and p >= 0.05:
            print("  → разница статистически незначима (p ≥ 0.05)")
        if not HAVE_SCIPY:
            print("  ! scipy не установлен — p-value не посчитан (pip install scipy)")

    result = {
        "summary": summary,
        "by_mode_runs": {m: [r["dir"] for r in mr] for m, mr in by_mode.items()},
        "mcnemar_primary": mcnemar_result,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nСохранено: {args.out}")


if __name__ == "__main__":
    main()
