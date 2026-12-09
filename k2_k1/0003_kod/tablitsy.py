"""Таблицы CSV из журналов прогонов (письмо 0001: Д9, п. 8 и п. 10).
Запуск: python tablitsy.py K2 --metric comp.mean.acc --pairs В1:В0 В2:В1 [--holm] [--runs runs] [--out reports/tables]
Числа берутся только из журналов. Если прогонов не хватает, в таблице стоит «нет данных»."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import komponent_tajriba as kt

SEEDS = (0, 1, 2)                                                          # п. 3.6: три зерна на фолд
COLS = ["metric", "arm_a", "arm_b", "mean_a", "mean_b", "diff", "ci_lo", "ci_hi", "n_pos_of_10", "verdict", "p_boot", "holm"]
HERE = Path(__file__).resolve().parent


def load(series, runs):
    logs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((Path(runs) / series).glob("*.json"))]
    return [g for g in logs if "metrics" in g]                             # журналы внутренней проверки в таблицы не идут


def value(log, metric):
    v = log["metrics"]
    for key in metric.split("."):
        v = v[key]
    return float(v)


def by_fold(logs, arm, metric, seeds=SEEDS):
    """-> ({фолд: (значение, исполнители)}, [фолды без полного набора прогонов]).
    Значение: сначала среднее по зёрнам, затем по разбиениям по жестам, если они есть."""
    cell, who = {}, {}
    for g in logs:
        if g["arm"] == arm:
            cell.setdefault(g["fold"], {}).setdefault(g["split"], {})[g["seed"]] = value(g, metric)
            who[g["fold"]] = "+".join(g.get("eval_signers") or [str(g["fold"])])
    splits = set().union(*[set(s) for s in cell.values()]) if cell else set()
    done, missing = {}, []
    for fold, per in sorted(cell.items()):
        if set(per) == splits and all(set(s) >= set(seeds) for s in per.values()):
            done[fold] = (float(np.mean([np.mean([s[z] for z in seeds]) for s in per.values()])), who[fold])
        else:
            missing.append(fold)
    return done, missing


def boot_p(d, n=20000, seed=0):
    """Двусторонняя вероятность по тому же пересэмплированию исполнителей, что в bootstrap_ci."""
    x, rng = np.asarray(d, float), np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(min(1.0, 2 * min((m <= 0).mean(), (m >= 0).mean())))


def holm(ps, alpha=0.01):
    """Поправка Холма (п. 8.6): какие сравнения остаются значимыми на уровне alpha."""
    keep, ok = [False] * len(ps), True
    for rank, i in enumerate(np.argsort(ps)):
        ok = ok and ps[i] <= alpha / (len(ps) - rank)
        keep[i] = bool(ok)
    return keep


def compare(logs, metric, a, b, n_folds=10, seeds=SEEDS):
    """Строка таблицы сравнения: попарные разности по исполнителям, интервал 99 %, вердикт (п. 8)."""
    row = dict.fromkeys(COLS, "")
    row.update(metric=metric, arm_a=a, arm_b=b, verdict="нет данных")
    (va, ma), (vb, mb) = by_fold(logs, a, metric, seeds), by_fold(logs, b, metric, seeds)
    folds = sorted(set(va) & set(vb))
    if len(folds) != n_folds or ma or mb or len(va) != len(vb):
        return row
    xa, xb = np.array([va[f][0] for f in folds]), np.array([vb[f][0] for f in folds])
    d = xa - xb
    lo, hi = kt.bootstrap_ci(d, n=20000, level=0.99)
    row.update(mean_a=xa.mean(), mean_b=xb.mean(), diff=d.mean(), ci_lo=lo, ci_hi=hi, n_pos_of_10=int((d > 0).sum()),
               verdict="установлено" if lo > 0 else "хуже" if hi < 0 else "не установлено", p_boot=boot_p(d))
    return row


def tables(series, metrics, pairs, runs, out, use_holm=False, n_folds=10):
    logs = load(series, runs)
    rows = [compare(logs, m, a, b, n_folds) for m in metrics for a, b in pairs]
    if use_holm:                                                           # несколько первичных сравнений: вердикт только после поправки
        live = [r for r in rows if r["verdict"] != "нет данных"]
        for r, keep in zip(live, holm([r["p_boot"] for r in live])):
            r["holm"] = "да" if keep else "нет"
            if not keep:
                r["verdict"] = "не установлено"
    signers = [dict(signer_code=who, arm=arm, metric=m, value=v) for m in metrics for arm in sorted({g["arm"] for g in logs})
               for v, who in by_fold(logs, arm, m)[0].values()]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, cols, data in ((f"{series}_compare.csv", COLS, rows), (f"{series}_by_signer.csv", ["signer_code", "arm", "metric", "value"], signers)):
        with open(out / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(data)
    return rows, signers


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("series")
    ap.add_argument("--metric", nargs="+", required=True)
    ap.add_argument("--pairs", nargs="+", required=True, help="пары вариантов вида А:Б, разность считается как А − Б")
    ap.add_argument("--holm", action="store_true")
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--runs", default=str(HERE / "runs"))
    ap.add_argument("--out", default=str(HERE / "reports" / "tables"))
    a = ap.parse_args(argv)
    for r in tables(a.series, a.metric, [p.split(":") for p in a.pairs], a.runs, a.out, a.holm, a.folds)[0]:
        print(r["metric"], r["arm_a"], "−", r["arm_b"], "|", r["verdict"], "|", r["diff"], r["ci_lo"], r["ci_hi"])


if __name__ == "__main__":
    main()
