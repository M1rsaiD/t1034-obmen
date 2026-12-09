"""Разметка и база кодов (письмо 0001: Д8, Д10, п. 5.4, серии К0 и К1).
Команды: k1 — показатели базы кодов. Команды pilot, check, agree, kod добавляются на этапе 1."""
import csv
from pathlib import Path

import numpy as np

import komponent_tajriba as kt

HERE = Path(__file__).resolve().parent


def write_csv(path, cols, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)


def neighbor_counts(codes):
    """Число соседей каждой единицы по формуле (2.3): единицы, отличающиеся не больше чем одним компонентом."""
    comps = list(next(iter(codes.values())))
    table = {k: {v: i for i, v in enumerate(sorted({c[k] for c in codes.values()}, key=str))} for k in comps}
    M = np.array([[table[k][c[k]] for k in comps] for c in codes.values()])
    return {s: int(((M != M[i]).sum(1) <= 1).sum()) - 1 for i, s in enumerate(codes)}       # без самой единицы


def base_tables(codes, units, out):
    """Серия К1. codes: {единица: {компонент: значение}} — база; units: {единица: (категория, число записей)} — весь корпус.
    Пишет K1_coverage.csv, K1_values.csv, K1_summary.csv, K1_groups.csv и возвращает сводку."""
    out = Path(out)
    comps = list(next(iter(codes.values())))
    cats = sorted({c for c, _ in units.values()})
    cov = [[cat, sum(c == cat for c, _ in units.values()), sum(units[u][0] == cat for u in codes),
            sum(units[u][1] for u in codes if units[u][0] == cat)] for cat in cats]
    cov.append(["всего", len(units), len(codes), sum(units[u][1] for u in codes)])
    write_csv(out / "K1_coverage.csv", ["категория", "единиц в корпусе", "единиц в базе", "записей покрыто"], cov)
    vals = [[k, v, sum(c[k] == v for c in codes.values()), sum(units[u][1] for u, c in codes.items() if c[k] == v)]
            for k in comps for v in sorted({c[k] for c in codes.values()}, key=str)]
    write_csv(out / "K1_values.csv", ["компонент", "значение", "единиц", "записей"], vals)
    groups = {}
    for u, c in codes.items():
        groups.setdefault(tuple(c[k] for k in comps), []).append(u)
    same = sorted((g for g in groups.items() if len(g[1]) > 1), key=lambda g: -len(g[1]))
    write_csv(out / "K1_groups.csv", ["группа", "размер", "код", "единицы"],
              [[i + 1, len(us), " | ".join(map(str, code)), "; ".join(us)] for i, (code, us) in enumerate(same)])
    nb = np.array(list(neighbor_counts(codes).values()))
    q1, med, q3 = np.percentile(nb, [25, 50, 75])
    summary = dict(units=len(codes), U=kt.uniqueness(codes), neighbors_q1=float(q1), neighbors_median=float(med), neighbors_q3=float(q3),
                   groups=len(same), largest_group=max((len(us) for _, us in same), default=1))
    write_csv(out / "K1_summary.csv", ["показатель", "значение"],
              [["единиц в базе", summary["units"]], ["U, доля единиц с уникальным кодом (2.4)", summary["U"]],
               ["число соседей (2.3): первый квартиль", summary["neighbors_q1"]], ["число соседей: медиана", summary["neighbors_median"]],
               ["число соседей: третий квартиль", summary["neighbors_q3"]], ["групп единиц с одинаковым кодом", summary["groups"]],
               ["размер наибольшей группы", summary["largest_group"]]])
    return summary
