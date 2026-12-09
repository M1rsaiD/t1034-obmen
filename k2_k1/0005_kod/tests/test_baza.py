"""Д10: показатели базы (серия К1) на игрушечной базе из --selftest."""
import csv

import numpy as np

import komponent_tajriba as kt
import razmetka


def read(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.reader(f))


def test_k1_on_selftest_base(tmp_path):
    codes = dict(kt.selftest_data()["lex"])                                    # 80 единиц, 4 компонента, коды разные
    nb = razmetka.neighbor_counts(codes)
    assert all(nb[s] == len(kt.neighbors(codes, s)) for s in codes)            # сверка с формулой (2.3) опорного кода
    units = {u: ("so‘z", 3) for u in codes}
    units.update({f"x{i}": ("raqam", 2) for i in range(10)})                   # в корпусе есть единицы вне базы
    s = razmetka.base_tables(codes, units, tmp_path)
    assert s["U"] == 1.0 and s["groups"] == 0 and s["largest_group"] == 1 and s["units"] == 80
    assert s["neighbors_median"] == np.median(list(nb.values()))
    cov = {r[0]: r[1:] for r in read(tmp_path / "K1_coverage.csv")[1:]}
    assert cov == {"raqam": ["10", "0", "0"], "so‘z": ["80", "80", "240"], "всего": ["90", "80", "240"]}
    vals = read(tmp_path / "K1_values.csv")[1:]
    for k, n in dict(h=5, l=4, o=4, m=3).items():
        rows = [r for r in vals if r[0] == k]
        assert len(rows) == n and sum(int(r[2]) for r in rows) == 80 and sum(int(r[3]) for r in rows) == 240
    assert len(read(tmp_path / "K1_groups.csv")) == 1                          # только заголовок


def test_k1_groups_and_uniqueness(tmp_path):
    codes = dict(kt.selftest_data()["lex"])
    first = next(iter(codes))
    codes["dup1"], codes["dup2"] = dict(codes[first]), dict(codes[first])      # три единицы с одним кодом
    units = {u: ("so‘z", 1) for u in codes}
    s = razmetka.base_tables(codes, units, tmp_path)
    assert abs(s["U"] - 79 / 82) < 1e-12 and s["groups"] == 1 and s["largest_group"] == 3
    g = read(tmp_path / "K1_groups.csv")
    assert len(g) == 2 and g[1][1] == "3" and set(g[1][3].split("; ")) == {first, "dup1", "dup2"}
    nb = razmetka.neighbor_counts(codes)
    assert nb["dup1"] == nb[first] == len(kt.neighbors(codes, first))          # одинаковый код — тоже соседи
    summary = dict(read(tmp_path / "K1_summary.csv")[1:])
    assert summary["размер наибольшей группы"] == "3" and float(summary["U, доля единиц с уникальным кодом (2.4)"]) == s["U"]
