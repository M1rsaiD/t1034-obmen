"""Д9: таблицы из искусственных журналов с известной разностью."""
import csv
import json

import numpy as np
import pytest

import tablitsy


def write_logs(root, arm, vals, seeds=(0, 1, 2), split=None, series="K9"):
    """vals: {фолд: значение}; зёрна дают значение ± 0,01, среднее по зёрнам равно значению."""
    d = root / series
    d.mkdir(parents=True, exist_ok=True)
    for fold, v in vals.items():
        for s in seeds:
            log = dict(series=series, arm=arm, fold=fold, seed=s, split=split, eval_signers=[f"p{fold:02d}"],
                       metrics=dict(comp=dict(mean=dict(acc=v + 0.01 * (s - 1)))))
            (d / f"{arm}_f{fold}_s{s}{'' if split is None else f'_r{split}'}.json").write_text(json.dumps(log), encoding="utf-8")


BASE = {f: 0.5 + 0.02 * f for f in range(10)}


def test_known_difference(tmp_path):
    write_logs(tmp_path, "Б", BASE)
    write_logs(tmp_path, "А", {f: v + 0.05 for f, v in BASE.items()})
    rng = np.random.default_rng(0)
    write_logs(tmp_path, "В", {f: v + (0.03 if f % 2 else -0.03) for f, v in BASE.items()})    # разность то в плюс, то в минус
    rows, signers = tablitsy.tables("K9", ["comp.mean.acc"], [("А", "Б"), ("Б", "А"), ("В", "Б")], tmp_path, tmp_path / "out")
    up, down, flat = rows
    assert up["verdict"] == "установлено" and up["n_pos_of_10"] == 10
    assert abs(up["diff"] - 0.05) < 1e-9 and abs(up["ci_lo"] - 0.05) < 1e-9 and abs(up["ci_hi"] - 0.05) < 1e-9
    assert abs(up["mean_b"] - np.mean(list(BASE.values()))) < 1e-9                             # сначала среднее по зёрнам
    assert down["verdict"] == "хуже" and down["n_pos_of_10"] == 0 and abs(down["diff"] + 0.05) < 1e-9
    assert flat["verdict"] == "не установлено" and flat["n_pos_of_10"] == 5 and flat["ci_lo"] < 0 < flat["ci_hi"]
    assert len(signers) == 30 and {r["signer_code"] for r in signers} == {f"p{f:02d}" for f in range(10)}
    with open(tmp_path / "out" / "K9_compare.csv", encoding="utf-8") as f:
        head = next(csv.reader(f))
    assert head[:10] == ["metric", "arm_a", "arm_b", "mean_a", "mean_b", "diff", "ci_lo", "ci_hi", "n_pos_of_10", "verdict"]


def test_missing_runs_give_no_data(tmp_path):
    write_logs(tmp_path, "Б", BASE)
    write_logs(tmp_path, "А", {f: v + 0.05 for f, v in BASE.items() if f != 3})                # нет фолда 3
    assert tablitsy.tables("K9", ["comp.mean.acc"], [("А", "Б")], tmp_path, tmp_path / "out")[0][0]["verdict"] == "нет данных"
    write_logs(tmp_path, "А", {3: 0.9}, seeds=(0, 1))                                          # у фолда 3 нет зерна 2
    row = tablitsy.tables("K9", ["comp.mean.acc"], [("А", "Б")], tmp_path, tmp_path / "out")[0][0]
    assert row["verdict"] == "нет данных" and row["diff"] == ""
    (tmp_path / "K9" / "А_f3_s2_select.json").write_text(json.dumps(dict(arm="А", fold=3, seed=2, split=None, mode="select")), encoding="utf-8")
    assert tablitsy.tables("K9", ["comp.mean.acc"], [("А", "Б")], tmp_path, tmp_path / "out")[0][0]["verdict"] == "нет данных"


def test_splits_are_averaged_and_must_be_complete(tmp_path):
    for r in range(2):
        write_logs(tmp_path, "Б", {f: v + 0.1 * r for f, v in BASE.items()}, split=r)          # среднее по разбиениям: +0,05
        write_logs(tmp_path, "А", {f: v + 0.1 * r + 0.02 for f, v in BASE.items()}, split=r)
    row = tablitsy.tables("K9", ["comp.mean.acc"], [("А", "Б")], tmp_path, tmp_path / "out")[0][0]
    assert abs(row["mean_b"] - (np.mean(list(BASE.values())) + 0.05)) < 1e-9 and abs(row["diff"] - 0.02) < 1e-9
    (tmp_path / "K9" / "А_f0_s0_r1.json").unlink()                                             # в одном разбиении не хватает зерна
    assert tablitsy.tables("K9", ["comp.mean.acc"], [("А", "Б")], tmp_path, tmp_path / "out")[0][0]["verdict"] == "нет данных"


def test_holm():
    assert tablitsy.holm([0.001, 0.004, 0.02], alpha=0.01) == [True, True, False]              # 0,001 ≤ 0,01/3; 0,004 ≤ 0,01/2; 0,02 > 0,01
    assert tablitsy.holm([0.004, 0.004, 0.004], alpha=0.01) == [False, False, False]           # первое же сравнение не проходит 0,01/3
    assert tablitsy.holm([0.02, 0.001], alpha=0.01) == [False, True]
    assert tablitsy.boot_p([0.05] * 10) == 0 and tablitsy.boot_p([0.03, -0.03] * 5) > 0.5


def test_holm_changes_verdict(tmp_path):
    write_logs(tmp_path, "Б", BASE)
    rng = np.random.default_rng(1)
    write_logs(tmp_path, "А", {f: v + 0.05 for f, v in BASE.items()})
    write_logs(tmp_path, "Г", {f: v + 0.02 + rng.normal(0, 0.02) for f, v in BASE.items()})    # слабый и шумный выигрыш
    plain = tablitsy.tables("K9", ["comp.mean.acc"], [("А", "Б"), ("Г", "Б")], tmp_path, tmp_path / "o1")[0]
    corrected = tablitsy.tables("K9", ["comp.mean.acc"], [("А", "Б"), ("Г", "Б")], tmp_path, tmp_path / "o2", use_holm=True)[0]
    assert corrected[0]["verdict"] == "установлено" and corrected[0]["holm"] == "да"
    assert [r["holm"] for r in corrected] == ["да" if k else "нет" for k in tablitsy.holm([r["p_boot"] for r in plain])]
