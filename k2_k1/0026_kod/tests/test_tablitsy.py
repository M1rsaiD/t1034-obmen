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
    with open(tmp_path / "out" / "K9_primary_compare.csv", encoding="utf-8") as f:
        head = next(csv.reader(f))
    assert head[:10] == ["metric", "arm_a", "arm_b", "mean_a", "mean_b", "diff", "ci_lo", "ci_hi", "n_pos_of_10", "verdict"]
    assert up["p_flip"] == 2 / 1024 and down["p_flip"] == 2 / 1024 and flat["p_flip"] == 1.0
    # второй набор сравнений той же серии пишется в свой файл и первый не затирает
    args = ["K9", "--metric", "comp.mean.acc", "--pairs", "В:Б", "--runs", str(tmp_path), "--out", str(tmp_path / "out")]
    tablitsy.main(args + ["--set", "secondary"])
    rows = {n: list(csv.DictReader(open(tmp_path / "out" / f"K9_{n}_compare.csv", encoding="utf-8"))) for n in ("primary", "secondary")}
    assert len(rows["primary"]) == 3 and [r["arm_a"] for r in rows["secondary"]] == ["В"]
    assert (tmp_path / "out" / "K9_secondary_by_signer.csv").exists()
    with pytest.raises(SystemExit):                                                            # без метки набора запуск не идёт
        tablitsy.main(args)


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


def test_flip_p_exact():
    """П4 письма 0007: точный двусторонний тест перестановки знаков, статистика — средняя разность."""
    assert tablitsy.flip_p([0.05] * 10) == 2 / 1024                                            # десять положительных разностей
    assert tablitsy.flip_p([0.05] * 9 + [-0.001]) == 4 / 1024                                  # одна малая отрицательная
    assert tablitsy.flip_p([1, 2, 3]) == 0.25 and tablitsy.flip_p([3, 2, -1]) == 0.5           # ручной счёт по 8 наборам знаков
    assert tablitsy.flip_p([0.03, -0.03] * 5) == 1.0
    assert tablitsy.holm([2 / 1024] * 5) == [True] * 5 and tablitsy.holm([2 / 1024] * 6) == [False] * 6   # 0,01/6 < 2/1024


def test_holm_changes_verdict(tmp_path):
    """Интервал выше нуля, но поправку по p_flip сравнение не проходит: вердикт «не установлено»."""
    write_logs(tmp_path, "Б", BASE)
    for arm in "ВГД":                                                                          # девять разностей +0,05 и одна −0,001
        write_logs(tmp_path, arm, {f: v + (0.05 if f else -0.001) for f, v in BASE.items()})
    pairs = [(a, "Б") for a in "ВГД"]
    plain = tablitsy.tables("K9", ["comp.mean.acc"], pairs, tmp_path, tmp_path / "o1")[0]
    assert [r["verdict"] for r in plain] == ["установлено"] * 3 and [r["p_flip"] for r in plain] == [4 / 1024] * 3
    assert plain[0]["holm"] == "" and plain[0]["n_pos_of_10"] == 9
    three = tablitsy.tables("K9", ["comp.mean.acc"], pairs, tmp_path, tmp_path / "o2", use_holm=True)[0]
    assert [r["holm"] for r in three] == ["нет"] * 3 and [r["verdict"] for r in three] == ["не установлено"] * 3   # 4/1024 > 0,01/3
    two = tablitsy.tables("K9", ["comp.mean.acc"], pairs[:2], tmp_path, tmp_path / "o3", use_holm=True)[0]
    assert [r["holm"] for r in two] == ["да"] * 2 and [r["verdict"] for r in two] == ["установлено"] * 2          # 4/1024 ≤ 0,01/2
    # сравнение без данных остаётся в семействе: порог считается по трём, а не по двум
    gap = tablitsy.tables("K9", ["comp.mean.acc"], pairs[:2] + [("Н", "Б")], tmp_path, tmp_path / "o4", use_holm=True)[0]
    assert [r["holm"] for r in gap] == ["нет", "нет", ""] and [r["verdict"] for r in gap] == ["не установлено"] * 2 + ["нет данных"]


def test_family_of_six_is_refused(tmp_path):
    """При десяти исполнителях и уровне 0,01 поправку Холма может пройти семейство не больше чем из пяти сравнений."""
    write_logs(tmp_path, "Б", BASE)
    arms = "АВГДЕЖ"
    for arm in arms:
        write_logs(tmp_path, arm, {f: v + 0.05 for f, v in BASE.items()})                      # все десять разностей положительны
    five = tablitsy.tables("K9", ["comp.mean.acc"], [(a, "Б") for a in arms[:5]], tmp_path, tmp_path / "o", use_holm=True)[0]
    assert [r["p_flip"] for r in five] == [2 / 1024] * 5 and [r["holm"] for r in five] == ["да"] * 5
    assert [r["verdict"] for r in five] == ["установлено"] * 5
    with pytest.raises(ValueError, match="не больше 5"):
        tablitsy.tables("K9", ["comp.mean.acc"], [(a, "Б") for a in arms], tmp_path, tmp_path / "o", use_holm=True)


def test_diagnostic_logs_are_left_out(tmp_path):
    """Письмо 0010: журналы диагностических прогонов (ключ diagnostic) в таблицы сравнения вариантов не идут."""
    write_logs(tmp_path, "А", {0: 0.5, 1: 0.6})
    d = tmp_path / "K9"
    (d / "диагностика_f0_s0.json").write_text(json.dumps(dict(series="K9", arm="А", fold=2, seed=0, split=None, diagnostic=True,
                                                               metrics=dict(comp=dict(mean=dict(acc=0.9))))), encoding="utf-8")
    logs = tablitsy.load("K9", tmp_path)
    assert len(logs) == 6 and not any(g.get("diagnostic") for g in logs) and {g["fold"] for g in logs} == {0, 1}


def test_cross_table(tmp_path):
    """Диагностика К3: таблица «канал × компонент» из диагностических журналов с ключом cross. Обычные журналы, журналы
    внутренней проверки и диагностика со своим маршрутом в неё не идут; последняя строка — уровень самого частого класса."""
    d = tmp_path / "K3"
    d.mkdir()

    def log(name, cross, fold, acc, **extra):
        g = dict(series="K3", arm=f"cross_{cross}", fold=fold, seed=0, split=None, diagnostic=True, cross=cross,
                 metrics=dict(comp=dict(l=dict(acc=acc[1]), h=dict(acc=acc[0]), mean=dict(acc=sum(acc) / 2))),   # столбцы не по алфавиту
                 floor=dict(h=dict(majority_acc=0.2 + 0.1 * fold), l=dict(majority_acc=0.4)))
        (d / f"{name}.json").write_text(json.dumps(dict(g, **extra)), encoding="utf-8")

    log("a", "l", 0, (0.2, 0.8)), log("b", "l", 1, (0.4, 0.6))
    log("c", "h", 0, (0.9, 0.3)), log("e", "h", 1, (0.7, 0.5))
    log("f", "l", 2, (0.0, 0.0), diagnostic=False)                             # обычный прогон
    log("g", None, 0, (1.0, 1.0))                                              # диагностика со своим маршрутом, без cross
    (d / "h.json").write_text(json.dumps(dict(series="K3", arm="cross_l", fold=0, seed=0, split=None, diagnostic=True, cross="l", mode="select")),
                              encoding="utf-8")                                # внутренняя проверка: показателей нет
    tablitsy.main(["K3", "--cross", "--runs", str(tmp_path), "--out", str(tmp_path / "out")])
    with open(tmp_path / "out" / "K3_cross.csv", encoding="utf-8") as f:
        table = list(csv.reader(f))
    num = lambda row: [round(float(x), 9) for x in row[2:]]
    assert table[0] == ["канал компонента", "прогонов", "l", "h"] and len(table) == 4
    assert table[1][:2] == ["l", "2"] and num(table[1]) == [0.7, 0.3]          # строки идут в порядке столбцов: своя ячейка на диагонали
    assert table[2][:2] == ["h", "2"] and num(table[2]) == [0.4, 0.8]
    assert table[3][:2] == ["самый частый класс", "2"] and num(table[3]) == [0.4, 0.25]
    log("i", "l", 2, (0.5, 0.5))                                               # у канала l лишний прогон: строки несравнимы
    with pytest.raises(ValueError, match="набор прогонов"):
        tablitsy.cross("K3", tmp_path, tmp_path / "out")
    with pytest.raises(ValueError, match="нет диагностических"):
        tablitsy.cross("K9", tmp_path, tmp_path / "out")


def test_grid_table(tmp_path):
    """Письмо 0012 консультанта_1: выбранный набор сетки по каждому фолду идёт в отчёт серии. Таблица берётся из журналов
    прогонов (config.grid); журналы точек сетки и прогоны без сетки в неё не идут; разный выбор у прогонов фолда — ошибка."""
    d = tmp_path / "K2"
    d.mkdir()
    sets = [[32, 0.001], [32, 0.003], [64, 0.001], [64, 0.003]]

    def log(name, fold, **grid):
        g = dict(series="K2", arm="В1", fold=fold, seed=0, split=None, config=dict(lr=0.003, grid=dict(base="В0", **grid) if grid else None))
        (d / f"{name}.json").write_text(json.dumps(g), encoding="utf-8")

    log("a", 0, chosen=1, sets=sets, mean=[0.5, 0.6, 0.6, 0.6]), log("b", 0, chosen=1, sets=sets, mean=[0.5, 0.6, 0.6, 0.6])
    log("c", 1, chosen=2, sets=sets, mean=[0.1, 0.2, 0.7, 0.3])
    log("e", 0, point=3)                                                       # точка сетки: выбора в журнале нет
    log("f", 2)                                                                # прогон без сетки
    tablitsy.main(["K2", "--grid", "--runs", str(tmp_path), "--out", str(tmp_path / "out")])
    with open(tmp_path / "out" / "K2_setka.csv", encoding="utf-8") as f:
        table = list(csv.reader(f))
    assert table[0] == ["фолд", "слой", "шаг обучения", "среднее по зёрнам", "выбран"] and len(table) == 9
    assert [r[:3] for r in table if r[4] == "да"] == [["0", "32", "0.003"], ["1", "64", "0.001"]]
    assert [float(r[3]) for r in table[1:5]] == [0.5, 0.6, 0.6, 0.6] and [r[0] for r in table[5:]] == ["1"] * 4
    log("g", 0, chosen=2, sets=sets, mean=[0.5, 0.6, 0.6, 0.6])                # у прогонов фолда 0 разный выбор
    with pytest.raises(ValueError, match="разный выбор"):
        tablitsy.grid("K2", tmp_path, tmp_path / "out")
    with pytest.raises(ValueError, match="нет журналов с выбором"):
        tablitsy.grid("K9", tmp_path, tmp_path / "out")


def test_series_logs_must_agree(tmp_path):
    """Письма 0013 и 0017 консультанта_1: таблицы строятся, только если все журналы серии получены на одной версии корпуса,
    одной базе кодов и одном виде устройства, а у каждого варианта одна подготовка признаков. У разных вариантов подготовка
    может быть разной: вход [30] и каналы § 2.4."""
    write_logs(tmp_path, "Б", BASE)
    write_logs(tmp_path, "А", {f: v + 0.05 for f, v in BASE.items()})
    d = tmp_path / "K9"
    meta = lambda arm: dict(corpus_version="v1", base_version="1.0", code_hash="к1", prep_hash=f"подготовка-{arm}")

    def stamp(name, **change):
        g = json.loads((d / name).read_text(encoding="utf-8"))
        g.update(meta(g["arm"]), config=dict(device="cuda"))
        g.update({k: v for k, v in change.items() if k != "device"})
        g["config"].update({k: v for k, v in change.items() if k == "device"})
        (d / name).write_text(json.dumps(g), encoding="utf-8")

    names = sorted(p.name for p in d.glob("*.json"))
    for n in names:
        stamp(n)
    (d / "А_f0_s0_select.json").write_text(json.dumps(dict(series="K9", arm="А", fold=0, seed=0, split=None, mode="select", config=dict(device="cuda"), **meta("А"))), encoding="utf-8")
    table = lambda: tablitsy.tables("K9", ["comp.mean.acc"], [("А", "Б")], tmp_path, tmp_path / "out")[0][0]
    assert table()["verdict"] == "установлено"                                  # у вариантов разная подготовка — это не расхождение
    for change, word in ((dict(corpus_version="v2"), "версия корпуса"), (dict(base_version="1.1"), "версия базы кодов"), (dict(code_hash="к2"), "расчётный код"),
                         (dict(device="cpu"), "устройство"), (dict(prep_hash="другая"), "подготовка признаков варианта Б")):
        stamp("Б_f4_s1.json", **change)
        with pytest.raises(ValueError, match=word):
            table()
        with pytest.raises(ValueError, match=word):                             # таблицы сетки и диагностики читают те же журналы
            tablitsy.grid("K9", tmp_path, tmp_path / "out")
        with pytest.raises(ValueError, match=word):
            tablitsy.cross("K9", tmp_path, tmp_path / "out")
        stamp("Б_f4_s1.json")
    stamp("А_f0_s0_select.json", device="cpu")                                  # журнал внутренней проверки тоже часть серии
    with pytest.raises(ValueError, match="устройство"):
        table()


def test_difference_of_two_metrics(tmp_path):
    """К5: показатель вида «a~b» — разность двух показателей одного журнала. Сравнение вариантов по ней отвечает на вопрос,
    у какой группы прирост больше."""
    d = tmp_path / "K9"
    d.mkdir()
    for arm, small, big in (("Ж0", 0.30, 0.60), ("Ж1", 0.50, 0.65)):           # прирост 0,20 у малых классов и 0,05 у больших
        for fold in range(10):
            for s in range(3):
                log = dict(series="K9", arm=arm, fold=fold, seed=s, split=None, eval_signers=[f"p{fold}"],
                           metrics=dict(sign=dict(by_count=dict(le4=dict(top1=small + 0.01 * fold), ge5=dict(top1=big + 0.01 * fold)))))
                (d / f"{arm}_f{fold}_s{s}.json").write_text(json.dumps(log), encoding="utf-8")
    row = tablitsy.tables("K9", ["sign.by_count.le4.top1~sign.by_count.ge5.top1"], [("Ж1", "Ж0")], tmp_path, tmp_path / "out")[0][0]
    assert abs(row["diff"] - 0.15) < 1e-9 and row["verdict"] == "установлено" and abs(row["mean_a"] + 0.15) < 1e-9 and abs(row["mean_b"] + 0.30) < 1e-9


def test_grid_table_with_splits(tmp_path):
    """Письмо 0018 консультанта_1: в серии с разбиениями по жестам набор выбран в каждой паре «фолд, разбиение», и таблица
    сетки получает столбец разбиения."""
    d = tmp_path / "K3"
    d.mkdir()
    sets = [[64, 0.001], [64, 0.003]]
    for name, split, chosen in (("a", 0, 0), ("b", 0, 0), ("c", 1, 1)):
        g = dict(series="K3", arm="В1", fold=0, seed=0, split=split, config=dict(grid=dict(base="В1", chosen=chosen, sets=sets, mean=[0.5, 0.4] if chosen == 0 else [0.2, 0.3])))
        (d / f"{name}.json").write_text(json.dumps(g), encoding="utf-8")
    rows = tablitsy.grid("K3", tmp_path, tmp_path / "out")
    with open(tmp_path / "out" / "K3_setka.csv", encoding="utf-8") as f:
        table = list(csv.reader(f))
    assert table[0] == ["фолд", "разбиение", "слой", "шаг обучения", "среднее по зёрнам", "выбран"] and len(table) == 5
    assert [r[:4] for r in table if r[5] == "да"] == [["0", "0", "64", "0.001"], ["0", "1", "64", "0.003"]]
    (d / "e.json").write_text(json.dumps(dict(series="K3", arm="В2", fold=0, seed=1, split=1, config=dict(grid=dict(base="В1", chosen=0, sets=sets, mean=[0.2, 0.3])))), encoding="utf-8")
    with pytest.raises(ValueError, match="разный выбор"):                       # у прогонов одной пары выбор должен совпадать
        tablitsy.grid("K3", tmp_path, tmp_path / "out")


def test_by_count_table(tmp_path):
    """К5, обязательная разбивка: top-1 жеста по группам классов с разным числом обучающих записей. У исполнителя в группе
    может не быть записей, поэтому таблица даёт по каждой группе число фолдов и записей; top-1 — среднее по фолдам, внутри
    фолда по зёрнам."""
    d = tmp_path / "K5"
    d.mkdir()

    def log(arm, fold, seed, **by):
        g = dict(series="K5", arm=arm, fold=fold, seed=seed, split=None, metrics=dict(sign=dict(top1=0.5, by_count={k: dict(top1=t, n=n) for k, (t, n) in by.items()})))
        (d / f"{arm}_f{fold}_s{seed}.json").write_text(json.dumps(g), encoding="utf-8")

    log("Ж0", 0, 0, n1=(0.4, 10), ge5=(0.8, 50)), log("Ж0", 0, 1, n1=(0.6, 10), ge5=(0.6, 50))
    log("Ж0", 1, 0, ge5=(0.9, 30))                                             # у исполнителя фолда 1 классов с одной записью нет
    log("Ж1", 0, 0, n1=(1.0, 10))
    tablitsy.main(["K5", "--counts", "--runs", str(tmp_path), "--out", str(tmp_path / "out")])
    with open(tmp_path / "out" / "K5_by_count.csv", encoding="utf-8") as f:
        table = list(csv.reader(f))
    assert table[0] == ["вариант", "обучающих записей у класса", "фолдов", "записей", "top1"]
    rows = {(r[0], r[1]): (int(r[2]), int(r[3]), float(r[4])) for r in table[1:]}
    assert rows[("Ж0", "1")] == (1, 10, 0.5) and rows[("Ж1", "1")] == (1, 10, 1.0)
    assert rows[("Ж0", "5 и больше")][:2] == (2, 80) and abs(rows[("Ж0", "5 и больше")][2] - (0.7 + 0.9) / 2) < 1e-9
    with pytest.raises(ValueError, match="нет разбивки"):
        tablitsy.counts("K9", tmp_path, tmp_path / "out")


def test_comparison_with_a_level(tmp_path):
    """К6: сравнение показателя с уровнем. Пара «вариант:0» сравнивает показатель варианта с нулём, а показатель вида «a~b»
    вычитает уровень, записанный в том же журнале; получаются разности по исполнителям и тот же интервал."""
    d = tmp_path / "K6"
    d.mkdir()
    for fold in range(10):
        for s in range(3):
            z = dict(group=dict(unseen=dict(top1=0.40 + 0.01 * fold, random_top1=0.05, prior_top1=0.10 + 0.08 * fold)), by_neighbors=dict(n0=dict(top1=0.5, n=4)) if fold < 3 else {})
            log = dict(series="K6", arm="Ж2", fold=fold, seed=s, split=0, eval_signers=[f"p{fold}"], metrics=dict(zero_shot=z))
            (d / f"Ж2_f{fold}_s{s}_r0.json").write_text(json.dumps(log), encoding="utf-8")
    rows = tablitsy.tables("K6", ["zero_shot.group.unseen.top1~zero_shot.group.unseen.random_top1", "zero_shot.group.unseen.top1~zero_shot.group.unseen.prior_top1"],
                           [("Ж2", "0")], tmp_path, tmp_path / "out")[0]
    assert rows[0]["verdict"] == "установлено" and abs(rows[0]["diff"] - (0.445 - 0.05)) < 1e-9 and rows[0]["n_pos_of_10"] == 10 and rows[0]["mean_b"] == 0
    assert rows[1]["verdict"] == "не установлено" and rows[1]["n_pos_of_10"] == 5      # у половины исполнителей уровень выше показателя
    tablitsy.main(["K6", "--set", "k6", "--metric", "zero_shot.group.unseen.top1~zero_shot.group.unseen.random_top1", "--pairs", "Ж2:0", "--holm",
                   "--runs", str(tmp_path), "--out", str(tmp_path / "out")])           # своя метка набора — имя файла таблицы
    assert (tmp_path / "out" / "K6_k6_compare.csv").exists() and (tmp_path / "out" / "K6_k6_by_signer.csv").exists()
    tablitsy.main(["K6", "--neighbors", "--runs", str(tmp_path), "--out", str(tmp_path / "out")])
    with open(tmp_path / "out" / "K6_by_neighbors.csv", encoding="utf-8") as f:
        table = list(csv.reader(f))
    assert table[0] == ["вариант", "соседей у единицы", "фолдов", "записей", "top1"] and table[1] == ["Ж2", "0", "3", "12", "0.5"]


def test_metric_absent_for_some_signers(tmp_path):
    """К7: показателя может не быть у части исполнителей — нет записей букв или запросов. Тогда вердикта нет, а в таблице по
    исполнителям стоят те, у кого показатель есть. Если его нет ни в одном журнале варианта, это ошибка в имени показателя."""
    write_logs(tmp_path, "Б", BASE)
    write_logs(tmp_path, "А", BASE)
    for p in (tmp_path / "K9").glob("*.json"):
        log = json.loads(p.read_text(encoding="utf-8"))
        if log["fold"] >= 4:                                                   # записи букв есть у шести исполнителей из десяти
            log["metrics"]["letters"] = dict(top1_merged=0.5 + 0.1 * (log["arm"] == "А"))
            p.write_text(json.dumps(log), encoding="utf-8")
    rows, signers = tablitsy.tables("K9", ["letters.top1_merged"], [("А", "Б")], tmp_path, tmp_path / "out")
    assert rows[0]["verdict"] == "нет данных" and rows[0]["diff"] == ""
    assert len(signers) == 12 and {r["signer_code"] for r in signers} == {f"p{f:02d}" for f in range(4, 10)}
    assert all(abs(r["value"] - (0.6 if r["arm"] == "А" else 0.5)) < 1e-9 for r in signers)
    with pytest.raises(KeyError, match="letters.top2"):
        tablitsy.tables("K9", ["letters.top2"], [("А", "Б")], tmp_path, tmp_path / "out")
