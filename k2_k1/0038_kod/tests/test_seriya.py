"""Серия одной командой (описание воспроизведения, задача М3 письма 0014 консультанта_1): порядок шагов, продолжение, параллельный запуск."""
import json

import pytest

import seriya


def test_series_runs_in_order_resumes_and_runs_in_parallel(tmp_path, capsys):
    """Серия на синтетике: сетка на базовом варианте, внутренняя проверка остальных, основные прогоны. Повторный запуск
    ничего не пересчитывает; прогон, посчитанный отдельно, даёт тот же журнал, что посчитанный одновременно с другими."""
    cfgs, out = tmp_path / "cfg", tmp_path / "runs"
    cfgs.mkdir()
    common = dict(series="K-s", data="synthetic", heads="components", d=32, lr=3e-3, epochs=3, batch=None, grid=dict(base="В1", d=[32], lr=[1e-3, 3e-3]))
    (cfgs / "v1.json").write_text(json.dumps(dict(common, arm="В1", encoder="shared")), encoding="utf-8")
    (cfgs / "v2.json").write_text(json.dumps(dict(common, arm="В2", encoder="channel", base=dict(encoder="shared"))), encoding="utf-8")
    seriya.main([str(cfgs), "--folds", "1", "--jobs", "4", "--out", str(out)])
    logs = {p.name: json.loads(p.read_text(encoding="utf-8")) for p in (out / "K-s").glob("*.json")}
    grid = {f"В1_f0_s{s}_g{g}_select.json" for s in range(3) for g in range(2)}
    select = {f"В2_f0_s{s}_select.json" for s in range(3)}
    main = {f"{a}_f0_s{s}.json" for a in ("В1", "В2") for s in range(3)}
    assert set(logs) == grid | select | main and len({p.name for p in (out / "K-s").glob("*.pt")}) == 6      # веса пишет только основной прогон
    chosen = logs["В1_f0_s0.json"]["config"]["grid"]["chosen"]
    for name in main:                                                          # основной прогон взял набор сетки и эпохи из внутренней проверки
        want = f"В1_f0_s{name[-6]}_g{chosen}_select.json" if name.startswith("В1") else name.replace(".json", "_select.json")
        assert logs[name]["config"]["grid"]["chosen"] == chosen and logs[name]["config"]["epochs_from"] == want
    text = capsys.readouterr().out
    assert "шаг 1: прогонов 6, уже были 0" in text and "шаг 2: прогонов 3, уже были 0" in text and "шаг 3: прогонов 6, уже были 0" in text
    stamp = {p.name: p.stat().st_mtime_ns for p in (out / "K-s").iterdir()}
    (out / "K-s" / "В2_f0_s2.json").unlink()                                   # продолжение: считается только недостающий прогон
    with pytest.raises(SystemExit, match="из 3 основных прогонов варианта В2 .* нет 1"):   # итоговая модель — только после всей серии (письмо 0020)
        seriya.main([str(cfgs), "--folds", "1", "--out", str(out), "--final", "В2"])
    seriya.main([str(cfgs), "--folds", "1", "--out", str(out)])
    text = capsys.readouterr().out
    assert "шаг 1: прогонов 6, уже были 6" in text and "шаг 3: прогонов 6, уже были 5" in text
    assert all(p.stat().st_mtime_ns == stamp[p.name] for p in (out / "K-s").iterdir() if not p.name.startswith("В2_f0_s2."))
    again = json.loads((out / "K-s" / "В2_f0_s2.json").read_text(encoding="utf-8"))
    assert again["metrics"] == logs["В2_f0_s2.json"]["metrics"] and again["weights"]["sha256"] == logs["В2_f0_s2.json"]["weights"]["sha256"]
    seriya.main([str(cfgs), "--folds", "1", "--out", str(out), "--final", "В1", "В2"])   # итоговые модели двух вариантов одной командой, по плану серии
    final = [json.loads((out / "K-s" / f"{a}_final.json").read_text(encoding="utf-8")) for a in ("В1", "В2")]
    assert all(g["mode"] == "final" and "по 3 основным" in g["config"]["epochs_from"] and (out / "K-s" / g["weights"]["file"]).exists() for g in final)
    with pytest.raises(SystemExit, match="варианта В9 в папке"):
        seriya.main([str(cfgs), "--folds", "1", "--out", str(out), "--final", "В9"])
    (cfgs / "v3.json").write_text(json.dumps(dict(common, arm="В3", series="K-другая")), encoding="utf-8")
    with pytest.raises(SystemExit, match="одной серии"):
        seriya.main([str(cfgs), "--folds", "1", "--out", str(out)])


def test_series_with_gesture_splits_chooses_grid_per_pair(tmp_path):
    """Письмо 0020 консультанта_1: серия с сеткой и разбиениями по жестам проходит от сетки до таблицы сетки. Набор выбирается
    в каждой паре «фолд, разбиение» по журналам сетки этой пары; основной прогон берёт набор и число эпох своей пары."""
    import tablitsy
    cfgs, out = tmp_path / "cfg", tmp_path / "runs"
    cfgs.mkdir()
    common = dict(series="K-r", data="synthetic", heads="components", d=32, lr=3e-3, epochs=3, batch=None, grid=dict(base="В1", d=[32], lr=[1e-3, 3e-3]))
    (cfgs / "v1.json").write_text(json.dumps(dict(common, arm="В1", encoder="shared")), encoding="utf-8")
    (cfgs / "v2.json").write_text(json.dumps(dict(common, arm="В2", encoder="channel", base=dict(encoder="shared"))), encoding="utf-8")
    seriya.main([str(cfgs), "--folds", "1", "--splits", "2", "--jobs", "4", "--out", str(out)])
    logs = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in (out / "K-r").glob("*.json")}
    assert len(logs) == 2 * 3 * (2 + 1 + 2)                                    # пара × зерно × (два набора сетки, внутренняя проверка В2, два основных прогона)
    rows = tablitsy.grid("K-r", out, tmp_path / "tables")
    assert [r[:2] for r in rows] == [[0, 0], [0, 0], [0, 1], [0, 1]]           # столбцы «фолд» и «разбиение»: по два набора на пару
    for r in (0, 1):
        mine = [row for row in rows if row[1] == r]
        chosen = [row[-1] for row in mine].index("да")
        assert [row[-1] for row in mine].count("да") == 1                      # в паре выбран ровно один набор
        mean = [sum(max(logs[f"В1_f0_s{s}_r{r}_g{g}_select"]["curve"]) for s in range(3)) / 3 for g in range(2)]
        assert [row[-2] for row in mine] == pytest.approx(mean)                # средние — по журналам сетки этой пары
        for arm in ("В1", "В2"):
            for s in range(3):
                g = logs[f"{arm}_f0_s{s}_r{r}"]
                want = f"В1_f0_s{s}_r{r}_g{chosen}_select.json" if arm == "В1" else f"В2_f0_s{s}_r{r}_select.json"
                assert g["split"] == r and g["config"]["grid"]["chosen"] == chosen and g["config"]["epochs_from"] == want
    assert rows[0][-2] != rows[2][-2]                                          # у двух пар средние разные: данные обучения у них разные


def test_failed_run_stops_the_series(tmp_path, capsys):
    """Прогон не прошёл — следующий шаг не начинается, причина печатается."""
    cfgs = tmp_path / "cfg"
    cfgs.mkdir()
    (cfgs / "v.json").write_text(json.dumps(dict(series="K-s", arm="В1", data="synthetic", heads="sign", encoder="channel", d=16, lr=3e-3, epochs=1, batch=None)), encoding="utf-8")
    with pytest.raises(SystemExit, match="голова жеста на кодировщике по каналам"):
        seriya.main([str(cfgs), "--folds", "1", "--out", str(tmp_path / "runs")])
    assert not list((tmp_path / "runs").rglob("*.json")) and "шаг 1" in capsys.readouterr().out


def test_series_plans_match_preregs():
    """Число прогонов по шагам у конфигов серий — то, что записано в предрегистрациях."""
    root = seriya.HERE / "configs"
    load = lambda name: {p: json.loads(p.read_text(encoding="utf-8")) for p in sorted((root / name).glob("*.json"))}
    assert [len(s) for s in seriya.plan(load("K2"), 10)] == [120, 30, 60]                       # К2: 210 прогонов
    assert [len(s) for s in seriya.plan(load("K3"), 10, 5)] == [600, 150, 300]                  # К3: 1 050 прогонов
    assert [len(s) for s in seriya.plan(load("K3_cross"), 10, seeds=(0,))] == [80, 80]          # диагностика К3: 8 каналов, одно зерно
    assert [len(s) for s in seriya.plan(load("K5"), 10)] == [120, 90, 120]                      # К5: 330 прогонов, из них 60 — вариант Б1 серии К7
    k5 = {c["arm"]: c for c in load("K5").values()}
    assert dict(k5["Б1"], search="cosine") == dict(k5["Ж0"], arm="Б1", merge_letters=True)      # Б1 — это Ж0 с объединением одинаковых букв, без поиска
    assert (k5["Ж0"]["search"], k5["Ж1"]["search"]) == ("cosine", "rule") and "search" not in k5["Б1"] and "search" not in k5["Ж3"]
    for name in ("K4_obshchiy", "K4_kanal"):                                                    # К4: 210 прогонов при любом лучшем варианте К3
        assert [len(s) for s in seriya.plan(load(name), 10)] == [120, 30, 60] and {c["max_gap"] for c in load(name).values()} == {0, 8}
    cross = load("K3_cross").values()
    assert {c["cross"] for c in cross} == set(__import__("opyt").ROUTE) and all(c["diagnostic"] and c["series"] == "K3" and "grid" not in c for c in cross)


def test_fewer_seeds_only_without_grid(tmp_path):
    cfgs = tmp_path / "cfg"
    cfgs.mkdir()
    common = dict(series="K-s", arm="В1", data="synthetic", heads="components", encoder="shared", d=16, lr=3e-3, epochs=1, batch=None)
    (cfgs / "v.json").write_text(json.dumps(common), encoding="utf-8")
    seriya.main([str(cfgs), "--folds", "1", "--seeds", "1", "--jobs", "2", "--out", str(tmp_path / "runs")])
    assert sorted(p.name for p in (tmp_path / "runs" / "K-s").glob("*.json")) == ["В1_f0_s0.json", "В1_f0_s0_select.json"]
    (cfgs / "v.json").write_text(json.dumps(dict(common, grid=dict(base="В1", d=[16], lr=[1e-3]))), encoding="utf-8")
    with pytest.raises(SystemExit, match="три зерна"):                          # набор сетки выбирается по трём зёрнам
        seriya.main([str(cfgs), "--folds", "1", "--seeds", "1", "--out", str(tmp_path / "runs2")])
