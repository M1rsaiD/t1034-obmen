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
    seriya.main([str(cfgs), "--folds", "1", "--out", str(out)])
    text = capsys.readouterr().out
    assert "шаг 1: прогонов 6, уже были 6" in text and "шаг 3: прогонов 6, уже были 5" in text
    assert all(p.stat().st_mtime_ns == stamp[p.name] for p in (out / "K-s").iterdir() if not p.name.startswith("В2_f0_s2."))
    again = json.loads((out / "K-s" / "В2_f0_s2.json").read_text(encoding="utf-8"))
    assert again["metrics"] == logs["В2_f0_s2.json"]["metrics"] and again["weights"]["sha256"] == logs["В2_f0_s2.json"]["weights"]["sha256"]
    (cfgs / "v3.json").write_text(json.dumps(dict(common, arm="В3", series="K-другая")), encoding="utf-8")
    with pytest.raises(SystemExit, match="одной серии"):
        seriya.main([str(cfgs), "--folds", "1", "--out", str(out)])


def test_failed_run_stops_the_series(tmp_path, capsys):
    """Прогон не прошёл — следующий шаг не начинается, причина печатается."""
    cfgs = tmp_path / "cfg"
    cfgs.mkdir()
    (cfgs / "v.json").write_text(json.dumps(dict(series="K-s", arm="В1", data="synthetic", heads="sign", encoder="channel", d=16, lr=3e-3, epochs=1, batch=None)), encoding="utf-8")
    with pytest.raises(SystemExit, match="голова жеста на кодировщике по каналам"):
        seriya.main([str(cfgs), "--folds", "1", "--out", str(tmp_path / "runs")])
    assert not list((tmp_path / "runs").rglob("*.json")) and "шаг 1" in capsys.readouterr().out
