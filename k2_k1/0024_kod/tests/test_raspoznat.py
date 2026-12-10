"""М1 и М2 письма 0014 консультанта_1: файл весов рядом с журналом и распознавание записи по нему."""
import hashlib
import json

import numpy as np
import pytest
import torch

import opyt
import raspoznat

BASE = dict(series="K-test", arm="В1", data="synthetic", heads="components", encoder="shared", d=64, lr=3e-3, epochs=8, batch=None)
ARMS = dict(В1={}, Ж0=dict(heads="sign", sign_by="head"), Ж2=dict(encoder="channel", sign_by="rule"),
            Ж3={"heads": "both", "sign_by": "fusion", "lambda": 0.5})


@pytest.fixture(scope="module")
def bundle():
    return opyt.synthetic_bundle()


def spy(monkeypatch):
    """Что считает evaluate() обученной модели: выходы голов и оценки жестов, по вызовам."""
    outs, scores, predict, sign = [], [], opyt.predict, opyt.sign_metrics
    monkeypatch.setattr(opyt, "predict", lambda *a: outs.append(predict(*a)) or outs[-1])
    monkeypatch.setattr(opyt, "sign_metrics", lambda S, *a: scores.append(S) or sign(S, *a))
    return outs, scores


def same(r, out, S, j, vocab, comps, top=5):
    """Ответ команды по записи равен строке j того, что посчитал evaluate()."""
    best = np.argsort(-S[j], kind="stable")[:top]
    assert {k: v for k, (v, _) in r["components"].items()} == {k: int(out[k][j].argmax()) for k in comps}
    assert all(0 < p <= 1 for _, p in r["components"].values())
    assert [u for u, _ in r["signs"]] == [vocab[i] for i in best] and np.allclose([s for _, s in r["signs"]], S[j][best], atol=1e-5)


@pytest.mark.parametrize("arm", ARMS)
def test_weights_file_gives_outputs_of_trained_model(arm, bundle, tmp_path, monkeypatch):
    """М1: модель из файла даёт на проверочных записях те же выходы, что обученная; в журнале имя файла и его sha256.
    М2: значения компонентов и пять лучших жестов совпадают с тем, что считает evaluate() на той же записи."""
    outs, scores = spy(monkeypatch)
    log = opyt.run(dict(BASE, arm=arm, **ARMS[arm]), 0, 0, bundle=bundle, weights=tmp_path / "m.pt")
    assert log["weights"] == dict(file="m.pt", sha256=hashlib.sha256((tmp_path / "m.pt").read_bytes()).hexdigest()) and log["config"]["device"] == "cpu"
    model, m = raspoznat.load(tmp_path / "m.pt")
    ev = opyt.select(bundle, 0)[1]
    out = raspoznat.outputs(model, m, [bundle["X"][i] for i in ev], [bundle["fps"][i] for i in ev])
    assert set(out) == set(outs[0]) and all(torch.equal(out[k], outs[0][k]) for k in out)
    S = scores[0] if scores else opyt.rule_scores(outs[0], m["vocab"], bundle["codes"], m["comps"])      # у В1 головы жеста нет: правило (2.5)
    for j in (0, len(ev) // 2, len(ev) - 1):
        r = raspoznat.recognize(model, m, bundle["X"][ev[j]], bundle["fps"][ev[j]])
        same(r, outs[0], S, j, m["vocab"], m["comps"])
        assert r["by"] == ARMS[arm].get("sign_by", "rule") and (arm == "Ж0") == (not r["components"])
    assert "weights" not in opyt.run(dict(BASE, arm=arm, epochs=1, **ARMS[arm]), 0, 0, bundle=bundle)       # без пути файл не пишется


@pytest.mark.skipif(not torch.cuda.is_available(), reason="нет видеокарты")
def test_cuda_run_file(bundle, tmp_path, monkeypatch):
    """Прогон на видеокарте: на ней же модель из файла даёт точно те же выходы, что обученная. Без видеокарты файл читается
    на процессоре, и выходы совпадают до погрешности вычислений (на этой машине расхождение до 3e-4)."""
    outs, _ = spy(monkeypatch)
    assert opyt.run(dict(BASE, device="cuda"), 0, 0, bundle=bundle, weights=tmp_path / "m.pt")["config"]["device"] == "cuda"   # устройство записано в журнал
    ev = opyt.select(bundle, 0)[1]
    X, fps = [bundle["X"][i] for i in ev], [bundle["fps"][i] for i in ev]
    model, m = raspoznat.load(tmp_path / "m.pt")
    assert m["device"].type == "cuda" and all(torch.equal(v, outs[0][k]) for k, v in raspoznat.outputs(model, m, X, fps).items())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model, m = raspoznat.load(tmp_path / "m.pt")
    assert m["device"].type == "cpu" and all(torch.allclose(v, outs[0][k], atol=2e-3) for k, v in raspoznat.outputs(model, m, X, fps).items())


def test_all_coded_units_include_unseen(bundle, tmp_path, monkeypatch, capsys):
    """М2а письма 0017 консультанта_1: с ключом --all словарь — все размеченные единицы, и жест, которого не было в обучении,
    распознаётся по правилу (2.5); оценки совпадают с тем, что считает evaluate() для жестов без примеров."""
    outs, _ = spy(monkeypatch)
    opyt.run(dict(BASE, arm="Ж3", epochs=60, **ARMS["Ж3"], encoder="shared"), 0, 0, split=0, bundle=bundle, weights=tmp_path / "m.pt")
    model, m = raspoznat.load(tmp_path / "m.pt")
    un = opyt.select(bundle, 0, 0)[2]                                           # записи невиданных единиц тестового исполнителя
    every, S = list(bundle["codes"]), opyt.rule_scores(outs[1], list(bundle["codes"]), bundle["codes"], m["comps"])
    assert len(every) > len(m["vocab"]) and not {bundle["unit"][i] for i in un} & set(m["vocab"])
    hits = 0
    for j in (0, len(un) // 2, len(un) - 1):
        x, fps, unit = bundle["X"][un[j]], bundle["fps"][un[j]], bundle["unit"][un[j]]
        r = raspoznat.recognize(model, m, x, fps, every=True)
        same(r, outs[1], S, j, every, m["comps"])
        assert r["by"] == "rule" and unit not in [u for u, _ in raspoznat.recognize(model, m, x, fps, top=len(every))["signs"]]   # без ключа невиданной единицы в словаре нет
        hits += unit in [u for u, _ in r["signs"]]
    assert hits >= 2                                                           # невиданный жест попадает в пять лучших
    capsys.readouterr()
    assert raspoznat.main([str(tmp_path / "m.pt"), str(un[0]), "--all"]) == raspoznat.recognize(model, m, bundle["X"][un[0]], bundle["fps"][un[0]], every=True)
    assert "все размеченные единицы" in capsys.readouterr().out
    opyt.run(dict(BASE, arm="Ж0", epochs=1, **ARMS["Ж0"]), 0, 0, bundle=bundle, weights=tmp_path / "h.pt")
    with pytest.raises(SystemExit, match="правилу"):                            # без голов компонентов правило (2.5) не посчитать
        raspoznat.main([str(tmp_path / "h.pt"), "3", "--all"])


def test_main_run_writes_weights_next_to_log(tmp_path, capsys):
    """Основной прогон пишет веса рядом с журналом, внутренняя проверка не пишет; команда печатает компоненты и жесты."""
    cfg = tmp_path / "v.json"
    cfg.write_text(json.dumps(dict(BASE, arm="Ж2", **ARMS["Ж2"])), encoding="utf-8")
    args, runs = ["--config", str(cfg), "--fold", "0", "--seed", "0", "--out", str(tmp_path / "runs")], tmp_path / "runs" / "K-test"
    opyt.main(args + ["--select"])
    assert not list(runs.glob("*.pt"))
    opyt.main(args)
    log, pt = json.loads((runs / "Ж2_f0_s0.json").read_text(encoding="utf-8")), runs / "Ж2_f0_s0.pt"
    assert log["weights"] == dict(file=pt.name, sha256=hashlib.sha256(pt.read_bytes()).hexdigest())
    capsys.readouterr()
    r = raspoznat.main([str(pt), "3"])
    text, b, (model, m) = capsys.readouterr().out, opyt.synthetic_bundle(), raspoznat.load(pt)
    assert r == raspoznat.recognize(model, m, b["X"][3], b["fps"][3]) and len(r["signs"]) == 5
    assert all(u in text for u, _ in r["signs"]) and all(f"{k}\t{v}\t" in text for k, (v, _) in r["components"].items()) and b["unit"][3] in text
    assert len(raspoznat.main([str(pt), "3", "--top", "2"])["signs"]) == 2


def test_command_on_corpus_recording(tmp_path, monkeypatch, capsys):
    """Запись корпуса: признаки строит adapter тем же путём, что при обучении (кэш признаков или вход [30]), с пределом длины
    и частотой кадров записи; значения печатаются словами алфавита базы. Другая версия корпуса или другая подготовка
    признаков останавливают команду. Корпус искусственный, устроен как настоящий."""
    import adapter
    from test_adapter import mini_corpus
    local, _ = mini_corpus(tmp_path / "corpus")
    monkeypatch.setattr(adapter, "LOCAL", local)
    adapter.reset()
    base = tmp_path / "baza"
    base.mkdir()
    (base / "kod_v1.0.csv").write_text("единица,h,h2\nolma,2,\nharf:b,1,3\n", encoding="utf-8")
    (base / "alifbo_v1.0.csv").write_text("компонент,номер значения,значение\nh,1,B\nh,2,A\nh2,1,B\nh2,2,A\nh2,3,S\n", encoding="utf-8")
    names = dict(h=["B", "A"], h2=["—", "B", "A", "S"])                         # номер 0 у второй кисти — «пусто»
    for f in opyt.CODE:                                                         # папка кода теста: файлы расчётного кода для code_hash
        (tmp_path / f).write_bytes((opyt.HERE / f).read_bytes())
    monkeypatch.setattr(opyt, "HERE", tmp_path)                                 # путь к базе в конфиге считается от папки кода
    cfg = dict(BASE, data="corpus", codes="baza", cache=str(tmp_path / "cache"), epochs=1, epochs_from="t", min_count=1, batch=64, sign_by="rule")
    rec = next(r["rec_id"] for r in adapter.list_recordings() if r["signer"] == "S01" and r["unit_id"] == "olma")   # запись тестового исполнителя, 11 кадров
    outs, scores = spy(monkeypatch)
    for extra in ({}, dict(input="30")):
        del outs[:], scores[:]
        pt = tmp_path / f"m{len(extra)}.pt"
        opyt.run(dict(cfg, **extra), 0, 0, weights=pt)
        capsys.readouterr()
        r = raspoznat.main([str(pt), rec])
        text, m = capsys.readouterr().out, raspoznat.load(pt)[1]
        same(r, outs[0], scores[0], 0, m["vocab"], m["comps"])
        assert sorted(u for u, _ in r["signs"]) == ["harf:b", "olma"] and m["cap"] == 10 and m["n_in"] == (708 if extra else 232)
        assert all(f"{k}\t{names[k][v]}\t" in text for k, (v, _) in r["components"].items()) and "olma" in text and "B\t" in text
    with pytest.raises(SystemExit, match="нет записи"):
        raspoznat.main([str(pt), "нет/такой"])
    with monkeypatch.context() as mp:                                           # признаки подготовлены иначе, чем при обучении
        mp.setattr(opyt, "corpus_input", lambda cfg, version: (None, "другая"))
        with pytest.raises(SystemExit, match="подготовк"):
            raspoznat.main([str(pt), rec])
    monkeypatch.setattr(adapter, "version", lambda: dict(sha256="0" * 64))      # другая версия корпуса
    with pytest.raises(SystemExit, match="верси"):
        raspoznat.main([str(pt), rec])
    adapter.reset()
