"""Д5, Д6, Д7: пакеты переменной длины, цикл обучения, голова жеста. Проверки приёмки из п. 6.2 письма 0001."""
import json

import numpy as np
import pytest
import torch

import komponent_tajriba as kt
import opyt

BASE = dict(series="K-test", arm="В1", data="synthetic", heads="components", encoder="shared", d=64, lr=3e-3, epochs=60, batch=None)


@pytest.fixture(scope="module")
def bundle():
    return opyt.synthetic_bundle()


def reference(route):
    """Показатели самопроверки, посчитанные её же способом: fit() на полном пакете."""
    D = kt.selftest_data()
    mu, sd = D["Xtr"].mean((0, 1)), D["Xtr"].std((0, 1)) + 1e-6
    Xtr, Xte, Xun = [(x - mu) / sd for x in (D["Xtr"], D["Xte"], D["Xun"])]
    Y = {k: torch.tensor([D["seen"][s][k] for s in D["ytr"]]) for k in kt.COMPS}
    torch.manual_seed(0)
    model = kt.fit(kt.MultiHead(Xtr.shape[2], D["nv"], route=route), Xtr, Y)
    with torch.no_grad():
        acc = {k: float((model(Xte)[k].argmax(1) == torch.tensor([D["seen"][s][k] for s in D["yte"]])).float().mean()) for k in kt.COMPS}
    names, S = kt.sign_scores(model, Xun, D["lex"])
    y = [names.index(s) for s in D["yun"]]
    return acc, kt.topk(S, y), kt.mrr(S, y)


CUDA = pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="нет видеокарты"))


@pytest.mark.parametrize("device", ["cpu", CUDA])
def test_batch_equals_single(device):
    torch.manual_seed(0)
    seqs = [torch.randn(t, 78).numpy() for t in (5, 9, 14)]
    X, L = opyt.pad_batch(seqs)
    assert X.shape == (3, 14, 78) and L.tolist() == [5, 9, 14] and (X[0, 5:] == 0).all()
    for route in (None, kt.CHANNELS):
        model = kt.MultiHead(78, dict(h=5, l=4, o=4, m=3), route=route).to(device)
        with torch.no_grad():
            both = model(X.to(device), L)
            for i, s in enumerate(seqs):
                one = model(torch.as_tensor(s)[None].to(device))
                assert all(torch.allclose(both[k][i], one[k][0], atol=1e-5) for k in both)
    lists = {k: list(range(s.start, s.stop)) for k, s in kt.CHANNELS.items()}       # маршрут списком столбцов — то же, что срезом
    torch.manual_seed(1)
    a = kt.MultiHead(78, dict(h=5, l=4, o=4, m=3), route=kt.CHANNELS)
    torch.manual_seed(1)
    b = kt.MultiHead(78, dict(h=5, l=4, o=4, m=3), route=lists)
    with torch.no_grad():
        assert all(torch.equal(a(X, L)[k], b(X, L)[k]) for k in lists)
    assert opyt.pad_batch(seqs, cap=9)[0].shape[1] == 9 and opyt.pad_batch(seqs, cap=9)[1].tolist() == [5, 9, 9]
    assert 10 <= opyt.length_cap([10] * 99 + [1000]) < 1000


def test_split_keeps_test_signer_out(bundle):
    tr, ev, un, unseen = opyt.select(bundle, 0, 0)
    who, unit = bundle["signer"], bundle["unit"]
    assert len(tr) == 240 and len(ev) == 240 and len(un) == 80 and len(unseen) == 20
    assert {who[i] for i in tr} == {"s1", "s2"} and {who[i] for i in ev + un} == {"s0"}
    assert not {unit[i] for i in tr} & set(unseen) and {unit[i] for i in un} == set(unseen)
    tr2, ev2, un2, _ = opyt.select(bundle, 0, 0, hold_inner=True)             # внутренняя проверка: s0 не участвует вовсе
    assert {who[i] for i in tr2} == {"s1"} and {who[i] for i in ev2} == {"s2"} and not un2
    # у обучающего исполнителя есть записи невиданных единиц: в обучение они идти не должны
    leak = dict(bundle, signer=["s1" if u in set(unseen) and i % 2 else w for i, (u, w) in enumerate(zip(unit, who))])
    tr3, ev3, un3, _ = opyt.select(leak, 0, 0)
    assert not {unit[i] for i in tr3} & set(unseen) and len(tr3) == 240 and len(un3) == 40 and len(ev3) == 240


@pytest.mark.parametrize("enc,route", [("shared", None), ("channel", kt.CHANNELS)])
def test_reproduces_selftest(bundle, enc, route):
    acc, top1, mrr = reference(route)
    own = {"route": {k: [k] for k in kt.COMPS}} if route else {}             # самопроверка подаёт в кодировщик канал без признака «измерено»
    m = opyt.run(dict(BASE, encoder=enc, **own), fold=0, seed=0, split=0, bundle=bundle)["metrics"]
    for k in kt.COMPS:
        assert abs(m["comp"][k]["acc"] - acc[k]) < 1e-6
    z = m["zero_shot"]["strict"]["all"]
    assert abs(z["top1_unseen"] - top1) < 1e-6 and abs(z["mrr_unseen"] - mrr) < 1e-6
    if enc == "channel":                                                       # на независимых каналах невиданные жесты узнаются
        assert z["top1_unseen"] > 0.9 and m["zero_shot"]["strict"]["unseen"]["top1"] > 0.9


def test_same_seed_same_log(bundle):
    cfg = dict(BASE, epochs=8, batch=64)
    a, b, c = (opyt.run(cfg, 0, s, split=0, bundle=bundle) for s in (0, 0, 1))
    assert a["metrics"] == b["metrics"] and a["floor"] == b["floor"] and a["config"] == b["config"]
    assert a["metrics"] != c["metrics"]                                        # другое зерно — другой прогон


def test_floors_and_group_scoring(bundle):
    log = opyt.run(dict(BASE, epochs=2), 0, 0, split=0, bundle=bundle)
    for k in kt.COMPS:
        f = log["floor"][k]
        assert 0 < f["majority_acc"] < 1 and abs(f["random_acc"] - 1 / bundle["sizes"][k]) < 1e-9
    z = log["metrics"]["zero_shot"]
    assert z["nonunique_share"] == 0                                           # в синтетике все коды разные,
    assert z["strict"] == z["group"]                                           # поэтому два способа счёта совпадают
    codes = {"a": dict(h=0), "b": dict(h=1), "c": dict(h=1)}                   # b и c неразличимы
    S, pos = opyt.by_group(np.array([[0.1, 0.9, 0.9]]), list(codes), codes, ["h"])
    assert S.shape == (1, 2) and pos == {"a": 0, "b": 1, "c": 1}


def test_inner_validation_selects_epochs(bundle):
    log = opyt.run(dict(BASE, epochs=12), 0, 0, split=0, select_mode=True, bundle=bundle)
    assert log["mode"] == "select" and len(log["curve"]) == 12 and 1 <= log["best_epoch"] <= 12
    assert log["curve"][log["best_epoch"] - 1] == max(log["curve"]) and log["n_train"] == 120 and log["n_test"] == 120
    assert "metrics" not in log                                                # тестовый исполнитель не оценивается


def test_sign_head_learns(bundle):
    """Д7: голова жеста учится на синтетике, число параметров записано; поздняя сумма с правилом (2.5) считается."""
    only = opyt.run(dict(BASE, arm="Ж0", heads="sign", sign_by="head"), 0, 0, bundle=bundle)
    both = opyt.run(dict(BASE, arm="Ж1", heads="both", sign_by="head"), 0, 0, bundle=bundle)
    chance = 1 / only["n_units_train"]
    assert only["metrics"]["sign"]["top1"] > 20 * chance and both["metrics"]["sign"]["top1"] > 20 * chance
    assert both["config"]["n_params"] > only["config"]["n_params"] > 0 and "comp" in both["metrics"] and "comp" not in only["metrics"]
    rule = opyt.run(dict(BASE, arm="Ж2", encoder="channel", sign_by="rule"), 0, 0, bundle=bundle)
    assert rule["metrics"]["sign"]["top1"] > 0.9 and set(rule["metrics"]["sign"]["by_signer"]) == {"s0"}
    sel = opyt.run(dict(BASE, arm="Ж3", heads="both", sign_by="fusion", primary="sign.top1", epochs=10), 0, 0, select_mode=True, bundle=bundle)
    assert sel["best_lambda"] in opyt.LAMBDAS and 1 <= sel["best_epoch"] <= 10
    fus = opyt.run(dict(BASE, arm="Ж3", heads="both", sign_by="fusion", **{"lambda": 0}), 0, 0, bundle=bundle)
    assert fus["metrics"]["sign"]["top1"] == both["metrics"]["sign"]["top1"]   # λ = 0 — это голова жеста без добавки


HEADS = dict(tau=5, h=8, h2=9, l=5, o=6, m=7, mu=3, rho=2)                    # стартовые значения приложения Б письма 0001


@pytest.mark.parametrize("d,d_in", [(3, 165), (2, 104)])
def test_channels_cover_whole_vector(d, d_in):
    """П1 письма 0007 и письмо 0008: объединение каналов равно всему вектору вместе с разностями формы и ориентации
    ведущей кисти; оба признака «измерено» идут в каждый кодировщик."""
    two, n_dif = dict(d=d, two=True, changes=True), 21 * d + (9 if d == 3 else 2)
    route, g = opyt.routing({}, list(HEADS), d_in, two), opyt.groups(d_in, d, True)
    assert {i for v in route.values() for i in v} == set(range(d_in + n_dif))
    assert len(g["ok"]) == 2 and all(set(g["ok"]) <= set(v) for v in route.values())
    assert {k for k, v in route.items() if max(v) >= d_in} == {"mu"}           # в В2 разности идут в канал внутреннего движения
    assert g["dh"] + g["do"] == list(range(d_in, d_in + n_dif))                # столбцы with_changes идут сразу за вектором
    assert set(route["tau"]) == set(g["l"] + g["o2"] + g["l2"] + g["m2"] + g["ok"])
    assert set(route["mu"]) == set(g["m"] + g["dh"] + g["do"] + g["ok"])
    with pytest.raises(ValueError, match="o2"):                                # без типа жеста каналы второй кисти не покрыты
        opyt.routing({}, [k for k in HEADS if k != "tau"], d_in, two)
    with pytest.raises(ValueError, match="dh"):                                # без внутреннего движения не покрыты разности
        opyt.routing({}, [k for k in HEADS if k != "mu"], d_in, two)
    own = {"route": {"h": ["l", "ok"]}}
    assert set(opyt.routing(dict(own, data="synthetic"), ["h"], d_in, two)["h"]) == set(g["l"] + g["ok"])   # на синтетике свой маршрут не проверяется
    with pytest.raises(ValueError, match="не покрывают"):                      # на корпусе покрытие проверяется и при своём маршруте
        opyt.routing(dict(own, data="corpus"), ["h"], d_in, two)
    full = {"route": {k: opyt.ROUTE[k] + ["ok"] for k in HEADS}, "data": "corpus"}
    assert opyt.routing(full, list(HEADS), d_in, two) == route                 # свой маршрут, покрывающий всё, на корпусе проходит
    flat, n_one = dict(d=d, two=False, changes=False), n_dif + 2 * d + 1       # раскладка опорного кода: одна рука, без разностей
    one = opyt.routing({}, list(kt.COMPS), n_one, flat)
    assert {i for v in one.values() for i in v} == set(range(n_one)) and "dh" not in opyt.groups(n_one, d, False, False)


def test_changes_are_not_taken_across_missing_hand():
    """Изменение формы и ориентации во времени: разности соседних кадров за секунду; через кадр без кисти не считаются."""
    ch = kt.channels(3, two=True)
    x = np.random.default_rng(0).normal(size=(6, 165)).astype(np.float32)
    x[2, :ch["o"].stop] = 0                                                    # кадр без кисти: форма и ориентация нулевые
    y, n = opyt.with_changes(x, ch, fps=30.0), ch["o"].stop
    assert y.shape == (6, 165 + n) and y.dtype == np.float32 and (y[:, :165] == x).all() and (y[[0, 2, 3], 165:] == 0).all()
    assert np.allclose(y[1, 165:], 30 * (x[1, :n] - x[0, :n]), atol=1e-4) and np.allclose(y[5, 165:], 30 * (x[5, :n] - x[4, :n]), atol=1e-4)
    assert np.allclose(opyt.with_changes(x, ch, fps=60.0)[:, 165:], 2 * y[:, 165:], atol=1e-4)


def moving_shape_bundle(n=40, T=12):
    """Записи для головы внутреннего движения: у единицы stat форма кисти постоянна, у chg меняется от A к B; запястье неподвижно."""
    rng = np.random.default_rng(0)
    A, B = rng.normal(size=(2, 21, 3))
    A[[0, 5, 9, 17]] = B[[0, 5, 9, 17]] = [[0, 0, 0], [-0.3, 1, 0], [0, 1, 0], [0.4, 0.9, 0]]   # ладонь задаёт систему кисти
    pt = lambda *v: np.tile(np.array(v, dtype=float), (T, 1))
    t = np.linspace(0, 1, T)[:, None, None]
    X, unit, signer = [], [], []
    for i in range(2 * n):
        chg = i % 2
        a = A if chg or i % 4 else B                                           # у постоянных записей встречаются обе формы
        hand = ((1 - t) * A + t * B if chg else np.repeat(a[None], T, 0)) + rng.normal(scale=0.01, size=(T, 21, 3))
        rec = dict(rh=0.2 * hand + [0.1, -0.2, 0.0], lh=np.full((T, 21, 3), np.nan), ls=pt(-0.5, 0, 0), rs=pt(0.5, 0, 0),
                   nose=pt(0, -0.6, 0.1), mouth=pt(0, -0.5, 0.1), fps=30.0)
        X.append(kt.features(rec, two=True))
        unit.append("chg" if chg else "stat")
        signer.append("s1" if i < n else "s0")
    return dict(X=X, unit=unit, signer=signer, fps=[30.0] * len(X), codes=dict(stat=dict(mu=0), chg=dict(mu=1)), sizes=dict(mu=2),
                d=3, two=True, changes=True, folds={0: dict(test=["s0"], inner=[])}, version="t", base_version="t", prep_hash="t")


def test_inner_movement_channel_sees_shape_change():
    """П. 7.1: канал внутреннего движения = движение + изменение формы и ориентации во времени. Без производных он слеп."""
    b = moving_shape_bundle()
    acc = lambda groups: opyt.run(dict(BASE, encoder="channel", route={"mu": groups}), 0, 0, bundle=b)["metrics"]["comp"]["mu"]["acc"]
    assert acc(["m", "dh", "do", "ok"]) > 0.95 and acc(["m", "ok"]) < 0.7      # без производных остаётся шум запястья: уровень случайного
    assert opyt.tensors(b, [0, 1], 99)[0].shape[2] == 165 + 72 and opyt.tensors(dict(b, changes=False), [0, 1], 99)[0].shape[2] == 165   # письмо 0008: разности входят в общий вектор


def test_default_routing_on_two_hand_layout():
    """П1, П2 и письмо 0008: В1 и В2 на раскладке с двумя кистями и восемью головами видят один вектор из 165 значений и
    72 разностей; оба числа параметров в журнале."""
    b = moving_shape_bundle()
    b.update(codes=dict(stat={k: 0 for k in HEADS}, chg={k: 1 for k in HEADS}), sizes=HEADS)
    ref = opyt.run(dict(BASE, epochs=2), 0, 0, bundle=b)["config"]
    var = opyt.run(dict(BASE, arm="В2", encoder="channel", base=dict(encoder="shared"), epochs=40), 0, 0, bundle=b)
    c = var["config"]
    assert ref["n_params"] == opyt.n_params([165 + 72], HEADS, 64) == c["n_params_base"] and abs(c["n_params"] - ref["n_params"]) <= 0.05 * ref["n_params"]
    assert c["d"] < c["d_base"] == 64 and set(var["metrics"]["comp"]) == set(HEADS) | {"mean"}
    assert var["metrics"]["comp"]["mu"]["acc"] > 0.95                          # канал внутреннего движения видит изменение формы
    both = opyt.run(dict(BASE, arm="Ж1", heads="both", sign_by="head", epochs=2), 0, 0, bundle=b)["config"]
    assert both["n_params"] == opyt.n_params([165 + 72], {**HEADS, "sign": 2}, 64)   # варианты с головой жеста получают тот же вектор
    flat = opyt.run(dict(BASE, epochs=2), 0, 0, bundle=dict(b, changes=False))["config"]
    assert flat["n_params"] == opyt.n_params([165], HEADS, 64)                # набор без разностей (вход [30]) не меняется


def test_param_budget(bundle):
    """П2 письма 0007: размер слоя варианта выводится так, чтобы число параметров было не дальше 5 % от базового."""
    route = opyt.routing({}, list(HEADS), 165, dict(d=3, two=True, changes=True))   # настоящий вход при d = 3: 165 значений и 72 разности
    real = lambda d, r: sum(p.numel() for p in kt.MultiHead(237, HEADS, d=d, route=r).parameters())
    dims, base = [len(v) for v in route.values()], opyt.n_params([237], HEADS, 64)
    w = opyt.width(dims, HEADS, base)
    own = opyt.n_params(dims, HEADS, w)
    assert base == real(64, None) and own == real(w, route) and abs(own - base) <= 0.05 * base and w < 64
    assert abs(opyt.n_params(dims, HEADS, 64) - base) > 0.05 * base            # при одинаковом размере слоя бюджет не выполняется
    ref = opyt.run(dict(BASE, epochs=2), 0, 0, split=0, bundle=bundle)["config"]
    var = opyt.run(dict(BASE, arm="В2", encoder="channel", base=dict(encoder="shared"), epochs=2), 0, 0, split=0, bundle=bundle)["config"]
    assert ref["d"] == ref["d_base"] == 64 and ref["n_params_base"] is None
    assert ref["n_params"] == opyt.n_params([bundle["X"][0].shape[1]], bundle["sizes"], 64)   # синтетика самопроверки подаётся как есть
    assert var["n_params_base"] == ref["n_params"] and abs(var["n_params"] - ref["n_params"]) <= 0.05 * ref["n_params"]
    assert var["d_base"] == 64 and var["d"] == opyt.width([64, 4, 10, 4], bundle["sizes"], ref["n_params"]) != 64


def test_epochs_come_from_select_log(tmp_path, bundle):
    """П3 письма 0007: основной прогон берёт число эпох из журнала внутренней проверки того же варианта, фолда и зерна."""
    cfg, runs = tmp_path / "v1.json", tmp_path / "runs" / "K-test"
    cfg.write_text(json.dumps(dict(BASE, epochs=6)), encoding="utf-8")
    args = lambda seed, *more: ["--config", str(cfg), "--fold", "0", "--seed", str(seed), "--out", str(tmp_path / "runs"), *more]
    read = lambda name: json.loads((runs / name).read_text(encoding="utf-8"))
    opyt.main(args(0, "--select"))
    opyt.main(args(0))
    assert read("В1_f0_s0.json")["config"]["epochs"] == read("В1_f0_s0_select.json")["best_epoch"]
    assert read("В1_f0_s0.json")["config"]["epochs_from"] == "В1_f0_s0_select.json"
    fake = dict(read("В1_f0_s0_select.json"), seed=1, best_epoch=3)            # у зерна 1 внутренняя проверка выбрала три эпохи
    (runs / "В1_f0_s1_select.json").write_text(json.dumps(fake), encoding="utf-8")
    opyt.main(args(1))
    assert read("В1_f0_s1.json")["config"]["epochs"] == 3 and read("В1_f0_s1.json")["config"]["epochs_from"] == "В1_f0_s1_select.json"
    opyt.main(args(2))                                                         # журнала внутренней проверки нет: синтетике можно из конфига
    assert read("В1_f0_s2.json")["config"]["epochs"] == 6 and read("В1_f0_s2.json")["config"]["epochs_from"] == "config"
    with pytest.raises(ValueError, match="_select"):                           # на корпусе без такого журнала прогон не идёт
        opyt.run(dict(BASE, data="corpus"), 0, 0, bundle=bundle)
    with pytest.raises(ValueError, match="пакет"):                             # на корпусе пакет 64 записи (письмо 0010)
        opyt.run(dict(BASE, data="corpus", epochs=2), 0, 0, select_mode=True, bundle=bundle)
    assert opyt.run(dict(BASE, data="corpus", epochs=2, batch=64), 0, 0, select_mode=True, bundle=bundle)["mode"] == "select"
    (runs / "В1_f0_s3_select.json").write_text(json.dumps(dict(fake, seed=3, config=dict(fake["config"], lr=1e-3))), encoding="utf-8")
    with pytest.raises(SystemExit, match="других настройках"):                 # внутренняя проверка шла с другим шагом обучения
        opyt.main(args(3))
    cfg.write_text(json.dumps(dict(BASE, arm="Ж3", heads="both", sign_by="fusion", epochs=4)), encoding="utf-8")
    (runs / "Ж3_f0_s0_select.json").write_text(json.dumps(dict(fake, arm="Ж3", seed=0, best_epoch=2, best_lambda=0.5)), encoding="utf-8")
    opyt.main(args(0))                                                         # для Ж3 из того же журнала берётся λ
    assert read("Ж3_f0_s0.json")["config"]["lambda"] == 0.5 and read("Ж3_f0_s0.json")["config"]["epochs"] == 2


def test_inner_validation_uses_primary_metric(bundle):
    """Число эпох выбирается по первичному показателю серии; путь показателя задаёт ключ primary."""
    a = opyt.run(dict(BASE, epochs=8, primary="comp.mean.bal_acc"), 0, 0, split=0, select_mode=True, bundle=bundle)
    b = opyt.run(dict(BASE, epochs=8, primary="comp.h.mcc"), 0, 0, split=0, select_mode=True, bundle=bundle)
    assert a["primary"] == "comp.mean.bal_acc" and b["primary"] == "comp.h.mcc" and a["curve"] != b["curve"]
    with pytest.raises(ValueError, match="ни у одного исполнителя обучающей части"):   # в синтетике таких записей нет ни у кого, кроме тестового: отказ с причиной
        opyt.run(dict(BASE, epochs=1, primary="zero_shot.group.all.top1_unseen"), 0, 0, split=0, select_mode=True, bundle=bundle)
    leak = dict(bundle, signer=["s2" if u in set(bundle["unseen"][0]) and w == "s0" else w for u, w in zip(bundle["unit"], bundle["signer"])])
    z = opyt.run(dict(BASE, epochs=3, primary="zero_shot.group.all.top1_unseen"), 0, 0, split=0, select_mode=True, bundle=leak)
    assert len(z["curve"]) == 3 and all(0 <= v <= 1 for v in z["curve"])       # теперь такие записи есть, показатель считается


def test_rule_coverage():
    """П5 письма 0007: единицы со значением вне обученных считаются; показатели без примеров даются на всех и на покрытых."""
    rng = np.random.default_rng(0)
    codes = {**{f"u{i}": dict(h=i % 2) for i in range(6)}, "r1": dict(h=2), "r2": dict(h=2)}
    unit = [u for u in codes for _ in range(3)] * 2                            # по три записи единицы у s1 и у s0
    signer = ["s1"] * 24 + ["s0"] * 24
    X = [(rng.normal(size=(6, 78)) + 3 * codes[u]["h"]).astype(np.float32) for u in unit]
    b = dict(X=X, unit=unit, signer=signer, codes=codes, sizes=dict(h=3), d=3, two=False, changes=False, unseen={0: ["u5", "r2"]},
             folds={0: dict(test=["s0"], inner=[])}, version="t", base_version="t", prep_hash="t")
    log = opyt.run(dict(BASE, epochs=30), 0, 0, split=0, bundle=b)
    assert log["rare"]["h"] == dict(values=1, train=3)                         # значение 2 в обучении есть только у r1: три записи
    assert log["uncovered_units"] == dict(seen=1, unseen=1, seen_total=6, unseen_total=2)
    z, zc = log["metrics"]["zero_shot"], log["metrics"]["zero_shot_covered"]
    assert z["n"] == 6 and zc["n"] == 3                                        # записи u5 и r2 против записей одной u5
    assert zc["strict"]["unseen"]["top1"] == 1.0 and z["strict"]["unseen"]["top1"] == 0.5   # голова не училась значению 2


def test_sign_metrics_counts_skipped_records():
    """П8 письма 0007: по каждому исполнителю пишется число записей, не оценённых из-за отсутствия класса в обучении."""
    S = np.array([[0.9, 0.1], [0.2, 0.8], [0.6, 0.4], [0.7, 0.3], [0.5, 0.5]])
    m = opyt.sign_metrics(S, ["a", "b", "x", "b", "x"], ["p1", "p1", "p1", "p2", "p3"], ["a", "b"])
    assert m["by_signer"]["p1"] == dict(top1=1.0, top5=1.0, n=2, skipped=1)
    assert m["by_signer"]["p2"] == dict(top1=0.0, top5=1.0, n=1, skipped=0)
    assert m["by_signer"]["p3"] == dict(n=0, skipped=1)                        # у исполнителя нет оцениваемых записей
    assert m["top1"] == 0.5 and m["top5"] == 1.0                               # среднее по исполнителям, у которых они есть


def test_rare_values_are_left_out():
    """П. 5.4: значение, которого в обучении фолда меньше пяти записей, не участвует в потерях и в оценке своей головы."""
    rng = np.random.default_rng(0)
    codes = {f"u{i}": dict(h=i % 2) for i in range(6)}
    codes["u6"] = dict(h=2)                                                    # значение 2 есть только у одной единицы
    unit = [u for u in codes for _ in range(3)] * 2                            # по три записи единицы у s1 и у s0
    signer = ["s1"] * 21 + ["s0"] * 21
    X = [(rng.normal(size=(6, 78)) + codes[u]["h"]).astype(np.float32) for u in unit]
    bundle = dict(X=X, unit=unit, signer=signer, codes=codes, sizes=dict(h=3), d=3, two=False, changes=False,
                  folds={0: dict(test=["s0"], inner=[])}, version="t", base_version="t", prep_hash="t")
    log = opyt.run(dict(BASE, epochs=30), 0, 0, bundle=bundle)
    assert log["rare"]["h"] == dict(values=1, train=3) and log["metrics"]["comp"]["h"]["n"] == 18    # 21 запись минус 3 редкие
    assert log["metrics"]["comp"]["h"]["acc"] == 1.0 and np.isfinite(log["floor"]["h"]["majority_acc"])
    keep = opyt.run(dict(BASE, epochs=30, min_count=1), 0, 0, bundle=bundle)
    assert keep["rare"]["h"] == dict(values=0, train=0) and keep["metrics"]["comp"]["h"]["n"] == 21


@pytest.mark.skipif(not torch.cuda.is_available(), reason="нет видеокарты")
def test_cuda_matches_cpu_and_repeats(bundle):
    """На видеокарте те же показатели, что на процессоре, и одно зерно даёт один журнал (в том числе с малыми пакетами)."""
    for enc in ("shared", "channel"):
        cpu = opyt.run(dict(BASE, encoder=enc), 0, 0, split=0, bundle=bundle)["metrics"]
        gpu = [opyt.run(dict(BASE, encoder=enc, device="cuda"), 0, 0, split=0, bundle=bundle)["metrics"] for _ in range(2)]
        assert gpu[0] == gpu[1] and abs(gpu[0]["comp"]["mean"]["acc"] - cpu["comp"]["mean"]["acc"]) < 0.02
    small = [opyt.run(dict(BASE, device="cuda", batch=64, epochs=10), 0, 0, split=0, bundle=bundle)["metrics"] for _ in range(2)]
    assert small[0] == small[1]


def test_log_file(tmp_path):
    cfg = tmp_path / "v1.json"
    cfg.write_text(json.dumps(dict(BASE, epochs=2)), encoding="utf-8")
    args = ["--config", str(cfg), "--fold", "0", "--seed", "0", "--split", "0", "--out", str(tmp_path / "runs")]
    opyt.main(args)
    log = json.loads((tmp_path / "runs" / "K-test" / "В1_f0_s0_r0.json").read_text(encoding="utf-8"))
    need = {"series", "arm", "fold", "seed", "split", "commit", "code_hash", "corpus_version", "base_version", "prep_hash", "config",
            "n_train", "n_test", "n_units_train", "n_units_test", "metrics", "floor", "time_s", "env"}
    assert need <= set(log) and {"d", "lr", "epochs", "n_params"} <= set(log["config"]) and {"python", "torch", "numpy"} <= set(log["env"])
    with pytest.raises(SystemExit):                                            # журнал не переписывается
        opyt.main(args)


def test_corpus_bundle(tmp_path, monkeypatch):
    """Загрузчик корпуса: набор из записей размеченных единиц. Каналы § 2.4 идут с разностями, вход [30] без них;
    фолды — исполнители списков [30], внутренний — следующий по порядку. Корпус искусственный, устроен как настоящий."""
    import adapter
    from test_adapter import mini_corpus
    local, _ = mini_corpus(tmp_path / "corpus")
    monkeypatch.setattr(adapter, "LOCAL", local)
    adapter.reset()
    base = tmp_path / "baza"
    base.mkdir()
    (base / "kod_v1.0.csv").write_text("единица,h,h2\nolma,2,\nharf:b,1,3\n", encoding="utf-8")     # в базе две единицы из четырёх
    (base / "alifbo_v1.0.csv").write_text("компонент,номер значения,значение\nh,1,B\nh,2,A\nh2,1,B\nh2,2,A\nh2,3,S\n", encoding="utf-8")
    cfg = dict(BASE, data="corpus", codes=str(base), cache=str(tmp_path / "cache"), epochs=1, epochs_from="t", min_count=1, batch=64)
    b = opyt.load_bundle(cfg)
    assert b["unit"] == ["harf:b", "olma", "olma"] and b["signer"] == ["S11", "S01", None] and b["fps"] == [30.0, 25.0, 30.0]
    assert b["codes"] == {"olma": dict(h=1, h2=0), "harf:b": dict(h=0, h2=3)} and b["sizes"] == dict(h=2, h2=4)   # пустая вторая кисть — значение 0
    assert [x.shape for x in b["X"]] == [(6, 160), (11, 160), (10, 160)] and b["changes"] and b["d"] == 3 and b["two"] and b["place2d"]   # место в плоскости кадра
    assert b["folds"] == {0: dict(test=["S01"], inner=[])} and len(b["prep_hash"]) == 16 and len(b["version"]) == 12 and b["base_version"] == "1.0"
    assert b["suspect"] == [False, False, True] and b["skip"] == set()        # запись с вопросом к владельцу помечена; неверных меток нет
    assert b["letters"] == {"harf:b": "lotin harfi"} and b["gallery"] == {}    # К7: буква с её алфавитом; у единиц базы записей видеословаря нет
    log = opyt.run(cfg, 0, 0, bundle=b)                                       # обучение на записях корпуса проходит
    assert log["n_train"] == 2 and log["n_test"] == 1 and log["config"]["n_params"] == opyt.n_params([160 + 72], b["sizes"], 64)
    assert log["inner"] == [] and log["suspect"] == dict(train=1, test=0) and log["diagnostic"] is False and log["config"]["batch"] == 64
    old = opyt.load_bundle(dict(cfg, input="30"))                             # вход по способу [30]
    assert [x.shape for x in old["X"]] == [(6, 708), (11, 708), (10, 708)] and not old["changes"] and old["prep_hash"] == "input30"
    assert opyt.run(dict(cfg, input="30"), 0, 0, bundle=old)["config"]["n_params"] == opyt.n_params([708], b["sizes"], 64)
    monkeypatch.setattr(adapter, "wrong_labels", lambda: {"C01/2"})           # запись с неверной меткой в проверку не идёт
    alone = opyt.load_bundle(cfg)
    assert alone["skip"] == {1}
    with pytest.raises(ValueError, match="нет оцениваемых записей"):          # других записей у тестового исполнителя нет
        opyt.run(cfg, 0, 0, bundle=alone)
    (base / "kod_v1.0.csv").write_text("единица,h,h2\nolma,2,\nharf:b,1,3\nraqam:5,1,\n", encoding="utf-8")   # в базе появилась единица с записью видеословаря
    more = opyt.load_bundle(cfg)
    assert more["gallery"] == {"raqam:5": more["unit"].index("raqam:5")} and more["letters"] == b["letters"]   # галерея поиска: единица -> её запись из видеословаря
    adapter.reset()


def test_routing_with_place_in_plane():
    """Письмо 0010, вариант Б: вектор из 160 значений и 72 разностей; каналы п. 7.1 покрывают его целиком."""
    b = dict(d=3, two=True, changes=True, place2d=True)
    route, g = opyt.routing({}, list(HEADS), 160, b), opyt.groups(160, 3, True, True, True)
    assert {i for v in route.values() for i in v} == set(range(232)) and [len(g[k]) for k in ("l", "m", "l2", "m2", "ok")] == [8, 2, 2, 2, 2]
    assert {k: len(v) for k, v in route.items()} == dict(tau=23, h=65, h2=65, l=10, o=11, m=4, mu=76, rho=4)
    x = np.random.default_rng(0).normal(size=(5, 160)).astype(np.float32)
    bundle = dict(b, X=[x], fps=[25.0])
    assert opyt.tensors(bundle, [0], 99)[0].shape == (1, 5, 232)


def test_inner_validation_takes_enough_records():
    """Письмо 0010: внутренний исполнитель — следующий за тестовым; если у него меньше 100 оцениваемых записей,
    добавляется следующий. Тестовый исполнитель в набор не входит."""
    order, n = ["a", "b", "c", "d"], dict(a=300, b=40, c=70, d=20)
    assert opyt.inner_signers(order, "d", n) == ["a"] and opyt.inner_signers(order, "a", n) == ["b", "c"]
    assert opyt.inner_signers(order, "b", n) == ["c", "d", "a"] and opyt.inner_signers(order, "c", n) == ["d", "a"]
    assert opyt.inner_signers(order, "a", n, need=30) == ["b"] and opyt.inner_signers(order, "a", dict.fromkeys(order, 1)) == ["b", "c", "d"]
    assert opyt.inner_signers(["a"], "a", n) == []
    assert opyt.inner_signers(["a", "b", "c"], "a", dict(b=100, c=5)) == ["b"] and opyt.inner_signers(["a", "b", "c"], "a", dict(b=99, c=5)) == ["b", "c"]   # ровно 100 хватает


def test_wrong_label_records_are_not_evaluated(bundle):
    """Письмо 0010 (как в [30]): запись с неверной меткой не оценивается, но в обучении остаётся."""
    tr, ev, un, _ = opyt.select(bundle, 0, 0)
    drop = {ev[0], un[0], tr[0]}
    tr2, ev2, un2, _ = opyt.select(dict(bundle, skip=drop), 0, 0)
    assert tr2 == tr and ev2 == ev[1:] and un2 == un[1:]
    inner = opyt.select(bundle, 0, 0, hold_inner=True)[1]                    # во внутренней проверке — так же
    assert opyt.select(dict(bundle, skip={inner[0]}), 0, 0, hold_inner=True)[1] == inner[1:]


def test_diagnostic_runs_may_use_one_channel(bundle):
    """Письмо 0010: ключ diagnostic разрешает на корпусе маршрут, не покрывающий вектор (таблица K3_cross); он пишется в журнал."""
    two, own = dict(d=3, two=True, changes=True), {"route": {"h": ["l", "ok"]}, "data": "corpus"}
    with pytest.raises(ValueError, match="не покрывают"):
        opyt.routing(own, ["h"], 165, two)
    assert len(opyt.routing(dict(own, diagnostic=True), ["h"], 165, two)["h"]) == 12
    with pytest.raises(ValueError, match="не покрывают"):                      # без своего маршрута ключ ничего не разрешает
        opyt.routing(dict(data="corpus", diagnostic=True), ["h"], 165, two)
    cross = {k: ["l"] for k in kt.COMPS}                                       # все головы смотрят на канал места
    log = opyt.run(dict(BASE, encoder="channel", route=cross, diagnostic=True, epochs=1), 0, 0, bundle=bundle)
    assert log["diagnostic"] is True and opyt.run(dict(BASE, epochs=1), 0, 0, bundle=bundle)["diagnostic"] is False


def test_cross_key_points_all_heads_at_one_channel(bundle):
    """Диагностика К3 (таблица K3_cross): ключ cross называет компонент, на канал которого смотрят все головы. Он действует
    только вместе с diagnostic, не сочетается со своим маршрутом и пишется в журнал."""
    two, heads = dict(d=3, two=True, changes=True), list(opyt.ROUTE)
    own = opyt.routing(dict(data="corpus"), heads, 165, two)
    got = opyt.routing(dict(data="corpus", cross="mu", diagnostic=True), heads, 165, two)
    assert all(got[k] == own["mu"] for k in heads) and own["mu"] != own["h"]   # все головы получают канал внутреннего движения
    with pytest.raises(ValueError, match="не покрывают"):                      # без diagnostic неполный маршрут на корпусе запрещён
        opyt.routing(dict(data="corpus", cross="mu"), heads, 165, two)
    with pytest.raises(ValueError, match="cross"):                             # свой маршрут и cross вместе не задаются
        opyt.routing(dict(data="corpus", cross="mu", route={k: ["l"] for k in heads}, diagnostic=True), heads, 165, two)
    log = opyt.run(dict(BASE, encoder="channel", cross="l", diagnostic=True, epochs=1), 0, 0, bundle=bundle)
    assert log["cross"] == "l" and log["diagnostic"] is True and opyt.run(dict(BASE, epochs=1), 0, 0, bundle=bundle)["cross"] is None


def test_grid_set_is_chosen_per_fold_by_mean_over_seeds(tmp_path):
    """Письмо 0012 консультанта_1: набор сетки (слой и шаг обучения, п. 7.2) выбирается в каждом фолде по внутренней проверке
    базового варианта — наибольшее среднее первичного показателя по трём зёрнам фолда, при равенстве меньший слой, затем
    меньший шаг. Набор получают все варианты и зёрна фолда, число эпох каждый прогон берёт из своей внутренней проверки,
    выбор пишется в журнал; в серии с П2 слой варианта выводится из слоя базового в том же фолде."""
    grid = dict(base="В0", d=[32, 64], lr=[1e-3, 3e-3])
    sets = [[32, 1e-3], [32, 3e-3], [64, 1e-3], [64, 3e-3]]                    # номер набора — место в этом списке
    out, runs = tmp_path / "runs", tmp_path / "runs" / "K-test"

    def conf(arm, **more):
        (tmp_path / f"{arm}.json").write_text(json.dumps(dict(BASE, arm=arm, epochs=3, grid=grid, **more)), encoding="utf-8")
        return tmp_path / f"{arm}.json"

    args = lambda cfg, seed, *more: ["--config", str(cfg), "--fold", "0", "--seed", str(seed), "--out", str(out), *more]
    read = lambda name: json.loads((runs / name).read_text(encoding="utf-8"))
    b0, b1 = conf("В0"), conf("В1")
    opyt.main(args(b0, 0, "--select", "--grid", "1"))                          # точка сетки: внутренняя проверка базового варианта
    real = read("В0_f0_s0_g1_select.json")
    assert (real["config"]["d_base"], real["config"]["lr"], real["config"]["grid"]) == (32, 3e-3, dict(base="В0", point=1))
    with pytest.raises(SystemExit, match="сетка не закончена"):               # набор не выбирается, пока нет всех журналов сетки
        opyt.main(args(b0, 0))
    for bad in (args(b0, 1, "--grid", "1"), args(b1, 1, "--select", "--grid", "1"), args(b0, 1, "--select", "--grid", "4")):
        with pytest.raises(SystemExit, match="--grid"):                        # точка сетки — только внутренняя проверка базового варианта
            opyt.main(bad)
    with pytest.raises(SystemExit, match="В0_f0_s0_r0_g0_select"):             # у разбиения по жестам свои журналы сетки: по паре «фолд, разбиение»
        opyt.main(args(b0, 0, "--split", "0"))

    def fake(fold, point, best, tail=0.0, split=None, **config):
        """Журналы сетки фолда при наборе point: у зерна s показатель best[s] на первой эпохе и tail на последней."""
        for seed, v in enumerate(best):
            log = dict(real, fold=fold, seed=seed, split=split, curve=[v, tail], best_epoch=1,
                       config=dict(real["config"], d_base=sets[point][0], lr=sets[point][1], **config))
            (runs / f"В0_f{fold}_s{seed}{'' if split is None else f'_r{split}'}_g{point}_select.json").write_text(json.dumps(log), encoding="utf-8")

    choice = lambda fold: opyt.grid_choice(json.loads(b0.read_text(encoding="utf-8")), fold, runs)
    assert np.mean([0.9, 0.8, 0.1]) > np.mean([0.5, 0.5, 0.8]) and np.mean([0.4, 0.2, 0.3]) > np.mean([0.5, 0.1, 0.3])   # равные средние
    fake(0, 0, [0.9, 0.3, 0.3]), fake(0, 1, [0.5, 0.5, 0.8]), fake(0, 2, [0.9, 0.8, 0.1]), fake(0, 3, [0.9, 0.8, 0.1])     # расходятся в последнем знаке
    assert choice(0) == (1, [0.5, 0.6, 0.6, 0.6])                              # среднее по зёрнам, а не лучшее зерно; при равенстве меньший слой
    fake(1, 0, [0.5, 0.1, 0.3]), fake(1, 1, [0.4, 0.2, 0.3]), fake(1, 2, [0.4, 0.2, 0.3]), fake(1, 3, [0.1, 0.1, 0.1])
    assert choice(1) == (0, [0.3, 0.3, 0.3, 0.1])                              # при равенстве и одном слое — меньший шаг
    fake(2, 0, [0.5, 0.5, 0.5], tail=0.5), fake(2, 1, [0.4] * 3), fake(2, 2, [0.4] * 3), fake(2, 3, [0.7, 0.7, 0.7])
    assert choice(2)[0] == 3                                                   # значение зерна — на его лучшей эпохе, не на последней
    fake(3, 0, [0.5] * 3), fake(3, 1, [0.5] * 3), fake(3, 2, [0.5] * 3), fake(3, 3, [0.5] * 2)
    with pytest.raises(SystemExit, match="сетка не закончена"):               # у набора 3 нет журнала третьего зерна
        choice(3)
    fake(3, 3, [0.5] * 3, batch=64)
    with pytest.raises(SystemExit, match="других настройках"):                 # журнал сетки получен при другом пакете
        choice(3)

    opyt.main(args(b0, 0))                                                     # основной прогон базового варианта
    main0 = read("В0_f0_s0.json")["config"]
    assert (main0["d_base"], main0["lr"]) == (32, 3e-3) and main0["grid"] == dict(base="В0", chosen=1, sets=sets, mean=[0.5, 0.6, 0.6, 0.6])
    assert (main0["epochs"], main0["epochs_from"]) == (1, "В0_f0_s0_g1_select.json")   # эпохи — из его журнала сетки при выбранном наборе
    opyt.main(args(b1, 0, "--select"))                                         # другой вариант получает тот же набор, эпохи выбирает сам
    opyt.main(args(b1, 0))
    sel1, main1 = read("В1_f0_s0_select.json"), read("В1_f0_s0.json")["config"]
    assert (sel1["config"]["d_base"], sel1["config"]["lr"], sel1["config"]["grid"]) == (32, 3e-3, main0["grid"])
    assert (main1["d_base"], main1["lr"], main1["epochs"], main1["epochs_from"]) == (32, 3e-3, sel1["best_epoch"], "В1_f0_s0_select.json")
    opyt.main(args(conf("В2", encoder="channel", base=dict(encoder="shared")), 0, "--select"))
    sel2 = read("В2_f0_s0_select.json")["config"]                              # П2: бюджет считается от слоя базового, выбранного в этом фолде
    assert sel2["d_base"] == 32 != sel2["d"] and sel2["n_params_base"] == sel1["config"]["n_params"]
    # письмо 0018 консультанта_1: в серии с разбиениями по жестам набор выбирается в каждой паре «фолд, разбиение»
    fake(0, 0, [0.1] * 3, split=0), fake(0, 1, [0.1] * 3, split=0), fake(0, 2, [0.9] * 3, split=0), fake(0, 3, [0.2] * 3, split=0)
    assert opyt.grid_choice(json.loads(b0.read_text(encoding="utf-8")), 0, runs, 0)[0] == 2 != choice(0)[0]      # у пары свой выбор
    opyt.main(args(b0, 0, "--split", "0"))
    pair = read("В0_f0_s0_r0.json")["config"]
    assert pair["grid"]["chosen"] == 2 and (pair["d_base"], pair["lr"], pair["epochs_from"]) == (64, 1e-3, "В0_f0_s0_r0_g2_select.json")
    with pytest.raises(SystemExit, match="В0_f0_s0_r1_g0_select"):             # у другого разбиения того же фолда журналов сетки нет
        opyt.main(args(b0, 0, "--split", "1"))


def test_commit_mark_is_about_code_not_new_logs(tmp_path, monkeypatch):
    """Пометка «+правки» в журнале значит, что файл кода отличается от коммита. Новые журналы и таблицы — не правка кода:
    иначе пометку получал бы каждый прогон серии после первого."""
    import shutil
    import subprocess
    if not shutil.which("git"):
        pytest.skip("нет git")
    git = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=tmp_path, check=True, capture_output=True)
    git("init", "-q")
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    git("add", "a.py")
    git("commit", "-q", "-m", "c")
    monkeypatch.setattr(opyt, "HERE", tmp_path)
    head = opyt.commit()
    assert len(head) >= 7 and "+" not in head
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs" / "В1_f0_s0.json").write_text("{}", encoding="utf-8")
    assert opyt.commit() == head                                               # новый журнал
    (tmp_path / "b.py").write_text("y = 2\n", encoding="utf-8")
    assert opyt.commit() == head + "+правки"                                   # новый файл кода
    (tmp_path / "b.py").unlink()
    (tmp_path / "a.py").write_text("x = 2\n", encoding="utf-8")
    assert opyt.commit() == head + "+правки"                                   # изменённый файл кода


def test_component_metrics_on_unseen_signs(bundle, monkeypatch):
    """Вторичный показатель К3: показатели компонентов на записях невиданных жестов, с уровнем самого частого класса на тех же
    записях. Без разбиения по жестам их нет."""
    outs, predict = [], opyt.predict
    monkeypatch.setattr(opyt, "predict", lambda *a: outs.append(predict(*a)) or outs[-1])
    log = opyt.run(dict(BASE, encoder="channel", route={k: [k] for k in kt.COMPS}), 0, 0, split=0, bundle=bundle)
    un = opyt.select(bundle, 0, 0)[2]
    m, units = log["metrics"]["comp_unseen"], [bundle["unit"][i] for i in un]
    for k in kt.COMPS:                                                         # второй вызов predict в evaluate() — записи невиданных единиц
        y = np.array([bundle["codes"][u][k] for u in units])
        assert m[k]["n"] == len(un) and abs(m[k]["acc"] - float((outs[1][k].argmax(1).numpy() == y).mean())) < 1e-9
        assert 0 < log["floor_unseen"][k]["majority_acc"] < 1
    assert m["mean"]["acc"] > 0.9 and set(m["mean"]) == {"acc", "bal_acc", "mcc"}   # на независимых каналах компоненты невиданных жестов узнаются
    plain = opyt.run(dict(BASE, epochs=2), 0, 0, bundle=bundle)
    assert "comp_unseen" not in plain["metrics"] and "floor_unseen" not in plain


def test_breakdown_by_missing_frames(bundle):
    """К4: первичный показатель по группам записей с разной долей кадров без ведущей кисти. Группы задаёт ключ missing_bins;
    доля берётся из признака «измерено» записи. Сумма по группам даёт показатель на всех записях."""
    import copy
    b = copy.deepcopy(bundle)
    ev = opyt.select(b, 0)[1]
    col = opyt.groups(b["X"][0].shape[1], b["d"], b["two"], b["changes"])["ok"][0]
    for n, i in enumerate(ev):                                                 # треть записей без пропусков, треть с 10 %, треть с 50 % кадров
        k = (0, 2, 12)[n % 3]
        b["X"][i] = b["X"][i].copy()
        b["X"][i][:k, col] = 0
    log = opyt.run(dict(BASE, epochs=8, missing_bins=[0, 0.2]), 0, 0, bundle=b)
    by, m = log["metrics"]["by_missing"], log["metrics"]["comp"]
    assert list(by) == ["0", "1", "2"] and [by[g]["h"]["n"] for g in by] == [len(ev[0::3]), len(ev[1::3]), len(ev[2::3])]
    for k in kt.COMPS:
        assert abs(sum(by[g][k]["n"] * by[g][k]["acc"] for g in by) / len(ev) - m[k]["acc"]) < 1e-9
    assert "by_missing" not in opyt.run(dict(BASE, epochs=1), 0, 0, bundle=b)["metrics"]      # без ключа разбивки нет


def test_max_gap_reaches_feature_settings(monkeypatch):
    """К4: ключ конфига max_gap задаёт порог восстановления пропусков в подготовке признаков; 0 — без восстановления.
    Другой порог — другой хэш подготовки."""
    import adapter
    seen = []
    monkeypatch.setattr(adapter, "feature_cache", lambda settings, root=None: seen.append(settings) or (None, adapter.prep_hash(settings)))
    keys = [opyt.corpus_input(cfg, "v")[1] for cfg in ({}, dict(max_gap=0), dict(max_gap=8))]
    assert [s["max_gap"] for s in seen] == [8, 0, 8] and keys[0] == keys[2] != keys[1]


def test_sign_top1_by_training_count(bundle):
    """К5: top-1 жеста по группам классов с разным числом обучающих записей (1; 2; 3–4; 5 и больше, как в [30]) и по двум
    сводным группам: до четырёх записей и от пяти. Показатель считается по исполнителю, затем усредняется по исполнителям."""
    vocab, units = ["a", "b", "c", "d"], ["a", "a", "b", "c", "c", "d", "d", "d"]
    S = np.zeros((8, 4))
    for row, guess in enumerate([0, 1, 1, 2, 0, 3, 3, 0]):                     # верны записи 0, 2, 3, 5, 6
        S[row, guess] = 1
    m = opyt.sign_metrics(S, units, ["s"] * 8, vocab, counts=dict(a=1, b=2, c=4, d=9))
    by = m["by_count"]
    assert by == dict(n1=dict(top1=0.5, n=2), n2=dict(top1=1.0, n=1), n3_4=dict(top1=0.5, n=2), ge5=dict(top1=2 / 3, n=3), le4=dict(top1=0.6, n=5))
    two = opyt.sign_metrics(S, units, ["s"] * 4 + ["t"] * 4, vocab, counts=dict(a=1, b=2, c=4, d=9))["by_count"]
    assert two["le4"] == dict(top1=(3 / 4 + 0) / 2, n=5) and two["n1"] == dict(top1=0.5, n=2)          # среднее по исполнителям, у кого группа есть
    assert "by_count" not in opyt.sign_metrics(S, units, ["s"] * 8, vocab)
    groups = [[g for g, inside in opyt.COUNT_BINS.items() if inside(n)] for n in (1, 2, 3, 4, 5, 9)]                  # границы групп, как в [30]
    assert groups == [["n1", "le4"], ["n2", "le4"], ["n3_4", "le4"], ["n3_4", "le4"], ["ge5"], ["ge5"]]
    log = opyt.run(dict(BASE, arm="Ж0", heads="sign", sign_by="head", epochs=8), 0, 0, bundle=bundle)
    s = log["metrics"]["sign"]
    n, total = {k: v["n"] for k, v in s["by_count"].items()}, s["by_signer"]["s0"]["n"]     # записи, чей класс есть в обучении
    assert n.get("le4", 0) + n.get("ge5", 0) == total and sum(n[k] for k in ("n1", "n2", "n3_4") if k in n) == n.get("le4", 0)
    assert abs(sum(s["by_count"][k]["top1"] * n[k] for k in ("le4", "ge5") if k in n) / total - s["top1"]) < 1e-9   # один исполнитель


def test_code_hash_follows_calculation_code(tmp_path, monkeypatch):
    """Письмо 0018 консультанта_1: в журнал идёт code_hash — sha256 содержимого opyt.py, komponent_tajriba.py и adapter.py.
    Правка любого из трёх файлов его меняет, новый файл в prereg/ или правка другого файла — нет."""
    import shutil
    for f in opyt.CODE + ("tablitsy.py",):
        shutil.copy(opyt.HERE / f, tmp_path / f)
    real = opyt.code_hash()
    monkeypatch.setattr(opyt, "HERE", tmp_path)
    assert opyt.CODE == ("opyt.py", "komponent_tajriba.py", "adapter.py") and opyt.code_hash() == real and len(real) == 64
    (tmp_path / "prereg").mkdir()
    (tmp_path / "prereg" / "K9.md").write_text("черновик", encoding="utf-8")
    (tmp_path / "tablitsy.py").write_text("# правка\n", encoding="utf-8")
    assert opyt.code_hash() == real
    seen = {real}
    for f in opyt.CODE:
        with open(tmp_path / f, "a", encoding="utf-8") as h:
            h.write("# правка\n")
        seen.add(opyt.code_hash())
    assert len(seen) == 4                                                      # каждая правка дала новый хэш


def test_zero_shot_levels_ordinary_mode_and_neighbors(bundle):
    """К6: рядом с показателями для жестов без примеров идут уровни сравнения — случайный выбор из словаря и ответ, одинаковый
    для всех записей (единица с самым вероятным по обучающей части кодом); те же показатели в обычном режиме, на записях
    невиданных жестов от исполнителей из обучения; top-1 по числу соседей единицы (0; 1–2; 3 и больше)."""
    import copy
    b = copy.deepcopy(bundle)
    tr, _, un, unseen = opyt.select(b, 0, 0)
    assert opyt.ordinary_records(b, 0, 0) == [] and len(un) > 10               # в синтетике невиданные единицы показывает только тестовый исполнитель
    moved = sorted(un[::2] + un[1::4])
    for i in moved:                                                            # часть их записей отдаём исполнителям из обучения: s1 и внутреннему s2
        b["signer"][i] = "s1" if i in un[::2] else "s2"
    (tr, _, un, unseen), ordinary = opyt.select(b, 0, 0), opyt.ordinary_records(b, 0, 0)
    assert ordinary == moved and not set(ordinary) & set(tr) and not set(ordinary) & set(un)
    log = opyt.run(dict(BASE, encoder="channel", route={k: [k] for k in kt.COMPS}), 0, 0, split=0, bundle=b)
    z, zo, codes = log["metrics"]["zero_shot"], log["metrics"]["zero_shot_ordinary"], b["codes"]
    assert z["n"] == len(un) and zo["n"] == len(ordinary) and zo["group"]["unseen"]["top1"] > 0.9
    assert z["group"]["unseen"]["random_top1"] == 1 / len(unseen) and z["strict"]["all"]["random_top1"] == 1 / len(codes)
    freq = {k: np.bincount([codes[b["unit"][i]][k] for i in tr], minlength=b["sizes"][k]) / len(tr) for k in kt.COMPS}
    score = lambda u: sum(np.log(max(freq[k][codes[u][k]], 1e-12)) for k in kt.COMPS)
    best = max(unseen, key=score)                                              # единица с самым вероятным кодом: один ответ на все записи
    assert abs(z["strict"]["unseen"]["prior_top1"] - np.mean([b["unit"][i] == best for i in un])) < 1e-9
    assert z["group"]["unseen"]["top1"] > 5 * z["group"]["unseen"]["prior_top1"]   # правило (2.5) на каналах много выше обоих уровней
    near = {u: len(kt.neighbors(codes, u)) for u in unseen}
    assert [[g for g, inside in opyt.NEIGHBOR_BINS.items() if inside(n)] for n in (0, 1, 2, 3, 9)] == [["n0"], ["n1_2"], ["n1_2"], ["n3plus"], ["n3plus"]]
    count = [near[b["unit"][i]] for i in un]
    want = dict(n0=sum(n == 0 for n in count), n1_2=sum(1 <= n <= 2 for n in count), n3plus=sum(n >= 3 for n in count))   # границы заданы здесь, не взяты из кода
    assert {g: v["n"] for g, v in z["by_neighbors"].items()} == {g: n for g, n in want.items() if n} and sum(want.values()) == len(un)
    assert all(0 <= v["top1"] <= 1 for v in z["by_neighbors"].values())
    sel = opyt.run(dict(BASE, epochs=2, primary="zero_shot.group.all.mrr_unseen"), 0, 0, split=0, select_mode=True, bundle=b)
    assert "metrics" not in sel and len(sel["curve"]) == 2                     # внутренняя проверка: обычный режим не считается


def test_final_model_on_all_signers(tmp_path, capsys):
    """Письмо 0017 консультанта_1: итоговая модель варианта обучается на всех исполнителях после своей серии. Число эпох —
    медиана лучших эпох по основным прогонам варианта, набор сетки — выбранный в большинстве фолдов (при равенстве меньший
    слой, затем меньший шаг), зерно 0. Показателей у неё нет, в таблицы она не идёт, файл весов пишется рядом с журналом."""
    import raspoznat
    import tablitsy
    conf = dict(BASE, arm="В1", epochs=6, sign_by="rule")
    cfg, out, plan = tmp_path / "v.json", tmp_path / "runs", [f"В1_f0_s{s}" for s in range(3)]   # plan — основные прогоны варианта по плану серии
    cfg.write_text(json.dumps(conf), encoding="utf-8")
    final = lambda names: opyt.final_run(dict(conf), out, names)
    with pytest.raises(SystemExit, match="после серии"):                        # основных прогонов варианта ещё нет
        final(plan)
    for seed in range(3):
        args = ["--config", str(cfg), "--fold", "0", "--seed", str(seed), "--out", str(out)]
        opyt.main(args + ["--select"]), opyt.main(args)
    runs = out / "K-test"
    used = sorted(json.loads((runs / f"В1_f0_s{s}.json").read_text(encoding="utf-8"))["config"]["epochs"] for s in range(3))
    with pytest.raises(SystemExit, match="из 4 основных прогонов варианта В1 .* нет 1"):   # письмо 0020: прогонов меньше, чем в плане серии
        final(plan + ["В1_f1_s0"])
    assert not (runs / "В1_final.json").exists() and not (runs / "В1_final.pt").exists()
    final(plan)
    log = json.loads((runs / "В1_final.json").read_text(encoding="utf-8"))
    b = opyt.synthetic_bundle()
    assert log["mode"] == "final" and "metrics" not in log and (log["fold"], log["seed"], log["n_test"]) == (None, 0, 0)
    assert log["n_train"] == len(b["X"]) and log["n_units_train"] == len(b["codes"])          # все записи и все размеченные единицы
    assert log["config"]["epochs"] == used[1] and "3" in log["config"]["epochs_from"]         # медиана трёх прогонов
    assert log["weights"]["file"] == "В1_final.pt" and (runs / "В1_final.pt").exists()
    model, m = raspoznat.load(runs / "В1_final.pt")
    assert len(m["vocab"]) == len(b["codes"]) and len(raspoznat.recognize(model, m, b["X"][0])["signs"]) == 5
    assert len(tablitsy.load("K-test", out)) == 3                                 # в таблицы идут только три основных прогона
    with pytest.raises(SystemExit, match="журнал уже есть"):
        final(plan)
    fake = lambda name, d, lr, ep, arm="А": (tmp_path / "f" / "K" / name).write_text(json.dumps(dict(arm=arm, metrics={}, config=dict(d_base=d, lr=lr, epochs=ep))), encoding="utf-8")
    (tmp_path / "f" / "K").mkdir(parents=True)
    for i, (d, lr, ep) in enumerate([(64, 3e-3, 10), (64, 3e-3, 40), (32, 3e-3, 20), (32, 3e-3, 30), (32, 1e-3, 50), (32, 1e-3, 60)]):
        fake(f"А_f{i}_s0.json", d, lr, ep)
    fake("А_f-другой_f0_s0.json", 128, 1e-3, 999, arm="А_f-другой")             # журнал варианта с похожим именем — не прогон этого варианта
    six = [f"А_f{i}_s0" for i in range(6)]
    assert opyt.final_settings(dict(arm="А"), tmp_path / "f" / "K", six) == (30, 32, 1e-3)     # три набора по два голоса: меньший слой, затем меньший шаг; медиана — нижняя из двух средних
    for i in range(6, 10):
        fake(f"А_f{i}_s0.json", 128, 1e-3, 999)
    with pytest.raises(SystemExit, match="вне названного плана: 5"):            # письмо 0022: журналы десяти фолдов, план на пять
        opyt.final_settings(dict(arm="А"), tmp_path / "f" / "K", six[:5])


def test_letters_of_two_alphabets(bundle):
    """К7, часть А (письмо 0020 консультанта_1). Одинаковые буквы — буквы с одним кодом экспертов. При раздельных классах (Б0)
    считаются доля ошибок «та же буква другого алфавита» среди ошибок на буквах и top-1, где путаница одинаковых букв
    засчитана как верный ответ. При объединении (Б1) одинаковые буквы — один класс, и top-1 по объединённым классам идёт
    на тех же записях. Слово с тем же кодом буквой не становится; цифры и слова не объединяются."""
    import copy
    code = lambda h: dict(h=h, l=0)
    codes = dict(a=code(0), б=code(0), в=code(0), c=code(1), d=code(2), д=code(2), e=code(3), f=code(3), w=code(0), я=code(4), z=code(5))
    lat, kir = "lotin harfi", "kirill harfi"
    letters = dict(a=lat, c=lat, d=lat, e=lat, f=lat, z=lat, б=kir, в=kir, д=kir, я=kir)       # w — слово с тем же кодом, что у a, б, в
    groups = opyt.letter_groups(letters, codes)
    assert groups == [["a", "б", "в"], ["d", "д"], ["e", "f"]]                 # буква без пары группой не считается, слово в группу не входит
    assert opyt.group_kinds(groups, letters) == dict(cross=1, within=1, mixed=1)   # d–д между алфавитами, e–f внутри одного, a–б–в смешанная
    vocab = ["a", "б", "c", "d", "e", "f", "w", "я"]                           # у букв в, д и z обучающих записей нет
    pairs = [("a", "a"), ("a", "б"), ("б", "a"), ("a", "w"), ("c", "d"), ("e", "f"), ("в", "б"), ("д", "d"), ("я", "я"), ("w", "a"), ("d", "d"), ("z", "a")]   # (верная единица, ответ)
    S = np.zeros((len(pairs), len(vocab)))
    for row, (_, guess) in enumerate(pairs):
        S[row, vocab.index(guess)] = 1
    m = opyt.letter_metrics(S, [u for u, _ in pairs], vocab, letters, codes)
    # по протоколу [30] (класс записи есть в обучении) записей букв 8: a, a, б, a, c, e, я, d; ошибок 5, из них «та же буква другого алфавита» две: a→б и б→a
    assert (m["n"], m["errors"], m["cross_errors"], m["cross_share"], m["top1"]) == (8, 5, 2, 0.4, 3 / 8)
    # с зачётом одинаковых букв считаются и записи в и д: у их групп обучающие записи есть; неверны только a→w и c→d; z без пары не считается
    assert (m["n_merged"], m["top1_merged"]) == (10, 0.8)
    cls = {u: g[0] for g in groups for u in g}                                 # объединение: класс группы — её первая единица
    vocab1 = list(dict.fromkeys(cls.get(u, u) for u in vocab))
    S1 = np.zeros((len(pairs), len(vocab1)))
    for row, (_, guess) in enumerate(pairs):
        S1[row, vocab1.index(cls.get(guess, guess))] = 1
    m1 = opyt.letter_metrics(S1, [cls.get(u, u) for u, _ in pairs], vocab1, letters, codes)
    assert (m1["n"], m1["n_merged"], m1["errors"], m1["cross_errors"]) == (10, 10, 2, 0) and m1["top1"] == m1["top1_merged"] == 0.8
    assert opyt.letter_metrics(S, ["w"] * len(pairs), vocab, letters, codes) is None            # записей букв нет — показателей нет
    b = copy.deepcopy(bundle)
    u1, u2, u3 = list(dict.fromkeys(b["unit"][i] for i in opyt.select(b, 0)[0]))[:3]           # три обучающие единицы синтетики
    b["codes"][u2] = dict(b["codes"][u1])                                      # u1 и u2 — одинаковые буквы разных алфавитов
    b["letters"] = {u1: lat, u2: kir, u3: lat}
    cfg = dict(BASE, arm="Ж0", heads="sign", sign_by="head", epochs=8)
    sep, mer = opyt.run(cfg, 0, 0, bundle=b), opyt.run(dict(cfg, arm="Б1", merge_letters=True), 0, 0, bundle=b)
    assert sep["letter_groups"] == mer["letter_groups"] == dict(cross=1, within=0, mixed=0)
    assert mer["n_units_train"] == sep["n_units_train"] - 1                    # два класса стали одним
    ls, lm = sep["metrics"]["letters"], mer["metrics"]["letters"]
    n = sum(b["unit"][i] in b["letters"] for i in opyt.select(b, 0)[1])
    assert ls["n"] == ls["n_merged"] == lm["n"] == lm["n_merged"] == n > 0     # записи букв тестового исполнителя: одни и те же у обоих вариантов
    assert ls["top1_merged"] >= ls["top1"] and lm["top1"] == lm["top1_merged"] and lm["cross_errors"] == 0
    plain = opyt.run(cfg, 0, 0, bundle=bundle)                                 # в наборе нет букв — нет и показателей
    assert "letters" not in plain["metrics"] and "letter_groups" not in plain


def test_dictionary_search(bundle, tmp_path):
    """К7, часть Б (письмо 0020 консультанта_1). Галерея — по одной записи на единицу; запросы — записи единиц галереи у
    тестового исполнителя. Единицы галереи ранжируются по правилу (2.5) с их кодами или по косинусной близости векторов
    кодировщика; считаются recall@1, recall@10, MRR и место верной единицы. Равные оценки (их даёт правило единицам с одним
    кодом) считаются так, как если бы порядок среди равных был случайным."""
    import copy
    import raspoznat
    S = np.zeros((4, 12))
    S[0] = np.arange(12, 0, -1)                                                # верная единица первая, равных нет
    S[1, :3] = 5                                                               # верная делит первое место с двумя другими
    S[2, :9], S[2, 9:11] = 9, 5                                                # девять единиц выше, верная делит десятое и одиннадцатое места
    S[3] = np.arange(12)                                                       # верная последняя из двенадцати
    m = opyt.search_metrics(S, [0, 1, 9, 0])
    rr = [1, (1 + 1 / 2 + 1 / 3) / 3, (1 / 10 + 1 / 11) / 2, 1 / 12]
    assert m["n"] == 4 and abs(m["recall1"] - (1 + 1 / 3) / 4) < 1e-12 and abs(m["recall10"] - (1 + 1 + 1 / 2) / 4) < 1e-12
    assert abs(m["mrr"] - np.mean(rr)) < 1e-12 and m["rank_median"] == np.median([1, 2, 10.5, 12])
    rec = lambda rid, unit, source: dict(rec_id=rid, unit_id=unit, source=source)
    recs = [rec("D/2", "a", "словарь"), rec("U/1", "a", "уроки"), rec("D/3", "b", "словарь"), rec("D/1", "a", "словарь"), rec("D/0", "c", "словарь"), rec("P/1", "d", "пилот")]
    assert opyt.gallery_records(recs, skip={4}) == dict(a=3, b=2)              # у a две записи видеословаря: первая по идентификатору; запись с неверной меткой и другие источники не идут
    b = copy.deepcopy(bundle)
    tr, ev, _, _ = opyt.select(b, 0)
    seen = list(dict.fromkeys(b["unit"][i] for i in tr))[:30]
    b["gallery"] = {u: next(i for i in tr if b["unit"][i] == u) for u in seen}     # запись галереи — обучающая запись единицы
    queries = [i for i in ev if b["unit"][i] in b["gallery"]]
    rule = opyt.run(dict(BASE, encoder="channel", route={k: [k] for k in kt.COMPS}, search="rule"), 0, 0, bundle=b)["metrics"]["search"]
    assert (rule["by"], rule["gallery"], rule["n"]) == ("rule", 30, len(queries)) and rule["recall10"] >= rule["recall1"] > 0.9
    cfg0, w = dict(BASE, arm="Ж0", heads="sign", sign_by="head", search="cosine"), tmp_path / "w.pt"
    log0 = opyt.run(cfg0, 0, 0, bundle=b, weights=w)
    cos = log0["metrics"]["search"]
    assert (cos["by"], cos["gallery"], cos["n"]) == ("cosine", 30, len(queries)) and cos["recall10"] >= cos["recall1"] > 5 / 30
    model, meta = raspoznat.load(w)                                            # те же числа прямым счётом по сохранённой модели
    units = list(b["gallery"])
    vec = lambda idx: torch.nn.functional.normalize(model.encode(*opyt.tensors(b, idx, meta["cap"], meta["mu"], meta["sd"])[:2])["all"], dim=1)
    with torch.no_grad():
        sim = (vec(queries) @ vec([b["gallery"][u] for u in units]).T).numpy()
    want = opyt.search_metrics(sim, [units.index(b["unit"][i]) for i in queries])
    assert all(abs(cos[k] - want[k]) < 1e-6 for k in want)
    b["gallery"][seen[0]] = next(i for i in ev if b["unit"][i] == seen[0])     # запись галереи у тестового исполнителя запросом не бывает
    assert opyt.run(cfg0, 0, 0, bundle=b)["metrics"]["search"]["n"] == len(queries) - 1
    with pytest.raises(ValueError, match="search"):                            # правилу нужны головы компонентов
        opyt.run(dict(cfg0, search="rule"), 0, 0, bundle=b)
    with pytest.raises(ValueError, match="галере"):                            # поиск задан, а галереи в наборе нет
        opyt.run(cfg0, 0, 0, bundle=bundle)
    plain = opyt.run(dict(cfg0, search=None), 0, 0, bundle=b)["metrics"]       # поиск на обучение и на показатели жеста не влияет
    assert "search" not in plain and plain["sign"] == log0["metrics"]["sign"]


def test_equal_scores_count_as_random_order():
    """Письмо 0022 консультанта_1: равные оценки (правило (2.5) даёт их единицам с одним кодом) top-k и MRR считают так, как
    если бы порядок среди равных был случайным, — берётся ожидание. Без равных оценок счёт прежний."""
    S = np.zeros((4, 12))
    S[0] = np.arange(12, 0, -1)                                                # верный ответ первый, равных нет
    S[1, :3] = 5                                                               # верный делит первое место с двумя другими
    S[2, :9], S[2, 9:11] = 9, 5                                                # девять выше, верный делит десятое и одиннадцатое места
    S[3] = np.arange(12)                                                       # верный последний из двенадцати
    y = [0, 1, 9, 0]
    rr = [1, (1 + 1 / 2 + 1 / 3) / 3, (1 / 10 + 1 / 11) / 2, 1 / 12]
    assert abs(kt.topk(S, y, 1) - (1 + 1 / 3) / 4) < 1e-12 and abs(kt.topk(S, y, 2) - (1 + 2 / 3) / 4) < 1e-12
    assert abs(kt.topk(S, y, 10) - (1 + 1 + 1 / 2) / 4) < 1e-12 and abs(kt.mrr(S, y) - np.mean(rr)) < 1e-12
    above, tied = kt.ties(S, y)
    assert above.tolist() == [0, 0, 9, 11] and tied.tolist() == [1, 3, 2, 1]
    rng = np.random.default_rng(0)
    R, t = rng.normal(size=(50, 7)), rng.integers(0, 7, 50).tolist()           # без равных оценок: прежний счёт по сортировке
    assert kt.topk(R, t, 3) == np.mean([t[i] in np.argsort(-R[i])[:3] for i in range(50)])
    assert abs(kt.mrr(R, t) - np.mean([1 / (1 + np.sum(R[i] > R[i, t[i]])) for i in range(50)])) < 1e-12
    assert kt.topk(S.astype(np.float32), y, 1) == kt.topk(S, y, 1)             # вход одинарной точности считается так же


def test_inner_validation_adds_signers_until_unseen_records(bundle):
    """Письмо 0022 консультанта_1: во внутренней проверке по показателю жестов без примеров, если у внутренних исполнителей пары
    «фолд, разбиение» нет ни одной записи невиданных единиц, добавляется следующий исполнитель, пока такая запись не
    появится; сколько добавлено, пишется в журнал. Прогон останавливается, только если таких записей нет ни у одного
    исполнителя обучающей части. Порядок: исполнители фолдов по кругу после тестового, затем остальные исполнители с кодом."""
    import copy
    mini = dict(folds={0: dict(test=["A"], inner=["B"]), 1: dict(test=["B"], inner=["C"]), 2: dict(test=["C"], inner=["D"]), 3: dict(test=["D"], inner=["A"])},
                unit=["x", "y", "y", "y", "y", "x"], signer=["A", "B", "C", "D", "A", "Z"], codes=dict(x={}, y={}), unseen={0: ["x"]})
    assert opyt.pair_inner(mini, 0, 0) == ["B", "C", "D", "Z"]                 # запись невиданной единицы x в обучающей части есть только у Z: сначала исполнители фолдов, затем исполнитель вне фолдов
    assert opyt.pair_inner(mini, 1, 0) == ["C", "D", "A"]                      # по кругу после тестового B: у C нет, у D нет, у A есть
    assert opyt.pair_inner(dict(mini, signer=["A", "B", "C", "D", "A", "B"]), 0, 0) == ["B"]            # у своего внутреннего есть: никто не добавляется
    assert opyt.pair_inner(dict(mini, signer=["A", "B", "C", "D", "A", None]), 0, 0) == ["B", "C", "D"]   # нет ни у кого: перебраны все исполнители обучающей части
    assert opyt.pair_inner(dict(mini, skip={0}), 1, 0) == ["C", "D", "A", "Z"]   # запись x у A — с неверной меткой и в счёт не идёт: после A добавлен Z
    b = copy.deepcopy(bundle)
    unseen = set(b["unseen"][0])
    for i, w in enumerate(b["signer"]):
        if w == "s1" and i % 2:
            b["signer"][i] = "s3"                                              # четвёртый исполнитель: половина записей s1
    cfg = dict(BASE, epochs=2, primary="zero_shot.group.all.mrr_unseen")
    with pytest.raises(ValueError, match="ни у одного исполнителя обучающей части"):            # в синтетике невиданные единицы показывает только тестовый s0
        opyt.run(cfg, 0, 0, split=0, select_mode=True, bundle=b)
    for i in [i for i, (u, w) in enumerate(zip(b["unit"], b["signer"])) if u in unseen and w == "s0"][::2]:
        b["signer"][i] = "s1"                                                  # теперь такие записи есть у s1, а у внутреннего s2 их нет
    sel = opyt.run(cfg, 0, 0, split=0, select_mode=True, bundle=b)
    assert sel["inner"] == ["s2", "s1"] and sel["inner_added"] == 1 and len(sel["curve"]) == 2
    assert sel["n_train"] == sum(w == "s3" and u not in unseen for u, w in zip(b["unit"], b["signer"]))   # обучение — без тестового и без обоих внутренних
    main = opyt.run(cfg, 0, 0, split=0, bundle=b)
    assert main["inner"] == ["s2", "s1"] and main["inner_added"] == 1          # основной прогон пары пишет тех же внутренних исполнителей
    plain = opyt.run(dict(BASE, epochs=1), 0, 0, split=0, select_mode=True, bundle=b)
    assert plain["inner"] == ["s2"] and plain["inner_added"] == 0              # показателю компонентов записи невиданных единиц не нужны


def test_several_evaluated_signers_get_their_own_metrics(bundle):
    """Серия К8 (письмо 0034): в основном прогоне с несколькими оцениваемыми исполнителями показатели компонентов и жестов без
    примеров даются ещё и по каждому исполнителю. У прогона с одним оцениваемым исполнителем журнал прежний."""
    test = [i for i, s in enumerate(bundle["signer"]) if s == "s0"]
    name = {i: ("s0a", "s0b")[n % 3 > 0] for n, i in enumerate(test)}                # у второго исполнителя записей вдвое больше
    two = dict(bundle, signer=[name.get(i, s) for i, s in enumerate(bundle["signer"])], folds={0: dict(test=["s0a", "s0b"], inner=["s2"])})
    cfg = dict(BASE, epochs=8)
    one, both = opyt.run(cfg, 0, 0, 0, bundle=bundle)["metrics"], opyt.run(cfg, 0, 0, 0, bundle=two)["metrics"]
    by = both.pop("by_signer")
    assert "by_signer" not in one and both == one and set(by) == {"s0a", "s0b"}   # обучение то же, оцениваемые записи те же
    for k in bundle["sizes"]:                                                  # общая точность — среднее по исполнителям с весом числа записей
        n = [by[s]["comp"][k]["n"] for s in by]
        assert sum(n) == one["comp"][k]["n"] and min(n) > 0
        assert abs(sum(by[s]["comp"][k]["acc"] * by[s]["comp"][k]["n"] for s in by) / sum(n) - one["comp"][k]["acc"]) < 1e-9
    n = [by[s]["zero_shot"]["n"] for s in by]
    unseen = opyt.select(two, 0, 0)[2]
    assert n == [sum(two["signer"][i] == s for i in unseen) for s in by] and n[0] != n[1] and min(n) > 0   # у каждого исполнителя свои записи невиданных жестов
    for mode in ("strict", "group"):
        mean = sum(by[s]["zero_shot"][mode]["all"]["top1_unseen"] * by[s]["zero_shot"]["n"] for s in by) / sum(n)
        assert abs(mean - one["zero_shot"][mode]["all"]["top1_unseen"]) < 1e-9
    assert by["s0a"] != by["s0b"]


def test_batch_rule_and_length_cap_belong_to_the_data_set(tmp_path, bundle):
    """Серия К8 (письмо 0034): правило «пакет 64» относится к корпусу, у другого набора пакет свой; число эпох из внутренней
    проверки нужно любому набору, кроме синтетики; набор может сам задать предел длины записи."""
    log = opyt.run(dict(BASE, data="asl_citizen", epochs=2, batch=7), 0, 0, select_mode=True, bundle=bundle)
    assert log["mode"] == "select" and log["config"]["batch"] == 7
    with pytest.raises(ValueError, match="_select"):
        opyt.run(dict(BASE, data="asl_citizen", batch=7), 0, 0, bundle=bundle)
    cap = lambda b, name: json.loads(torch.load(opyt.run(dict(BASE, epochs=1), 0, 0, bundle=b, weights=tmp_path / name) and tmp_path / name)["meta"])["cap"]
    assert cap(bundle, "a.pt") == opyt.length_cap([len(x) for x in bundle["X"]]) and cap(dict(bundle, cap=3), "b.pt") == 3


def test_run_command_takes_a_ready_data_set(tmp_path, bundle):
    """Серия К8 (письмо 0034): команда одного прогона получает набор от вызывающего кода и работает с ним по своим правилам:
    имена журналов, число эпох из журнала внутренней проверки, отказ переписать журнал."""
    cfg, asked = tmp_path / "v.json", []
    cfg.write_text(json.dumps(dict(BASE, data="asl_citizen", epochs=4, batch=16)), encoding="utf-8")
    give = lambda c, select: asked.append((c["arm"], select)) or bundle
    args = lambda *more: ["--config", str(cfg), "--fold", "0", "--seed", "0", "--out", str(tmp_path / "runs"), *more]
    opyt.main(args("--select"), bundle=give)
    opyt.main(args(), bundle=give)
    read = lambda name: json.loads((tmp_path / "runs" / "K-test" / name).read_text(encoding="utf-8"))
    assert asked == [("В1", True), ("В1", False)] and read("В1_f0_s0.json")["config"]["epochs_from"] == "В1_f0_s0_select.json"
    assert read("В1_f0_s0.json")["config"]["epochs"] == read("В1_f0_s0_select.json")["best_epoch"] and read("В1_f0_s0.json")["config"]["batch"] == 16
    with pytest.raises(SystemExit, match="журнал уже есть"):
        opyt.main(args(), bundle=give)
