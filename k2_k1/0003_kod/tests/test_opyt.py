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


def test_batch_equals_single():
    torch.manual_seed(0)
    seqs = [torch.randn(t, 78).numpy() for t in (5, 9, 14)]
    X, L = opyt.pad_batch(seqs)
    assert X.shape == (3, 14, 78) and L.tolist() == [5, 9, 14] and (X[0, 5:] == 0).all()
    for route in (None, kt.CHANNELS):
        model = kt.MultiHead(78, dict(h=5, l=4, o=4, m=3), route=route)
        with torch.no_grad():
            both = model(X, L)
            for i, s in enumerate(seqs):
                one = model(torch.as_tensor(s)[None])
                assert all(torch.allclose(both[k][i], one[k][0], atol=1e-5) for k in both)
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
    m = opyt.run(dict(BASE, encoder=enc), fold=0, seed=0, split=0, bundle=bundle)["metrics"]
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
    sel = opyt.run(dict(BASE, arm="Ж3", heads="both", sign_by="fusion", primary="sign_top1", epochs=10), 0, 0, select_mode=True, bundle=bundle)
    assert sel["best_lambda"] in opyt.LAMBDAS and 1 <= sel["best_epoch"] <= 10
    fus = opyt.run(dict(BASE, arm="Ж3", heads="both", sign_by="fusion", **{"lambda": 0}), 0, 0, bundle=bundle)
    assert fus["metrics"]["sign"]["top1"] == both["metrics"]["sign"]["top1"]   # λ = 0 — это голова жеста без добавки


def test_rare_values_are_left_out():
    """П. 5.4: значение, которого в обучении фолда меньше пяти записей, не участвует в потерях и в оценке своей головы."""
    rng = np.random.default_rng(0)
    codes = {f"u{i}": dict(h=i % 2) for i in range(6)}
    codes["u6"] = dict(h=2)                                                    # значение 2 есть только у одной единицы
    unit = [u for u in codes for _ in range(3)] * 2                            # по три записи единицы у s1 и у s0
    signer = ["s1"] * 21 + ["s0"] * 21
    X = [(rng.normal(size=(6, 78)) + codes[u]["h"]).astype(np.float32) for u in unit]
    bundle = dict(X=X, unit=unit, signer=signer, codes=codes, sizes=dict(h=3), d=3, two=False,
                  folds={0: dict(test=["s0"], inner=[])}, version="t", base_version="t", prep_hash="t")
    log = opyt.run(dict(BASE, epochs=30), 0, 0, bundle=bundle)
    assert log["rare"]["h"] == dict(values=1, train=3) and log["metrics"]["comp"]["h"]["n"] == 18    # 21 запись минус 3 редкие
    assert log["metrics"]["comp"]["h"]["acc"] == 1.0 and np.isfinite(log["floor"]["h"]["majority_acc"])
    keep = opyt.run(dict(BASE, epochs=30, min_count=1), 0, 0, bundle=bundle)
    assert keep["rare"]["h"] == dict(values=0, train=0) and keep["metrics"]["comp"]["h"]["n"] == 21


def test_log_file(tmp_path):
    cfg = tmp_path / "v1.json"
    cfg.write_text(json.dumps(dict(BASE, epochs=2)), encoding="utf-8")
    args = ["--config", str(cfg), "--fold", "0", "--seed", "0", "--split", "0", "--out", str(tmp_path / "runs")]
    opyt.main(args)
    log = json.loads((tmp_path / "runs" / "K-test" / "В1_f0_s0_r0.json").read_text(encoding="utf-8"))
    need = {"series", "arm", "fold", "seed", "split", "commit", "corpus_version", "base_version", "prep_hash", "config",
            "n_train", "n_test", "n_units_train", "n_units_test", "metrics", "floor", "time_s", "env"}
    assert need <= set(log) and {"d", "lr", "epochs", "n_params"} <= set(log["config"]) and {"python", "torch", "numpy"} <= set(log["env"])
    with pytest.raises(SystemExit):                                            # журнал не переписывается
        opyt.main(args)
