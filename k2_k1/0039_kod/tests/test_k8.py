"""Серия К8: чтение файлов разбиения открытого набора, список видео для извлечения, метки в виде для опытов и числа отчёта
о готовности (k8.py; письма 0016, 0024 и 0026 консультанта_1). Набор здесь искусственный: настоящего архива на ПК ещё нет."""
import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest

import asl_lex
import k8
import komponent_tajriba as kt

BASE = {"EntryID": "x", "NumberOfMorphemes.2.0": "1", "SignType.2.0": "OneHanded", "Handshape.2.0": "5", "NonDominantHandshape.2.0": "NA", "MajorLocation.2.0": "Head",
        "MinorLocation.2.0": "Chin", "Movement.2.0": "Straight", "FlexionChange.2.0": "0", "SpreadChange.2.0": "NA", "UlnarRotation.2.0": "0", "RepeatedMovement.2.0": "1"}
TABLE = [dict(BASE, Code="A_01"), dict(BASE, Code="B_01", **{"Handshape.2.0": "1", "UlnarRotation.2.0": "1"}), dict(BASE, Code="C_01", **{"Handshape.2.0": "1"}),
         dict(BASE, Code="D_01", **{"NumberOfMorphemes.2.0": "2"}), dict(BASE, Code="E_01", **{"SignType.2.0": "SymmetricalOrAlternating", "NonDominantHandshape.2.0": "5"})]
SPLITS = dict(train=[("P1", "a1.mp4", "APPLE", "A_01"), ("P1", "b1.mp4", "BOOK", "B_01"), ("P2", " a2.mp4 ", "APPLE", "A_01"), ("P2", "d1.mp4", "DOOR", "D_01"),
                     ("P2", "x1.mp4", "XYLO", ""), ("P1", "y1.mp4", "YARN", "Y_99"), ("P1", "z1.mp4", "ZEBRA", "")],
              val=[("P3", "a3.mp4", "APPLE", "A_01"), ("P3", "c3.mp4", "CAT", "C_01")],
              test=[("P4", "a4.mp4", "APPLE", "A_01"), ("P5", "e5.mp4", "EGG", "E_01"), ("P5", "b5.mp4", "BOOK", "B_01")])


def write_set(root, splits=SPLITS, columns=k8.COLUMNS, table=TABLE):
    (root / "splits").mkdir(parents=True, exist_ok=True)
    for part, rows in splits.items():
        with open(root / "splits" / f"{part}.csv", "w", encoding="utf-8", newline="") as f:
            csv.writer(f).writerows([columns, *rows])
    with open(root / "signdata.csv", "w", encoding="latin-1", newline="") as f:
        w = csv.DictWriter(f, ["Code", *BASE])
        w.writeheader()
        w.writerows(table)
    return root


def test_split_files_give_records_in_the_order_of_parts_and_rows(tmp_path, capsys):
    root = write_set(tmp_path)
    recs = k8.records(root)
    assert [r["video"] for r in recs] == ["a1.mp4", "b1.mp4", "a2.mp4", "d1.mp4", "x1.mp4", "y1.mp4", "z1.mp4", "a3.mp4", "c3.mp4", "a4.mp4", "e5.mp4", "b5.mp4"]
    assert recs[2] == dict(part="train", signer="P2", video="a2.mp4", gloss="APPLE", code="A_01") and recs[-1]["part"] == "test"
    assert [r["video"] for r in k8.records(root, ["val"])] == ["a3.mp4", "c3.mp4"]
    k8.main(["spisok", str(root), "val", "train"])                             # порядок частей — как назван
    assert capsys.readouterr().out.split() == ["a3.mp4", "c3.mp4", "a1.mp4", "b1.mp4", "a2.mp4", "d1.mp4", "x1.mp4", "y1.mp4", "z1.mp4"]
    k8.main(["spisok", str(root)])
    assert capsys.readouterr().out.split()[-3:] == ["a4.mp4", "e5.mp4", "b5.mp4"]   # без частей: обучающая, проверочная, тестовая


def test_split_file_with_other_columns_is_refused(tmp_path):
    root = write_set(tmp_path, columns=("user", "file", "gloss", "code"))
    with pytest.raises(SystemExit, match="ASL-LEX Code"):
        k8.records(root)
    (root / "splits" / "train.csv").write_text(chr(0xFEFF) + ",".join(k8.COLUMNS) + "\nP1,a1.mp4,APPLE,A_01\n", encoding="utf-8")
    assert k8.records(root, ["train"])[0]["signer"] == "P1"                    # метка порядка байтов в начале файла не мешает


def test_labels_for_training_are_numbers_in_the_alphabet_of_values():
    codes, sizes, values = k8.kod(TABLE)
    assert list(codes) == ["A_01", "B_01", "C_01", "E_01"] and list(sizes) == list(asl_lex.FIELDS)   # D_01: две морфемы, кода нет
    assert sizes == dict(tau=2, h=2, h2=2, l=1, m=1, mu=2, rho=1) and values["h"] == ["1", "5"] and values["mu"] == ["0/0/0", "0/0/1"]
    assert codes["A_01"] == dict(tau=0, h=1, h2=1, l=0, m=0, mu=0, rho=0) and codes["B_01"]["mu"] == 1 and codes["E_01"] == dict(tau=1, h=1, h2=0, l=0, m=0, mu=0, rho=0)
    assert all(0 <= v < sizes[k] for c in codes.values() for k, v in c.items())
    assert {s: tuple(values[k][i] for k, i in c.items()) for s, c in codes.items()} == {s: tuple(c.values()) for s, c in asl_lex.codes(TABLE).items()}


def test_readiness_numbers_use_split_files_and_only_training_labels(tmp_path, capsys):
    root = write_set(tmp_path)
    d = k8.chisla(root, root / "signdata.csv")
    assert d["parts"] == dict(train=dict(videos=7, signs=6, codes=4, signers=2), val=dict(videos=2, signs=2, codes=2, signers=1), test=dict(videos=3, signs=3, codes=3, signers=2))
    assert d["train"]["signs"] == {"с кодом": 2, "число морфем больше 1": 1, "нет строки ASL-LEX": 3}   # XYLO и ZEBRA без Code, у YARN Code не из таблицы
    assert d["train"]["videos"] == {"с кодом": 3, "число морфем больше 1": 1, "нет строки ASL-LEX": 3}
    L = d["train"]["labels"]
    assert (L["signs"], L["codes"], L["single"], L["largest"]) == (2, 2, 2, 1) and L["values"]["h"] == {"5": 1, "1": 1}   # только APPLE и BOOK
    other = write_set(tmp_path / "drugoy", dict(SPLITS, test=[("P9", "z.mp4", "CAT", "C_01")] * 4, val=[("P8", "q.mp4", "EGG", "E_01")]))
    assert k8.chisla(other, other / "signdata.csv")["train"] == d["train"]     # метки считаются по обучающей части: другие части на них не влияют
    k8.main(["chisla", str(root), str(root / "signdata.csv")])
    out = capsys.readouterr().out
    assert "train: видео 7, жестов 6 (разных Code 4), исполнителей 2" in out and "test: видео 3, жестов 3 (разных Code 3), исполнителей 2" in out
    assert "обучающая часть, жесты: нет строки ASL-LEX — 3; с кодом — 2; число морфем больше 1 — 1" in out
    assert "жестов с кодом 2, разных кодов 2, жестов с единственным кодом 2 (100.0%), наибольшая группа 1" in out
    with pytest.raises(SystemExit):
        k8.main(["neizvestno"])


@pytest.mark.skipif(not asl_lex.TABLE.exists(), reason="нет таблицы ASL-LEX 2.0 в ../ext/asl_lex2")
def test_labels_from_the_table_have_seven_heads():
    codes, sizes, values = k8.kod()
    assert len(codes) == 2457 and sizes == dict(tau=6, h=57, h2=56, l=6, m=8, mu=8, rho=2)
    assert values["mu"] == ["0/0/0", "0/0/1", "0/1/0", "0/1/1", "1/0/0", "1/0/1", "1/1/0", "1/1/1"] and "NA" in values["h2"]


# ---------------------------------------------------------------- опыты К8 на искусственном наборе: точки пишет сама команда nabor
SIGNS = [dict(BASE, Code=f"S_{i:02d}", **{"SignType.2.0": ("OneHanded", "SymmetricalOrAlternating")[i % 2], "Handshape.2.0": ("5", "1", "b")[i % 3],
                                           "NonDominantHandshape.2.0": ("NA", "5")[i % 2], "MajorLocation.2.0": ("Head", "Neutral")[i // 2 % 2],
                                           "Movement.2.0": ("Straight", "Curved")[i // 3 % 2], "FlexionChange.2.0": "01"[i // 4 % 2],
                                           "UlnarRotation.2.0": "01"[i // 6 % 2], "RepeatedMovement.2.0": "01"[i % 2]}) for i in range(13)]
WHO = dict(train=("T1", "T2", "T3"), val=("V1", "V2"), test=("E1", "E2", "E3"))
ROUTE = dict(tau=["l", "o2", "l2", "m2", "ok"], h=["h", "ok"], h2=["h2", "ok"], l=["l", "ok"], m=["m", "ok"], mu=["m", "dh", "do", "o", "ok"], rho=["m", "ok"])


def fake_points(video, unmirror=False, max_frames=None):
    """Точки видео искусственного набора: у исполнителя T3 найдена только левая кисть, у остальных обе; длина 6–9 кадров."""
    rng = np.random.default_rng(sum(map(ord, video.name)))
    n = 6 + rng.integers(0, 4) + 6 * (video.name[0] in "VE")                  # в проверочной и тестовой частях видео длиннее
    x = rng.uniform(0.3, 0.7, (n, 553, 3)).astype(np.float32)
    if video.name.startswith("T3"):
        x[:, 54:75] = np.nan
    return dict(xyz=x, t_ms=40.0 * np.arange(n), fps=0.0 if video.name == "V1_05.mp4" else 25.0, width=640, height=480)   # у одного видео частоты кадров нет


@pytest.fixture(scope="module")
def nabor(tmp_path_factory):
    """Набор: 12 жестов с кодом у всех исполнителей; ещё жест без Code, жест с кодом только в тестовой части и видео без точек."""
    import tochki
    root = tmp_path_factory.mktemp("k8")
    rows = {p: [(s, f"{s}_{i:02d}.mp4", f"G{i}", f"S_{i:02d}") for s in who for i in range(12)] for p, who in WHO.items()}
    rows["train"] += [("T1", "T1_bez_koda.mp4", "NOCODE", ""), ("T2", "T2_bez_tochek.mp4", "G0", "S_00")]
    rows["test"] += [("E1", "E1_12.mp4", "G12", "S_12")]
    write_set(root, rows, table=SIGNS)
    names = [r[1] for p in rows.values() for r in p if r[1] != "T2_bez_tochek.mp4"]
    mp = pytest.MonkeyPatch()
    mp.setattr(tochki, "extract", fake_points)
    mp.setattr(tochki, "model_path", lambda: None)
    (root / "videos").mkdir()
    assert tochki.nabor(root / "videos", root / "tochki", names)["done"] == len(names)
    mp.undo()
    common = dict(data="asl_citizen", nabor=str(root), tochki=str(root / "tochki"), table=str(root / "signdata.csv"), cache=str(root / "cache"),
                  d=8, lr=0.01, epochs=3, batch=16, min_count=1, device="cpu")
    grid = lambda base: dict(base=base, d=[8], lr=[0.01, 0.03])
    arms = dict(K8a=[dict(arm="Ж0", heads="sign", encoder="shared", sign_by="head"), dict(arm="Ж1", heads="both", encoder="shared", sign_by="head")],
                K8b=[dict(arm="В1", heads="components", encoder="shared"), dict(arm="В2", heads="components", encoder="channel", route=ROUTE, base=dict(encoder="shared"))])
    extra = dict(K8a=dict(primary="sign.top1", grid=grid("Ж0")), K8b=dict(primary="zero_shot.group.all.top1_unseen", grid=grid("В1"), splits=1))
    for name, variants in arms.items():
        (root / "configs" / name).mkdir(parents=True)
        for v in variants:
            (root / "configs" / name / f"{v['arm']}.json").write_text(json.dumps(dict(common, series=name, **extra[name], **v), ensure_ascii=False), encoding="utf-8")
    return root


def in_process(args, out):
    try:
        k8.run([*args, "--out", str(out)])
        return SimpleNamespace(returncode=0, stderr="", stdout="")
    except (SystemExit, Exception) as e:
        return SimpleNamespace(returncode=1, stderr=str(e), stdout="")


def test_data_set_for_runs_follows_the_phase(nabor):
    """Набор К8: при выборе — обучающая и проверочная части, при оценке — обучающая и тестовая; жесты — с кодом и с записью в
    обучающей части; предел длины один и тот же; исполнитель-левша зеркалируется; признаки те же, что даёт код корпуса."""
    import adapter
    import tochki
    cfg = json.loads((nabor / "configs" / "K8a" / "Ж0.json").read_text(encoding="utf-8"))
    sel, tst = k8.bundle(cfg, True), k8.bundle(cfg, False)
    assert set(sel["signer"]) == {"T1", "T2", "T3", "V1", "V2"} and set(tst["signer"]) == {"T1", "T2", "T3", "E1", "E2", "E3"}
    assert sel["folds"] == {0: dict(test=["нет"], inner=["V1", "V2"])} and tst["folds"] == {0: dict(test=["E1", "E2", "E3"], inner=["V1", "V2"])}
    assert list(sel["codes"]) == [f"S_{i:02d}" for i in range(12)] == list(tst["codes"]) and set(tst["unit"]) == set(sel["codes"])   # S_12 только в тестовой части
    assert (len(sel["X"]), len(tst["X"]), sel["no_points"], tst["no_points"]) == (36 + 24, 36 + 36, 1, 1)
    assert list(sel["sizes"]) == ["tau", "h", "h2", "l", "m", "mu", "rho"] and sel["sizes"] == tst["sizes"]
    lengths = [len(x) for x, s in zip(sel["X"], sel["signer"]) if s[0] == "T"]
    assert sel["cap"] == tst["cap"] == int(np.percentile(lengths, 99)) < max(map(len, sel["X"])) and sel["left"] == ["T3"]   # предел — по обучающей части
    assert (sel["version"], sel["base_version"], sel["prep_hash"]) == (tst["version"], tst["base_version"], tst["prep_hash"]) and sel["version"].startswith("asl_citizen:")
    assert all(x.shape[1] == 160 and np.isfinite(x).all() for x in sel["X"]) and set(sel["fps"]) == {25.0}
    for who, left in (("T3", True), ("T1", False)):                            # признаки записи: тот же путь, что у записи корпуса
        i = sel["signer"].index(who)
        e = fake_points(nabor / "videos" / f"{who}_00.mp4")
        want = kt.features(adapter.prepare(tochki.raw(e), left=left), max_gap=8, two=True, place2d=True)
        assert sel["unit"][i] == "S_00" and np.array_equal(sel["X"][i], want)
    with open(nabor / "drugaya.csv", "w", encoding="latin-1", newline="") as f:  # та же таблица, у одного жеста другая форма кисти
        w = csv.DictWriter(f, ["Code", *BASE])
        w.writeheader()
        w.writerows([dict(r, **{"Handshape.2.0": "b"}) if r["Code"] == "S_00" else r for r in SIGNS])
    other = k8.bundle(dict(cfg, table=str(nabor / "drugaya.csv")), True)
    assert other["base_version"] != sel["base_version"] and other["version"] == sel["version"]   # другие метки — другая версия базы
    twice = write_set(nabor / "dvazhdy", dict(train=[("P1", "a.mp4", "G0", "S_00")], val=[("P1", "b.mp4", "G0", "S_00")], test=[("P2", "c.mp4", "G0", "S_00")]), table=SIGNS)
    with pytest.raises(SystemExit, match="в двух частях"):                      # исполнитель не может быть и в обучении, и в проверке
        k8.bundle(dict(cfg, nabor=str(twice)), True)
    with pytest.raises(SystemExit, match="нет ни одной записи"):                # таблица, в которой нет жестов набора
        k8.bundle(dict(cfg, table=str(nabor / "pustaya.csv")) if (nabor / "pustaya.csv").write_text("Code," + ",".join(BASE) + "\n" + "Z_99," + ",".join(BASE.values()) + "\n", encoding="latin-1") else cfg, True)


def test_series_goes_select_then_choice_then_test_once(nabor, tmp_path, monkeypatch, capsys):
    """Порядок К8 (письма 0026 и 0034): проверочные прогоны без тестовой части; файл выбора один раз; основные прогоны только
    по нему, учатся на обучающей части, оцениваются по каждому исполнителю тестовой части; повторный запуск отказывает."""
    monkeypatch.setattr(k8, "launch", in_process)
    out, cfgs = tmp_path / "runs", [str(nabor / "configs" / n) for n in ("K8a", "K8b")]
    read = lambda series, name: json.loads((out / series / f"{name}.json").read_text(encoding="utf-8"))
    with pytest.raises(SystemExit, match="vybor"):
        k8.main(["test", *cfgs, "--out", str(out)])                            # до файла выбора тестовая команда не идёт
    for _, args in k8.series(cfgs[0])[2][0]:                                   # сетка К8а на Ж0; затем второй набор делается лучшим во всех зёрнах
        assert in_process(args, out).returncode == 0
    for s in range(3):
        p = out / "K8a" / f"Ж0_f0_s{s}_g1_select.json"
        p.write_text(json.dumps(dict(json.loads(p.read_text(encoding="utf-8")), curve=[0.0, 2.0, 0.0], best_epoch=2), ensure_ascii=False), encoding="utf-8")
    k8.main(["select", *cfgs, "--out", str(out)])
    names = {s: sorted(p.stem for p in (out / s).glob("*.json")) for s in ("K8a", "K8b")}
    for n in ("В1_f0_s0_r0_g0_select", "В1_f0_s0_r0_g1_select"):                # лучшая эпоха равна пределу у обоих наборов сетки одного зерна: один из них выбран, другой нет
        p = out / "K8b" / f"{n}.json"
        p.write_text(json.dumps(dict(json.loads(p.read_text(encoding="utf-8")), best_epoch=3), ensure_ascii=False), encoding="utf-8")
    assert names["K8a"] == sorted([f"Ж0_f0_s{s}_g{g}_select" for s in range(3) for g in range(2)] + [f"Ж1_f0_s{s}_select" for s in range(3)])
    assert names["K8b"] == sorted([f"В1_f0_s{s}_r0_g{g}_select" for s in range(3) for g in range(2)] + [f"В2_f0_s{s}_r0_select" for s in range(3)])
    sel = read("K8a", "Ж1_f0_s0_select")
    assert sel["eval_signers"] == ["V1", "V2"] and sel["n_train"] == 36 and sel["config"]["batch"] == 16 and sel["primary"] == "sign.top1"
    with pytest.raises(SystemExit, match="vybor"):
        k8.run(["--config", str(nabor / "configs" / "K8a" / "Ж0.json"), "--seed", "0", "--out", str(out)])   # и отдельный основной прогон тоже
    k8.main(["vybor", *cfgs, "--out", str(out)])
    with pytest.raises(SystemExit, match="уже есть"):
        k8.main(["vybor", *cfgs, "--out", str(out)])
    v = json.loads((out / "K8a_vybor.json").read_text(encoding="utf-8"))
    assert sorted(v["runs"]) == [f"{a}_f0_s{s}" for a in ("Ж0", "Ж1") for s in range(3)] and len(v["journals"]) == 9
    assert v["runs"]["Ж1_f0_s2"] == dict(d=8, lr=0.03, epochs=read("K8a", "Ж1_f0_s2_select")["best_epoch"], select="Ж1_f0_s2_select.json")
    assert v["runs"]["Ж0_f0_s1"] == dict(d=8, lr=0.03, epochs=2, select="Ж0_f0_s1_g1_select.json") and len(v["code_hash"]) == 64   # набор и эпохи — из журналов выбранного набора
    vb = json.loads((out / "K8b_vybor.json").read_text(encoding="utf-8"))
    hit = {n for n in names["K8b"] if read("K8b", n)["best_epoch"] == 3}       # письмо 0027: предел эпох в конфигах набора — 3
    taken = {r["select"][:-5] for r in vb["runs"].values()}
    assert vb["at_limit"] == dict(select=len(hit), runs=len(hit & taken)) and len(hit & taken) >= 1 and len(hit - taken) >= 1
    assert vb["runs"]["В1_f0_s0_r0"]["epochs"] == 3 and all(read("K8b", n)["config"]["epochs"] == 3 for n in names["K8b"])
    one = out / "K8b" / "В2_f0_s0_r0_select.json"
    kept = one.read_text(encoding="utf-8")
    one.write_text(kept + " ", encoding="utf-8")
    with pytest.raises(SystemExit, match="не те, что в файле выбора"):          # журнал проверочной части изменён после выбора
        k8.main(["test", *cfgs, "--out", str(out)])
    one.write_text(kept, encoding="utf-8")
    extra = out / "K8a" / "Ж1_f0_s9_select.json"
    extra.write_text(kept, encoding="utf-8")
    with pytest.raises(SystemExit, match="не те, что в файле выбора"):          # после выбора появился новый журнал проверочной части
        k8.main(["test", *cfgs, "--out", str(out)])
    extra.unlink()
    import opyt
    with monkeypatch.context() as m:
        m.setattr(opyt, "code_hash", lambda: "другой")
        with pytest.raises(SystemExit, match="расчётный код изменился"):
            k8.main(["test", *cfgs, "--out", str(out)])
    assert not list((out / "K8a").glob("Ж?_f0_s?.json"))                        # ни одного основного прогона до этой строки не было
    k8.main(["test", *cfgs, "--out", str(out)])
    for series, arm, tail in (("K8a", "Ж0", ""), ("K8a", "Ж1", ""), ("K8b", "В1", "_r0"), ("K8b", "В2", "_r0")):
        for s in range(3):
            g, want = read(series, f"{arm}_f0_s{s}{tail}"), json.loads((out / f"{series}_vybor.json").read_text(encoding="utf-8"))["runs"][f"{arm}_f0_s{s}{tail}"]
            assert g["eval_signers"] == ["E1", "E2", "E3"] and (g["config"]["d_base"], g["config"]["lr"], g["config"]["epochs"]) == (want["d"], want["lr"], want["epochs"])
            assert g["n_train"] == read(series, want["select"][:-5])["n_train"]   # основной прогон учится на тех же записях, что проверочный: без проверочной части
            if series == "K8a":
                assert set(g["metrics"]["sign"]["by_signer"]) == {"E1", "E2", "E3"} and ("by_signer" in g["metrics"]) == (arm == "Ж1")
            else:
                assert all("top1_unseen" in g["metrics"]["by_signer"][e]["zero_shot"]["group"]["all"] for e in ("E1", "E2", "E3"))
    with pytest.raises(SystemExit, match="один раз"):
        k8.main(["test", *cfgs, "--out", str(out)])                            # всё посчитано: повторной оценки нет
    stamp = {p: p.stat().st_mtime_ns for s in ("K8a", "K8b") for p in (out / s).iterdir()}
    lost = out / "K8b" / "В1_f0_s1_r0.json"
    before = json.loads(lost.read_text(encoding="utf-8"))["metrics"]
    lost.unlink()
    lost.with_suffix(".pt").unlink()
    k8.main(["test", *cfgs, "--out", str(out)])                                # после обрыва досчитывается только недостающий прогон
    assert json.loads(lost.read_text(encoding="utf-8"))["metrics"] == before
    assert all(p.stat().st_mtime_ns == t for p, t in stamp.items() if p.stem != lost.stem)
    rows = k8.main(["itog", *cfgs, "--out", str(out), "--tables", str(tmp_path / "tables")])
    assert [(r["series"], r["arm_a"], r["arm_b"], r["metric"], r["signers"]) for r in rows] == [("K8a", "Ж1", "Ж0", "sign.top1", 3), ("K8b", "В2", "В1", "zero_shot.group.all.top1_unseen", 3)]
    mean = lambda arm, e: np.mean([read("K8a", f"{arm}_f0_s{s}")["metrics"]["sign"]["by_signer"][e]["top1"] for s in range(3)])
    assert abs(rows[0]["diff"] - np.mean([mean("Ж1", e) - mean("Ж0", e) for e in ("E1", "E2", "E3")])) < 1e-12
    assert all(r["verdict"] in ("установлено", "хуже", "не установлено") and r["holm"] in ("да", "нет") and r["p_flip"] >= 0.25 for r in rows)
    with open(tmp_path / "tables" / "K8_primary_compare.csv", encoding="utf-8", newline="") as f:
        assert [r["series"] for r in csv.DictReader(f)] == ["K8a", "K8b"]
    with open(tmp_path / "tables" / "K8_primary_by_signer.csv", encoding="utf-8", newline="") as f:
        per = {(r["series"], r["signer"], r["arm"]): float(r["value"]) for r in csv.DictReader(f)}
    assert len(per) == 12 and all(abs(per["K8a", e, a] - mean(a, e)) < 1e-12 for e in ("E1", "E2", "E3") for a in ("Ж0", "Ж1"))
    zs = lambda arm, e: np.mean([read("K8b", f"{arm}_f0_s{s}_r0")["metrics"]["by_signer"][e]["zero_shot"]["group"]["all"]["top1_unseen"] for s in range(3)])
    assert all(abs(per["K8b", e, a] - zs(a, e)) < 1e-12 for e in ("E1", "E2", "E3") for a in ("В1", "В2")) and len(set(per.values())) > 4
    choice = out / "K8b_vybor.json"                                            # файл выбора поправлен руками: прогон с ним не сходится
    kept = choice.read_text(encoding="utf-8")
    edited = json.loads(kept)
    edited["runs"]["В1_f0_s1_r0"]["epochs"] += 1
    choice.write_text(json.dumps(edited, ensure_ascii=False), encoding="utf-8")
    lost.unlink()
    lost.with_suffix(".pt").unlink()
    with pytest.raises(SystemExit, match="не с теми настройками"):
        k8.main(["test", *cfgs, "--out", str(out)])
    choice.write_text(kept, encoding="utf-8")
    text = capsys.readouterr().out
    assert "K8a: Ж1 − Ж0 по sign.top1, исполнителей 3:" in text
    assert f"K8b: основных прогонов 6, журналов проверочной части 9; лучшая эпоха равна пределу в {len(hit)} из них, в том числе в {len(hit & taken)} из 6 взятых основными прогонами" in text


def test_series_configs_follow_the_draft_plan():
    """Конфиги К8 по черновику плана (письмо 0026): К8а — Ж0 и Ж1 по sign.top1; К8б — В1 и В2 по жестам без примеров, три
    разбиения; сетка 2 × 2, пакет 256; всего 84 прогона. Предел эпох 200, как в сериях корпуса (письмо 0027). Маршрут В2
    покрывает весь вектор; бюджет ±5 %."""
    import opyt
    plans = {n: k8.series(k8.HERE / "configs" / n) for n in ("K8a", "K8b")}
    assert {n: [len(s) for s in p[2]] for n, p in plans.items()} == dict(K8a=[12, 3, 6], K8b=[36, 9, 18])
    cfgs = {c["arm"]: c for p in plans.values() for c in p[0].values()}
    assert all((c["data"], c["batch"], c["epochs"], c["grid"]["d"], c["grid"]["lr"]) == ("asl_citizen", 256, 200, [128, 256], [0.001, 0.003]) for c in cfgs.values())
    assert (cfgs["Ж0"]["primary"], cfgs["Ж0"]["grid"]["base"], cfgs["В2"]["primary"], cfgs["В2"]["grid"]["base"]) == ("sign.top1", "Ж0", "zero_shot.group.all.top1_unseen", "В1")
    assert (cfgs["Ж0"]["heads"], cfgs["Ж1"]["heads"], cfgs["В1"]["encoder"], cfgs["В2"]["encoder"], cfgs["В2"]["base"]) == ("sign", "both", "shared", "channel", dict(encoder="shared"))
    heads, layout = list(asl_lex.FIELDS), dict(d=3, two=True, changes=True, place2d=True)
    route = opyt.routing(cfgs["В2"], heads, 160, layout)                       # набор не синтетика: покрытие вектора проверяется
    assert {k: len(v) for k, v in route.items()} == dict(tau=23, h=65, h2=65, l=10, m=4, mu=85, rho=4) and len({i for v in route.values() for i in v}) == 232
    sizes = dict(tau=6, h=57, h2=56, l=6, m=8, mu=8, rho=2)                    # головы по настоящей таблице (test_labels_from_the_table_have_seven_heads)
    for d in (128, 256):
        base = opyt.n_params([232], sizes, d)
        assert abs(opyt.n_params([len(v) for v in route.values()], sizes, opyt.width([len(v) for v in route.values()], sizes, base)) - base) <= 0.05 * base
        sign = dict(sign=2457)
        assert abs(opyt.n_params([232], dict(sizes, **sign), d) - opyt.n_params([232], sign, d)) <= 0.05 * opyt.n_params([232], sign, d)


def test_one_run_is_a_separate_process(nabor, tmp_path):
    """Прогон серии запускается отдельным процессом той же командой, что и вручную."""
    args = ["--config", str(nabor / "configs" / "K8b" / "В1.json"), "--fold", "0", "--seed", "0", "--split", "0"]
    r = k8.launch([*args, "--select", "--grid", "1"], tmp_path / "runs")
    assert r.returncode == 0, r.stderr
    g = json.loads((tmp_path / "runs" / "K8b" / "В1_f0_s0_r0_g1_select.json").read_text(encoding="utf-8"))
    assert g["mode"] == "select" and g["primary"] == "zero_shot.group.all.top1_unseen" and g["eval_signers"] == ["V1", "V2"] and g["config"]["lr"] == 0.03
    bad = k8.launch(args, tmp_path / "runs")                                   # основной прогон без файла выбора
    assert bad.returncode != 0 and "vybor" in bad.stderr
