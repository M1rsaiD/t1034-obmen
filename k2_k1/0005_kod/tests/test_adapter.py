"""Д1 и Д4: адаптер (часть, не зависящая от формата корпуса) и кэш признаков. Проверки п. 5.2, 5.3 и 6.2 письма 0001.
Записи искусственные: сырые координаты заданы так, как их отдаёт MediaPipe (x в долях ширины кадра)."""
import numpy as np
import pytest

import adapter
import komponent_tajriba as kt

A = 16 / 9                                                                 # ширина кадра / высота


def rot_z(t):
    return np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])


def rot_y(t):
    return np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])


def raw_scene(rng, T=16, d=3, moving="right", turn=None):
    """Сцена в изотропных координатах (доли высоты кадра), затем x и z делятся на A, как в выдаче MediaPipe.
    Кисть moving сдвигается от кадра к кадру; turn(t) — поворот этой кисти в кадре t."""
    pt = lambda *v: np.tile(np.array(v[:d], dtype=float), (T, 1))
    shape = 0.05 * rng.normal(size=(2, 21, 3))
    shape[:, [0, 5, 9, 17]] = 0.05 * np.array([[0, 0, 0], [-0.3, 1, 0], [0, 1, 0], [0.4, 0.9, 0]])
    hands = {}
    for i, k in enumerate(("right", "left")):
        h = np.stack([shape[i] @ (turn(t).T if turn and k == moving else np.eye(3)) for t in range(T)])
        go = 0.02 * np.arange(T)[:, None] * [1.0, 0.5, 0.0] if k == moving else 0.0
        hands[k] = (h + [0.9 + 0.3 * i, 0.6, 0.0] + (go[:, None] if k == moving else 0.0))[..., :d]
    iso = dict(hands, ls=pt(1.05, 0.4, 0.0), rs=pt(0.75, 0.4, 0.0), nose=pt(0.9, 0.25, -0.1), mouth=pt(0.9, 0.3, -0.1))
    squash = np.array([1 / A, 1.0, 1 / A][:d])
    return dict({k: (v * squash).astype(np.float32) for k, v in iso.items()}, rec_id="r/1", unit_id="u1", label="olma",
                category="so‘z", signer="p01", source="уроки", fps=25.0, aspect=A), iso


@pytest.mark.parametrize("d,turn,wrong", [(2, rot_z, [1, 1]), (3, rot_z, [1, 1, 1]), (3, rot_y, [A, 1, 1])])
def test_isotropic_coordinates_keep_hand_shape(d, turn, wrong):
    """П. 5.2.1: после умножения x и z на ширину/высоту поворот кисти не меняет её форму. Без умножения форма
    меняется при повороте в плоскости кадра; при умножении одной x — при повороте вокруг вертикальной оси."""
    raw, iso = raw_scene(np.random.default_rng(0), d=d, turn=lambda t: turn(0.15 * t))
    frame = kt.hand_frame if d == 3 else kt.hand_frame_2d
    q = frame(adapter.prepare(raw)["rh"].astype(float))[0]
    assert np.allclose(q, q[:1], atol=1e-3)                                # форма одна во всех кадрах
    off = frame(raw["right"].astype(float) * wrong)[0]
    assert not np.allclose(off, off[:1], atol=1e-2)                        # при неверном масштабе — нет
    assert np.allclose(adapter.prepare(raw)["rh"], iso["right"], atol=1e-5) and raw["right"].dtype == np.float32


@pytest.mark.parametrize("d", [2, 3])
def test_leading_hand_and_mirroring(d):
    """П. 5.2.3: ведущая — кисть с большим путём запястья; запись с ведущей левой зеркалируется, стороны меняются."""
    rng = np.random.default_rng(1)
    raw, iso = raw_scene(rng, d=d, moving="left")
    rec = adapter.prepare(raw)
    flip = lambda x: np.concatenate([A - x[..., :1], x[..., 1:]], axis=-1)
    assert rec["dominant"] == "L" and rec["d"] == d and rec["fps"] == 25.0 and rec["signer"] == "p01"
    assert np.allclose(rec["rh"], flip(iso["left"]), atol=1e-5) and np.allclose(rec["lh"], flip(iso["right"]), atol=1e-5)
    assert np.allclose(rec["ls"], flip(iso["rs"]), atol=1e-5) and np.allclose(rec["nose"], flip(iso["nose"]), atol=1e-5)
    right = adapter.prepare(raw_scene(np.random.default_rng(1), d=d, moving="right")[0])
    assert right["dominant"] == "R" and np.allclose(right["rh"][..., 0], A * raw_scene(np.random.default_rng(1), d=d)[0]["right"][..., 0], atol=1e-5)
    still = dict(raw, left=np.repeat(raw["left"][:1], 16, 0))               # обе кисти неподвижны: при равенстве ведущая правая
    assert adapter.prepare(dict(still, right=np.repeat(raw["right"][:1], 16, 0)))["dominant"] == "R"
    # то же видео, снятое «как в зеркале»: после адаптера запись та же самая
    mirror = lambda x: np.concatenate([1 - x[..., :1], x[..., 1:]], axis=-1)
    seen = dict(raw, right=mirror(raw["left"]), left=mirror(raw["right"]), ls=mirror(raw["rs"]), rs=mirror(raw["ls"]),
                nose=mirror(raw["nose"]), mouth=mirror(raw["mouth"]))
    back = adapter.prepare(seen)
    assert back["dominant"] == "R" and all(np.allclose(back[k], rec[k], atol=1e-5) for k in ("rh", "lh", "ls", "rs", "nose", "mouth"))
    assert np.allclose(raw["left"][..., 0], raw_scene(np.random.default_rng(1), d=d, moving="left")[0]["left"][..., 0])   # сырая запись не изменена


def test_wrist_path_skips_missing_frames():
    hand = np.zeros((5, 21, 2))
    hand[:, 0, 0] = [0, 1, np.nan, 3, 3.5]                                  # смещения между найденными кадрами: 1, 2, 0,5
    hand[2] = np.nan
    assert adapter.wrist_path(hand) == 3.5 and adapter.wrist_path(hand, sigma=0.5) == 7.0
    assert adapter.wrist_path(np.full((4, 21, 2), np.nan)) == 0.0 and adapter.wrist_path(hand[:1]) == 0.0
    ls, rs = np.tile([0.0, 0.0], (5, 1)), np.tile([0.5, 0.0], (5, 1))
    ls[1] = np.nan                                                          # кадр без плеча в ширину плеч не входит
    assert adapter.shoulder_width(ls, rs) == 0.5 and adapter.shoulder_width(np.full((5, 2), np.nan), rs) == 1.0


def test_check_finds_broken_recordings():
    rec = adapter.prepare(raw_scene(np.random.default_rng(2))[0])
    assert adapter.check(rec) == []
    bad = dict(rec, lh=rec["lh"][:5], category="harf", fps=0.0)
    bad["ls"] = rec["ls"].copy()
    bad["ls"][3, 0] = np.inf
    found = adapter.check(bad)
    assert len(found) == 4 and any("lh: форма" in m for m in found) and any("ls: бесконечность" in m for m in found)
    assert any("категория" in m for m in found) and any("частота" in m for m in found)
    empty = {k: (v[:0] if isinstance(v, np.ndarray) else v) for k, v in rec.items()}
    assert adapter.check(empty) == ["нет кадров"]


def test_summary_for_k0():
    """Сводка К-0 на четырёх записях с известными пропусками; числа посчитаны руками."""
    rng, recs = np.random.default_rng(3), []
    for i, (source, signer, moving) in enumerate([("уроки", "p01", "right"), ("уроки", "p02", "left"), ("словарь", None, "right"),
                                                  ("словарь", "p01", "right"), ("пилот", "p03", None)]):
        raw = raw_scene(rng, T=10, moving=moving)[0]
        raw.update(rec_id=f"r{i}", unit_id=f"u{i % 2}", source=source, signer=signer, fps=[25.0, 25.0, 50.0, 50.0, 25.0][i])
        recs.append(raw)
    recs[4]["right"][:] = np.nan                                            # запись 4: правой кисти нет, левая неподвижна — ведущей остаётся правая
    recs[0]["right"][:4] = np.nan                                           # запись 0: 4 кадра без ведущей кисти
    recs[1]["right"][:] = np.nan                                            # запись 1 (левша): второй кисти нет вовсе
    recs[2]["ls"][:5] = np.nan                                              # запись 2: 5 кадров без плеча
    recs[3]["right"][:], recs[3]["left"][:] = np.nan, np.nan                # запись 3: кисть не найдена ни в одном кадре
    rows = [adapter.record_row(adapter.prepare(r)) for r in recs]
    assert [r["no_lead"] for r in rows] == [4, 0, 0, 10, 10] and [r["no_second"] for r in rows] == [0, 10, 0, 10, 0]
    assert [r["no_shoulders"] for r in rows] == [0, 0, 5, 0, 0] and [r["no_hand"] for r in rows] == [False, False, False, True, False]
    assert [r["dominant"] for r in rows] == ["R", "L", "R", "R", "R"] and rows[2]["seconds"] == 0.2 and all(r["problems"] == "" for r in rows)
    by = {r["group"]: r for r in adapter.aggregate(rows, "source")}
    assert by["уроки"]["share_no_lead"] == 4 / 20 and by["уроки"]["share_no_second"] == 10 / 20 and by["уроки"]["share_left"] == 0.5
    assert by["словарь"]["share_no_shoulders"] == 5 / 20 and by["словарь"]["share_no_hand"] == 0.5 and by["словарь"]["units"] == 2
    assert by["всего"]["records"] == 5 and by["всего"]["frames"] == 50 and by["всего"]["share_no_lead"] == 24 / 50 and by["всего"]["share_no_hand"] == 0.2
    assert by["пилот"]["share_no_lead"] == 1.0 and by["пилот"]["share_no_hand"] == 0.0     # вторая кисть в записи есть
    who = {r["group"]: r for r in adapter.aggregate(rows, "signer")}
    assert set(who) == {"p01", "p02", "p03", "None", "всего"} and who["None"]["records"] == 1 and who["p01"]["records"] == 2
    assert adapter.spread(rows, "frames") == dict(min=10, q25=10, median=10, q75=10, p99=10, max=10) and adapter.spread(rows, "seconds")["max"] == 0.4


def test_shared_frames_are_found():
    """П. 5.5.6: один фрагмент видео под разными идентификаторами находится по совпадающим кадрам."""
    rng = np.random.default_rng(4)
    a, b, c = (raw_scene(rng, T=12)[0] for _ in range(3))
    for k in adapter.POINTS:
        b[k] = np.concatenate([b[k][:3], a[k][4:12]])                       # в записи b восемь кадров записи a
    c["right"][:6], c["left"][:6] = np.nan, np.nan
    for k in ("ls", "rs", "nose", "mouth"):
        c[k][:6] = np.nan                                                   # шесть кадров без единой точки общими не считаются
    d = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in c.items()}
    keys = {name: adapter.frame_keys(r) for name, r in (("a", a), ("b", b), ("c", c), ("d", d))}
    assert len(keys["a"]) == 12 and len(keys["c"]) == 6
    assert adapter.shared_frames(keys) == [("a", "b", 8), ("c", "d", 6)] and adapter.shared_frames(keys, min_frames=9) == []


def test_feature_cache(tmp_path, monkeypatch):
    """Д4: повторный запрос не пересчитывает признаки; смена настроек или кода признаков меняет ключ."""
    rec, calls = adapter.prepare(raw_scene(np.random.default_rng(5))[0]), []
    load = lambda rec_id: calls.append(rec_id) or rec
    settings = dict(max_gap=8, two=True, corpus="t")
    get, key = adapter.feature_cache(settings, load, tmp_path)
    first, again = get("r/1"), get("r/1")
    assert calls == ["r/1"] and np.array_equal(first, again) and np.array_equal(first, kt.features(rec, max_gap=8, two=True))
    assert [p.name for p in (tmp_path / key).iterdir()] == ["r%2F1.npy"] and first.shape == (16, 165)
    assert adapter.feature_cache(settings, load, tmp_path)[0]("r/1") is not None and calls == ["r/1"]     # новый запуск берёт с диска
    other = adapter.feature_cache(dict(settings, max_gap=2), load, tmp_path)
    assert other[1] != key and other[0]("r/1") is not None and calls == ["r/1", "r/1"]
    assert adapter.prep_hash(dict(settings, corpus="t2")) != key and adapter.prep_hash(dict(settings)) == key
    monkeypatch.setattr(adapter, "CODE", adapter.CODE[:-1])                 # изменился код, считающий признаки
    assert adapter.prep_hash(settings) != key


def test_hand_drawing(tmp_path):
    rec = adapter.prepare(raw_scene(np.random.default_rng(6))[0])
    q3 = kt.hand_frame(rec["rh"].astype(float))[0]
    q2 = kt.hand_frame_2d(rec["rh"][..., :2].astype(float))[0]
    adapter.draw_hands([(f"z{i}", q) for i, q in enumerate(list(q3[:10]) + list(q2[:10]))], tmp_path / "f" / "hands.svg")
    svg = (tmp_path / "f" / "hands.svg").read_text(encoding="utf-8")
    assert svg.count("<line") == 20 * 21 and svg.count("#c0392b") == 20 * 4 and svg.count("<text") == 20 and 'width="700" height="560"' in svg and "nan" not in svg


def test_corpus_reading_waits_for_version():
    with pytest.raises(NotImplementedError, match="версия корпуса"):
        adapter.list_recordings()
    with pytest.raises(NotImplementedError):
        adapter.load_recording("r1")
