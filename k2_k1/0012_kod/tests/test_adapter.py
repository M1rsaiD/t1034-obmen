"""Д1 и Д4: адаптер (часть, не зависящая от формата корпуса) и кэш признаков. Проверки п. 5.2, 5.3 и 6.2 письма 0001.
Записи искусственные: сырые координаты заданы так, как их отдаёт MediaPipe (x в долях ширины кадра)."""
import hashlib
import json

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
    """Письмо 0010: ведущую руку задаёт исполнитель, а не запись. Запись левши зеркалируется, стороны меняются;
    запись правши остаётся как есть, даже если левая кисть прошла больший путь."""
    rng = np.random.default_rng(1)
    raw, iso = raw_scene(rng, d=d, moving="left")
    rec = adapter.prepare(raw, left=True)
    flip = lambda x: np.concatenate([A - x[..., :1], x[..., 1:]], axis=-1)
    assert rec["dominant"] == "L" and rec["d"] == d and rec["fps"] == 25.0 and rec["signer"] == "p01"
    assert np.allclose(rec["rh"], flip(iso["left"]), atol=1e-5) and np.allclose(rec["lh"], flip(iso["right"]), atol=1e-5)
    assert np.allclose(rec["ls"], flip(iso["rs"]), atol=1e-5) and np.allclose(rec["nose"], flip(iso["nose"]), atol=1e-5)
    same = adapter.prepare(raw)                                              # правша: запись не зеркалируется
    assert same["dominant"] == "R" and np.allclose(same["rh"], iso["right"], atol=1e-5) and np.allclose(same["ls"], iso["ls"], atol=1e-5)
    assert same["paths"][1] > same["paths"][0] == 0 and rec["paths"] == same["paths"]    # пути запястий остаются для сверки рук


def test_left_handed_signers():
    """Правило письма 0010: левша — исполнитель, у которого не меньше пяти одноручных записей и больше половины из них
    левой рукой. Одноручная запись: одна кисть найдена не меньше чем в половине кадров, другая меньше чем в десятой части."""
    R, L, both, weak = (0.9, 0.0), (0.05, 0.8), (0.9, 0.7), (0.4, 0.0)
    rows = ([("a", *L)] * 3 + [("a", *R)] * 2 + [("a", *both)] * 9            # a: 5 одноручных, 3 левой — левша
            + [("b", *L)] * 4                                                # b: одноручных меньше пяти
            + [("c", *L)] * 3 + [("c", *R)] * 3                              # c: ровно половина — не левша
            + [("d", *R)] * 6 + [("d", *both)] * 2 + [(None, *L)] * 9        # записи без исполнителя не считаются
            + [("e", *L)] * 2 + [("e", *weak)] * 9 + [("e", *both)] * 9      # e: слабые и двуручные записи одноручными не считаются
            + [("f", *L)] * 3 + [("f", *R)] * 2 + [("f", *weak)] * 3)        # f: 3 из 5; три слабые записи правой в счёт не идут
    assert adapter.lefties(rows) == {"a", "f"} and adapter.lefties(rows, min_records=3) == {"a", "b", "f"}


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
    recs[1]["right"][:] = np.nan                                            # запись 1: работает только левая кисть
    recs[2]["ls"][:5] = np.nan                                              # запись 2: 5 кадров без плеча
    recs[3]["right"][:], recs[3]["left"][:] = np.nan, np.nan                # запись 3: кисть не найдена ни в одном кадре
    rows = [adapter.record_row(adapter.prepare(r)) for r in recs]
    assert [r["no_lead"] for r in rows] == [4, 10, 0, 10, 10] and [r["no_second"] for r in rows] == [0, 0, 0, 10, 0]   # запись 1 не зеркалируется
    lefty = adapter.record_row(adapter.prepare(recs[1], left=True))          # та же запись у исполнителя-левши
    assert lefty["no_lead"] == 0 and lefty["no_second"] == 10 and lefty["dominant"] == "L"
    assert [r["no_shoulders"] for r in rows] == [0, 0, 5, 0, 0] and [r["no_hand"] for r in rows] == [False, False, False, True, False]
    assert [r["left_path"] for r in rows] == [False, True, False, False, False] and {r["dominant"] for r in rows} == {"R"}   # руку задаёт исполнитель
    assert rows[2]["seconds"] == 0.2 and all(r["problems"] == "" for r in rows)
    by = {r["group"]: r for r in adapter.aggregate(rows, "source")}
    assert by["уроки"]["share_no_lead"] == 14 / 20 and by["уроки"]["share_no_second"] == 0 and by["уроки"]["share_left"] == 0.5 and by["уроки"]["share_mirrored"] == 0
    assert by["словарь"]["share_no_shoulders"] == 5 / 20 and by["словарь"]["share_no_hand"] == 0.5 and by["словарь"]["units"] == 2
    assert by["всего"]["records"] == 5 and by["всего"]["frames"] == 50 and by["всего"]["share_no_lead"] == 34 / 50 and by["всего"]["share_no_hand"] == 0.2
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


def test_palm_spread_tells_z_scale():
    """Проверка масштаба z для К-0: жёсткая кисть наклоняется к камере; длина ладони постоянна только при z в масштабе x."""
    rot_x = lambda t: np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
    raw = raw_scene(np.random.default_rng(8), turn=lambda t: rot_x(0.08 * t))[0]
    good, flat, plain = (adapter.palm_spread(raw, s) for s in ([A, 1, A], [A, 1, 0], [A, 1, 1]))
    assert good < 1e-4 and flat > 0.05 and good < plain < flat
    raw["right"][:10], raw["left"][:] = np.nan, np.nan                       # кисть найдена меньше чем в восьми кадрах
    assert np.isnan(adapter.palm_spread(raw, [A, 1, A]))


def test_input_of_30_by_hand():
    """Д3, вход по способу [30], счёт руками на четырёх кадрах: центр — среднее точки нижней губы по кадрам; масштаб —
    стандартное отклонение всех точек вокруг центра по каждой оси; разности со следующим кадром и через кадр; NaN -> 0."""
    x = np.zeros((4, 118, 2), np.float32)
    x[..., 0], x[..., 1] = np.array([1, 2, 4, 7])[:, None], np.array([0, 0, 6, 6])[:, None]   # в кадре все точки в одном месте
    F, s = adapter.features30(x), np.sqrt(21 / 4)                            # центр (3,5; 3), масштаб (√5,25; 3)
    assert F.shape == (4, 708) and F.dtype == np.float32
    assert np.allclose(F[:, 0], np.array([-2.5, -1.5, 0.5, 3.5]) / s, atol=1e-6) and np.allclose(F[:, 1], [-1, -1, 1, 1], atol=1e-6)
    assert np.allclose(F[:, 236], np.array([1, 2, 3, 0]) / s, atol=1e-6) and np.allclose(F[:, 237], [0, 2, 0, 0], atol=1e-6)      # со следующим кадром
    assert np.allclose(F[:, 472], np.array([3, 5, 0, 0]) / s, atol=1e-6) and np.allclose(F[:, 473], [2, 2, 0, 0], atol=1e-6)      # через кадр
    assert np.allclose(F[:, 2 * adapter.LIP30], F[:, 0]) and np.allclose(F[:, :236:2], F[:, :1])                                   # все точки одинаковы
    gap = np.insert(x, 2, np.nan, axis=0)                                    # кадр без единой точки убирается
    assert np.array_equal(adapter.features30(gap), F)
    hole = x.copy()
    hole[1, 7] = np.nan                                                      # одна точка в одном кадре не найдена
    H = adapter.features30(hole)
    assert H[1, 14] == 0 and H[1, 15] == 0 and H[0, 236 + 14] == 0 and H[1, 236 + 14] == 0 and H[0, 472 + 14] != 0 and np.isfinite(H).all()
    short = adapter.features30(x, max_len=2)                                 # окно — первые кадры; центр и масштаб по всей записи
    assert short.shape == (2, 708) and np.allclose(short[:, 0], F[:2, 0]) and np.allclose(short[:, 236], [1 / s, 0], atol=1e-6) and (short[:, 472:] == 0).all()
    lost = x.copy()
    lost[:, adapter.LIP30] = np.nan                                          # точки нижней губы нет: центр 0,5
    assert np.allclose(adapter.features30(lost)[:, 0] * np.sqrt(np.mean((np.array([1, 2, 4, 7]) - 0.5) ** 2)), np.array([1, 2, 4, 7]) - 0.5, atol=1e-5)


def test_wrong_labels_rule(monkeypatch):
    """Запись с неверной меткой: её нет в проверке по спискам [30], хотя единица есть в обучении фолда."""
    c = {"a1": dict(signer="A", unit_id="u1"), "a2": dict(signer="A", unit_id="u2"), "a3": dict(signer="A", unit_id="u3"),
         "b1": dict(signer="B", unit_id="u1"), "b2": dict(signer="B", unit_id="u2"), "n1": dict(signer=None, unit_id="u1")}
    monkeypatch.setattr(adapter, "corpus", lambda: c)
    monkeypatch.setattr(adapter, "folds", lambda: {"A": dict(train=["b1", "b2", "n1"], test=["a1"]), "B": dict(train=["a1", "a2", "a3", "n1"], test=["b1", "b2"])})
    assert adapter.wrong_labels() == {"a2"}                                  # a3 не в проверке, потому что её единицы нет в обучении


def test_hand_table():
    """Сверка рук: одноручные и двуручные записи, близкие пути кистей, единицы с разной ведущей рукой; счёт руками."""
    row = lambda signer, unit, dominant, found, paths: dict(signer=signer, unit_id=unit, dominant=dominant, found=found, paths=paths)
    rows = [row("S01", "a", "R", [0.9, 0.0], (2.0, 0.0)), row("S01", "a", "L", [0.05, 0.8], (0.0, 1.0)),      # одноручные: правая и левая
            row("S01", "b", "L", [1.0, 0.6], (1.0, 1.2)), row("S01", "c", "R", [0.7, 0.7], (3.0, 1.0)),       # двуручные: пути близки и нет
            row("S02", "a", "R", [0.3, 0.2], (1.0, 0.5)),                                                      # ни то ни другое
            row("нет", "a", "R", [1.0, 0.0], (1.0, 0.0)), row("нет", "a", "L", [0.0, 1.0], (0.0, 1.0))]       # исполнитель неизвестен
    t = {r[0]: r[1:] for r in adapter.hand_table(rows)}
    assert t["S01"] == [2, 0.5, 2, 0.5, 0.5, 1, 1.0]                         # единица a: две записи, ведущая рука разная
    assert t["S02"][0] == 0 and np.isnan(t["S02"][1]) and t["S02"][2] == 0 and t["S02"][5] == 0
    assert t["нет"][:2] == [2, 0.5] and t["нет"][5] == 0                     # без исполнителя единицы не сравниваются
    assert t["всего"][:5] == [4, 0.5, 2, 0.5, 0.5] and t["всего"][5] == 1


def test_link_and_time():
    """Шаг 2 п. 5.4: открытая ссылка собирается по шаблону источника из полей строки разметки, время — из номеров кадров."""
    row = dict(video_path="h264/07_AbCdEfGhI_-.mp4", start_frame=4899, end_frame=4962, fps="25.0", page="https://example.org/p/7")
    s = dict(link="https://example.org/watch?v={vid}&t={t}s", vid=r"(.{11})\.mp4$")
    assert adapter.link(s, row) == "https://example.org/watch?v=AbCdEfGhI_-&t=195s 3:15–3:19"      # 195,96 с и 198,48 с
    assert adapter.link(dict(link="{page}"), row) == "https://example.org/p/7 3:15–3:19"
    assert adapter.link(dict(link="{page}"), dict(row, start_frame=0, end_frame=1500)) == "https://example.org/p/7 0:00–1:00"
    assert adapter.link({}, row) is None                                      # у источника нет шаблона
    assert adapter.link(s, dict(row, video_path="clip.mp4")) is None          # в имени файла нет идентификатора видео
    assert adapter.link(dict(link="{nope}"), row) is None                     # в строке нет поля шаблона
    times = [i / 5 for i in range(6000)]                                      # метки времени кадров: в файле 5 кадров в секунду, в разметке 25
    assert adapter.link(s, row, times) == "https://example.org/watch?v=AbCdEfGhI_-&t=979s 16:19–16:33"   # кадры 4899 и 4961: 979,8 с и 992,2 с
    assert adapter.link(s, row, times[:4962]) is not None and adapter.link(s, row, times[:4961]) is None   # кадров записи в файле видео нет


LAY = {"wide": dict(ls=3, rs=4, left=[10, 31], right=[31, 52], nose=60, lips=[61, 62]),      # искусственные раскладки: 70 и 47 точек
       "slim": dict(ls=0, rs=1, left=[2, 23], right=[23, 44], nose=44, lips=[45, 46])}


def mini_corpus(root):
    """Искусственный корпус: список записей версии, разметка источников, файлы точек двух раскладок, точки входа [30]."""
    rng = np.random.default_rng(7)

    def points(path, n, key, w=640, h=480, gap=()):
        xyz = rng.uniform(0.2, 0.8, size=(n, 70 if key == "wide" else 47, 3)).astype(np.float32)
        for t in gap:
            xyz[t, slice(*LAY[key]["left"])] = np.nan                       # левая кисть в кадре не найдена
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **{key: xyz}, meta=np.array(json.dumps(dict(width=w, height=h, unmirror=key == "wide"))))
        return xyz

    def dump(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")

    pts = dict(full=points(root / "p/points/002/7.npz", 6, "wide", 1280, 720, gap=range(6)),               # одноручная запись: левой кисти нет
               lesson=points(root / "ds/chan_a/pts/p1/01.npz", 40, "slim", gap=(12, 13)))
    points(root / "elsewhere/w1.npz", 9, "slim")
    points(root / "ds/chan_c/pts/x/02.npz", 30, "slim")
    (root / "p/index.jsonl").write_text(json.dumps(dict(sample_id="7", npz_relpath="points/002/7.npz")) + "\n", encoding="utf-8")
    lesson = "pts/p1/01.npz"
    dump(root / "ds/chan_a/ann.json", [dict(sample_id="1", keypoints_path=lesson, start_frame=10, end_frame=18, fps="25.0", video_path="01_abcdefghijk.mp4"),
                                       dict(sample_id="2", keypoints_path=lesson, start_frame=20, end_frame=31, fps="25.0", video_path="h264/01_abcdefghijk.mp4"),
                                       dict(sample_id="3", keypoints_path=lesson, start_frame=0, end_frame=5, fps="25.0")])   # в версию не входит
    dump(root / "dict/ann.json", [dict(sample_id="w1", word=5, keypoints_path=str(root / "elsewhere/w1.npz"), start_frame=2, end_frame=9, fps=23.976)])
    (root / "dict/pages.tsv").write_text("word\tpage\n4\thttps://example.org/dict/4-tort\n5\thttps://example.org/dict/5-besh\n", encoding="utf-8")   # страницы словаря
    dump(root / "ds/chan_c/ann.json", [dict(lesson="02", sample_id="1", keypoints_path="pts/x/02.npz", start_frame=3, end_frame=13, fps=30.0, url="https://example.org/watch?v=x02")])
    dump(root / "codes.json", dict(signers={"sig_b": "S11", "p1": "S01"}, channels={"chan_a": "C01"}))
    dump(root / "folds.json", dict(folds={"p1": dict(train=["d/w1", "x/02_1"], val=["p/7"], test=["chan_a/2"])}))
    clips = [dict(sample_id="p/7", signer_id="sig_b", gloss="harf:b"), dict(sample_id="chan_a/1", signer_id="p1", gloss="harf:" + chr(0x448)),
             dict(sample_id="chan_a/2", signer_id="p1", gloss="olma"), dict(sample_id="d/w1", signer_id="sig_c", gloss="raqam:5"),
             dict(sample_id="x/02_1", signer_id="unknown", gloss="olma")]
    np.savez(root / "clips.npz", clips=np.array(json.dumps(clips)))
    lens = np.array([6, 8, 11, 7, 10])                                       # точки входа [30]: 118 точек на кадр для тех же записей
    np.savez(root / "points30.npz", clips=np.array(json.dumps(clips)), offsets=np.concatenate([[0], np.cumsum(lens)]),
             xy=rng.uniform(0.2, 0.8, size=(lens.sum(), 118, 2)).astype(np.float32))
    dump(root / "corpus.local.json", dict(root=str(root), clips="clips.npz", codes="codes.json", folds="folds.json", points30="points30.npz", layouts=LAY, suspect=["X/02_1"], sources={
        "p": dict(index="p/index.jsonl", fps=30.0, source="пилот", code="P"),
        "d": dict(ann="dict/ann.json", base="dict", source="словарь", code="D", join=dict(file="dict/pages.tsv", on="word"), link="{page}"),
        "x": dict(ann="ds/chan_c/ann.json", base="ds/chan_c", source="уроки", code="X", id="{lesson}_{sample_id}", link="{url}&t={t}s"),
        "*": dict(ann="ds/{prefix}/ann.json", base="ds/{prefix}", source="уроки", link="https://example.org/watch?v={vid}&t={t}s", vid=r"(.{11})\.mp4$", video="{video_path}")}))
    return root / "corpus.local.json", pts


def test_corpus_reading(tmp_path, monkeypatch):
    """Д1: опись версии и чтение записи из файлов точек двух раскладок. Корпус искусственный; где в массиве плечи, кисти,
    нос и губы, адаптер узнаёт из файла corpus.local.json."""
    local, pts = mini_corpus(tmp_path)
    monkeypatch.setattr(adapter, "LOCAL", local)
    adapter.reset()
    recs = adapter.list_recordings()
    assert [r["rec_id"] for r in recs] == ["P/7", "C01/1", "C01/2", "D/w1", "X/02_1"]
    assert [r["category"] for r in recs] == ["lotin harfi", "kirill harfi", "so‘z", "raqam", "so‘z"]
    assert [r["label"] for r in recs] == ["B", chr(0x428), "olma", "5", "olma"] and recs[1]["unit_id"] == "harf:" + chr(0x448)
    assert [r["signer"] for r in recs] == ["S11", "S01", "S01", None, None]   # у источника без кода исполнителя идентификатора нет
    assert [r["suspect"] for r in recs] == [False, False, False, False, True] and adapter.left_handed() == set()   # левшей нет: одноручная запись одна
    assert [r["source"] for r in recs] == ["пилот", "уроки", "уроки", "словарь", "уроки"] and [r["fps"] for r in recs] == [30.0, 25.0, 25.0, 23.976, 30.0]
    asked, lesson = [], "https://example.org/watch?v=abcdefghijk&t="        # шаг 2 п. 5.4: открытая ссылка и время записи в видео
    monkeypatch.setattr(adapter, "_frame_times", lambda video: asked.append(video) or [i / 5 for i in range(100)])   # в файле видео 5 кадров в секунду, в разметке 25
    assert [adapter.link_of(r["rec_id"]) for r in recs] == [None, lesson + "2s 0:02–0:04", lesson + "4s 0:04–0:06", "https://example.org/dict/5-besh 0:00–0:01",
                                                            "https://example.org/watch?v=x02&t=0s 0:00–0:01"]      # без файла видео — по частоте из разметки
    assert asked == [tmp_path / "ds/chan_a/01_abcdefghijk.mp4", tmp_path / "ds/chan_a/h264/01_abcdefghijk.mp4"]   # время — из файла видео источника
    raw, L = adapter.read_raw("C01/1"), pts["lesson"][10:18]                 # кадры [10, 18) файла, раскладка из 47 точек
    assert raw["right"].shape == (8, 21, 3) and np.array_equal(raw["right"], L[:, 23:44]) and np.array_equal(raw["ls"], L[:, 0])
    assert np.isnan(raw["left"][2:4]).all() and not np.isnan(raw["left"][[0, 1, 4]]).any()    # пропуск кисти остаётся NaN
    assert np.array_equal(raw["nose"], L[:, 44]) and np.allclose(raw["mouth"], (L[:, 45] + L[:, 46]) / 2) and abs(raw["aspect"] - 640 / 480) < 1e-9
    full, F = adapter.read_raw("P/7"), pts["full"]                           # запись целиком, раскладка из 70 точек
    assert np.isnan(full["left"]).all() and np.array_equal(full["right"], F[:, 31:52]) and np.array_equal(full["rs"], F[:, 4]) and np.array_equal(full["nose"], F[:, 60])
    assert np.allclose(full["mouth"], (F[:, 61] + F[:, 62]) / 2) and abs(full["aspect"] - 1280 / 720) < 1e-9
    assert full["unmirror"] and not raw["unmirror"] and full["unit_id"] == "harf:b" and full["fps"] == 30.0
    assert len(adapter.read_raw("D/w1")["right"]) == 7 and len(adapter.read_raw("X/02_1")["right"]) == 10
    rec = adapter.load_recording("C01/2")
    assert adapter.check(rec) == [] and rec["rh"].shape == (11, 21, 3) and rec["unit_id"] == "olma" and rec["d"] == 3 and rec["dominant"] == "R"
    monkeypatch.setattr(adapter, "left_handed", lambda: {"S01"})             # у исполнителя-левши зеркалируются все записи
    assert adapter.load_recording("C01/2")["dominant"] == "L" and adapter.load_recording("P/7")["dominant"] == "R"
    monkeypatch.undo()
    monkeypatch.setattr(adapter, "LOCAL", local)
    v, keys = adapter.version(), ["chan_a/1", "chan_a/2", "d/w1", "p/7", "x/02_1"]       # исходные идентификаторы по порядку
    assert v["records"] == 5 and v["units"] == 4 and v["sha256"] == hashlib.sha256("\n".join(keys).encode("utf-8")).hexdigest()
    assert adapter.folds() == {"S01": dict(train=["P/7", "D/w1", "X/02_1"], test=["C01/2"])}   # часть «val» возвращена в обучение
    monkeypatch.setattr(adapter, "LOCAL", tmp_path / "net.json")            # корпуса нет: ошибка, а не пустой список
    adapter.reset()
    with pytest.raises(FileNotFoundError):
        adapter.list_recordings()
    adapter.reset()


def test_k0_tables(tmp_path, monkeypatch):
    """Отчёт К-0 на искусственном корпусе: таблицы сводных чисел, идентификатор версии, рисунок кистей, пары с общими кадрами."""
    import csv
    local, _ = mini_corpus(tmp_path)
    monkeypatch.setattr(adapter, "LOCAL", local)
    adapter.reset()
    adapter.k0(tmp_path / "rep", n_draw=3)
    read = lambda name: list(csv.DictReader(open(tmp_path / "rep" / "tables" / name, encoding="utf-8")))
    src = {r["group"]: r for r in read("K-0_by_source.csv")}
    assert src["всего"]["records"] == "5" and src["уроки"]["records"] == "3" and float(src["пилот"]["share_unmirror"]) == 1.0
    assert float(src["уроки"]["share_no_lead"]) + float(src["уроки"]["share_no_second"]) > 0      # в уроке два кадра без левой кисти
    assert {r["group"] for r in read("K-0_by_signer.csv")} == {"S01", "S11", "нет", "всего"}
    assert {r["group"] for r in read("K-0_by_category.csv")} == {"so‘z", "lotin harfi", "kirill harfi", "raqam", "всего"}
    assert [r["показатель"] for r in read("K-0_spread.csv")] == ["frames", "seconds", "fps"]
    fold = read("K-0_folds.csv")
    assert len(fold) == 1 and fold[0]["исполнитель"] == "S01" and fold[0]["обучение"] == "3" and fold[0]["проверка"] == "1" and fold[0]["записей исполнителя"] == "2"
    assert read("K-0_leaks.csv") == [] and len(read("K-0_z.csv")) == 3 and [r["исполнитель"] for r in read("K-0_hands.csv")] == ["S01", "S11", "нет", "всего"]
    assert [list(r.values()) for r in read("K-0_mirror.csv")] == [["S01", "False", "2", "0", ""], ["S11", "True", "1", "1", "0.0"], ["нет", "False", "2", "0", ""]]
    ver = json.loads((tmp_path / "rep" / "K-0_versiya.json").read_text(encoding="utf-8"))
    assert ver["records"] == 5 and ver["sha256"] == adapter.version()["sha256"]
    assert (tmp_path / "rep" / "figures" / "K-0_kisti.svg").read_text(encoding="utf-8").count("<text") == 3
    adapter.reset()
