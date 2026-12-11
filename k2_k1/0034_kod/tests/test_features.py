"""Д2: вторая кисть и новые признаки места в features(two=True). Проверки приёмки из п. 6.2 письма 0001."""
import numpy as np
import pytest
from komponent_tajriba import _rot, channels, features

DIM = {3: 165, 2: 104}


def scene(rng, T=16, d=3, lh=True):
    pt = lambda *v: np.tile(np.array(v[:d], dtype=float), (T, 1))
    return dict(rh=0.1 * rng.normal(size=(T, 21, d)) + rng.normal(size=d) + 0.02 * np.arange(T)[:, None, None],
                lh=0.1 * rng.normal(size=(T, 21, d)) + rng.normal(size=d) if lh else np.full((T, 21, d), np.nan),
                ls=pt(-0.5, 0, 0), rs=pt(0.5, 0, 0), nose=pt(0, -0.6, 0.1), mouth=pt(0, -0.5, 0.1), fps=30.0)


def turn(rng, d):
    if d == 3:
        return _rot(rng)
    a = rng.uniform(0.3, 2.5)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


@pytest.mark.parametrize("d", [3, 2])
def test_dims_and_layout(d):
    F, ch = features(scene(np.random.default_rng(0), d=d), two=True), channels(d, two=True)
    assert F.shape == (16, DIM[d]) and F.dtype == np.float32 and np.isfinite(F).all()
    order = ["h", "o", "l", "m", "h2", "o2", "l2", "m2"]
    assert list(ch) == order and ch["l"].stop - ch["l"].start == 2 * d + 4
    assert all(ch[a].stop <= ch[b].start for a, b in zip(order, order[1:]))        # срезы не пересекаются
    assert ch["h2"].start == ch["m"].stop + 1 and ch["m2"].stop == DIM[d] - 1          # между блоками и в конце — маски
    assert (F[:, ch["m"].stop] == 1).all() and (F[:, -1] == 1).all()


@pytest.mark.parametrize("d", [3, 2])
def test_leading_block_matches_reference_layout(d):
    rec = scene(np.random.default_rng(1), d=d)
    old, new, co, cn = features(rec), features(rec, two=True), channels(d), channels(d, two=True)
    for k in ("h", "o", "m"):
        assert np.allclose(old[:, co[k]], new[:, cn[k]], atol=1e-6)
    assert np.allclose(old[:, co["l"]], new[:, cn["l"]][:, :d], atol=1e-6)             # p ведущей кисти — первые d значений места


@pytest.mark.parametrize("d", [3, 2])
def test_second_hand_shape_invariant(d):
    rng = np.random.default_rng(2)
    rec, ch = scene(rng, d=d), channels(d, two=True)
    moved = dict(rec, lh=2.3 * rec["lh"] @ turn(rng, d).T + rng.normal(size=d))        # сдвиг, масштаб, поворот второй кисти
    a, b = features(rec, two=True), features(moved, two=True)
    assert np.allclose(a[:, ch["h2"]], b[:, ch["h2"]], atol=1e-5)
    assert np.allclose(a[:, ch["h"]], b[:, ch["h"]], atol=1e-6)                        # ведущую кисть это не трогает
    assert not np.allclose(a[:, ch["l2"]], b[:, ch["l2"]], atol=1e-3)                  # а место второй кисти меняется


@pytest.mark.parametrize("d", [3, 2])
def test_no_second_hand_gives_zero_block(d):
    rng = np.random.default_rng(3)
    rec, ch = scene(rng, d=d), channels(d, two=True)
    one = features(dict(rec, lh=np.full_like(rec["lh"], np.nan)), two=True)
    assert (one[:, ch["h2"].start:] == 0).all()                                        # весь блок второй кисти и её маска
    assert (one[:, ch["l"]][:, d:2 * d] == 0).all()                                    # вектора между запястьями нет
    two = features(rec, two=True)
    keep = np.r_[0:ch["l"].start + d, ch["l"].start + 2 * d:ch["h2"].start]            # всё ведущее, кроме вектора между запястьями
    assert np.allclose(one[:, keep], two[:, keep], atol=1e-6)


def test_long_gap_is_zero_short_gap_is_filled():
    rng = np.random.default_rng(4)
    rec, ch = scene(rng, T=20), channels(3, two=True)
    rec["rh"][3:12] = np.nan                                                           # длинный пропуск: 9 кадров при пределе 2
    rec["rh"][15] = np.nan                                                             # короткий: один кадр
    F = features(rec, max_gap=2, two=True)
    lead = slice(0, ch["m"].stop + 1)
    assert (F[5:10, lead] == 0).all() and (F[[3, 4, 10, 11], ch["m"].stop] == 0).all() # середина пропуска пуста, края не «измерены»
    assert np.abs(F[15, ch["h"]]).sum() > 0 and F[15, ch["m"].stop] == 0               # восстановлено, но не измерено
    assert (F[12, ch["m"]] == 0).all()                                                 # скорость не считается через пустой кадр
    assert np.isfinite(F).all()


@pytest.mark.parametrize("d", [3, 2])
def test_single_hand_layout_treats_gaps_like_two_hand(d):
    """П6 письма 0007: в раскладке с одной рукой кадры без кисти дают нули и скорость через них не считается."""
    rec, co, cn = scene(np.random.default_rng(8), T=20, d=d), channels(d), channels(d, two=True)
    rec["ls"], rec["rs"] = rec["ls"] + 0.3, rec["rs"] + 0.3                            # середина плеч не в нуле
    rec["rh"][3:12] = np.nan                                                           # длинный пропуск при пределе 2
    rec["rh"][15] = np.nan                                                             # короткий восстанавливается
    old, new = features(rec, max_gap=2), features(rec, max_gap=2, two=True)
    assert (old[3:12] == 0).all() and (old[12, co["m"]] == 0).all() and np.isfinite(old).all()
    assert np.abs(old[15, co["h"]]).sum() > 0 and old[15, -1] == 0 and old[14, -1] == 1
    for k in ("h", "o", "m"):
        assert np.allclose(old[:, co[k]], new[:, cn[k]], atol=1e-6)
    assert np.allclose(old[:, co["l"]], new[:, cn["l"]][:, :d], atol=1e-6) and (old[:, -1] == new[:, cn["m"].stop]).all()


def test_speed_scales_with_fps():
    rec, ch = scene(np.random.default_rng(5)), channels(3, two=True)
    a, b = features(rec, two=True), features(dict(rec, fps=60.0), two=True)
    assert np.abs(a[:, ch["m"]]).sum() > 0 and np.allclose(2 * a[:, ch["m"]], b[:, ch["m"]], rtol=1e-5)
    assert np.allclose(2 * a[:, ch["m2"]], b[:, ch["m2"]], rtol=1e-5) and np.allclose(a[:, ch["l"]], b[:, ch["l"]])


def test_place_features_in_shoulder_widths():
    rec, ch = scene(np.random.default_rng(6)), channels(3, two=True)
    F, w1, w2 = features(rec, two=True), rec["rh"][:, 0], rec["lh"][:, 0]
    L = F[:, ch["l"]]                                                                  # p, вектор между запястьями, 4 расстояния
    assert np.allclose(L[:, :3], w1, atol=1e-5) and np.allclose(L[:, 3:6], w2 - w1, atol=1e-5)   # плечи на расстоянии 1, середина в нуле
    for i, k in enumerate(("nose", "mouth", "ls", "rs")):
        assert np.allclose(L[:, 6 + i], np.linalg.norm(w1 - rec[k], axis=1), atol=1e-5)
    wide = {k: (2 * v if k != "fps" else v) for k, v in rec.items()}                   # та же сцена ближе к камере
    assert np.allclose(features(wide, two=True)[:, ch["l"]], L, atol=1e-5)


def test_missing_shoulders():
    rng = np.random.default_rng(7)
    rec, ch = scene(rng), channels(3, two=True)
    part = dict(rec, ls=rec["ls"].copy())
    part["ls"][4:6] = np.nan                                                           # два кадра без плеча восстанавливаются
    assert np.allclose(features(part, two=True), features(rec, two=True), atol=1e-5)
    none = features(dict(rec, ls=np.full_like(rec["ls"], np.nan)), two=True)           # плеч нет совсем
    assert np.isfinite(none).all() and np.abs(none[:, ch["h"]]).sum() > 0              # форма кисти остаётся
    for k in ("l", "m", "l2", "m2"):
        assert (none[:, ch[k]] == 0).all()                                             # место и движение не определены


def test_place_in_plane_of_frame():
    """Письмо 0010, вариант Б: место, вектор между запястьями, расстояния и скорость считаются в плоскости кадра;
    форма и ориентация кисти остаются трёхмерными. Вектор при d = 3 — 160 значений."""
    rec = scene(np.random.default_rng(7))
    full, flat = features(rec, two=True), features(rec, two=True, place2d=True)
    c3, c2 = channels(3, two=True), channels(3, two=True, place2d=True)
    assert flat.shape == (16, 160) and c2["m2"].stop == 159 and [c2[k].stop - c2[k].start for k in ("l", "m", "l2", "m2")] == [8, 2, 2, 2]
    for k in ("h", "o", "h2", "o2"):
        assert np.array_equal(flat[:, c2[k]], full[:, c3[k]])                          # форма и ориентация те же, что в 3D
    assert np.array_equal(flat[:, c2["m"].stop], full[:, c3["m"].stop]) and np.array_equal(flat[:, -1], full[:, -1])   # признаки «измерено»
    deep = dict(rec, ls=rec["ls"] + [0, 0, 0.3], rs=rec["rs"] - [0, 0, 0.2], nose=rec["nose"] + [0, 0, 1.0], mouth=rec["mouth"] - [0, 0, 1.0])
    assert np.array_equal(features(deep, two=True, place2d=True), flat)                # глубина плеч, носа и рта ни на что не влияет
    assert not np.allclose(features(deep, two=True), full)                             # а в трёхмерном счёте влияет
    plane = {k: (v[..., :2] if isinstance(v, np.ndarray) else v) for k, v in rec.items()}   # та же сцена в двух координатах
    two_d, cp = features(plane, two=True), channels(2, two=True)
    for k in ("l", "m", "l2", "m2"):
        assert np.allclose(flat[:, c2[k]], two_d[:, cp[k]], atol=1e-6)                 # место и скорость равны счёту по x и y
    assert channels(3) == channels(3, place2d=False) and features(rec).shape == (16, 79)   # раскладка опорного кода не меняется
