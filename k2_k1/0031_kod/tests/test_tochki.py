"""Точки из видео (tochki.py) и вход из видео в raspoznat.py (М2б письма 0017 консультанта_1). Тесты с MediaPipe идут там,
где он установлен и лежит файл модели; сверка с точками корпуса — только на лабораторном ПК."""
import importlib.util
import json
from types import SimpleNamespace

import numpy as np
import pytest

import adapter
import opyt
import raspoznat
import tochki


def _model():
    try:
        return bool(importlib.util.find_spec("mediapipe") and tochki.model_path())
    except SystemExit:
        return False


needs_model = pytest.mark.skipif(not _model(), reason="нет MediaPipe или файла модели")
needs_corpus = pytest.mark.skipif(not adapter.LOCAL.exists(), reason="корпус есть только на лабораторном ПК")
SETTINGS = dict(max_gap=8, two=True, place2d=True, corpus="x")


def part(n, v):
    return [SimpleNamespace(x=v, y=v + 1, z=v + 2)] * n


def test_frame_points_follow_corpus_order():
    """Порядок точек кадра: поза, левая кисть, правая кисть, лицо; у ненайденной части NaN; другое число точек — ошибка."""
    res = SimpleNamespace(pose_landmarks=part(33, 1.0), left_hand_landmarks=[], right_hand_landmarks=part(21, 3.0), face_landmarks=part(478, 4.0))
    p = tochki.frame_points(res)
    assert p.shape == (553, 3) and p.dtype == np.float32
    assert (p[:33] == [1, 2, 3]).all() and np.isnan(p[33:54]).all() and (p[54:75] == [3, 4, 5]).all() and (p[75:] == [4, 5, 6]).all()
    with pytest.raises(ValueError):
        tochki.frame_points(SimpleNamespace(pose_landmarks=part(32, 1.0), left_hand_landmarks=[], right_hand_landmarks=[], face_landmarks=[]))


def test_compare_counts_missing_parts_and_largest_difference():
    a = np.random.default_rng(0).random((5, 553, 3)).astype(np.float32)
    assert tochki.compare(a, a.copy()) == dict(frames=(5, 5), parts=0, max=0.0, median=0.0)
    a[2, 33:54] = np.nan                                                       # левой кисти нет в обоих наборах: расхождением не считается
    b = a.copy()
    b[1, 54:75] = np.nan                                                       # правая кисть найдена только в одном наборе
    b[3, 100, 1] += 0.25
    b[4] += 9                                                                  # пятого кадра во втором наборе нет: он не сравнивается
    c = tochki.compare(a, b[:4])
    assert c["frames"] == (5, 4) and c["parts"] == 1 and abs(c["max"] - 0.25) < 1e-6 and c["median"] == 0.0


def test_video_points_become_adapter_record():
    """Сырая запись из точек видео устроена как запись корпуса: кисти, плечи, нос, середина губ, отношение сторон кадра."""
    x = np.random.default_rng(1).random((6, 553, 3)).astype(np.float32)
    raw = tochki.raw(dict(xyz=x, fps=25.0, width=1280, height=720))
    assert raw["aspect"] == 1280 / 720 and raw["fps"] == 25.0 and set(adapter.POINTS) <= set(raw)
    assert np.array_equal(raw["left"], x[:, 33:54]) and np.array_equal(raw["right"], x[:, 54:75])
    assert np.array_equal(raw["ls"], x[:, 11]) and np.array_equal(raw["rs"], x[:, 12])
    assert np.array_equal(raw["nose"], x[:, 75 + 4]) and np.allclose(raw["mouth"], (x[:, 75 + 13] + x[:, 75 + 14]) / 2)
    rec = adapter.prepare(raw)
    assert rec["rh"].shape == rec["lh"].shape == (6, 21, 3) and rec["dominant"] == "R"


def test_video_is_refused_for_other_weights(tmp_path):
    """Вход из видео строится только для весов, обученных на корпусе по каналам § 2.4 тем же кодом признаков."""
    video = tmp_path / "v.mp4"
    video.write_bytes(b"0")
    for cfg in (dict(data="synthetic"), dict(data="corpus", input="30")):
        with pytest.raises(SystemExit, match="вход из видео"):
            raspoznat.record(dict(cfg=cfg, run={}), str(video))
    with pytest.raises(SystemExit, match="код признаков"):
        raspoznat.record(dict(cfg=dict(data="corpus"), run=dict(corpus_version="x", prep_hash="другой")), str(video))


def test_model_file_is_checked(tmp_path, monkeypatch):
    """Файл модели с другой контрольной суммой не принимается: точки были бы не те, что в корпусе."""
    monkeypatch.setenv("T1034_HOLISTIC", str(tmp_path / "net.task"))
    with pytest.raises(SystemExit, match="нет файла модели"):
        tochki.model_path()
    (tmp_path / "net.task").write_bytes(b"0")
    with pytest.raises(SystemExit, match="контрольная сумма"):
        tochki.model_path()


@needs_model
def test_video_without_people_gives_frames_without_points(tmp_path, capsys):
    """Все кадры видео доходят до MediaPipe по порядку, время кадра берётся из контейнера; на пустых кадрах точек нет, и
    распознавание такое видео не принимает."""
    import cv2
    video = tmp_path / "pusto.mp4"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (320, 240))
    for _ in range(8):
        w.write(np.zeros((240, 320, 3), np.uint8))
    w.release()
    e = tochki.extract(video)
    assert e["xyz"].shape == (8, 553, 3) and np.isnan(e["xyz"]).all() and (e["width"], e["height"], e["fps"]) == (320, 240, 25.0)
    assert np.allclose(e["t_ms"], 40.0 * np.arange(8))
    assert len(tochki.extract(video, unmirror=True, max_frames=3)["xyz"]) == 3
    tochki.main([str(video)])
    assert "кадров 8" in capsys.readouterr().out
    m = dict(cfg=dict(data="corpus"), run=dict(corpus_version="x", prep_hash=adapter.prep_hash(SETTINGS)))
    with pytest.raises(SystemExit, match="не найдена ни одна кисть"):
        raspoznat.record(m, str(video))


@needs_corpus
def test_layout_is_the_layout_of_corpus_files():
    want = adapter._local()[0]["layouts"]["xyz"]
    assert {k: list(v) if isinstance(v, tuple) else v for k, v in tochki.LAYOUT.items()} == want


@needs_corpus
@needs_model
def test_video_of_corpus_record_reproduces_points_and_input(tmp_path):
    """Сверка п. 5 раздела 4 письма 0016 на первом видео списка и М2б: точки из видео записи корпуса равны точкам корпуса;
    вход, построенный из видео, равен входу из точек корпуса, поэтому и ответ по любым весам тот же."""
    cfg, root, _ = adapter._local()
    s = cfg["sverka"][0]
    with np.load(root / s["points"], allow_pickle=False) as z:
        ref, unmirror = z["xyz"], bool(json.loads(str(z["meta"])).get("unmirror"))
    c = tochki.compare(tochki.extract(root / s["video"], unmirror)["xyz"], ref)
    assert c["frames"][0] == c["frames"][1] > 0 and c["parts"] == 0 and c["max"] == 0.0
    rec_id = next(k for k, v in adapter.corpus().items() if v["path"] == root / s["points"] and v["a"] == 0 and v["b"] is None)
    version = adapter.version()["sha256"][:12]
    get, key = opyt.corpus_input(dict(cache=tmp_path), version)
    x, fps = raspoznat.video_input(dict(cfg=dict(data="corpus"), run=dict(corpus_version=version, prep_hash=key)), root / s["video"], unmirror)
    assert np.array_equal(x, get(rec_id)) and fps == adapter.corpus()[rec_id]["fps"]
