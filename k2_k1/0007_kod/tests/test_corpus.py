"""Проверки адаптера на корпусе статьи [30] (п. 5.1 и 5.2 письма 0001). Идут только на лабораторном ПК: без файла
corpus.local.json пропускаются. Числа паспорта взяты из [30]: 7 815 записей, 3 531 единица, десять исполнителей в проверке."""
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

import adapter

pytestmark = pytest.mark.skipif(not adapter.LOCAL.exists(), reason="корпус есть только на лабораторном ПК")


@pytest.fixture(scope="module")
def recs():
    adapter.corpus.cache_clear()
    return adapter.list_recordings()


def test_version_matches_passport(recs):
    v = adapter.version()
    assert v["records"] == len(recs) == 7815 and v["units"] == len({r["unit_id"] for r in recs}) == 3531
    assert Counter(r["source"] for r in recs) == {"уроки": 5746, "словарь": 1747, "пилот": 322}
    assert len({r["signer"] for r in recs} - {None}) == 12 and sum(r["signer"] is None for r in recs) == 1822
    assert {r["category"] for r in recs} == set(adapter.CATEGORIES) and len({r["rec_id"] for r in recs}) == 7815


def test_every_recording_reads_and_matches_cache_of_30(recs):
    """Каждая запись читается; формы согласованы, бесконечностей нет; число кадров, кадры с найденной кистью и её
    координаты x, y те же, что в кэше Т6435, на котором получены числа [30]."""
    cfg = json.loads(adapter.LOCAL.read_text(encoding="utf-8"))
    with np.load(Path(cfg["root"]) / cfg["clips"], allow_pickle=False) as z:
        off, xy, present = z["offsets"], z["xy"], z["present"]
    bad, worst = [], 0.0
    for i, r in enumerate(recs):
        raw = adapter.read_raw(r["rec_id"])
        seg, have = xy[off[i]:off[i + 1]].astype(np.float32), present[off[i]:off[i + 1]]
        if adapter.check(adapter.prepare(raw)) or len(raw["right"]) != len(seg):
            bad.append(r["rec_id"])
            continue
        for k, cols, part in (("left", slice(6, 27), 1), ("right", slice(27, 48), 2)):
            m = have[:, part]
            if not np.array_equal(m, ~np.isnan(raw[k]).any(axis=(1, 2))):
                bad.append(r["rec_id"])
            elif m.any():
                worst = max(worst, float(np.abs(raw[k][m][..., :2] - seg[m][:, cols]).max()))
    assert not bad and worst < 1e-3                                           # кэш хранит float16


def test_reference_points_are_where_expected(recs):
    """Раскладки точек: левое плечо человека на кадре правее правого; нос выше рта; рот выше плеч и между ними."""
    rng, votes = np.random.default_rng(0), []
    for i in rng.choice(len(recs), 300, replace=False):
        raw = adapter.read_raw(recs[i]["rec_id"])
        ok = ~np.isnan(raw["ls"]).any(axis=1) & ~np.isnan(raw["nose"]).any(axis=1)
        if ok.any():
            ls, rs, nose, mouth = (np.median(raw[k][ok], axis=0) for k in ("ls", "rs", "nose", "mouth"))
            votes.append((ls[0] > rs[0], nose[1] < mouth[1], mouth[1] < min(ls[1], rs[1]), rs[0] < mouth[0] < ls[0]))
    assert len(votes) > 250 and np.mean(votes, axis=0).min() > 0.97


def test_fold_lists_of_30(recs):
    """Списки фолдов [30]: десять исполнителей; обучение фолда — все записи остальных; проверочных записей 4 084."""
    f, by = adapter.folds(), {r["rec_id"]: r["signer"] for r in recs}
    assert len(f) == 10 and None not in f
    for signer, v in f.items():
        assert not set(v["train"]) & set(v["test"]) and {by[i] for i in v["test"]} == {signer}
        assert sorted(v["train"]) == sorted(i for i, s in by.items() if s != signer)
    assert sum(len(v["test"]) for v in f.values()) == 4084


def test_features_on_corpus(recs, tmp_path):
    """Признаки § 2.4 на записях корпуса: 165 значений на кадр, без NaN и бесконечностей; кэш отдаёт то же самое."""
    get, key = adapter.feature_cache(dict(max_gap=8, two=True, corpus=adapter.version()["sha256"][:12]), root=tmp_path)
    some = [recs[i]["rec_id"] for i in (0, 1, 400, 3000, 6000, 7000, 7700, 7814)]
    first = {r: get(r) for r in some}
    for r, F in first.items():
        assert F.shape == (len(adapter.read_raw(r)["right"]), 165) and np.isfinite(F).all()
    assert all(np.array_equal(get(r), F) for r, F in first.items()) and len(list((tmp_path / key).iterdir())) == len(some)


def test_input_of_30_matches_existing_implementation(recs):
    """Д3: вход по способу [30] совпадает с существующей реализацией Т6435 на 10 записях с точностью 1e-5.
    Реализация Т6435 только читается: её файл загружается как модуль без записи байт-кода."""
    cfg = json.loads(adapter.LOCAL.read_text(encoding="utf-8"))
    spec = importlib.util.spec_from_file_location("input_of_30", Path(cfg["root"]) / cfg["input30_code"])
    their, keep = importlib.util.module_from_spec(spec), sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(their)
    finally:
        sys.dont_write_bytecode = keep
    assert their.LOCAL[their.REF_POINT] == adapter.LIP30 and their.CHANNELS == 708 and their.MAX_LEN == 384
    with np.load(Path(cfg["root"]) / cfg["points30"], allow_pickle=False) as z:
        off, xy, absent = z["offsets"], z["xy"], z["absent"]
    worst = 0.0
    for i in (0, 5, 321, 322, 1500, 3000, 5992, 5993, 7600, 7814):           # пилот, уроки, словари, канал с авторазметкой
        want = their.preprocess(their.filter_nans(xy[off[i]:off[i + 1]], absent[off[i]:off[i + 1]])[0])
        got = adapter.input30(recs[i]["rec_id"])
        assert got.shape == want.shape and got.shape[1] == 708
        worst = max(worst, float(np.abs(got - want).max()))
    assert worst < 1e-5
    assert len({recs[i]["source"] for i in (0, 322, 5993, 7600, 7814)}) == 3
