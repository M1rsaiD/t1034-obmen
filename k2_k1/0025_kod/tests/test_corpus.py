"""Проверки адаптера на корпусе статьи [30] (п. 5.1 и 5.2 письма 0001). Идут только на лабораторном ПК: без файла
corpus.local.json пропускаются. Ожидаемые числа записаны в этом файле (ключ expect), в коде их нет."""
import importlib.util
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

import adapter

pytestmark = pytest.mark.skipif(not adapter.LOCAL.exists(), reason="корпус есть только на лабораторном ПК")


@pytest.fixture(scope="module")
def cfg():
    return json.loads(adapter.LOCAL.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def recs():
    adapter.reset()
    return adapter.list_recordings()


def test_version_matches_passport(recs, cfg):
    want, v = cfg["expect"], adapter.version()
    assert v["records"] == len(recs) == len({r["rec_id"] for r in recs}) == want["records"]
    assert v["units"] == len({r["unit_id"] for r in recs}) == want["units"]
    assert Counter(r["source"] for r in recs) == want["by_source"] and {r["category"] for r in recs} == set(adapter.CATEGORIES)
    assert len({r["signer"] for r in recs} - {None}) == want["signers"] and sum(r["signer"] is None for r in recs) == want["no_signer"]


def test_every_recording_reads_and_matches_points_of_30(recs, cfg):
    """Каждая запись читается; формы согласованы, бесконечностей нет; число кадров, кадры с найденной кистью и её
    координаты x, y те же, что в данных, на которых получены числа [30]."""
    with np.load(Path(cfg["root"]) / cfg["clips"], allow_pickle=False) as z:
        off, xy, present = z["offsets"], z["xy"], z["present"]
    bad, worst = [], 0.0
    for i, r in enumerate(recs):
        raw = adapter.read_raw(r["rec_id"])
        seg, have = xy[off[i]:off[i + 1]].astype(np.float32), present[off[i]:off[i + 1]]
        if adapter.check(adapter.prepare(raw)) or len(raw["right"]) != len(seg):
            bad.append(r["rec_id"])
            continue
        for k, (a, b, part) in cfg["expect"]["cache_hands"].items():
            m = have[:, part]
            if not np.array_equal(m, ~np.isnan(raw[k]).any(axis=(1, 2))):
                bad.append(r["rec_id"])
            elif m.any():
                worst = max(worst, float(np.abs(raw[k][m][..., :2] - seg[m][:, a:b]).max()))
    assert not bad and worst < 1e-3                                           # точность хранения сверяемых данных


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


def test_fold_lists_of_30(recs, cfg):
    """Списки фолдов [30]: обучение фолда — все записи остальных исполнителей; числа фолдов и проверочных записей — из expect."""
    f, by = adapter.folds(), {r["rec_id"]: r["signer"] for r in recs}
    assert len(f) == cfg["expect"]["folds"] and None not in f
    for signer, v in f.items():
        assert not set(v["train"]) & set(v["test"]) and {by[i] for i in v["test"]} == {signer}
        assert sorted(v["train"]) == sorted(i for i, s in by.items() if s != signer)
    assert sum(len(v["test"]) for v in f.values()) == cfg["expect"]["test_records"]


def test_features_on_corpus(recs, cfg, tmp_path):
    """Признаки § 2.4 на записях корпуса: без NaN и бесконечностей, по кадру на кадр записи; кэш отдаёт то же самое."""
    get, key = adapter.feature_cache(dict(max_gap=8, two=True, place2d=True, corpus=adapter.version()["sha256"][:12]), root=tmp_path)
    some = [recs[i]["rec_id"] for i in cfg["expect"]["some"]]
    first = {r: get(r) for r in some}
    for r, F in first.items():
        assert F.shape == (len(adapter.read_raw(r)["right"]), 160) and np.isfinite(F).all()   # место в плоскости кадра (письмо 0010)
    assert all(np.array_equal(get(r), F) for r, F in first.items()) and len(list((tmp_path / key).iterdir())) == len(some)


def test_input_of_30_matches_existing_implementation(recs, cfg):
    """Д3: вход по способу [30] совпадает с существующей реализацией на 10 записях с точностью 1e-5. Существующая
    реализация подключается файлом local/input30_reference.py, который есть только на лабораторном ПК."""
    spec = importlib.util.spec_from_file_location("input30_reference", adapter.HERE / "local" / "input30_reference.py")
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    assert ref.constants() == dict(lip=adapter.LIP30, channels=708, max_len=384)
    with np.load(Path(cfg["root"]) / cfg["points30"], allow_pickle=False) as z:
        off, xy, absent = z["offsets"], z["xy"], z["absent"]
    worst, ten = 0.0, cfg["expect"]["ten"]
    for i in ten:
        want = ref.reference(xy[off[i]:off[i + 1]], absent[off[i]:off[i + 1]])
        got = adapter.input30(recs[i]["rec_id"])
        assert got.shape == want.shape and got.shape[1] == 708
        worst = max(worst, float(np.abs(got - want).max()))
    assert worst < 1e-5 and len(ten) == 10 and len({recs[i]["source"] for i in ten}) == cfg["expect"]["ten_sources"]


def test_signer_rules_of_letter_0010(recs, cfg):
    """Письмо 0010: левшей по правилу нет, записи не зеркалируются; записи с неверной меткой и записи с вопросом к
    владельцу корпуса найдены; их число — из expect."""
    want = cfg["expect"]
    assert sorted(adapter.left_handed()) == want["left_handed"] and adapter.load_recording(recs[0]["rec_id"])["dominant"] == "R"
    wrong = adapter.wrong_labels()
    assert len(wrong) == want["wrong"] and wrong <= {r["rec_id"] for r in recs} and all(i not in f["test"] for i in wrong for f in adapter.folds().values())
    assert sum(r["suspect"] for r in recs) == want["suspect"]


def test_open_links(recs, cfg):
    """Шаг 2 п. 5.4: у записей открытых источников есть ссылка и время, у записей источника «пилот» ссылки нет. Время берётся
    из меток времени кадров видео: у проверочных записей (expect) оно известно из независимого расчёта."""
    import re
    first = {}
    for r in recs:
        first.setdefault(r["rec_id"].split("/")[0], r)
    for r in first.values():                                                   # первая запись каждого источника
        got = adapter.link_of(r["rec_id"])
        assert (got is None) == (r["source"] == adapter.SOURCES[2])
        assert got is None or re.fullmatch(r"https://\S+ \d+:\d\d–\d+:\d\d", got)
    want = cfg["expect"]["link_times"]
    assert len(want) >= 3 and all(adapter.link_of(i).endswith(" " + t) for i, t in want.items())
    src = lambda e: cfg["sources"].get(e["key"].split("/", 1)[0]) or cfg["sources"]["*"]
    built = Counter(e["source"] for e in adapter.corpus().values() if e["row"] is not None and adapter.link(src(e), e["row"]))
    assert built == {k: n for k, n in cfg["expect"]["by_source"].items() if k != adapter.SOURCES[2]}   # ссылка строится у каждой открытой записи
