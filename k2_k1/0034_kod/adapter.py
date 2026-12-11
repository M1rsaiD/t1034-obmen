"""Адаптер к корпусу [30] и кэш признаков (письмо 0001: Д1, п. 5.1 и 5.2; Д4, п. 5.3).
Запуск: python adapter.py version | k0. Адаптер корпус только читает.
Где лежит корпус и как он хранится, записано в corpus.local.json; этот файл есть только на лабораторном ПК, и сведений о
корпусе в коде нет. В файле: root; clips — список записей версии; folds — списки фолдов; codes — коды исполнителей и
каналов; layouts — где в массиве точек плечи, кисти, нос и губы; points30 — точки входа [30]; expect — числа для проверок
на корпусе; sources — по началу идентификатора записи: index (опись с файлом точек на запись) или ann (разметка с файлом
точек и границами кадров), base, source, code, id; у открытых источников link — шаблон ссылки на видео, vid — выражение,
которое достаёт идентификатор видео из пути к нему, video — шаблон пути к файлу видео (по нему считается время в ссылке),
join — таблица источника с полями, которых нет в разметке.
Сырая запись read_raw: rec_id, unit_id, label, category, signer, source, fps, aspect (ширина кадра / высота);
right, left [T,21,d] — кисти так, как их назвал MediaPipe; ls, rs, nose, mouth [T,d]; NaN там, где точки не найдены."""
import argparse
import csv
import functools
import hashlib
import inspect
import json
import math
import os
import re
import subprocess
from collections import Counter
from pathlib import Path
from urllib.parse import quote

import numpy as np

import komponent_tajriba as kt

HERE = Path(__file__).resolve().parent
META = ("rec_id", "unit_id", "label", "category", "signer", "source")
POINTS = ("right", "left", "ls", "rs", "nose", "mouth")
CATEGORIES = ("so‘z", "lotin harfi", "kirill harfi", "raqam")
SOURCES = ("уроки", "словарь", "пилот")
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14),
         (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]   # первые четыре — большой палец
LOCAL = HERE / "corpus.local.json"


# ---------------------------------------------------------------- п. 5.1 и 5.2: чтение корпуса
def category(unit_id):
    """Категория единицы по имени класса корпуса: harf:<буква>, raqam:<цифра>, остальное — слова."""
    kind, _, v = unit_id.partition(":")
    if kind == "harf" and v:
        return CATEGORIES[2] if any(chr(0x400) <= ch <= chr(0x4FF) for ch in v) else CATEGORIES[1]
    return CATEGORIES[3] if kind == "raqam" and v else CATEGORIES[0]


def label(unit_id):
    kind, _, v = unit_id.partition(":")
    return v.upper() if kind == "harf" and v else v if kind == "raqam" and v else unit_id


def _local():
    cfg = json.loads(LOCAL.read_text(encoding="utf-8"))
    root = Path(cfg["root"])
    return cfg, root, lambda p: json.loads((root / p).read_text(encoding="utf-8"))


def _join(root, s):
    """Поля, которых нет в разметке источника, из его таблицы (join: file — файл с табуляцией, on — общее поле)."""
    j = s.get("join")
    if not j:
        return lambda r: r
    with open(root / j["file"], encoding="utf-8", newline="") as f:
        table = {x[j["on"]]: x for x in csv.DictReader(f, delimiter="\t")}
    return lambda r: {**table.get(str(r[j["on"]]), {}), **r}


@functools.lru_cache(maxsize=None)
def _frame_times(video):
    """Метки времени кадров файла видео по порядку показа, секунды (ffprobe)."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time", "-of", "csv=p=0", str(video)],
                         capture_output=True, text=True, check=True, timeout=600).stdout
    return np.sort([float(x.rstrip(",")) for x in out.split() if x.rstrip(",") not in ("", "N/A")])


def link(s, r, times=None):
    """Где открыто посмотреть запись (шаг 2 п. 5.4): шаблон link источника, заполненный полями строки разметки, и время
    записи в видео. В шаблоне, кроме полей строки: t — секунда начала, vid — часть пути к видео по выражению vid.
    times — метки времени кадров файла видео; без них время считается по номеру кадра и частоте кадров из разметки, и при
    неточной частоте такой счёт уходит на секунды.
    -> «ссылка м:сс–м:сс»; None, если шаблона нет или для него не хватает данных."""
    if "link" not in s:
        return None
    m = re.search(s["vid"], str(r.get("video_path", ""))) if "vid" in s else None
    a, b, fps = int(r["start_frame"]), int(r["end_frame"]), float(r["fps"])
    if ("vid" in s and not m) or (times is not None and not 0 <= a < b <= len(times)):   # кадров записи в файле видео нет
        return None
    t0, t1 = (times[a], times[b - 1]) if times is not None else (a / fps, b / fps)
    t0, t1 = int(t0), math.ceil(t1)
    try:
        url = s["link"].format(**{**r, "t": t0, "vid": m and m[1]})
    except KeyError:
        return None
    return f"{url} {t0 // 60}:{t0 % 60:02d}–{t1 // 60}:{t1 % 60:02d}"


@functools.lru_cache(maxsize=1)
def corpus():
    """Опись версии корпуса статьи [30]: {rec_id: запись}, в порядке корпуса. У записи, кроме полей п. 5.2, есть путь к
    файлу точек, границы кадров [a, b) в нём, исходный идентификатор (key) и строка разметки источника (row) или None.
    Нет кода исполнителя — signer = None."""
    cfg, root, read = _local()
    codes = read(cfg["codes"])
    with np.load(root / cfg["clips"], allow_pickle=False) as z:
        clips = json.loads(str(z["clips"]))
    tables, out, suspect = {}, {}, set(cfg.get("suspect", []))               # suspect: записи с вопросом к владельцу корпуса
    for c in clips:
        prefix, sid = c["sample_id"].split("/", 1)
        s = cfg["sources"].get(prefix) or cfg["sources"]["*"]
        if prefix not in tables and "index" in s:                          # опись: файл точек на запись, запись целиком
            index = root / s["index"]
            tables[prefix] = {r["sample_id"]: (index.parent / r["npz_relpath"], 0, None, s["fps"], None)
                              for r in map(json.loads, index.read_text(encoding="utf-8").splitlines())}
        elif prefix not in tables:                                         # разметка: файл точек и границы кадров в нём
            base, more = root / s["base"].format(prefix=prefix), _join(root, s)
            tables[prefix] = {s.get("id", "{sample_id}").format(**r): (base / r["keypoints_path"], int(r["start_frame"]), int(r["end_frame"]), float(r["fps"]), more(r))
                              for r in read(s["ann"].format(prefix=prefix))}
        path, a, b, fps, row = tables[prefix][sid]
        rec_id = f"{s.get('code') or codes['channels'][prefix]}/{sid}"
        out[rec_id] = dict(rec_id=rec_id, unit_id=c["gloss"], label=label(c["gloss"]), category=category(c["gloss"]),
                           signer=codes["signers"].get(c["signer_id"]), source=s["source"], fps=fps, path=path, a=a, b=b, key=c["sample_id"], suspect=rec_id in suspect, row=row)
    assert len(out) == len(clips), "идентификаторы записей повторяются"
    return out


def list_recordings():
    return [{k: e[k] for k in META + ("fps", "suspect")} for e in corpus().values()]


def link_of(rec_id):
    """Открытая ссылка на запись и время в видео (шаг 2 п. 5.4) или None. Если источник называет файл видео (video), время
    берётся из меток времени его кадров."""
    e = corpus()[rec_id]
    if e["row"] is None:
        return None
    cfg, root, _ = _local()
    prefix = e["key"].split("/", 1)[0]
    s = cfg["sources"].get(prefix) or cfg["sources"]["*"]
    video = root / s["base"].format(prefix=prefix) / s["video"].format(**e["row"]) if "video" in s else None
    return link(s, e["row"], None if video is None else _frame_times(video))


@functools.lru_cache(maxsize=2)
def _points(path):
    """Файл точек целиком: раскладка, точки [N, P, 3], ширина кадра / высота, было ли видео отражено обратно при
    извлечении. Записи из одного файла идут подряд, поэтому он читается один раз. Раскладка (layouts в corpus.local.json)
    выбирается по имени массива: номера точек плеч и носа, границы кистей, две точки губ."""
    layouts = _local()[0]["layouts"]
    with np.load(path, allow_pickle=False) as z:
        key = next(k for k in layouts if k in z.files)
        meta = json.loads(str(z["meta"]))
        return layouts[key], z[key], meta["width"] / meta["height"], bool(meta.get("unmirror"))


def read_raw(rec_id):
    e = corpus()[rec_id]
    L, xyz, aspect, unmirror = _points(e["path"])
    x = xyz[e["a"]:e["b"]]
    return dict({k: e[k] for k in META}, fps=e["fps"], aspect=aspect, unmirror=unmirror, mouth=x[:, L["lips"]].mean(axis=1),
                right=x[:, slice(*L["right"])], left=x[:, slice(*L["left"])], ls=x[:, L["ls"]], rs=x[:, L["rs"]], nose=x[:, L["nose"]])


def found(raw):
    """Доли кадров записи, в которых найдены правая и левая кисть."""
    return [float((~np.isnan(raw[k]).any(axis=(1, 2))).mean()) for k in ("right", "left")]


def lefties(rows, min_records=5):
    """Исполнители-левши (письмо 0010 консультанта_1): не меньше min_records одноручных записей, и больше половины из
    них левой рукой. rows: (исполнитель, доля кадров с правой кистью, доля кадров с левой). Одноручная запись: одна кисть
    найдена не меньше чем в половине кадров, другая меньше чем в десятой части. Записи без исполнителя не учитываются."""
    one = {}
    for signer, right, left in rows:
        if signer is not None and min(right, left) < 0.1 and max(right, left) >= 0.5:
            one.setdefault(signer, []).append(left > right)
    return {s for s, v in one.items() if len(v) >= min_records and sum(v) > len(v) / 2}


@functools.lru_cache(maxsize=1)
def left_handed():
    """Левши корпуса по правилу lefties. Для этого один раз читаются все записи версии."""
    return lefties((e["signer"], *found(read_raw(rec_id))) for rec_id, e in corpus().items())


def load_recording(rec_id):
    return prepare(read_raw(rec_id), left=corpus()[rec_id]["signer"] in left_handed())


def wrong_labels():
    """Записи, которых нет в проверке по спискам [30], хотя их единица есть в обучении фолда: метка признана неверной.
    В опытах они остаются в обучении и не оцениваются (письмо 0010 консультанта_1, как в [30])."""
    c, out = corpus(), set()
    for signer, f in folds().items():
        seen, test = {c[i]["unit_id"] for i in f["train"]}, set(f["test"])
        out |= {i for i, e in c.items() if e["signer"] == signer and i not in test and e["unit_id"] in seen}
    return out


def reset():
    """Забыть прочитанное: корпус, файлы точек, точки входа [30], левшей. Нужно тестам, которые подменяют LOCAL."""
    for f in (corpus, _points, _points30, left_handed):
        f.cache_clear()


def version():
    """Идентификатор версии корпуса (п. 5.1.2): число записей и единиц, sha256 отсортированного списка исходных идентификаторов."""
    ids = sorted(e["key"] for e in corpus().values())
    return dict(records=len(ids), units=len({e["unit_id"] for e in corpus().values()}),
                sha256=hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest())


LIP30 = 15                                                                # место точки нижней губы среди 118 точек входа [30]


def features30(x, max_len=384):
    """Д3, вход по способу [30]. x [T, 118, 2]: точки в долях кадра, NaN там, где часть тела не найдена. Кадры без единой
    точки убираются. Центр — среднее точки нижней губы по кадрам (нет точки — 0,5). Масштаб — стандартное отклонение всех
    точек вокруг центра, отдельно по x и y, одно на запись. Берутся первые max_len кадров; к значениям дописываются
    разность со следующим кадром и разность через кадр; NaN -> 0. -> [T, 708]. Порядок счёта — как в существующей реализации."""
    x = x[~np.isnan(x).all(axis=(1, 2))]
    if not len(x):
        x = np.full((1,) + x.shape[1:], np.nan, np.float32)                # пустая запись — один кадр без точек
    with np.errstate(invalid="ignore", divide="ignore"):
        lip = x[:, LIP30]
        n = (~np.isnan(lip)).sum(axis=0)
        center = np.where(n > 0, np.nansum(lip, axis=0) / np.maximum(n, 1), np.float32(0.5)).astype(np.float32)
        d = x - center
        scale = np.sqrt(np.nansum(d * d, axis=(0, 1)) / (~np.isnan(d)).sum(axis=(0, 1))).astype(np.float32)
        x = (d / scale)[:max_len]
    dx, dx2 = np.zeros_like(x), np.zeros_like(x)
    dx[:-1], dx2[:-2] = x[1:] - x[:-1], x[2:] - x[:-2]
    T = len(x)
    return np.nan_to_num(np.concatenate([x.reshape(T, -1), dx.reshape(T, -1), dx2.reshape(T, -1)], axis=1), nan=0.0).astype(np.float32)


@functools.lru_cache(maxsize=1)
def _points30():
    """Точки входа [30] для всех записей версии: 118 точек на кадр (файл points30 из corpus.local.json).
    -> (номер записи по rec_id, границы записей, точки). Читается целиком: около 0,7 ГБ памяти."""
    cfg, root, _ = _local()
    with np.load(root / cfg["points30"], allow_pickle=False) as z:
        keys, off, xy = [c["sample_id"] for c in json.loads(str(z["clips"]))], z["offsets"], z["xy"]
    assert keys == [e["key"] for e in corpus().values()], "точки входа [30] собраны по другому списку записей"
    return {rec_id: i for i, rec_id in enumerate(corpus())}, off, xy


def input30(rec_id):
    index, off, xy = _points30()
    return features30(xy[off[index[rec_id]]:off[index[rec_id] + 1]])


def folds():
    """Списки фолдов [30] без изменений: {код тестового исполнителя: {"train": [...], "test": [...]}}, записи — по rec_id.
    Часть «val» списков возвращается в обучение."""
    cfg, _, read = _local()
    code, rid = read(cfg["codes"])["signers"], {e["key"]: k for k, e in corpus().items()}
    return {code[s]: dict(train=[rid[i] for i in v["val"] + v["train"]], test=[rid[i] for i in v["test"]]) for s, v in read(cfg["folds"])["folds"].items()}


# ---------------------------------------------------------------- п. 5.2: приведение записи
def shoulder_width(ls, rs):
    both = ~np.isnan(ls).any(axis=1) & ~np.isnan(rs).any(axis=1)
    s = float(np.median(np.linalg.norm(ls[both] - rs[both], axis=1))) if both.any() else 0.0
    return s if s > 0 else 1.0                                             # без плеч пути двух кистей сравниваются в одних единицах


def wrist_path(hand, sigma=1.0):
    """Длина пути запястья: сумма смещений между соседними найденными кадрами, в ширинах плеч (п. 5.2.3)."""
    w = hand[:, 0][~np.isnan(hand[:, 0]).any(axis=1)]
    return float(np.linalg.norm(np.diff(w, axis=0), axis=1).sum() / sigma)


def prepare(raw, left=False):
    """Сырая запись -> словарь п. 5.2: изотропные координаты; ведущая рука всегда rh. Ведущую руку задаёт исполнитель, а
    не запись (письмо 0010 консультанта_1): left=True — исполнитель левша, запись зеркалируется. paths — пути запястий
    правой и левой кисти в ширинах плеч; на выбор руки они не влияют и оставлены для сверки рук."""
    a = float(raw["aspect"])
    p = {k: np.array(raw[k], dtype=np.float32) for k in POINTS}           # копии: сырые массивы не меняются
    for v in p.values():
        v[..., 0] *= a                                                     # x в долях высоты кадра (п. 5.2.1)
        if v.shape[-1] == 3:
            v[..., 2] *= a                                                 # z у MediaPipe задана в масштабе x
    sigma = shoulder_width(p["ls"], p["rs"])
    paths = wrist_path(p["right"], sigma), wrist_path(p["left"], sigma)   # правая и левая, как их назвал MediaPipe
    if left:                                                               # x -> ширина/высота − x; кисти и плечи меняются местами
        for v in p.values():
            v[..., 0] = a - v[..., 0]
        p.update(right=p["left"], left=p["right"], ls=p["rs"], rs=p["ls"])
    return dict({k: raw[k] for k in META}, fps=float(raw["fps"]), rh=p["right"], lh=p["left"], ls=p["ls"], rs=p["rs"],
                nose=p["nose"], mouth=p["mouth"], dominant="L" if left else "R", d=p["right"].shape[2], paths=paths)


def check(rec):
    """Проверки записи из п. 5.2 -> список замечаний (пустой, если всё в порядке)."""
    T, d, bad = len(rec["rh"]), rec["d"], []
    if T == 0:
        bad.append("нет кадров")
    for k, shape in (("rh", (T, 21, d)), ("lh", (T, 21, d)), ("ls", (T, d)), ("rs", (T, d)), ("nose", (T, d)), ("mouth", (T, d))):
        if rec[k].shape != shape:
            bad.append(f"{k}: форма {rec[k].shape}, нужна {shape}")
        if np.isinf(rec[k]).any():
            bad.append(f"{k}: бесконечность")
    for ok, msg in ((d in (2, 3), f"размерность координат {d}"), (rec["category"] in CATEGORIES, f"категория {rec['category']!r}"),
                    (rec["source"] in SOURCES, f"источник {rec['source']!r}"), (rec["fps"] > 0, f"частота кадров {rec['fps']}"),
                    (rec["dominant"] in ("R", "L"), f"ведущая рука {rec['dominant']!r}")):
        if not ok:
            bad.append(msg)
    return bad


# ---------------------------------------------------------------- отчёт К-0: сводка без точек
def record_row(rec):
    """Строка сводки на запись: только числа и коды. Кадр «без кисти» — в нём нет хотя бы одной её точки."""
    gone = lambda k: np.isnan(rec[k]).any(axis=tuple(range(1, rec[k].ndim)))
    lead, second, T = gone("rh"), gone("lh"), len(rec["rh"])
    return dict({k: rec[k] for k in ("rec_id", "unit_id", "category", "source", "signer", "fps", "d", "dominant")}, frames=T,
                seconds=T / rec["fps"], no_lead=int(lead.sum()), no_second=int(second.sum()),
                no_shoulders=int((gone("ls") | gone("rs")).sum()), no_hand=bool((lead & second).all()), left_path=rec["paths"][1] > rec["paths"][0],
                problems="; ".join(check(rec)))


def aggregate(rows, by):
    """Сводка по группам (источник или исполнитель) и строка «всего»: доли кадров без ведущей кисти, без второй кисти,
    без плеч; доли записей, где путь левого запястья больше пути правого (share_left), записей, зеркалированных как записи
    левши (share_mirrored), записей без кисти во всех кадрах и записей из видео, отражённых обратно при извлечении точек."""
    out = []
    for g in sorted({str(r[by]) for r in rows}) + ["всего"]:
        part = [r for r in rows if g == "всего" or str(r[by]) == g]
        frames = sum(r["frames"] for r in part)
        out.append(dict(group=g, records=len(part), units=len({r["unit_id"] for r in part}), frames=frames,
                        **{f"share_{k}": sum(r[k] for r in part) / frames for k in ("no_lead", "no_second", "no_shoulders")},
                        share_left=sum(r["left_path"] for r in part) / len(part), share_mirrored=sum(r["dominant"] == "L" for r in part) / len(part),
                        share_no_hand=sum(r["no_hand"] for r in part) / len(part),
                        share_unmirror=sum(bool(r.get("unmirror")) for r in part) / len(part)))
    return out


def spread(rows, key):
    """Распределение длины записей (кадры или секунды): наименьшее, квартили, 99-й процентиль, наибольшее."""
    x = np.array([r[key] for r in rows], float)
    return dict(zip(("min", "q25", "median", "q75", "p99", "max"), np.percentile(x, [0, 25, 50, 75, 99, 100]).tolist()))


# ---------------------------------------------------------------- п. 5.5.6: один фрагмент видео под разными идентификаторами
def frame_keys(raw, digits=4):
    """Ключи кадров записи: округлённые координаты всех точек кадра. Кадры без единой точки пропускаются."""
    x = np.concatenate([np.asarray(raw[k], np.float32).reshape(len(raw["right"]), -1) for k in POINTS], axis=1)
    return {hash((np.round(r, digits) + 0.0).tobytes()) for r in x[~np.isnan(x).all(axis=1)]}


def shared_frames(keys, min_frames=5):
    """keys: {rec_id: ключи кадров} -> [(запись, запись, число общих кадров)] для пар, у которых общих кадров не меньше
    min_frames. Находит только совпадение точек с точностью округления: повторное извлечение с другими настройками не найдёт."""
    owners, pairs = {}, Counter()
    for rec, ks in keys.items():
        for k in ks:
            owners.setdefault(k, []).append(rec)
    for recs in owners.values():
        pairs.update((a, b) for i, a in enumerate(recs) for b in recs[i + 1:])
    return sorted(((a, b, n) for (a, b), n in pairs.items() if n >= min_frames), key=lambda t: (-t[2], t[0], t[1]))


# ---------------------------------------------------------------- п. 5.2: рисунок кистей для просмотра глазами
def draw_hands(shapes, path, cols=5, cell=140):
    """shapes: [(подпись, q[21, d])] — кисть в канонической системе (после hand_frame или hand_frame_2d).
    Пишет SVG: пальцы вверх, большой палец выделен цветом. Файл остаётся на лабораторном ПК."""
    rows, out = -(-len(shapes) // cols), []
    for i, (name, q) in enumerate(shapes):
        across, along = (q[:, 1], q[:, 0]) if q.shape[1] == 3 else (q[:, 0], q[:, 1])
        x, y = (i % cols + 0.5 + across / 3.6) * cell, (i // cols + 0.8 - along / 3.6) * cell   # один масштаб по обеим осям
        out.append(f'<text x="{(i % cols + 0.05) * cell:.0f}" y="{(i // cols + 0.97) * cell:.0f}" font-size="10">{name}</text>')
        out += [f'<line x1="{x[a]:.1f}" y1="{y[a]:.1f}" x2="{x[b]:.1f}" y2="{y[b]:.1f}" stroke="{"#c0392b" if j < 4 else "#2c3e50"}" stroke-width="2"/>'
                for j, (a, b) in enumerate(BONES)]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{cols * cell}" height="{rows * cell}" style="background:#fff">'
                          + "".join(out) + "</svg>", encoding="utf-8")


# ---------------------------------------------------------------- п. 5.3: кэш признаков
CODE = (kt.impute, kt.hand_frame, kt.hand_frame_2d, kt.channels, kt._hand, kt._place, kt.features, shoulder_width, wrist_path, prepare, lefties, found)


def prep_hash(settings):
    """Хэш настроек обработки: параметры (max_gap, two, версия корпуса) и текст функций, которые считают признаки.
    Правка любой из этих функций меняет хэш, и старый кэш перестаёт использоваться."""
    code = "".join(inspect.getsource(f) for f in CODE)
    return hashlib.sha256((json.dumps(settings, sort_keys=True, ensure_ascii=False) + code).encode("utf-8")).hexdigest()[:16]


def feature_cache(settings, load=load_recording, root=HERE / "cache"):
    """-> (функция rec_id -> признаки, хэш настроек). Признаки считаются один раз на запись и лежат в root/<хэш>/."""
    key = prep_hash(settings)

    def get(rec_id):
        path = Path(root) / key / (quote(str(rec_id), safe="") + ".npy")
        if path.exists():
            return np.load(path)
        F = kt.features(load(rec_id), max_gap=settings["max_gap"], two=settings["two"], place2d=settings.get("place2d", False))
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, F)
        os.replace(tmp, path)                                              # прерванная запись не оставит половину файла
        return F

    return get, key


# ---------------------------------------------------------------- отчёт К-0
def palm_spread(raw, scale):
    """Разброс длины ладони (точки 0 и 9) по кадрам записи: стандартное отклонение / среднее. У жёсткой кисти он мал,
    если масштабы осей согласованы. scale — множители x, y, z; кисть берётся та, что найдена в большем числе кадров."""
    hand = max((raw["right"], raw["left"]), key=lambda h: (~np.isnan(h).any(axis=(1, 2))).sum())
    hand = hand[~np.isnan(hand).any(axis=(1, 2))]
    size = np.linalg.norm((hand[:, 9] - hand[:, 0]) * scale, axis=1)
    return float(size.std() / size.mean()) if len(size) >= 8 else float("nan")


def hand_table(rows):
    """Сверка рук (п. 5.2.4) по исполнителям. Одноручные записи (одна кисть найдена не меньше чем в половине кадров,
    другая меньше чем в десятой части) показывают, какой рукой человек работает. У двуручных (обе найдены не меньше чем
    в половине кадров) видно, как часто правило «больший путь запястья» выбирает левую и как часто пути кистей близки
    (различаются меньше чем на четверть). Последние столбцы: единицы с двумя и более записями одного исполнителя и доля
    тех из них, у которых ведущая рука в разных записях разная."""
    share = lambda xs, f: sum(map(f, xs)) / len(xs) if xs else float("nan")
    longer = lambda r: r["paths"][1] > r["paths"][0]                       # путь левого запястья больше
    out = []
    for g in sorted({r["signer"] for r in rows}) + ["всего"]:
        part = [r for r in rows if g in ("всего", r["signer"])]
        one = [r for r in part if min(r["found"]) < 0.1 and max(r["found"]) >= 0.5]
        two = [r for r in part if min(r["found"]) >= 0.5]
        units = {}
        for r in part:
            units.setdefault((r["signer"], r["unit_id"]), []).append(longer(r))
        many = [v for (who, _), v in units.items() if len(v) > 1 and who != "нет"]
        out.append([g, len(one), share(one, lambda r: r["found"][1] > r["found"][0]), len(two), share(two, longer), share(two, lambda r: max(r["paths"]) < 1.25 * min(r["paths"])),
                    len(many), share(many, lambda v: len(set(v)) > 1)])
    return out


def k0(out=HERE / "reports", n_draw=20, seed=0):
    """Отчёт К-0 (п. 5.1, 5.2, 5.5.6): таблицы сводных чисел в out/tables, идентификатор версии в out/K-0_versiya.json.
    Рисунок кистей и список пар записей с общими кадрами пишутся в out/figures и остаются на лабораторном ПК."""
    from razmetka import write_csv
    out, cfg = Path(out), _local()[0]
    rows, keys, cv = [], {}, []
    for r in list_recordings():
        raw = read_raw(r["rec_id"])
        rec = prepare(raw, left=r["signer"] in left_handed())
        rows.append(dict(record_row(rec), unmirror=raw["unmirror"], signer=r["signer"] or "нет", paths=rec["paths"], found=found(raw)))
        keys[r["rec_id"]] = frame_keys(raw)
        a = raw["aspect"]
        if abs(a - 1) > 0.01:                                              # при квадратном кадре множитель ничего не меняет
            cv.append([palm_spread(raw, s) for s in ([a, 1, 0], [a, 1, 1], [a, 1, a])])
    for by in ("source", "signer", "category"):
        table = aggregate(rows, by)
        write_csv(out / "tables" / f"K-0_by_{by}.csv", list(table[0]), [list(t.values()) for t in table])
    write_csv(out / "tables" / "K-0_spread.csv", ["показатель", "min", "q25", "median", "q75", "p99", "max"],
              [[k, *spread(rows, k).values()] for k in ("frames", "seconds", "fps")])
    cv = np.array(cv)
    cv = cv[np.isfinite(cv).all(axis=1)]
    write_csv(out / "tables" / "K-0_z.csv", ["координаты", "записей", "медиана разброса длины ладони", "доля записей, где разброс меньше, чем в предыдущей строке"],
              [[name, len(cv), float(np.median(cv[:, j])), float((cv[:, j] < cv[:, j - 1]).mean()) if j else ""]
               for j, name in enumerate(("x, y (2D)", "x, y, z; z без множителя", "x, y, z; z в масштабе x"))])
    one = [r for r in rows if min(r["found"]) < 0.1 and max(r["found"]) >= 0.5]                # одноручные записи, как в hand_table
    write_csv(out / "tables" / "K-0_mirror.csv", ["исполнитель", "видео отражено обратно при извлечении", "записей", "одноручных записей", "из них левой рукой"],
              [[s, u, sum(r["signer"] == s and r["unmirror"] == u for r in rows), len(part), sum(r["found"][1] > r["found"][0] for r in part) / len(part) if part else ""]
               for s, u in sorted({(r["signer"], r["unmirror"]) for r in rows}) for part in [[r for r in one if r["signer"] == s and r["unmirror"] == u]]])
    write_csv(out / "figures" / "K-0_records.csv", [k for k in rows[0] if k != "problems"], [[r[k] for k in r if k != "problems"] for r in rows])
    write_csv(out / "tables" / "K-0_hands.csv", ["исполнитель", "одноручных записей", "из них левой рукой", "двуручных записей", "из них ведущая левая",
                                                  "из них пути кистей близки", "единиц с 2+ записями исполнителя", "из них с разной ведущей рукой"], hand_table(rows))
    by, who = {r["rec_id"]: r for r in rows}, lambda a, b: "исполнитель неизвестен" if "нет" in (a, b) else "один исполнитель" if a == b else "разные исполнители"
    pairs = shared_frames(keys)
    kinds = Counter((by[a]["source"], by[b]["source"], "одна единица" if by[a]["unit_id"] == by[b]["unit_id"] else "разные единицы",
                     who(by[a]["signer"], by[b]["signer"])) for a, b, _ in pairs)
    write_csv(out / "tables" / "K-0_leaks.csv", ["источник 1", "источник 2", "единицы", "исполнители", "пар записей"], [[*k, n] for k, n in sorted(kinds.items())])
    write_csv(out / "figures" / "K-0_leak_pairs.csv", ["запись 1", "запись 2", "общих кадров"], pairs)
    f = folds()
    write_csv(out / "tables" / "K-0_folds.csv", ["исполнитель", "записей исполнителя", "обучение", "проверка", "единиц в проверке"],
              [[s, sum(r["signer"] == s for r in rows), len(v["train"]), len(v["test"]), len({by[i]["unit_id"] for i in v["test"]})] for s, v in sorted(f.items())])
    rng, shapes = np.random.default_rng(seed), []
    for i in rng.permutation(len(rows)):                                    # случайные записи, первый кадр с ведущей кистью
        if len(shapes) == n_draw:
            break
        rec = load_recording(rows[i]["rec_id"])
        have = ~np.isnan(rec["rh"]).any(axis=(1, 2))
        if have.any():
            shapes.append((f"{len(shapes) + 1}: {rec['source']}, {rec['dominant']}", kt.hand_frame(rec["rh"][have][:1].astype(float))[0][0]))
    draw_hands(shapes, out / "figures" / "K-0_kisti.svg")
    ver = dict(version(), passport=cfg.get("passport"), built=cfg.get("built"), d=sorted({r["d"] for r in rows}),
               problems=sum(bool(r["problems"]) for r in rows), shared_frame_pairs=len(pairs))
    (out / "K-0_versiya.json").write_text(json.dumps(ver, ensure_ascii=False, indent=1), encoding="utf-8")
    return ver


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("version", "k0"))
    a = ap.parse_args(argv)
    if a.cmd == "k0":
        print(json.dumps(k0(), ensure_ascii=False))
        return
    v, saved = version(), json.loads((HERE / "reports" / "K-0_versiya.json").read_text(encoding="utf-8"))
    same = all(saved[k] == v[k] for k in v)
    print(f"версия {'совпала' if same else 'НЕ совпала с reports/K-0_versiya.json'}: {v['records']} записей, {v['units']} единица, sha256 {v['sha256'][:16]}…")
    raise SystemExit(0 if same else 1)


if __name__ == "__main__":
    main()
