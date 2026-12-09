"""Адаптер к корпусу [30] и кэш признаков (письмо 0001: Д1, п. 5.1 и 5.2; Д4, п. 5.3).
Запуск: python adapter.py version | k0. Адаптер корпус только читает.
Где лежит корпус и из каких файлов он читается, записано в corpus.local.json; этот файл есть только на лабораторном ПК.
В нём: root; clips — список записей версии [30]; folds — списки фолдов; codes — коды исполнителей и каналов;
points30 — точки входа [30] (118 точек на кадр); input30_code — файл реализации входа [30] в Т6435, нужен только тесту;
sources — по началу идентификатора записи: index (опись записей с файлом точек на запись) или ann (разметка с файлом
точек урока и границами кадров), base, source, code, id. Имён людей и наборов в коде нет: они приходят из этих файлов.
Сырая запись read_raw: rec_id, unit_id, label, category, signer, source, fps, aspect (ширина кадра / высота);
right, left [T,21,d] — кисти так, как их назвал MediaPipe; ls, rs, nose, mouth [T,d]; NaN там, где точки не найдены."""
import argparse
import functools
import hashlib
import inspect
import json
import os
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
# Раскладки точек в файлах корпуса: полный вывод извлечения (553 точки: поза, левая кисть, правая кисть, лицо) и
# сокращённый (85 точек). Плечи — точки позы 11 и 12; нос — точка лица 4; рот — середина точек лица 13 и 14.
LAYOUT = {"xyz": dict(ls=11, rs=12, left=slice(33, 54), right=slice(54, 75), nose=79, lips=[88, 89]),
          "xyz85": dict(ls=0, rs=1, left=slice(6, 27), right=slice(27, 48), nose=49, lips=[50, 51])}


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


@functools.lru_cache(maxsize=1)
def corpus():
    """Опись версии корпуса статьи [30]: {rec_id: запись}, в порядке корпуса. У записи, кроме полей п. 5.2, есть путь к
    файлу точек, границы кадров [a, b) в нём и идентификатор Т6435 (key). У источников без кода исполнителя signer = None."""
    cfg, root, read = _local()
    codes = read(cfg["codes"])
    with np.load(root / cfg["clips"], allow_pickle=False) as z:
        clips = json.loads(str(z["clips"]))
    tables, out = {}, {}
    for c in clips:
        prefix, sid = c["sample_id"].split("/", 1)
        s = cfg["sources"].get(prefix) or cfg["sources"]["*"]
        if prefix not in tables and "index" in s:                          # опись: файл точек на запись, запись целиком
            index = root / s["index"]
            tables[prefix] = {r["sample_id"]: (index.parent / r["npz_relpath"], 0, None, s["fps"])
                              for r in map(json.loads, index.read_text(encoding="utf-8").splitlines())}
        elif prefix not in tables:                                         # разметка: файл точек урока и границы кадров
            base = root / s["base"].format(prefix=prefix)
            tables[prefix] = {s.get("id", "{sample_id}").format(**r): (base / r["keypoints_path"], int(r["start_frame"]), int(r["end_frame"]), float(r["fps"]))
                              for r in read(s["ann"].format(prefix=prefix))}
        path, a, b, fps = tables[prefix][sid]
        rec_id = f"{s.get('code') or codes['channels'][prefix]}/{sid}"
        out[rec_id] = dict(rec_id=rec_id, unit_id=c["gloss"], label=label(c["gloss"]), category=category(c["gloss"]),
                           signer=codes["signers"].get(c["signer_id"]), source=s["source"], fps=fps, path=path, a=a, b=b, key=c["sample_id"])
    assert len(out) == len(clips), "идентификаторы записей повторяются"
    return out


def list_recordings():
    return [{k: e[k] for k in META + ("fps",)} for e in corpus().values()]


@functools.lru_cache(maxsize=2)
def _points(path):
    """Файл точек целиком: имя раскладки, точки [N, P, 3], ширина кадра / высота, было ли видео отражено обратно при
    извлечении. Записи одного урока идут подряд, поэтому файл урока читается один раз."""
    with np.load(path, allow_pickle=False) as z:
        key = "xyz85" if "xyz85" in z.files else "xyz"
        meta = json.loads(str(z["meta"]))
        return key, z[key], meta["width"] / meta["height"], bool(meta.get("unmirror"))


def read_raw(rec_id):
    e = corpus()[rec_id]
    key, xyz, aspect, unmirror = _points(e["path"])
    L, x = LAYOUT[key], xyz[e["a"]:e["b"]]
    return dict({k: e[k] for k in META}, fps=e["fps"], aspect=aspect, unmirror=unmirror, mouth=x[:, L["lips"]].mean(axis=1),
                **{k: x[:, L[k]] for k in ("right", "left", "ls", "rs", "nose")})


def load_recording(rec_id):
    return prepare(read_raw(rec_id))


def version():
    """Идентификатор версии корпуса (п. 5.1.2): число записей и единиц, sha256 отсортированного списка идентификаторов Т6435."""
    ids = sorted(e["key"] for e in corpus().values())
    return dict(records=len(ids), units=len({e["unit_id"] for e in corpus().values()}),
                sha256=hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest())


LIP30 = 15                                                                # место точки нижней губы (точка лица 17) среди 118 точек статьи [30]


def features30(x, max_len=384):
    """Д3, вход по способу [30]. x [T, 118, 2]: точки в долях кадра, NaN там, где часть тела не найдена. Кадры без единой
    точки убираются. Центр — среднее точки нижней губы по кадрам (нет точки — 0,5). Масштаб — стандартное отклонение всех
    точек вокруг центра, отдельно по x и y, одно на запись. Берутся первые max_len кадров; к значениям дописываются
    разность со следующим кадром и разность через кадр; NaN -> 0. -> [T, 708]. Порядок счёта — как в реализации Т6435."""
    x = x[~np.isnan(x).all(axis=(1, 2))]
    if not len(x):
        x = np.full((1,) + x.shape[1:], np.nan, np.float32)                # пустая запись — один кадр без точек, как в Т6435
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
    """Точки статьи [30] для всех записей версии: кэш Т6435 из 118 точек на кадр, уже приведённый к 30 кадрам в секунду,
    как в [30]. -> (номер записи по rec_id, границы записей, точки). Читается целиком: около 0,7 ГБ памяти."""
    cfg, root, _ = _local()
    with np.load(root / cfg["points30"], allow_pickle=False) as z:
        keys, off, xy = [c["sample_id"] for c in json.loads(str(z["clips"]))], z["offsets"], z["xy"]
    assert keys == [e["key"] for e in corpus().values()], "кэш точек [30] собран по другому списку записей"
    return {rec_id: i for i, rec_id in enumerate(corpus())}, off, xy


def input30(rec_id):
    index, off, xy = _points30()
    return features30(xy[off[index[rec_id]]:off[index[rec_id] + 1]])


def folds():
    """Списки фолдов [30] без изменений: {код тестового исполнителя: {"train": [...], "test": [...]}}, записи — по rec_id.
    Запись, которую Т6435 формально держит в «val», возвращена в обучение: там она тоже сливается с обучением."""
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


def prepare(raw):
    """Сырая запись -> словарь п. 5.2: изотропные координаты; ведущая рука всегда rh; запись левши зеркалируется."""
    a = float(raw["aspect"])
    p = {k: np.array(raw[k], dtype=np.float32) for k in POINTS}           # копии: сырые массивы не меняются
    for v in p.values():
        v[..., 0] *= a                                                     # x в долях высоты кадра (п. 5.2.1)
        if v.shape[-1] == 3:
            v[..., 2] *= a                                                 # z у MediaPipe задана в масштабе x
    sigma = shoulder_width(p["ls"], p["rs"])
    paths = wrist_path(p["right"], sigma), wrist_path(p["left"], sigma)   # правая и левая, как их назвал MediaPipe
    left = paths[1] > paths[0]                                             # при равенстве ведущая правая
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
                no_shoulders=int((gone("ls") | gone("rs")).sum()), no_hand=bool((lead & second).all()), problems="; ".join(check(rec)))


def aggregate(rows, by):
    """Сводка по группам (источник или исполнитель) и строка «всего»: доли кадров без ведущей кисти, без второй кисти,
    без плеч; доли записей с ведущей левой рукой, записей, где кисть не найдена ни в одном кадре, и записей, видео
    которых при извлечении точек было отражено обратно (съёмка «как в зеркале»)."""
    out = []
    for g in sorted({str(r[by]) for r in rows}) + ["всего"]:
        part = [r for r in rows if g == "всего" or str(r[by]) == g]
        frames = sum(r["frames"] for r in part)
        out.append(dict(group=g, records=len(part), units=len({r["unit_id"] for r in part}), frames=frames,
                        **{f"share_{k}": sum(r[k] for r in part) / frames for k in ("no_lead", "no_second", "no_shoulders")},
                        share_left=sum(r["dominant"] == "L" for r in part) / len(part), share_no_hand=sum(r["no_hand"] for r in part) / len(part),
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
CODE = (kt.impute, kt.hand_frame, kt.hand_frame_2d, kt.channels, kt._hand, kt._place, kt.features, shoulder_width, wrist_path, prepare)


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
        F = kt.features(load(rec_id), max_gap=settings["max_gap"], two=settings["two"])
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
    left = lambda r: r["dominant"] == "L"
    out = []
    for g in sorted({r["signer"] for r in rows}) + ["всего"]:
        part = [r for r in rows if g in ("всего", r["signer"])]
        one = [r for r in part if min(r["found"]) < 0.1 and max(r["found"]) >= 0.5]
        two = [r for r in part if min(r["found"]) >= 0.5]
        units = {}
        for r in part:
            units.setdefault((r["signer"], r["unit_id"]), []).append(r["dominant"])
        many = [v for (who, _), v in units.items() if len(v) > 1 and who != "нет"]
        out.append([g, len(one), share(one, left), len(two), share(two, left), share(two, lambda r: max(r["paths"]) < 1.25 * min(r["paths"])),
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
        rec = prepare(raw)
        rows.append(dict(record_row(rec), unmirror=raw["unmirror"], signer=r["signer"] or "нет", paths=rec["paths"],
                         found=[float((~np.isnan(raw[k]).any(axis=(1, 2))).mean()) for k in ("right", "left")]))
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
              [[s, u, sum(r["signer"] == s and r["unmirror"] == u for r in rows), len(part), sum(r["dominant"] == "L" for r in part) / len(part) if part else ""]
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
