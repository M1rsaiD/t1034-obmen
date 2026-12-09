"""Адаптер к корпусу [30] и кэш признаков (письмо 0001: Д1, п. 5.2; Д4, п. 5.3).
Здесь то, что не зависит от формата хранения корпуса: приведение записи к виду п. 5.2, проверки записи, сводка для
отчёта К-0, поиск общих кадров у разных записей, рисунок кистей, кэш признаков. Чтение файлов корпуса (list_recordings,
read_raw) будет дописано, когда названы версия корпуса и списки фолдов [30]. Адаптер корпус только читает.
Сырая запись read_raw: rec_id, unit_id, label, category, signer, source, fps, aspect (ширина кадра / высота);
right, left [T,21,d] — кисти так, как их назвал MediaPipe; ls, rs, nose, mouth [T,d]; NaN там, где точки не найдены."""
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
WAIT = "версия корпуса и списки фолдов [30] не названы: вопрос у заказчика с 09.12.2026"


# ---------------------------------------------------------------- чтение корпуса: ждёт версии
def list_recordings():
    raise NotImplementedError(WAIT)


def read_raw(rec_id):
    raise NotImplementedError(WAIT)


def load_recording(rec_id):
    return prepare(read_raw(rec_id))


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
    left = wrist_path(p["left"], sigma) > wrist_path(p["right"], sigma)   # при равенстве ведущая правая
    if left:                                                               # x -> ширина/высота − x; кисти и плечи меняются местами
        for v in p.values():
            v[..., 0] = a - v[..., 0]
        p.update(right=p["left"], left=p["right"], ls=p["rs"], rs=p["ls"])
    return dict({k: raw[k] for k in META}, fps=float(raw["fps"]), rh=p["right"], lh=p["left"], ls=p["ls"], rs=p["rs"],
                nose=p["nose"], mouth=p["mouth"], dominant="L" if left else "R", d=p["right"].shape[2])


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
    без плеч; доли записей с ведущей левой рукой и записей, где кисть не найдена ни в одном кадре."""
    out = []
    for g in sorted({str(r[by]) for r in rows}) + ["всего"]:
        part = [r for r in rows if g == "всего" or str(r[by]) == g]
        frames = sum(r["frames"] for r in part)
        out.append(dict(group=g, records=len(part), units=len({r["unit_id"] for r in part}), frames=frames,
                        **{f"share_{k}": sum(r[k] for r in part) / frames for k in ("no_lead", "no_second", "no_shoulders")},
                        share_left=sum(r["dominant"] == "L" for r in part) / len(part), share_no_hand=sum(r["no_hand"] for r in part) / len(part)))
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
