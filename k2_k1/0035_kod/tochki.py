"""Точки из видео: свой скрипт извлечения (письмо 0016 консультанта_1, п. 5 раздела 4) и вход из видео для raspoznat.py (М2б).
Запуск: python tochki.py <видео> [--unmirror]   сводка по видео: кадры и доли кадров, где найдены поза, кисти и лицо
        python tochki.py sverka                  сверка с точками корпуса на видео из списка sverka файла corpus.local.json
        python tochki.py nabor <папка видео> <папка точек> [--spisok файл] [--jobs N] [--limit K]
                                                 пакетное извлечение для открытого набора (ASL Citizen, письмо 0026 консультанта_1)
Первые две команды точек не сохраняют. Команда nabor пишет файл точек на каждое видео открытого набора; с папками корпуса она
не работает: точки видео корпуса не сохраняются.
Настройки те, с какими получены точки корпуса [30]; они записаны в самих файлах точек: MediaPipe Holistic Landmarker из
пакета 1.1.1, файл модели с контрольной суммой MODEL_SHA256, все пороги 0,5, режим видео; кадры читает OpenCV 5.0.0, все и по
порядку; метка времени кадра берётся из контейнера и округляется до миллисекунды; unmirror — кадр до поиска точек отражается
по горизонтали (видео, снятое зеркально, или видео левши).
Кадр — 553 точки: поза 33, левая кисть 21, правая кисть 21, лицо 478; x и y в долях кадра, z в масштабе x; NaN там, где часть
тела не найдена. Файл модели: переменная окружения T1034_HOLISTIC или ../ext/mediapipe/holistic_landmarker.task."""
import argparse
import concurrent.futures
import csv
import hashlib
import json
import multiprocessing
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODEL_SHA256 = "e2dab61191e2dcd0a15f943d8e3ed1dce13c82dfa597b9dd39f562975a50c3f8"   # записана в файлах точек корпуса [30]
THRESHOLDS = ("min_face_detection_confidence", "min_face_suppression_threshold", "min_face_landmarks_confidence", "min_pose_detection_confidence",
              "min_pose_suppression_threshold", "min_pose_landmarks_confidence", "min_hand_landmarks_confidence")
PARTS = dict(pose=(0, 33), left_hand=(33, 54), right_hand=(54, 75), face=(75, 553))   # порядок точек кадра, как в файлах корпуса
N = 553
UNMIRROR = "кадр до поиска точек отражается по горизонтали: для видео, снятого зеркально, и для видео левши (видео левши, снятое зеркально, — без ключа); на записях левшей не проверено"
LAYOUT = dict(ls=11, rs=12, left=PARTS["left_hand"], right=PARTS["right_hand"], nose=75 + 4, lips=(75 + 13, 75 + 14))   # плечи — поза 11 и 12; нос и губы — точки лица
JOURNAL = ("video", "frames", "width", "height", "fps", *PARTS, "sec", "status")   # столбцы журнала пакетного извлечения


def model_path():
    p = Path(os.environ.get("T1034_HOLISTIC") or HERE.parent / "ext" / "mediapipe" / "holistic_landmarker.task")
    if not p.is_file():
        raise SystemExit(f"нет файла модели MediaPipe: {p}; откуда его взять, написано в VOSPROIZVEDENIE.md")
    if hashlib.sha256(p.read_bytes()).hexdigest() != MODEL_SHA256:
        raise SystemExit(f"файл модели {p} не тот, с которым получены точки корпуса: контрольная сумма другая")
    return p


def frame_points(res):
    """Ответ MediaPipe на кадр -> [553, 3]; у ненайденной части тела NaN."""
    out = np.full((N, 3), np.nan, np.float32)
    for name, (a, b) in PARTS.items():
        lm = getattr(res, name + "_landmarks")
        if lm:
            out[a:b] = [(p.x, p.y, p.z) for p in lm]                       # другое число точек у части — ошибка формы
    return out


def extract(video, unmirror=False, max_frames=None):
    """Видео -> dict(xyz [T, 553, 3], t_ms [T] — время кадров по контейнеру, fps, width, height)."""
    import cv2                                                             # здесь, а не сверху: остальному коду видео не нужно
    sys.modules.setdefault("sounddevice", None)                            # mediapipe при импорте поднимает звук (PortAudio); с ним процесс гибнет при создании модели, а звук здесь не нужен
    import mediapipe as mp
    opts = mp.tasks.vision.HolisticLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path())),
                                                     running_mode=mp.tasks.vision.RunningMode.VIDEO, **dict.fromkeys(THRESHOLDS, 0.5))
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"видео не открывается: {video}")
    xyz, t_ms, last = [], [], -1
    try:
        lm = mp.tasks.vision.HolisticLandmarker.create_from_options(opts)
        try:
            while max_frames is None or len(xyz) < max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                t = cap.get(cv2.CAP_PROP_POS_MSEC)                         # время прочитанного кадра по контейнеру
                if unmirror:
                    frame = cv2.flip(frame, 1)
                last = max(round(t), last + 1)                             # MediaPipe принимает только растущие метки времени
                xyz.append(frame_points(lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), last)))
                t_ms.append(t)
        finally:
            threading.Thread(target=lm.close).start()                      # MediaPipe 1.1.1 закрывает граф 5 с без работы: следующее видео этого не ждёт
        return dict(xyz=np.stack(xyz) if xyz else np.zeros((0, N, 3), np.float32), t_ms=np.array(t_ms, dtype=np.float64),
                    fps=float(cap.get(cv2.CAP_PROP_FPS)), width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    finally:
        cap.release()


def raw(e):
    """Точки видео -> сырая запись в том виде, в каком adapter.read_raw отдаёт запись корпуса."""
    x, L = e["xyz"], LAYOUT
    return dict(rec_id=None, unit_id=None, label=None, category=None, signer=None, source=None, fps=e["fps"], aspect=e["width"] / e["height"],
                right=x[:, slice(*L["right"])], left=x[:, slice(*L["left"])], ls=x[:, L["ls"]], rs=x[:, L["rs"]], nose=x[:, L["nose"]],
                mouth=x[:, list(L["lips"])].mean(axis=1))


def compare(a, b):
    """Два набора точек [T, 553, 3] -> dict: frames — число кадров в каждом; parts — сколько раз часть тела найдена только
    в одном из наборов (по кадрам и четырём частям); max — наибольшая разность координат точек, найденных в обоих наборах,
    в долях кадра; median — медиана таких разностей. Сравниваются общие по счёту кадры."""
    T = min(len(a), len(b))
    fa, fb = ~np.isnan(a[:T]).any(axis=2), ~np.isnan(b[:T]).any(axis=2)
    parts = sum(int((fa[:, i:j].all(axis=1) != fb[:, i:j].all(axis=1)).sum()) for i, j in PARTS.values())
    d = np.abs(a[:T].astype(np.float64) - b[:T])[fa & fb]
    return dict(frames=(len(a), len(b)), parts=parts, max=float(d.max()) if d.size else 0.0, median=float(np.median(d)) if d.size else 0.0)


def sverka():
    """Сверка с точками корпуса: каждое видео списка читается, точки считаются заново и сравниваются с файлом точек корпуса.
    -> худшее по списку: dict(frames, parts, max). Печатаются номера видео, без имён."""
    import adapter                                                         # где лежит корпус, знает только corpus.local.json
    cfg, root, _ = adapter._local()
    total = dict(frames=0, differ=0, parts=0, max=0.0)
    for i, s in enumerate(cfg["sverka"], 1):
        with np.load(root / s["points"], allow_pickle=False) as z:
            ref, meta = z["xyz"], json.loads(str(z["meta"]))
        t0 = time.time()
        got = extract(root / s["video"], unmirror=bool(meta.get("unmirror")))
        c, sec = compare(got["xyz"], ref), time.time() - t0
        print(f"видео {i}: {meta['width']}×{meta['height']}, кадров {c['frames'][0]} и {c['frames'][1]}, часть тела найдена только в одном наборе: {c['parts']}, "
              f"наибольшая разность {c['max']:.2e}, медиана {c['median']:.2e}; {len(got['xyz']) / sec:.1f} кадра в секунду")
        total = dict(frames=total["frames"] + min(c["frames"]), differ=total["differ"] + abs(c["frames"][0] - c["frames"][1]),
                     parts=total["parts"] + c["parts"], max=max(total["max"], c["max"]))
    print(f"сверка: видео {len(cfg['sverka'])}, кадров {total['frames']}, разница в числе кадров {total['differ']}, "
          f"часть тела найдена только в одном наборе: {total['parts']}, наибольшая разность координат {total['max']:.2e} доли кадра")
    return total


def save_points(task):
    """(видео, файл точек) -> строка журнала. В файле .npz: xyz [T, 553, 3], t_ms [T] и meta — строка JSON с размером кадра
    и настройками под теми же именами, что в файлах точек корпуса. Файл появляется сразу целым: пишется рядом и переименовывается."""
    video, out = map(Path, task)
    row, t0 = dict(video=video.name, status="готово"), time.time()
    try:
        e = extract(video)
        if not len(e["xyz"]):
            raise SystemExit("в видео нет кадров")
        row.update(frames=len(e["xyz"]), width=e["width"], height=e["height"], fps=round(e["fps"], 3),
                   **{name: round(float((~np.isnan(e["xyz"][:, i:j]).any(axis=(1, 2))).mean()), 4) for name, (i, j) in PARTS.items()})
        version = lambda module: getattr(sys.modules.get(module), "__version__", None)
        meta = dict(video=video.name, width=e["width"], height=e["height"], fps_container=e["fps"], n_frames_decoded=len(e["xyz"]), unmirror=False,
                    model_sha256=MODEL_SHA256, holistic_params=dict.fromkeys(THRESHOLDS, 0.5), mediapipe_version=version("mediapipe"),
                    cv2_version=version("cv2"), extract_seconds=round(time.time() - t0, 2))
        tmp = out.with_name(out.name + ".tmp")
        with open(tmp, "wb") as f:
            np.savez_compressed(f, xyz=e["xyz"], t_ms=e["t_ms"], meta=json.dumps(meta, ensure_ascii=False))
        os.replace(tmp, out)
    except (Exception, SystemExit) as err:                                # одно негодное видео не останавливает очередь
        row["status"] = f"ошибка: {err}"
    return dict(row, sec=round(time.time() - t0, 2))


def outside_corpus(*paths):
    """Точки видео корпуса не сохраняются, и в папки корпуса ничего не пишется (письмо 0001; письмо 0026 консультанта_1)."""
    import adapter
    if adapter.LOCAL.exists():
        root = adapter._local()[1].resolve()
        for p in paths:
            if Path(p).resolve().is_relative_to(root):
                raise SystemExit(f"{p} лежит в папке корпуса: точки видео корпуса не сохраняются, команда nabor только для открытого набора")


def nabor(videos, out, names=None, jobs=1, limit=None):
    """Пакетное извлечение для открытого набора: точки каждого видео из папки videos пишутся в out/<имя без расширения>.npz,
    строка о каждом видео дописывается в out/zhurnal.csv. Видео с готовым файлом точек пропускается, поэтому после остановки
    та же команда продолжает работу; видео с ошибкой остаётся без файла и при следующем запуске пробуется снова.
    names — имена видео в порядке обработки (без них — все файлы папки по алфавиту); limit — не больше стольких видео за запуск.
    -> dict(done, errors, frames, sec)."""
    videos, out = Path(videos), Path(out)
    outside_corpus(videos, out)
    model_path()                                                           # нет файла модели — остановка до первого видео
    names = [p.name for p in sorted(videos.iterdir()) if p.is_file()] if names is None else list(names)
    if len({Path(n).stem for n in names}) != len(names):
        raise SystemExit("имена видео без расширения повторяются: файлы точек затёрли бы друг друга")
    out.mkdir(parents=True, exist_ok=True)
    todo = [(videos / n, out / (Path(n).stem + ".npz")) for n in names]
    todo = [t for t in todo if not t[1].exists()]
    print(f"видео в списке {len(names)}, с готовым файлом точек {len(names) - len(todo)}, к обработке {len(todo[:limit])}, процессов {jobs}", flush=True)
    todo, new = todo[:limit], not (out / "zhurnal.csv").exists()
    total, t0 = dict(done=0, errors=0, frames=0), time.time()
    pool = concurrent.futures.ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("spawn"))   # новый интерпретатор на процесс: у MediaPipe свои потоки
    try:
        with open(out / "zhurnal.csv", "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, JOURNAL)
            if new:
                w.writeheader()
            for i, row in enumerate(pool.map(save_points, todo) if jobs > 1 else map(save_points, todo), 1):   # один процесс — без пула
                w.writerow(row)
                f.flush()
                ok = row["status"] == "готово"
                total = dict(done=total["done"] + ok, errors=total["errors"] + (not ok), frames=total["frames"] + row.get("frames", 0))
                if i % 100 == 0 or i == len(todo):
                    sec = time.time() - t0
                    print(f"{i} из {len(todo)}: {60 * i / sec:.1f} видео в минуту, {total['frames'] / sec:.1f} кадра в секунду, ошибок {total['errors']}, "
                          f"осталось около {(len(todo) - i) * sec / i / 3600:.1f} ч", flush=True)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)                     # при остановке очередь не дорабатывается
    return dict(total, sec=round(time.time() - t0, 1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("video", help="файл видео; sverka — сверка с точками корпуса; nabor — пакетное извлечение для открытого набора")
    ap.add_argument("folders", nargs="*", help="после nabor: папка с видео набора и папка для файлов точек")
    ap.add_argument("--unmirror", action="store_true", help=UNMIRROR)
    ap.add_argument("--spisok", help="nabor: файл с именами видео по одному в строке, в порядке обработки; без него — все файлы папки")
    ap.add_argument("--jobs", type=int, default=1, help="nabor: число процессов")
    ap.add_argument("--limit", type=int, help="nabor: обработать за запуск не больше стольких видео")
    a = ap.parse_args(argv)
    if a.video == "sverka":
        return sverka()
    if a.video == "nabor":
        if len(a.folders) != 2:
            ap.error("nabor: нужны папка с видео и папка для файлов точек")
        names = [n.strip() for n in Path(a.spisok).read_text(encoding="utf-8").splitlines() if n.strip()] if a.spisok else None
        r = nabor(*a.folders, names, a.jobs, a.limit)
        print(f"готово {r['done']}, ошибок {r['errors']}, кадров {r['frames']}, {r['sec']} с")
        return r
    e = extract(a.video, a.unmirror)
    print(f"кадров {len(e['xyz'])}, кадр {e['width']}×{e['height']}, {e['fps']:.3f} кадра в секунду")
    for name, (i, j) in PARTS.items():
        print(name, f"найдена в {(~np.isnan(e['xyz'][:, i:j]).any(axis=(1, 2))).mean():.3f} кадров" if len(e["xyz"]) else "кадров нет", sep="\t")
    return e


if __name__ == "__main__":
    main()
