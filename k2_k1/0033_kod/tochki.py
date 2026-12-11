"""Точки из видео: свой скрипт извлечения (письмо 0016 консультанта_1, п. 5 раздела 4) и вход из видео для raspoznat.py (М2б).
Запуск: python tochki.py <видео> [--unmirror]   сводка по видео: кадры и доли кадров, где найдены поза, кисти и лицо
        python tochki.py sverka                  сверка с точками корпуса на видео из списка sverka файла corpus.local.json
Точки не сохраняются ни одной из команд.
Настройки те, с какими получены точки корпуса [30]; они записаны в самих файлах точек: MediaPipe Holistic Landmarker из
пакета 1.1.1, файл модели с контрольной суммой MODEL_SHA256, все пороги 0,5, режим видео; кадры читает OpenCV 5.0.0, все и по
порядку; метка времени кадра берётся из контейнера и округляется до миллисекунды; unmirror — кадр до поиска точек отражается
по горизонтали (видео, снятое зеркально, или видео левши).
Кадр — 553 точки: поза 33, левая кисть 21, правая кисть 21, лицо 478; x и y в долях кадра, z в масштабе x; NaN там, где часть
тела не найдена. Файл модели: переменная окружения T1034_HOLISTIC или ../ext/mediapipe/holistic_landmarker.task."""
import argparse
import hashlib
import json
import os
import sys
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
        with mp.tasks.vision.HolisticLandmarker.create_from_options(opts) as lm:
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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("video", help="файл видео; слово sverka — сверка с точками корпуса")
    ap.add_argument("--unmirror", action="store_true", help=UNMIRROR)
    a = ap.parse_args(argv)
    if a.video == "sverka":
        return sverka()
    e = extract(a.video, a.unmirror)
    print(f"кадров {len(e['xyz'])}, кадр {e['width']}×{e['height']}, {e['fps']:.3f} кадра в секунду")
    for name, (i, j) in PARTS.items():
        print(name, f"найдена в {(~np.isnan(e['xyz'][:, i:j]).any(axis=(1, 2))).mean():.3f} кадров" if len(e["xyz"]) else "кадров нет", sep="\t")
    return e


if __name__ == "__main__":
    main()
