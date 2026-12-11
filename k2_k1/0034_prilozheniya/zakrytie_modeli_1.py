import os, sys, time
sys.modules.setdefault("sounddevice", None)
t0 = time.time()
import numpy as np
import cv2
import mediapipe as mp
print("импорт mediapipe и cv2: %.2f с" % (time.time() - t0))
sys.path.insert(0, sys.argv[1])
import tochki
opts = mp.tasks.vision.HolisticLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(tochki.model_path())),
                                                 running_mode=mp.tasks.vision.RunningMode.VIDEO, **dict.fromkeys(tochki.THRESHOLDS, 0.5))
rng = np.random.default_rng(0)
frame = (rng.random((720, 1280, 3)) * 255).astype(np.uint8)
for k in range(3):
    c0 = os.times()
    t0 = time.time()
    lm = mp.tasks.vision.HolisticLandmarker.create_from_options(opts)
    t1 = time.time()
    lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=frame), 0)
    t2 = time.time()
    for i in range(1, 31):
        lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=frame), 40 * i)
    t3 = time.time()
    lm.close()
    t4 = time.time()
    c1 = os.times()
    print("создание %.2f с, первый кадр %.2f с, следующие 30 кадров %.2f с (%.1f кадра в секунду), закрытие %.2f с; процессорное время %.2f с на %.2f с часов" % (
        t1 - t0, t2 - t1, t3 - t2, 30 / (t3 - t2), t4 - t3, (c1.user + c1.system) - (c0.user + c0.system), t4 - t0))
