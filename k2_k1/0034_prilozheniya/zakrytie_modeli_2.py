import os, sys, time, threading
sys.modules.setdefault("sounddevice", None)
import numpy as np
import mediapipe as mp
sys.path.insert(0, sys.argv[1])
import tochki
opts = mp.tasks.vision.HolisticLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(tochki.model_path())),
                                                 running_mode=mp.tasks.vision.RunningMode.VIDEO, **dict.fromkeys(tochki.THRESHOLDS, 0.5))
frame = (np.random.default_rng(0).random((720, 1280, 3)) * 255).astype(np.uint8)
img = lambda: mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
make = lambda: mp.tasks.vision.HolisticLandmarker.create_from_options(opts)

lm = make()
for i in range(5):
    lm.detect_for_video(img(), 40 * i)
t0 = time.time(); lm._lib.MpHolisticLandmarkerClose(lm._handle); t1 = time.time()
lm._handle = None
lm._dispatcher.close(); t2 = time.time()
lm._lib.close(); t3 = time.time()
print("шаги close: закрытие графа %.2f с, диспетчер результатов %.2f с, очередь вызовов %.2f с" % (t1 - t0, t2 - t1, t3 - t2))

# закрытие в фоне: мешает ли оно следующему экземпляру
a = make()
for i in range(5):
    a.detect_for_video(img(), 40 * i)
t0 = time.time()
th = threading.Thread(target=a.close, daemon=True); th.start()
b = make()
t1 = time.time()
for i in range(30):
    b.detect_for_video(img(), 40 * i)
t2 = time.time()
print("пока первый закрывается в фоне: создание второго %.2f с, 30 кадров %.2f с" % (t1 - t0, t2 - t1))
th.join(); t3 = time.time()
print("первый закрылся через %.2f с после начала закрытия" % (t3 - t0))
tb = threading.Thread(target=b.close, daemon=True); tb.start()
print("потоков в процессе:", threading.active_count())
t0 = time.time(); tb.join(); print("второй закрылся за %.2f с" % (time.time() - t0))
