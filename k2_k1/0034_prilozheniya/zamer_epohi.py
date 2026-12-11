"""Замер времени эпохи К8 на искусственных данных размера набора (письмо 0026 консультанта_1). Расчётный код не меняется:
opyt.run получает готовый набор; метки и размеры голов — настоящие из ASL-LEX (k8.kod), признаки случайные.
Запуск: python k8_time.py <папка кода> <длина записи в кадрах> <вариант> <слой> <эпох> [разбиение]"""
import json
import sys
import time

sys.path.insert(0, sys.argv[1])
import numpy as np

import k8
import opyt

T, arm, d, epochs = int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
split = int(sys.argv[6]) if len(sys.argv) > 6 else None
N = dict(train=36000, val=9300)                                               # 90 % от 40 154 и 10 304: доля жестов с кодом
codes, sizes, _ = k8.kod()
units = list(codes)
rng = np.random.default_rng(0)
X, unit, signer = [], [], []
for part, n, who in (("train", N["train"], 35), ("val", N["val"], 6)):
    for i in range(n):
        X.append(rng.standard_normal((int(T * rng.uniform(0.75, 1.25)), 160), dtype=np.float32))
        unit.append(units[i % len(units)])
        signer.append(f"{part}{i % who}")
bundle = dict(X=X, unit=unit, signer=signer, fps=[30.0] * len(X), codes=codes, sizes=sizes, d=3, two=True, place2d=True, changes=True,
              version="искусственный", base_version="ASL-LEX 2.0", prep_hash="замер",
              folds={0: dict(test=["нет"], inner=[f"val{i}" for i in range(6)])})
ROUTE = dict(tau=["l", "o2", "l2", "m2", "ok"], h=["h", "ok"], h2=["h2", "ok"], l=["l", "ok"], m=["m", "ok"], mu=["m", "dh", "do", "o", "ok"], rho=["m", "ok"])
ARMS = dict(Ж0=dict(heads="sign", encoder="shared", sign_by="head", primary="sign.top1"),
            Ж1=dict(heads="both", encoder="shared", sign_by="head", primary="sign.top1"),
            В1=dict(heads="components", encoder="shared", primary="zero_shot.group.all.top1_unseen"),
            В2=dict(heads="components", encoder="channel", route=ROUTE, base=dict(encoder="shared", route=None), primary="zero_shot.group.all.top1_unseen"))
cfg = dict(series="K8-замер", arm=arm, data="synthetic", d=d, lr=0.001, epochs=epochs, batch=256, device="cuda", **ARMS[arm])
t0 = time.time()
log = opyt.run(cfg, 0, 0, split, select_mode=True, bundle=bundle)
print(json.dumps(dict(arm=arm, d=log["config"]["d"], d_base=d, T=T, epochs=epochs, split=split, time_s=log["time_s"], wall=round(time.time() - t0, 1),
                      n_params=log["config"]["n_params"], n_train=log["n_train"], n_test=log["n_test"], best=log["best_epoch"]), ensure_ascii=False))
