"""Замер основного прогона К8 на искусственных данных размера набора: обучение на обучающей части и оценка на тестовой
части с показателями по каждому из 11 исполнителей. Запуск: python zamer_osnovnogo.py <папка кода> <длина записи> <вариант> <слой> <эпох> [разбиение]"""
import json
import resource
import sys
import time

sys.path.insert(0, sys.argv[1])
import numpy as np

import k8
import opyt

T, arm, d, epochs = int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
split = int(sys.argv[6]) if len(sys.argv) > 6 else None
N = dict(train=36000, test=29600)                                             # 90 % от 40 154 и 32 941: доля жестов с кодом
codes, sizes, _ = k8.kod()
units = list(codes)
rng = np.random.default_rng(0)
X, unit, signer = [], [], []
for part, n, who in (("train", N["train"], 35), ("test", N["test"], 11)):
    for i in range(n):
        X.append(rng.standard_normal((int(T * rng.uniform(0.75, 1.25)), 160), dtype=np.float32))
        unit.append(units[i % len(units)])
        signer.append(f"{part}{i % who}")
bundle = dict(X=X, unit=unit, signer=signer, fps=[30.0] * len(X), codes=codes, sizes=sizes, d=3, two=True, place2d=True, changes=True,
              version="искусственный", base_version="ASL-LEX 2.0", prep_hash="замер",
              folds={0: dict(test=[f"test{i}" for i in range(11)], inner=[])})
ROUTE = dict(tau=["l", "o2", "l2", "m2", "ok"], h=["h", "ok"], h2=["h2", "ok"], l=["l", "ok"], m=["m", "ok"], mu=["m", "dh", "do", "o", "ok"], rho=["m", "ok"])
ARMS = dict(Ж0=dict(heads="sign", encoder="shared", sign_by="head", primary="sign.top1"),
            Ж1=dict(heads="both", encoder="shared", sign_by="head", primary="sign.top1"),
            В1=dict(heads="components", encoder="shared", primary="zero_shot.group.all.top1_unseen"),
            В2=dict(heads="components", encoder="channel", route=ROUTE, base=dict(encoder="shared", route=None), primary="zero_shot.group.all.top1_unseen"))
cfg = dict(series="K8-замер", arm=arm, data="synthetic", d=d, lr=0.001, epochs=epochs, batch=256, device="cuda", **ARMS[arm])
log = opyt.run(cfg, 0, 0, split, bundle=bundle)
m = log["metrics"]
print(json.dumps(dict(arm=arm, d=log["config"]["d"], T=T, epochs=epochs, split=split, time_s=log["time_s"], n_train=log["n_train"], n_test=log["n_test"], n_unseen=log.get("n_unseen"),
                      signers=len((m.get("sign") or {}).get("by_signer") or m.get("by_signer") or {}), peak_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1)), ensure_ascii=False))
