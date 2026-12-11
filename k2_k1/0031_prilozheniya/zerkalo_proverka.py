"""Ключ --unmirror (кадр отражается до поиска точек) против того, что adapter.prepare делает с записью левши (отражаются найденные точки).
Видео из списка sverka только читаются, точки живут в памяти и не сохраняются. Печатаются номера видео, без имён."""
import json, sys
import numpy as np
sys.path.insert(0, sys.argv[1])                                              # папка кода: python zerkalo_proverka.py <папка кода>
import adapter, tochki

def found(h):
    return ~np.isnan(h).reshape(len(h), -1).any(axis=1)

def run():
    cfg, root, _ = adapter._local()
    acc = dict(hand2=[], hand3=[], body=[])
    tot = dict(frames=0, both=0, onlyA=0, onlyB=0, gross=0, ctrl=[])
    for i, s in enumerate(cfg["sverka"], 1):
        with np.load(root / s["points"], allow_pickle=False) as z:
            ref, meta = z["xyz"], json.loads(str(z["meta"]))
        um = bool(meta.get("unmirror"))
        got = tochki.extract(root / s["video"], unmirror=not um)                 # не так, как в корпусе: кадр отражён (или, для видео пилота, не отражён)
        geo = dict(fps=got["fps"], width=got["width"], height=got["height"])
        A = adapter.prepare(tochki.raw(got))                                     # путь ключа
        B = adapter.prepare(tochki.raw(dict(geo, xyz=ref)), left=True)           # путь адаптера для левши: точки корпуса отражены
        C = adapter.prepare(tochki.raw(dict(geo, xyz=ref)))                      # контроль: точки корпуса без отражения
        T = min(len(A["rh"]), len(B["rh"]))
        sigma = adapter.shoulder_width(B["ls"], B["rs"])
        line = [f"видео {i}: кадров {len(A['rh'])} и {len(B['rh'])}"]
        for k in ("rh", "lh"):
            fa, fb = found(A[k][:T]), found(B[k][:T])
            both = fa & fb
            d2 = np.linalg.norm(A[k][:T][both][..., :2] - B[k][:T][both][..., :2], axis=-1) / sigma
            d3 = np.linalg.norm(A[k][:T][both] - B[k][:T][both], axis=-1) / sigma
            gross = int((d2.mean(axis=1) > 0.5).sum()) if both.any() else 0
            acc["hand2"].append(d2.ravel()); acc["hand3"].append(d3.ravel())
            tot["both"] += int(both.sum()); tot["onlyA"] += int((fa & ~fb).sum()); tot["onlyB"] += int((~fa & fb).sum()); tot["gross"] += gross
            line.append(f"{k}: в обоих {int(both.sum())}, только ключ {int((fa & ~fb).sum())}, только адаптер {int((~fa & fb).sum())}, грубо {gross}, "
                        f"медиана {np.median(d2) if d2.size else float('nan'):.4f}")
            fc = found(C[k][:T])
            if (fa & fc).any():
                tot["ctrl"].append(np.linalg.norm(A[k][:T][fa & fc][..., :2] - C[k][:T][fa & fc][..., :2], axis=-1).ravel() / sigma)
        for k in ("ls", "rs", "nose", "mouth"):
            both = found(A[k][:T]) & found(B[k][:T])
            acc["body"].append(np.linalg.norm(A[k][:T][both][..., :2] - B[k][:T][both][..., :2], axis=-1) / sigma)
        tot["frames"] += T
        print("; ".join(line), flush=True)
    q = lambda v: (float(np.median(v)), float(np.quantile(v, 0.95)), float(v.max()))
    h2, h3, body = (np.concatenate(acc[k]) for k in ("hand2", "hand3", "body"))
    ctrl = np.concatenate(tot["ctrl"])
    print(f"итог: кадров {tot['frames']}; кисть найдена в обоих путях {tot['both']} раз, только по ключу {tot['onlyA']}, только по адаптеру {tot['onlyB']}; грубых расхождений кисти {tot['gross']}")
    print("расстояние между точками кистей, 2D, в ширинах плеч: медиана %.4f, 95%% %.4f, наибольшее %.4f" % q(h2))
    print("расстояние между точками кистей, 3D, в ширинах плеч: медиана %.4f, 95%% %.4f, наибольшее %.4f" % q(h3))
    print("расстояние между плечами, носом, ртом, 2D, в ширинах плеч: медиана %.4f, 95%% %.4f, наибольшее %.4f" % q(body))
    print("контроль (точки корпуса без отражения против пути ключа), кисти 2D: медиана %.4f, 95%% %.4f, наибольшее %.4f" % q(ctrl))

run()
