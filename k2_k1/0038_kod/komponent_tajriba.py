"""Опорные функции для опытов глав III–IV (Т1034, вариант «компонентный»).

Что есть: обработка ключевых точек по § 2.4 (формулы 2.7–2.11) для координат 3D и 2D; работа с базой кодов
(2.2–2.4, 2.6), согласованность разметчиков, разбиение по жестам; модель с головами по компонентам в двух
вариантах; правило (2.5); показатели; бутстреп по исполнителям.
Чего нет: чтения корпуса (load_recording), второй руки, цикла обучения для настоящих данных.
Проверка: python komponent_tajriba.py --selftest
Числа самопроверки получены на синтетике и результатами диссертации не являются.
"""
import sys
import numpy as np
import torch
from torch import nn

COMPS = ("h", "l", "o", "m")  # форма кисти, место, ориентация, движение


# ---------------------------------------------------------------- § 2.4: ключевые точки
def impute(x, max_gap=8):
    """x[T,N,d], NaN — группа точек не найдена в кадре. Возвращает (x, measured[T])."""
    ok = ~np.isnan(x).any(axis=(1, 2))
    out, idx = np.where(np.isnan(x), 0.0, x), np.flatnonzero(ok)
    for t in np.flatnonzero(~ok):
        prev, nxt = idx[idx < t], idx[idx > t]
        if len(prev) and len(nxt) and nxt[0] - prev[-1] - 1 <= max_gap:   # внутри ряда — линейно
            a, b = prev[-1], nxt[0]
            w = (t - a) / (b - a)
            out[t] = (1 - w) * x[a] + w * x[b]
        elif len(idx) and bool(len(prev)) != bool(len(nxt)):              # край ряда — ближайший кадр
            k = nxt[0] if len(nxt) else prev[-1]
            if abs(k - t) <= max_gap:
                out[t] = x[k]
    return out, ok


def hand_frame(h, eps=1e-8):
    """h[T,21,3] -> q[T,21,3] (форма, не зависит от сдвига, масштаба, поворота), R[T,3,3] (ориентация)."""
    o, f = h[:, 0], h[:, 9] - h[:, 0]
    n = np.cross(h[:, 5] - o, h[:, 17] - o)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + eps
    e2 = np.cross(n, f)
    e2 /= np.linalg.norm(e2, axis=1, keepdims=True) + eps
    R = np.stack([np.cross(e2, n), e2, n], axis=2)                        # столбцы — e1, e2, n
    lam = np.linalg.norm(f, axis=1) + eps
    q = np.einsum("tji,tnj->tni", R, h - o[:, None]) / lam[:, None, None]  # R^T (x - x0) / λ
    return q, R


def hand_frame_2d(h, eps=1e-8):
    """Запасной вариант без z. h[T,21,2] -> q[T,21,2] (не зависит от сдвига, масштаба и поворота в плоскости
    кадра), e1[T,2] (направление пальцев в кадре). Наклон ладони к камере из 2D не восстанавливается."""
    d, f = h - h[:, :1], h[:, 9] - h[:, 0]
    lam = np.linalg.norm(f, axis=1, keepdims=True) + eps
    e1 = f / lam
    e2 = np.stack([-e1[:, 1], e1[:, 0]], axis=1)
    q = np.stack([np.einsum("tnj,tj->tn", d, e2), np.einsum("tnj,tj->tn", d, e1)], axis=2) / lam[:, None]
    return q, e1


def channels(d=3, two=False, place2d=False):
    """Срезы признаков features() по каналам табл. 2.6 для координат размерности d (3 или 2).
    two=True — раскладка со второй кистью (Д2): h, o, l, m — ведущая кисть, причём l включает новые признаки
    места (вектор между запястьями и четыре расстояния); h2, o2, l2, m2 — те же каналы второй кисти.
    place2d=True — место, вектор между запястьями и скорость заданы двумя координатами при любой d."""
    no, p = 9 if d == 3 else 2, 2 if place2d else d
    w = [21 * d, no, 2 * p + 4 if two else p, p]                           # ширины h, o, l, m
    edges = np.cumsum([0] + w + ([1, 21 * d, no, p, p] if two else []))    # «_» — признак «измерено» ведущей кисти
    names = ("h", "o", "l", "m") + (("_", "h2", "o2", "l2", "m2") if two else ())
    return {k: slice(int(a), int(b)) for k, a, b in zip(names, edges, edges[1:]) if k != "_"}


CHANNELS = channels(3)


def _hand(hand, max_gap):
    """Кисть [T,21,d] с NaN -> форма q, ориентация, запястье, «есть после восстановления», «измерено»."""
    x, ok = impute(hand, max_gap)
    have = np.abs(x).sum(axis=(1, 2)) > 0
    q, o = hand_frame(x) if x.shape[2] == 3 else hand_frame_2d(x)
    q, o = q.reshape(len(x), -1), o.reshape(len(x), -1)
    q[~have], o[~have] = 0, 0                                              # кисти нет и после восстановления — нули
    return q, o, x[:, 0], have, ok


def _place(w, have, b, sigma, fps):
    """Место запястья относительно середины плеч и скорость, в ширинах плеч (и за секунду)."""
    p = np.where(have[:, None], (w - b) / sigma, 0.0)
    v = np.diff(p, axis=0, prepend=p[:1]) * fps
    v[~have] = 0
    v[1:][~have[:-1]] = 0                                                  # скорость не считается через кадр без кисти
    return p, v


def features(rec, max_gap=8, two=False, place2d=False):
    """rec: rh[T,21,d], ls[T,d], rs[T,d], d = 3 или 2; необязательно fps. Ведущая рука уже правая, координаты
    изотропные (x умножен на ширину/высоту кадра). -> [T, 21d + (9|2) + d + d + 1]: q, ориентация, p, v, маска.
    two=True (Д2): нужны ещё lh[T,21,d], nose[T,d], mouth[T,d]; NaN там, где точки не найдены.
    -> [T, 165] при d = 3 и [T, 104] при d = 2: блок ведущей кисти (q, ориентация, p, вектор между запястьями,
    расстояния от ведущего запястья до носа, рта и плеч, v, маска) и блок второй кисти (q, ориентация, p, v, маска).
    Раскладка — channels(d, two=True). Если второй кисти в записи нет, её блок нулевой и маска 0.
    place2d=True (только с two=True): место, вектор между запястьями, расстояния и скорость считаются по x и y, форма и
    ориентация кисти — по всем d координатам; при d = 3 выходит [T, 160]. Глубина z у кисти, плеч и лица отсчитана от
    разных точек, поэтому о месте кисти она ничего не говорит."""
    assert two or not place2d
    if two:
        fps = rec.get("fps", 1.0)
        q1, o1, w1, a1, ok1 = _hand(rec["rh"], max_gap)
        q2, o2, w2, a2, ok2 = _hand(rec["lh"], max_gap)
        flat = (lambda a: a[:, :2]) if place2d else (lambda a: a)
        w1, w2, ls, rs = flat(w1), flat(w2), flat(rec["ls"]), flat(rec["rs"])
        pts = {k: flat(impute(rec[k][:, None], max_gap)[0][:, 0]) for k in ("ls", "rs", "nose", "mouth")}
        hv = {k: np.abs(v).sum(axis=1) > 0 for k, v in pts.items()}
        both = ~np.isnan(ls).any(axis=1) & ~np.isnan(rs).any(axis=1)
        sigma = float(np.median(np.linalg.norm(ls[both] - rs[both], axis=1))) if both.any() else 0.0
        scale = sigma > 0                                                  # без плеч место и движение не определены
        sigma = sigma if scale else 1.0
        body = hv["ls"] & hv["rs"] & scale
        b = (pts["ls"] + pts["rs"]) / 2
        p1, v1 = _place(w1, a1 & body, b, sigma, fps)
        p2, v2 = _place(w2, a2 & body, b, sigma, fps)
        w12 = np.where((a1 & a2 & scale)[:, None], (w2 - w1) / sigma, 0.0)
        dist = np.stack([np.where(a1 & hv[k] & scale, np.linalg.norm(w1 - pts[k], axis=1) / sigma, 0.0)
                         for k in ("nose", "mouth", "ls", "rs")], axis=1)
        return np.concatenate([q1, o1, p1, w12, dist, v1, ok1[:, None], q2, o2, p2, v2, ok2[:, None]],
                              axis=1).astype(np.float32)
    # одна ведущая рука: раскладка опорного кода, используется самопроверкой; кадры без кисти — нули, как при two=True
    q, o, w, have, ok = _hand(rec["rh"], max_gap)
    sigma = np.median(np.linalg.norm(rec["ls"] - rec["rs"], axis=1))
    p, v = _place(w, have, (rec["ls"] + rec["rs"]) / 2, sigma, rec.get("fps", 1.0))   # скорость в ширинах плеч за секунду
    return np.concatenate([q, o, p, v, ok[:, None]], axis=1).astype(np.float32)


def load_recording(path):
    """Адаптер к корпусу [30]: вернуть dict rh, ls, rs (NaN там, где точки не найдены), ведущая рука — правая."""
    raise NotImplementedError("формат хранения корпуса задаёт его владелец; здесь адаптера нет")


# ---------------------------------------------------------------- § 2.1–2.3: база кодов
def load_codes(xlsx, cols=None):
    """Лист «Belgilash» шаблона -> {id: {столбец: значение}}; строка-образец N-0000 пропускается."""
    from openpyxl import load_workbook
    rows = load_workbook(xlsx, read_only=True)["Belgilash"].iter_rows(values_only=True)
    head = next(rows)
    cols = cols or head[4:13]
    return {r[0]: {c: r[head.index(c)] for c in cols} for r in rows if r[0] and r[0] != "N-0000"}


def distance(c1, c2, w=None):
    return sum((w or {}).get(k, 1) * (c1[k] != c2[k]) for k in c1)        # (2.2)


def neighbors(codes, s):
    return [t for t in codes if t != s and distance(codes[s], codes[t]) <= 1]  # (2.3)


def uniqueness(codes):
    keys = [tuple(c.values()) for c in codes.values()]
    return sum(keys.count(k) == 1 for k in keys) / len(keys)              # (2.4)


def cohen_kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    ao = np.mean(a == b)
    ae = sum(np.mean(a == v) * np.mean(b == v) for v in np.union1d(a, b))
    return (ao - ae) / (1 - ae)                                            # (2.6)


def fleiss_kappa(M):
    """M[единицы, разметчики] — метки; у каждой единицы одно и то же число разметчиков (три и более)."""
    M = np.asarray(M)
    n = M.shape[1]
    N = np.stack([(M == c).sum(1) for c in np.unique(M)], axis=1)         # [единицы, значения]
    po, pe = (((N * N).sum(1) - n) / (n * (n - 1))).mean(), ((N.sum(0) / N.sum()) ** 2).sum()
    return (po - pe) / (1 - pe)


def split_unseen(codes, frac=0.2, seed=0):
    """Вывести долю frac единиц из обучения так, чтобы каждое значение каждого компонента осталось в обучении.
    Возвращает (обучение, невиданные)."""
    ids = list(codes)
    np.random.default_rng(seed).shuffle(ids)
    cnt = {}
    for c in codes.values():
        for kv in c.items():
            cnt[kv] = cnt.get(kv, 0) + 1
    unseen = []
    for s in ids:
        if len(unseen) >= round(frac * len(ids)):
            break
        if all(cnt[kv] > 1 for kv in codes[s].items()):
            unseen.append(s)
            for kv in codes[s].items():
                cnt[kv] -= 1
    return [s for s in ids if s not in unseen], unseen


# ---------------------------------------------------------------- главы III–IV: модель и правило
class MultiHead(nn.Module):
    """Линейная голова на компонент; потери складываются без весов.
    route=None — общий кодировщик на все признаки; route=channels(d) — свой кодировщик на канал компонента;
    значение route — срез или список номеров столбцов (канал может состоять из несмежных столбцов).
    lengths — число настоящих кадров в каждой записи пакета, дополненного нулями справа."""

    def __init__(self, d_in, sizes, d=64, route=None):
        super().__init__()
        self.route = route and {k: list(range(d_in))[r] if isinstance(r, slice) else list(r) for k, r in route.items()}
        dims = {k: (len(self.route[k]) if route else d_in) for k in (sizes if route else ["all"])}
        self.enc = nn.ModuleDict({k: nn.GRU(n, d, batch_first=True) for k, n in dims.items()})
        self.heads = nn.ModuleDict({k: nn.Linear(d, n) for k, n in sizes.items()})

    def encode(self, x, lengths=None):
        """Векторы кодировщиков: среднее состояний GRU по настоящим кадрам. -> {имя кодировщика: [B, d]}; общий называется all."""
        if lengths is None:
            lengths = torch.full((x.shape[0],), x.shape[1])
        lengths = lengths.to(x.device)                                    # вход может лежать на видеокарте
        mask = (torch.arange(x.shape[1], device=x.device)[None] < lengths[:, None]).unsqueeze(2)
        pool = lambda h: (h * mask).sum(1) / lengths[:, None]             # среднее только по настоящим кадрам
        return {k: pool(enc(x[..., self.route[k]] if self.route else x)[0]) for k, enc in self.enc.items()}

    def forward(self, x, lengths=None):
        z = self.encode(x, lengths)
        return {k: head(z[k if self.route else "all"]) for k, head in self.heads.items()}


def fit(model, X, Y, epochs=60, lr=3e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        out = model(X)
        sum(nn.functional.cross_entropy(out[k], Y[k]) for k in out).backward()
        opt.step()
    return model


def sign_scores(model, X, codes, lengths=None):
    """Правило (2.5) при равных априорных вероятностях. codes: {жест: {компонент: индекс}} -> имена, S[B, жесты]."""
    with torch.no_grad():
        lp = {k: torch.log_softmax(v, 1) for k, v in model(X, lengths).items()}
    names = list(codes)
    return names, torch.stack([sum(lp[k][:, codes[s][k]] for k in lp) for s in names], 1).numpy()


# ---------------------------------------------------------------- показатели
def ties(S, y):
    """По каждой записи: сколько оценок строго выше верной и сколько равны ей, считая её саму."""
    S = np.asarray(S, float)
    own = S[np.arange(len(y)), y][:, None]
    return (S > own).sum(1), (S == own).sum(1)


def topk(S, y, k=1):
    """Доля записей, у которых верный ответ среди первых k. Равные оценки (правило (2.5) даёт их единицам с одним кодом)
    считаются так, как если бы порядок среди равных был случайным: берётся ожидание."""
    above, tied = ties(S, y)
    return float(np.clip((k - above) / tied, 0, 1).mean())


def mrr(S, y):
    """Среднее обратное место верного ответа; при равных оценках — ожидание по местам среди равных."""
    above, tied = ties(S, y)
    return float(np.mean([np.mean(1 / (a + np.arange(1, t + 1))) for a, t in zip(above, tied)]))


def balanced_accuracy(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return float(np.mean([np.mean(p[y == c] == c) for c in np.unique(y)]))


def mcc(y, p):
    """Коэффициент корреляции Мэтьюса для многих классов."""
    y, p = np.asarray(y), np.asarray(p)
    cls = np.union1d(y, p)
    t, q = np.array([np.sum(y == c) for c in cls], float), np.array([np.sum(p == c) for c in cls], float)
    s, c = len(y), np.sum(y == p)
    den = np.sqrt((s * s - (q * q).sum()) * (s * s - (t * t).sum()))
    return float((c * s - (t * q).sum()) / den) if den else 0.0


def bootstrap_ci(per_signer, n=20000, level=0.99, seed=0):
    """Интервал среднего по исполнителям: пересэмплирование исполнителей, как в [30].
    Для сравнения двух вариантов передать попарные разности по исполнителям."""
    x, rng = np.asarray(per_signer, float), np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return tuple(np.quantile(m, [(1 - level) / 2, (1 + level) / 2]))


# ---------------------------------------------------------------- самопроверка
def _rot(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))                                   # собственный поворот


def _checks(rng):
    """Шаги 1–4 самопроверки: система кисти, пропуски, согласованность, база кодов и показатели."""
    # 1. форма не зависит от сдвига, масштаба и поворота; ориентация поворачивается вместе с кистью
    h, Rot = rng.normal(size=(5, 21, 3)), _rot(rng)
    q0, R0 = hand_frame(h)
    q1, R1 = hand_frame(2.7 * h @ Rot.T + rng.normal(size=3))
    assert np.allclose(q0, q1, atol=1e-6) and np.allclose(R1, Rot @ R0, atol=1e-6)
    assert np.allclose(np.einsum("tji,tjk->tik", R0, R0), np.eye(3), atol=1e-6)
    a = 0.7                                                                # то же в плоскости кадра
    Rot2 = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    q0, e0 = hand_frame_2d(h[..., :2])
    q1, e1 = hand_frame_2d(1.9 * h[..., :2] @ Rot2.T + rng.normal(size=2))
    assert np.allclose(q0, q1, atol=1e-6) and np.allclose(e1, e0 @ Rot2.T, atol=1e-6)
    rec2 = dict(rh=h[..., :2], ls=np.tile([-0.5, 0.0], (5, 1)), rs=np.tile([0.5, 0.0], (5, 1)))
    assert features(rec2).shape == (5, 49) and channels(2)["m"].stop == 48 and CHANNELS["m"].stop == 78

    # 2. пропуски: короткий — линейно, край — ближайший кадр, длинный — не восстанавливается
    x = np.arange(12, dtype=float)[:, None, None] * np.ones((12, 2, 3))
    x[[0, 4, 5]] = np.nan
    y, ok = impute(x, max_gap=2)
    assert np.allclose(y[:, 0, 0], np.r_[1, np.arange(1, 12)]) and ok.sum() == 9
    x[2:9] = np.nan
    assert (impute(x, max_gap=2)[0][5] == 0).all()

    # 3. согласованность: 2 разметчика, 10 единиц, согласие 0,8, ожидаемое 0,5 -> 0,6
    r1, r2 = list("AAAAABBBBB"), list("AAAABBBBBA")
    assert abs(cohen_kappa(r1, r2) - 0.6) < 1e-9 and abs(fleiss_kappa(np.array([r1, r2]).T) - 0.6) < 1e-9
    assert abs(fleiss_kappa(np.array([r1, r1, r1]).T) - 1) < 1e-9

    # 4. расстояние, соседи, различимость, показатели
    codes = {"a": dict(h=0, l=0), "b": dict(h=1, l=0), "c": dict(h=1, l=1), "d": dict(h=1, l=1)}
    assert distance(codes["a"], codes["c"]) == 2 and neighbors(codes, "a") == ["b"] and uniqueness(codes) == 0.5
    yt, yp = [1, 1, 1, 0, 0, 0], [1, 1, 0, 0, 0, 1]                        # TP = TN = 2, FP = FN = 1
    assert abs(balanced_accuracy(yt, yp) - 2 / 3) < 1e-9 and abs(mcc(yt, yp) - 1 / 3) < 1e-9 and mcc(yt, yt) == 1


def synthetic(rng):
    """Синтетика самопроверки. Каналы в ней независимы, поэтому числа на ней проверяют код и ничего не говорят
    о настоящих данных. Возвращает словарь: nv, lex, seen, unseen и пары (признаки, имена жестов) Xtr, Xte, Xun."""
    # 5. сквозной прогон на синтетике: жест = сочетание (форма, место, ориентация, движение)
    nv = dict(h=5, l=4, o=4, m=3)
    protos = rng.normal(size=(nv["h"], 21, 3))
    protos[:, [0, 5, 9, 17]] = [[0, 0, 0], [-0.3, 1, 0], [0, 1, 0], [0.4, 0.9, 0]]   # ладонь задаёт систему кисти
    locs, rots = rng.uniform(-1, 1, (nv["l"], 3)), [_rot(rng) for _ in range(nv["o"])]

    def sample(c, T=24, noise=0.03):
        t = np.linspace(0, 1, T)[:, None]
        path = [0 * t * [1, 0, 0], t * [0.6, 0, 0], 0.3 * np.hstack([np.cos(6.28 * t) - 1, np.sin(6.28 * t), 0 * t])][c["m"]]
        hand = (protos[c["h"]] + rng.normal(scale=noise, size=(21, 3))) @ rots[c["o"]].T
        s, d = rng.uniform(0.5, 2), rng.normal(size=3)                     # расстояние до камеры и сдвиг кадра
        rh = (0.2 * hand[None] + (locs[c["l"]] + path)[:, None]) * s + d
        sh = lambda v: np.tile(np.array(v) * s + d, (T, 1))
        return features(dict(rh=rh, ls=sh([-0.5, 0, 0]), rs=sh([0.5, 0, 0])))

    combos = [dict(zip(COMPS, v)) for v in np.ndindex(*nv.values())]
    rng.shuffle(combos)
    lex = {f"g{i}": c for i, c in enumerate(combos[:80])}
    tr_ids, un_ids = split_unseen(lex, frac=0.25, seed=0)
    assert len(un_ids) == 20 and not set(tr_ids) & set(un_ids) and split_unseen(lex, 0.25, 0)[1] == un_ids
    seen, unseen = {s: lex[s] for s in tr_ids}, {s: lex[s] for s in un_ids}
    for k in COMPS:                                                        # каждое значение встречается в обучении
        assert {c[k] for c in seen.values()} == {c[k] for c in lex.values()}
    pack = lambda signs, n: (torch.tensor(np.stack([sample(c) for c in signs.values() for _ in range(n)])),
                             [s for s in signs for _ in range(n)])
    Xtr, ytr = pack(seen, 4)                                               # 4 примера на жест
    Xte, yte = pack(seen, 4)
    Xun, yun = pack(unseen, 4)
    return dict(nv=nv, lex=lex, seen=seen, unseen=unseen, Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte, Xun=Xun, yun=yun)


def selftest_data():
    """Те же данные, что в --selftest: генератор случайных чисел проходит те же шаги 1–4."""
    rng = np.random.default_rng(0)
    _checks(rng)
    return synthetic(rng)


def _selftest():
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    _checks(rng)
    D = synthetic(rng)
    nv, lex, seen = D["nv"], D["lex"], D["seen"]
    Xtr, ytr, Xte, yte, Xun, yun = (D[k] for k in ("Xtr", "ytr", "Xte", "yte", "Xun", "yun"))
    mu, sd = Xtr.mean((0, 1)), Xtr.std((0, 1)) + 1e-6                      # стандартизация по обучающей выборке
    Xtr, Xte, Xun = [(x - mu) / sd for x in (Xtr, Xte, Xun)]
    Ytr = {k: torch.tensor([seen[s][k] for s in ytr]) for k in COMPS}
    for name, route in (("общий кодировщик", None), ("кодировщик на канал", CHANNELS)):
        torch.manual_seed(0)
        model = fit(MultiHead(Xtr.shape[2], nv, route=route), Xtr, Ytr)
        with torch.no_grad():
            acc = {k: float((model(Xte)[k].argmax(1) == torch.tensor([seen[s][k] for s in yte])).float().mean()) for k in COMPS}
            pad = torch.cat([Xun, torch.zeros(len(Xun), 7, Xun.shape[2])], 1)   # дополнение нулями не меняет ответ
            full = torch.full((len(Xun),), Xun.shape[1])
            assert all(torch.allclose(model(pad, full)[k], model(Xun)[k], atol=1e-5) for k in COMPS)
        names, S = sign_scores(model, Xun, lex)
        y = [names.index(s) for s in yun]
        print(f"{name} (синтетика): компоненты", {k: round(v, 2) for k, v in acc.items()},
              "| без примеров top-1:", round(topk(S, y), 2), "| MRR:", round(mrr(S, y), 2), "| случайно:", round(1 / len(lex), 3))
    assert min(acc.values()) > 0.8 and topk(S, y) > 0.5                    # проверяется вариант «кодировщик на канал»
    lo, hi = bootstrap_ci([0.5, 0.6, 0.7, 0.55, 0.65])
    assert lo < 0.6 < hi
    print("самопроверка пройдена")


if __name__ == "__main__":
    _selftest() if "--selftest" in sys.argv else print(__doc__)
