"""Один прогон по конфигу: обучение, оценка, журнал прогона (письмо 0001: Д5, Д6, Д7 и п. 10; правки письма 0007).
Запуск: python opyt.py --config configs/<вариант>.json --fold 0 --seed 0 [--split 0] [--select] [--out runs]
Данные: "synthetic" — синтетика самопроверки; иначе корпус [30] через adapter.py: записи единиц, у которых есть код.
Для корпуса в конфиге: codes — папка с kod_v<версия>.csv и alifbo_v<версия>.csv; base_version (по умолчанию 1.0);
input: "30" — вход по способу [30] вместо каналов § 2.4; cache — папка кэша признаков.
Набор данных сам говорит ключом changes, дописываются ли к вектору разности формы и ориентации ведущей кисти: да для входа
из каналов § 2.4 (В1, В2, Ж0–Ж3; письмо 0008), нет для входа [30] и для синтетики самопроверки. Конфигом это не меняется.
Ключи конфига: series, arm, data, heads (components | sign | both), encoder (shared | channel), d, lr, epochs, batch, device,
sign_by (head | rule | fusion), lambda, min_count; max_gap — порог восстановления пропусков в кадрах (по умолчанию 8; 0 — без
восстановления, серия К4); missing_bins — границы долей кадров без ведущей кисти: показатели компонентов даются и по группам
проверочных записей (metrics.by_missing); diagnostic — диагностический прогон: маршрут может не покрывать вектор,
журнал не идёт в таблицы сравнения; на корпусе batch = 64; primary — путь первичного показателя для внутренней проверки
(например comp.mean.bal_acc); route — {компонент: [группы столбцов]} вместо соответствия ROUTE; cross — компонент, на канал
которого смотрят все головы (диагностика К3, таблица K3_cross; только вместе с diagnostic); base — {ключ: значение},
чем базовый вариант серии отличается от этого: тогда размер слоя подбирается под число параметров базового (П2).
Порядок на корпусе: сначала прогон с --select, затем основной; он берёт число эпох из журнала _select (П3).
Сетка шага обучения и слоя (п. 7.2; правило письма 0012 консультанта_1): grid — {base: имя базового варианта серии, d: [слои],
lr: [шаги]}, один и тот же в конфигах всех вариантов серии. Сначала внутренняя проверка базового варианта при каждом наборе
и каждом из трёх зёрен фолда: --select --grid <номер набора>. После этого любой прогон фолда сам берёт набор с наибольшим
средним по зёрнам (grid_choice) и пишет выбор в журнал (config.grid); таблица выбора: python tablitsy.py <серия> --grid.
В серии с разбиениями по жестам (--split) набор выбирается в каждой паре «фолд, разбиение».
Итоговая модель варианта на всех исполнителях: python seriya.py configs/<серия> --final <вариант> — после серии; число эпох и
набор сетки берутся из журналов основных прогонов варианта по плану серии (final_run, final_settings), показателей у неё нет.
Серия К7 (письмо 0020 консультанта_1) считается в прогонах К5. merge_letters — буквы с одним кодом экспертов становятся одним
классом (вариант Б1). Если в наборе есть буквы, прогон с оценкой жеста пишет показатели на записях букв (metrics.letters) и
число групп одинаковых букв (letter_groups). search — поиск в словаре: единицы галереи ранжируются по правилу (2.5) с их
кодами (rule) или по косинусной близости векторов кодировщика (cosine); показатели идут в metrics.search.
Основной прогон пишет рядом с журналом файл весов <имя журнала>.pt; его имя и sha256 идут в журнал (ключ weights). Запись по
этому файлу распознаёт raspoznat.py. Файлы весов остаются на лабораторном ПК (письмо 0014 консультанта_1)."""
import argparse
import functools
import hashlib
import json
import os
import platform
import statistics
import subprocess
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:2")               # детерминизм GRU на CUDA (документация torch.nn.RNN)

import numpy as np
import torch
from torch import nn

import komponent_tajriba as kt
from tablitsy import SEEDS

LAMBDAS = (0, 0.25, 0.5, 1, 2)                                            # п. 7.1, вариант Ж3
PRIMARY = "comp.mean.acc"                                                 # первичный показатель внутренней проверки, если в конфиге нет primary
# Компонент -> группы столбцов входа его кодировщика: п. 7.1 письма 0001 с поправкой П1 письма 0007.
# К каждому добавляются признаки «измерено» (ok); dh, do — изменение формы и ориентации ведущей кисти во времени.
ROUTE = dict(h=["h"], h2=["h2"], o=["o"], l=["l"], tau=["l", "o2", "l2", "m2"], m=["m"], mu=["m", "dh", "do"], rho=["m"])
HERE = Path(__file__).resolve().parent
CODE = ("opyt.py", "komponent_tajriba.py", "adapter.py")                  # расчётный код: его правка меняет code_hash журнала


# ---------------------------------------------------------------- данные
def synthetic_bundle():
    """Синтетика самопроверки в общем виде: записи, единицы, исполнители, коды, фолды.
    Обучающие примеры поделены между исполнителями s1 и s2, проверочные принадлежат s0."""
    D = kt.selftest_data()
    X, unit, signer = [], [], []
    for part, names, who in (("Xtr", "ytr", None), ("Xte", "yte", "s0"), ("Xun", "yun", "s0")):
        for i, (x, s) in enumerate(zip(D[part], D[names])):
            X.append(x.numpy())
            unit.append(s)
            signer.append(who or ("s1", "s2")[i % 4 // 2])
    # changes=False: синтетика подаётся как есть, иначе показатели самопроверки не воспроизвести (проверка приёмки Д6)
    return dict(X=X, unit=unit, signer=signer, fps=[1.0] * len(X), codes=D["lex"], sizes=D["nv"], d=3, two=False, changes=False,
                folds={0: dict(test=["s0"], inner=["s2"])}, unseen={0: list(D["unseen"])},
                version="synthetic", base_version="selftest", prep_hash="selftest")


def inner_signers(order, test, counts, need=100):
    """Внутренняя проверка (п. 5.5.4 и письмо 0010): исполнитель, следующий за тестовым; пока у набранных меньше need
    оцениваемых записей, добавляется следующий. order — исполнители фолдов по порядку; counts — их оцениваемые записи."""
    out = []
    for step in range(1, len(order)):
        out.append(order[(order.index(test) + step) % len(order)])
        if sum(counts.get(s, 0) for s in out) >= need:
            break
    return out


def corpus_input(cfg, version):
    """-> (функция rec_id -> вектор входа записи, ключ подготовки): вход [30] или каналы § 2.4 из кэша признаков.
    Один путь для обучения и для распознавания по сохранённым весам (raspoznat.py)."""
    import adapter                                                         # здесь, а не сверху: синтетике корпус не нужен
    if cfg.get("input") == "30":
        return adapter.input30, "input30"
    return adapter.feature_cache(dict(max_gap=cfg.get("max_gap", 8), two=True, place2d=True, corpus=version), root=cfg.get("cache", HERE / "cache"))   # max_gap=0: без восстановления (К4)


def corpus_bundle(cfg):
    """Набор из корпуса [30]: записи единиц, у которых есть код (п. 5.5.1). Фолды — исполнители списков [30] по порядку
    кодов; внутренние исполнители — по inner_signers. Вход [30] идёт без разностей; каналы § 2.4 — с разностями и с местом
    в плоскости кадра (письмо 0010). skip — записи с неверной меткой: они не оцениваются; suspect — записи с вопросом к
    владельцу корпуса: они остаются в данных и считаются в журнале прогона."""
    import adapter                                                         # здесь, а не сверху: синтетике корпус не нужен
    import razmetka
    version, base = adapter.version()["sha256"][:12], cfg.get("base_version", "1.0")
    codes, sizes = razmetka.load_kod(HERE / cfg["codes"], base)           # путь в конфиге — от папки кода
    recs = [r for r in adapter.list_recordings() if r["unit_id"] in codes]
    get, key = corpus_input(cfg, version)
    X = [get(r["rec_id"]) for r in recs]
    wrong, who = adapter.wrong_labels(), sorted(adapter.folds())
    skip = {i for i, r in enumerate(recs) if r["rec_id"] in wrong}
    letters = {u: adapter.category(u) for u in codes if adapter.category(u) in adapter.CATEGORIES[1:3]}   # единица-буква -> алфавит
    counts = {s: sum(r["signer"] == s for i, r in enumerate(recs) if i not in skip) for s in who}
    return dict(X=X, unit=[r["unit_id"] for r in recs], signer=[r["signer"] for r in recs], fps=[r["fps"] for r in recs], codes=codes,
                sizes=sizes, d=3, two=True, place2d=True, changes=cfg.get("input") != "30", version=version, base_version=base, prep_hash=key,
                skip=skip, suspect=[r["suspect"] for r in recs], gallery=gallery_records(recs, skip), letters=letters,
                folds={i: dict(test=[s], inner=inner_signers(who, s, counts)) for i, s in enumerate(who)})


def load_bundle(cfg):
    return synthetic_bundle() if cfg["data"] == "synthetic" else corpus_bundle(cfg)


def length_cap(lengths):
    """Д5: длина записи ограничивается 99-м процентилем по корпусу."""
    return int(np.percentile(lengths, 99))


def pad_batch(seqs, cap=None):
    """Д5: записи разной длины -> X[B, Tmax, F] с нулями справа и вектор длин."""
    seqs = [torch.as_tensor(s[:cap]) for s in seqs]
    lengths = torch.tensor([len(s) for s in seqs])
    X = torch.zeros(len(seqs), int(lengths.max()), seqs[0].shape[1])
    for i, s in enumerate(seqs):
        X[i, :len(s)] = s
    return X, lengths


def select(bundle, fold, split=None, hold_inner=False, inner=None):
    """Индексы записей: обучение, проверка на виденных единицах, проверка на невиданных единицах.
    hold_inner=True — внутренняя проверка: тестовый исполнитель не участвует вовсе (п. 5.5.4).
    inner — внутренние исполнители, если они не те, что записаны у фолда (pair_inner)."""
    f = bundle["folds"][fold]
    test, inner = set(f["test"]), set(f["inner"] if inner is None else inner)
    unseen = set()
    if split is not None:
        unseen = set(bundle.get("unseen", {}).get(split) or kt.split_unseen(bundle["codes"], bundle.get("frac", 0.2), split)[1])
    away, out = (test | inner, inner) if hold_inner else (test, test)
    coded = [i for i, u in enumerate(bundle["unit"]) if u in bundle["codes"]]   # только размеченные единицы (п. 5.5.1)
    who, skip = bundle["signer"], bundle.get("skip", ())                   # skip: записи с неверной меткой не оцениваются, как в [30]
    train = [i for i in coded if who[i] not in away and bundle["unit"][i] not in unseen]   # записи без исполнителя остаются в обучении
    ev_seen = [i for i in coded if who[i] in out and bundle["unit"][i] not in unseen and i not in skip]
    ev_unseen = [i for i in coded if who[i] in out and bundle["unit"][i] in unseen and i not in skip]
    return train, ev_seen, ev_unseen, sorted(unseen)


def pair_inner(bundle, fold, split):
    """Внутренние исполнители пары «фолд, разбиение» для внутренней проверки по показателю жестов без примеров (письмо 0022
    консультанта_1): исполнители фолда; если у них нет ни одной оцениваемой записи невиданных единиц, добавляется следующий
    исполнитель, пока такая запись не появится. Порядок: исполнители фолдов по кругу после тестового, затем остальные
    исполнители с кодом. Добавленные стоят в конце списка; если записей нет ни у кого, в списке вся обучающая часть."""
    f, order = bundle["folds"][fold], [x["test"][0] for x in bundle["folds"].values()]
    unseen, who, skip = set(select(bundle, fold, split)[3]), bundle["signer"], bundle.get("skip", ())
    have = {w for i, (u, w) in enumerate(zip(bundle["unit"], who)) if u in unseen and u in bundle["codes"] and i not in skip}
    ring = [order[(order.index(f["test"][0]) + k) % len(order)] for k in range(1, len(order))]
    rest = [s for s in ring + sorted({w for w in who if w is not None} - set(order)) if s not in f["inner"]]
    inner = list(f["inner"])
    while not have & set(inner) and rest:
        inner.append(rest.pop(0))
    return inner


def ordinary_records(bundle, fold, split):
    """Обычный режим К6: записи невиданных единиц от исполнителей, которые были в обучении (письмо 0017 консультанта_1).
    Строгий режим — записи тех же единиц от тестового исполнителя — даёт select()."""
    test, unseen = set(bundle["folds"][fold]["test"]), set(select(bundle, fold, split)[3])
    who, skip = bundle["signer"], bundle.get("skip", ())
    return [i for i, u in enumerate(bundle["unit"]) if u in unseen and u in bundle["codes"] and who[i] is not None and who[i] not in test and i not in skip]


def groups(d_in, d, two, changes=True, place2d=False):
    """Именованные группы столбцов: каналы kt.channels; ok — признаки «измерено»; dh, do — столбцы, которые
    with_changes дописывает справа от вектора из d_in значений (их нет, если набор идёт без разностей)."""
    g = {k: list(range(s.start, s.stop)) for k, s in kt.channels(d, two, place2d).items()}
    g["ok"] = sorted(set(range(d_in)) - {i for v in g.values() for i in v})
    if changes:
        g.update(dh=[d_in + i for i in g["h"]], do=[d_in + i for i in g["o"]])
    return g


def with_changes(x, ch, fps=1.0):
    """П. 7.1, внутреннее движение: справа дописываются разности формы и ориентации ведущей кисти между соседними
    кадрами, за секунду. Через кадр без кисти разность не считается, как скорость в kt._place."""
    hq = x[:, ch["h"].start:ch["o"].stop]
    have = np.abs(x[:, ch["h"]]).sum(1) > 0
    dx = np.diff(hq, axis=0, prepend=hq[:1]) * fps
    dx[~have] = 0
    dx[1:][~have[:-1]] = 0
    return np.concatenate([x, dx], 1).astype(np.float32)


def routing(cfg, heads, d_in, bundle):
    """Компонент -> номера столбцов входа его кодировщика; d_in — ширина вектора без разностей. Каналы вместе обязаны
    покрывать весь вектор вместе с разностями: у вариантов «общий» и «свой на канал» один и тот же вход (П1, письмо 0008).
    Без ключа route действует соответствие ROUTE. При своём route покрытие не проверяется на синтетике (одиночные каналы
    нужны проверкам) и в диагностических прогонах с ключом diagnostic (таблица K3_cross; письмо 0010). Ключ cross называет
    компонент, канал которого получают все головы: так считается строка таблицы K3_cross."""
    if cfg.get("route") and cfg.get("cross"):
        raise ValueError("свой маршрут (route) и cross вместе не задаются")
    g = groups(d_in, bundle["d"], bundle["two"], bundle["changes"], bundle.get("place2d", False))
    names = cfg.get("route") or {k: ROUTE[cfg.get("cross") or k] + ["ok"] for k in heads}
    route = {k: [i for n in names[k] for i in g[n]] for k in heads}
    left = {i for v in g.values() for i in v} - {i for v in route.values() for i in v}
    if left and not ((cfg.get("route") or cfg.get("cross")) and (cfg.get("data") == "synthetic" or cfg.get("diagnostic"))):
        raise ValueError(f"каналы не покрывают весь вектор, вне каналов остались: {[n for n, v in g.items() if set(v) & left]}")
    return route


def n_params(enc_dims, sizes, d):
    """Число параметров kt.MultiHead: GRU 3d(n + d + 2) на кодировщик со входом n и голова d·k + k на k значений."""
    return sum(3 * d * (n + d + 2) for n in enc_dims) + sum(d * k + k for k in sizes.values())


def width(enc_dims, sizes, target):
    """П2: размер скрытого слоя, при котором число параметров ближе всего к target."""
    return min(range(1, 1025), key=lambda d: abs(n_params(enc_dims, sizes, d) - target))


def tensors(bundle, idx, cap, mu=None, sd=None):
    """Стандартизация по обучающей части (п. 5.5.5) и пакет с нулями справа. Если набор идёт с разностями (changes),
    with_changes дописывает их к каждой записи: они входят в общий вектор всех вариантов с каналами (письмо 0008)."""
    seqs = [bundle["X"][i][:cap] for i in idx]
    if bundle["changes"]:
        ch = kt.channels(bundle["d"], bundle["two"], bundle.get("place2d", False))
        seqs = [with_changes(s, ch, bundle["fps"][i]) for s, i in zip(seqs, idx)]   # частота кадров записи обязательна
    seqs = [torch.as_tensor(s) for s in seqs]
    if mu is None:
        flat = torch.cat(seqs)
        mu, sd = flat.mean(0), flat.std(0) + 1e-6
    X, L = pad_batch([(s - mu) / sd for s in seqs])
    return X, L, mu, sd


# ---------------------------------------------------------------- модель и обучение
def train(model, X, L, Y, cfg, seed, device, epochs, on_epoch=None):
    """Adam, потери голов складываются без весов. batch=None — полный пакет без перемешивания, как fit()."""
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    g = torch.Generator().manual_seed(seed)
    n, bs = len(X), cfg.get("batch") or len(X)
    for ep in range(epochs):
        order = torch.randperm(n, generator=g) if bs < n else torch.arange(n)
        for i in range(0, n, bs):
            b = order[i:i + bs]
            opt.zero_grad()
            out = model(X[b, :int(L[b].max())].to(device), L[b])
            live = [k for k in out if (Y[k][b] >= 0).any()]                # голова без пригодных меток в пакете пропускается
            if live:
                sum(nn.functional.cross_entropy(out[k], Y[k][b].to(device), ignore_index=-100) for k in live).backward()
                opt.step()
        if on_epoch:
            on_epoch(ep + 1)


@torch.no_grad()
def predict(model, X, L, device, bs=512, call=None):
    """Выходы голов по пакетам; call=model.encode — векторы кодировщиков."""
    call = call or model
    outs = [call(X[i:i + bs, :int(L[i:i + bs].max())].to(device), L[i:i + bs]) for i in range(0, len(X), bs)]
    return {k: torch.cat([o[k] for o in outs]).cpu() for k in outs[0]}


# ---------------------------------------------------------------- показатели
def comp_metrics(out, units, codes, comps, ok):
    """Показатели по компонентам. Записи с редким значением компонента в его оценке не участвуют (п. 5.4)."""
    m = {}
    for k in comps:
        y, p = np.array([codes[u][k] for u in units]), out[k].argmax(1).numpy()
        y, p = y[np.isin(y, ok[k])], p[np.isin(y, ok[k])]
        m[k] = dict(acc=float(np.mean(y == p)), bal_acc=kt.balanced_accuracy(y, p), mcc=kt.mcc(y, p), n=len(y))
    m["mean"] = {s: float(np.mean([m[k][s] for k in comps])) for s in ("acc", "bal_acc", "mcc")}
    return m


def floors(train_units, eval_units, codes, sizes, comps, ok):
    """Уровни сравнения: самый частый класс обучающей части и случайный выбор; на тех же записях, что оценка."""
    f = {}
    for k in comps:
        vals, cnt = np.unique([codes[u][k] for u in train_units], return_counts=True)
        y = np.array([codes[u][k] for u in eval_units])
        f[k] = dict(majority_acc=float(np.mean(y[np.isin(y, ok[k])] == vals[cnt.argmax()])), random_acc=1 / sizes[k])
    return f


def rule_scores(out, vocab, codes, comps):
    """Правило (2.5) при равных априорных вероятностях -> S[записи, единицы словаря]."""
    lp = {k: torch.log_softmax(out[k], 1) for k in comps}
    return torch.stack([sum(lp[k][:, codes[s][k]] for k in comps) for s in vocab], 1).numpy()


def by_group(S, vocab, codes, comps):
    """Счёт «до группы»: единицы с одинаковым кодом считаются одной. -> (S по группам, единица -> номер группы)."""
    key = [tuple(codes[s][k] for k in comps) for s in vocab]
    cols = sorted({c: i for i, c in reversed(list(enumerate(key)))}.values())   # первая единица каждой группы
    col_of = {key[i]: j for j, i in enumerate(cols)}
    return S[:, cols], {s: col_of[c] for s, c in zip(vocab, key)}


def ranks(S, y):
    return dict(top1=kt.topk(S, y, 1), top5=kt.topk(S, y, 5), mrr=kt.mrr(S, y))


NEIGHBOR_BINS = dict(n0=lambda n: n == 0, n1_2=lambda n: 1 <= n <= 2, n3plus=lambda n: n >= 3)


def zero_shot(out_un, units_un, out_seen, units_seen, codes, comps, unseen, levels=None):
    """П. 8: словарь из невиданных единиц и словарь из всех размеченных; строгий счёт и счёт «до группы».
    n — число оцениваемых записей невиданных единиц.
    levels (серия К6) — {prior: {компонент: логарифмы частот значений в обучающей части}, neighbors: {единица: число соседей
    по формуле (2.3) среди всех размеченных}}. Тогда рядом с показателями даются уровни сравнения: random_top1 — случайный
    выбор из словаря; prior_top1 — один ответ на все записи, единица с самым вероятным по обучающей части кодом; и by_neighbors
    — top-1 по словарю невиданных единиц, счёт «до группы», по числу соседей единицы: 0; 1–2; 3 и больше."""
    every = list(codes)
    res = {"nonunique_share": 1 - kt.uniqueness({s: {k: codes[s][k] for k in comps} for s in every}), "n": len(units_un)}
    flat = {k: levels["prior"][k][None].expand(len(units_un), -1) for k in comps} if levels else None
    for mode in ("strict", "group"):
        r = {}
        for name, vocab in (("unseen", unseen), ("all", every)):
            S, pos = rule_scores(out_un, vocab, codes, comps), {s: i for i, s in enumerate(vocab)}
            P = rule_scores(flat, vocab, codes, comps) if levels else None
            if mode == "group":
                S, pos = by_group(S, vocab, codes, comps)
                P = by_group(P, vocab, codes, comps)[0] if levels else None
            y = [pos[u] for u in units_un]
            level = dict(random_top1=1 / S.shape[1], prior_top1=kt.topk(P, y, 1)) if levels else {}
            if name == "unseen":
                r[name] = {**ranks(S, y), **level}
                if levels and mode == "group":
                    near = [levels["neighbors"][u] for u in units_un]
                    rows = {g: [i for i, n in enumerate(near) if inside(n)] for g, inside in NEIGHBOR_BINS.items()}
                    res["by_neighbors"] = {g: dict(top1=kt.topk(S[v], [y[i] for i in v], 1), n=len(v)) for g, v in rows.items() if v}
                continue
            a = kt.topk(S, y, 1)
            S2 = rule_scores(out_seen, vocab, codes, comps)
            S2, pos2 = by_group(S2, vocab, codes, comps) if mode == "group" else (S2, pos)
            b = kt.topk(S2, [pos2[u] for u in units_seen], 1) if units_seen else float("nan")
            r[name] = dict(top1_unseen=a, mrr_unseen=kt.mrr(S, y), top1_seen=b, hmean=2 * a * b / (a + b) if a + b else 0.0, **level)
        res[mode] = r
    return res


def sign_scores(out, cfg, vocab, codes, comps, lam):
    """Оценки жестов по словарю обучающих единиц: голова жеста, правило (2.5) или их сумма с весом λ (Ж3)."""
    how = cfg["sign_by"]
    head = out["sign"].numpy() if how in ("head", "fusion") else 0
    rule = rule_scores(out, vocab, codes, comps) if how in ("rule", "fusion") else 0
    return head + (lam if how == "fusion" else 1) * rule


COUNT_BINS = dict(n1=lambda n: n == 1, n2=lambda n: n == 2, n3_4=lambda n: 3 <= n <= 4, ge5=lambda n: n >= 5, le4=lambda n: n <= 4)


def sign_metrics(S, units, signers, vocab, counts=None):
    """Macro top-1 и top-5: сначала по каждому исполнителю, затем среднее по исполнителям, как в [30].
    counts — {единица: число обучающих записей}: тогда top-1 даётся и по группам классов (by_count; серия К5): 1, 2, 3–4,
    от пяти записей и сводная группа до четырёх; среднее по исполнителям, у которых в группе есть записи."""
    pos, per, by = {s: i for i, s in enumerate(vocab)}, {}, {k: [] for k in COUNT_BINS}
    for who in sorted(set(signers)):
        mine = [i for i, w in enumerate(signers) if w == who]
        rows = [i for i in mine if units[i] in pos]                        # запись учитывается, если её класс есть в обучении
        y = [pos[units[i]] for i in rows]
        per[who] = dict(n=len(rows), skipped=len(mine) - len(rows))        # skipped: класс записи в обучении отсутствует
        if rows:
            per[who].update(top1=kt.topk(S[rows], y, 1), top5=kt.topk(S[rows], y, 5))
        for name, inside in COUNT_BINS.items() if counts else ():
            part = [i for i in rows if inside(counts[units[i]])]
            if part:
                by[name].append((kt.topk(S[part], [pos[units[i]] for i in part], 1), len(part)))
    seen = [v for v in per.values() if v["n"]]
    mean = {k: float(np.mean([v[k] for v in seen])) for k in ("top1", "top5")} if seen else {}
    groups = {"by_count": {k: dict(top1=float(np.mean([t for t, _ in v])), n=sum(n for _, n in v)) for k, v in by.items() if v}} if counts else {}
    return {**mean, **groups, "by_signer": per}


def gallery_records(recs, skip=()):
    """К7: галерея поиска — {единица: номер её записи из видеословаря}; если записей несколько, первая по идентификатору.
    skip — номера записей с неверной меткой: в галерею они не идут."""
    out = {}
    for i in sorted((i for i, r in enumerate(recs) if r["source"] == "словарь" and i not in skip), key=lambda i: recs[i]["rec_id"]):
        out.setdefault(recs[i]["unit_id"], i)
    return out


def letter_groups(letters, codes):
    """К7: группы одинаковых букв — две и больше букв с одним кодом экспертов по всем компонентам. letters — {единица-буква:
    алфавит}; цифры и слова в группы не входят. Группы и буквы в них идут по порядку имён."""
    by = {}
    for u in sorted(letters):
        by.setdefault(tuple(sorted(codes[u].items())), []).append(u)
    return [g for g in by.values() if len(g) > 1]


def group_kinds(groups, letters):
    """Число групп трёх видов: cross — только между алфавитами (по одной букве из каждого); within — внутри одного алфавита;
    mixed — оба алфавита и больше двух букв."""
    kind = lambda g: "within" if len({letters[u] for u in g}) == 1 else "cross" if len(g) == 2 else "mixed"
    return {k: sum(kind(g) == k for g in groups) for k in ("cross", "within", "mixed")}


def letter_metrics(S, units, vocab, letters, codes):
    """К7, часть А: показатели на записях букв. S[записи, классы словаря vocab]; units — единицы записей.
    По протоколу [30], когда класс записи есть в обучении: n, errors, top1; cross_errors — ошибки «та же буква другого
    алфавита» (ответ — буква с тем же кодом из другого алфавита) и их доля cross_share среди ошибок.
    С зачётом одинаковых букв: n_merged — записи букв, у группы которых есть обучающие записи; top1_merged — верным считается
    и ответ-буква с тем же кодом. При объединённых классах (Б1) обе пары чисел совпадают, поэтому top1_merged двух вариантов
    считается на одних и тех же записях."""
    code = lambda u: tuple(sorted(codes[u].items()))
    pos, have = set(vocab), {code(u) for u in vocab if u in letters}      # have: коды букв, у которых есть обучающие записи
    rows = [i for i, u in enumerate(units) if u in letters and code(u) in have]
    if not rows:
        return None
    true, guess = [units[i] for i in rows], [vocab[j] for j in S[rows].argmax(1)]
    hit = [g == t for t, g in zip(true, guess)]
    same = [g != t and g in letters and code(g) == code(t) for t, g in zip(true, guess)]   # ответ — другая буква с тем же кодом
    own = [t in pos for t in true]
    n, errors = sum(own), sum(o and not h for o, h in zip(own, hit))
    cross = sum(o and s and letters[g] != letters[t] for o, s, t, g in zip(own, same, true, guess))
    m = dict(n=n, errors=errors, cross_errors=cross, n_merged=len(rows), top1_merged=sum(h or s for h, s in zip(hit, same)) / len(rows))
    if n:
        m["top1"] = sum(hit) / n                                           # верный ответ бывает только у записи, чей класс есть в обучении
    if errors:
        m["cross_share"] = cross / errors
    return m


def search_metrics(S, y):
    """К7, часть Б: S[запросы, единицы галереи], y — номер верной единицы. Равные оценки (правило (2.5) даёт их единицам с
    одним кодом) считаются так, как если бы порядок среди равных был случайным: ожидание, как в kt.topk и kt.mrr.
    rank_median — медиана места верной единицы."""
    above, tied = kt.ties(S, y)                                            # строго выше верной; равные ей, считая её саму
    return dict(n=len(y), recall1=kt.topk(S, y, 1), recall10=kt.topk(S, y, 10), mrr=kt.mrr(S, y), rank_median=float(np.median(above + (tied + 1) / 2)))


# ---------------------------------------------------------------- прогон
def commit():
    git = lambda *a: subprocess.run(["git", *a], cwd=HERE, capture_output=True, text=True).stdout.strip()
    return (git("rev-parse", "--short", "HEAD") or "нет") + ("+правки" if git("status", "--porcelain", "--", "*.py") else "")   # правка — это файл кода, не новый журнал


def code_hash():
    """sha256 содержимого файлов расчётного кода (письмо 0018 консультанта_1). У журналов серии он должен быть один:
    черновик следующей серии можно закоммитить во время прогонов, а правка расчёта остановит таблицы."""
    return hashlib.sha256(b"".join((HERE / f).read_bytes() for f in CODE)).hexdigest()


def run(cfg, fold, seed, split=None, select_mode=False, bundle=None, weights=None, final=False):
    """Один прогон. select_mode=True — внутренняя проверка: выбор числа эпох (и λ для Ж3) без тестового исполнителя.
    weights — куда основной прогон пишет файл весов; в журнал идут имя файла и sha256.
    final=True — итоговая модель: обучение на всех записях размеченных единиц, без проверки и без показателей."""
    t0 = time.time()
    if not select_mode and cfg["data"] != "synthetic" and not cfg.get("epochs_from"):
        raise ValueError("на корпусе число эпох берётся из журнала внутренней проверки (_select) того же варианта, фолда "
                         "и зерна: сначала запуск с --select (П3 письма 0007)")
    if cfg["data"] == "corpus" and cfg.get("batch") != 64:
        raise ValueError("на корпусе пакет 64 записи, одинаково для всех вариантов (письмо 0010)")
    if cfg["encoder"] == "channel" and cfg["heads"] != "components":
        raise ValueError("голова жеста на кодировщике по каналам в п. 7.1 не предусмотрена")
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    bundle = bundle or load_bundle(cfg)
    device = torch.device(cfg.get("device", "cpu"))
    codes, units, who = bundle["codes"], bundle["unit"], bundle["signer"]
    comps = [k for k in bundle["sizes"]] if cfg["heads"] in ("components", "both") else []
    letters, gallery, search = bundle.get("letters") or {}, bundle.get("gallery") or {}, cfg.get("search")
    if search and not gallery:
        raise ValueError("в конфиге задан поиск в словаре (search), а галереи в наборе нет")
    if search and (search not in ("rule", "cosine") or (search == "rule" and not comps) or cfg.get("merge_letters")):
        raise ValueError("search — rule (нужны головы компонентов) или cosine; вместе с merge_letters не задаётся")
    if cfg.get("merge_letters"):                                           # К7, вариант Б1: буквы с одним кодом — один класс, имя класса — первая буква группы
        cls = {u: g[0] for g in letter_groups(letters, codes) for u in g}
        units = [cls.get(u, u) for u in units]
    zs_primary = cfg.get("primary", "").startswith("zero_shot")           # внутренняя проверка по показателю жестов без примеров
    inner = None if final else pair_inner(bundle, fold, split) if zs_primary and split is not None else bundle["folds"][fold]["inner"]
    if final:                                                              # все исполнители и все размеченные единицы: проверять не на ком
        tr, ev, un, unseen = [i for i, u in enumerate(units) if u in codes], [], [], []
    else:
        tr, ev, un, unseen = select(bundle, fold, split, hold_inner=select_mode, inner=inner)
        if select_mode and zs_primary and not un:
            raise ValueError(f"внутренняя проверка по {cfg['primary']} невозможна: записей невиданных единиц разбиения {split} нет ни у одного исполнителя обучающей части фолда {fold}")
        if not ev:
            raise ValueError(f"у исполнителя фолда {fold} нет оцениваемых записей")
    vocab = list(dict.fromkeys(units[i] for i in tr))                      # обучающие единицы в порядке появления
    d_in = bundle["X"][0].shape[1]                                         # ширина вектора записи без разностей
    cap = bundle.get("cap") or length_cap([len(x) for x in bundle["X"]])  # набор К8 задаёт предел сам: по обучающей части
    Xtr, Ltr, mu, sd = tensors(bundle, tr, cap)
    d_all = Xtr.shape[2]                                                   # вход модели: с разностями, если набор их дописывает

    def shape(c):
        """Вариант c -> маршруты каналов, размерности входов кодировщиков, размеры голов."""
        hs = {k: n for k, n in bundle["sizes"].items() if c["heads"] in ("components", "both")}
        if c["heads"] in ("sign", "both"):
            hs["sign"] = len(vocab)
        r = routing(c, list(hs), d_in, bundle) if c["encoder"] == "channel" else None
        return r, [len(v) for v in r.values()] if r else [d_all], hs

    route, dims, sizes = shape(cfg)
    d, n_base = cfg["d"], None
    if cfg.get("base"):                                                    # П2: размер слоя выводится из бюджета базового варианта
        n_base = n_params(*shape({**cfg, **cfg["base"]})[1:], cfg["d"])
        d = width(dims, sizes, n_base)
        if abs(n_params(dims, sizes, d) - n_base) > 0.05 * n_base:
            raise ValueError(f"число параметров не подгоняется к базовому {n_base} ближе 5 %: {n_params(dims, sizes, d)} при слое {d}")
    Y = {k: torch.tensor([codes[units[i]][k] for i in tr]) for k in comps}
    ok, rare = {}, {}
    for k in comps:                                                        # редкие значения: меньше пяти записей в обучении фолда
        vals, cnt = np.unique(Y[k].numpy(), return_counts=True)
        ok[k] = vals[cnt >= cfg.get("min_count", 5)]
        few = ~torch.isin(Y[k], torch.as_tensor(ok[k]))
        rare[k] = dict(values=int((cnt < cfg.get("min_count", 5)).sum()), train=int(few.sum()))
        Y[k][few] = -100                                                   # не участвуют в потерях этой головы
    if "sign" in sizes:
        pos = {u: i for i, u in enumerate(vocab)}
        Y["sign"] = torch.tensor([pos[units[i]] for i in tr])
    torch.manual_seed(seed)
    model = kt.MultiHead(d_all, sizes, d=d, route=route).to(device)
    n = sum(p.numel() for p in model.parameters())
    assert n == n_params(dims, sizes, d), "формула n_params разошлась с моделью"
    Xev, Lev = tensors(bundle, ev, cap, mu, sd)[:2] if ev else (None, None)
    ev_units, ev_who, un_units, un_who = [units[i] for i in ev], [who[i] for i in ev], [units[i] for i in un], [who[i] for i in un]
    Xun, Lun = tensors(bundle, un, cap, mu, sd)[:2] if comps and un else (None, None)
    trained = {k: set(ok[k].tolist()) for k in comps}
    covered = lambda u: all(codes[u][k] in trained[k] for k in comps)     # все значения единицы есть среди обученных (П5)
    cs, cu = ([i for i, u in enumerate(us) if covered(u)] for us in (ev_units, un_units))
    take = lambda out, rows: {k: v[rows] for k, v in out.items()}
    n_train_of = {u: sum(units[i] == u for i in tr) for u in vocab}       # число обучающих записей класса (разбивка К5)
    zs = Xun is not None and (not select_mode or zs_primary)               # при выборе эпох — только если нужен
    levels, ordn = None, []
    if zs:                                                                 # К6: уровни сравнения, соседи и записи обычного режима
        freq = {k: torch.bincount(torch.tensor([codes[units[i]][k] for i in tr]), minlength=bundle["sizes"][k]).float() / len(tr) for k in comps}
        levels = dict(prior={k: torch.log(f.clamp_min(1e-12)) for k, f in freq.items()}, neighbors={u: len(kt.neighbors(codes, u)) for u in unseen})
        ordn = [] if select_mode else ordinary_records(bundle, fold, split)
    Xord, Lord = tensors(bundle, ordn, cap, mu, sd)[:2] if ordn else (None, None)
    place = {u: j for j, u in enumerate(gallery)}                          # К7, поиск: запросы — записи единиц галереи у тестового исполнителя, кроме самой записи галереи
    q_rows = [n for n, i in enumerate(ev) if units[i] in place and gallery[units[i]] != i] if search and not select_mode else []
    Xg, Lg = tensors(bundle, list(gallery.values()), cap, mu, sd)[:2] if search == "cosine" and q_rows else (None, None)

    bins, by_gap = cfg.get("missing_bins"), {}
    if bins and comps:                                                     # К4: группы проверочных записей по доле кадров без ведущей кисти
        col = groups(d_in, bundle["d"], bundle["two"], bundle["changes"], bundle.get("place2d", False))["ok"][0]
        group = np.digitize([1 - float(bundle["X"][i][:cap, col].mean()) for i in ev], bins, right=True)
        by_gap = {str(g): [n for n, x in enumerate(group) if x == g] for g in range(len(bins) + 1)}

    def evaluate(lam=None):
        out, m = predict(model, Xev, Lev, device), {}
        if comps:
            m["comp"] = comp_metrics(out, ev_units, codes, comps, ok)
        if by_gap:                                                         # пустая группа у исполнителя в журнал не идёт
            m["by_missing"] = {g: comp_metrics(take(out, rows), [ev_units[i] for i in rows], codes, comps, ok) for g, rows in by_gap.items() if rows}
        if cfg.get("sign_by"):
            S = sign_scores(out, cfg, vocab, codes, comps, cfg.get("lambda", 1) if lam is None else lam)
            m["sign"] = sign_metrics(S, ev_units, ev_who, vocab, n_train_of)
            lt = letter_metrics(S, ev_units, vocab, letters, codes) if letters and not select_mode else None
            if lt:
                m["letters"] = lt
        if q_rows:
            if search == "rule":
                S = rule_scores(take(out, q_rows), list(gallery), codes, comps)
            else:                                                          # вектор кодировщика: среднее состояний GRU по настоящим кадрам
                vec = lambda X, L: nn.functional.normalize(torch.cat(list(predict(model, X, L, device, call=model.encode).values()), 1), dim=1)
                S = (vec(Xev, Lev)[q_rows] @ vec(Xg, Lg).T).numpy()
            m["search"] = dict(by=search, gallery=len(gallery), **search_metrics(S, [place[ev_units[n]] for n in q_rows]))
        if zs:                                                             # жесты без примеров: на всех невиданных единицах и на покрытых
            out_un = predict(model, Xun, Lun, device)
            m["comp_unseen"] = comp_metrics(out_un, un_units, codes, comps, ok)   # компоненты на записях невиданных единиц (вторичный показатель К3)
            m["zero_shot"] = zero_shot(out_un, un_units, out, ev_units, codes, comps, unseen, levels)
            if cu:
                m["zero_shot_covered"] = zero_shot(take(out_un, cu), [un_units[i] for i in cu], take(out, cs), [ev_units[i] for i in cs], codes, comps, unseen, levels)
            if ordn:                                                       # обычный режим: те же жесты у исполнителей из обучения
                m["zero_shot_ordinary"] = zero_shot(predict(model, Xord, Lord, device), [units[i] for i in ordn], out, ev_units, codes, comps, unseen, levels)
        if comps and not select_mode and len(set(ev_who)) > 1:             # несколько оцениваемых исполнителей (К8): те же показатели по каждому
            m["by_signer"] = {}
            for s in sorted(set(ev_who)):
                rows, rows_un = [i for i, w in enumerate(ev_who) if w == s], [i for i, w in enumerate(un_who) if w == s]
                m["by_signer"][s] = dict(comp=comp_metrics(take(out, rows), [ev_units[i] for i in rows], codes, comps, ok))
                if zs and rows_un:
                    m["by_signer"][s]["zero_shot"] = zero_shot(take(out_un, rows_un), [un_units[i] for i in rows_un], take(out, rows), [ev_units[i] for i in rows],
                                                               codes, comps, unseen, levels)
        return m

    log = dict(series=cfg["series"], arm=cfg["arm"], fold=fold, seed=seed, split=split, commit=commit(), code_hash=code_hash(),
               corpus_version=bundle["version"], base_version=bundle["base_version"], prep_hash=bundle["prep_hash"],
               config=dict(d=d, d_base=cfg["d"], lr=cfg["lr"], epochs=cfg["epochs"], epochs_from=cfg.get("epochs_from", "config"),
                           batch=cfg.get("batch"), n_params=n, n_params_base=n_base, grid=cfg.get("grid_from"), device=device.type),
               n_train=len(tr), n_test=len(ev), n_units_train=len(vocab), n_units_test=len(set(ev_units)),
               eval_signers=sorted({w for w in ev_who if w is not None}), rare=rare, inner=inner,
               inner_added=0 if final else len(inner) - len(bundle["folds"][fold]["inner"]),   # добавлены, пока не нашлись записи невиданных единиц (pair_inner)
               diagnostic=bool(cfg.get("diagnostic")), cross=cfg.get("cross"))
    if letters:                                                            # К7: сколько групп одинаковых букв и каких
        log["letter_groups"] = group_kinds(letter_groups(letters, codes), letters)
    if "suspect" in bundle:                                                # записи с вопросом к владельцу корпуса (письмо 0010)
        log["suspect"] = dict(train=sum(bundle["suspect"][i] for i in tr), test=sum(bundle["suspect"][i] for i in ev + un))
    if comps:                                                              # единицы, у которых хотя бы одно значение вне обученных
        log["uncovered_units"] = dict(seen=len({u for u in ev_units if not covered(u)}), unseen=len({u for u in un_units if not covered(u)}),
                                      seen_total=len(set(ev_units)), unseen_total=len(set(un_units)))
    if select_mode:                                                        # кривая первичного показателя по эпохам
        primary = cfg.get("primary", PRIMARY)
        key = lambda m: float(functools.reduce(lambda v, k: v[k], primary.split("."), m))
        grid = LAMBDAS if cfg.get("sign_by") == "fusion" else (None,)
        curve = []
        train(model, Xtr, Ltr, Y, cfg, seed, device, cfg["epochs"], on_epoch=lambda ep: curve.append([key(evaluate(lam)) for lam in grid]))
        best = int(np.argmax([max(c) for c in curve]))                     # первая эпоха с наибольшим значением
        log.update(mode="select", curve=[max(c) for c in curve], best_epoch=best + 1,
                   best_lambda=grid[int(np.argmax(curve[best]))], primary=primary)
    else:
        if cfg.get("sign_by") == "fusion":
            log["config"]["lambda"] = cfg.get("lambda", 1)
        train(model, Xtr, Ltr, Y, cfg, seed, device, cfg["epochs"])
        if weights:                                                        # веса и то, без чего запись не распознать: оно есть только в памяти прогона
            meta = dict(run={k: log[k] for k in ("series", "arm", "fold", "seed", "split", "commit", "corpus_version", "base_version", "prep_hash")},
                        cfg=cfg, n_in=d_all, sizes=sizes, d=d, route=route, cap=cap, changes=bundle["changes"], dims=bundle["d"],
                        two=bundle["two"], place2d=bundle.get("place2d", False), vocab=vocab, comps=comps, codes=codes)
            torch.save(dict(state={k: v.cpu() for k, v in model.state_dict().items()}, mu=mu, sd=sd, meta=json.dumps(meta, ensure_ascii=False)), weights)
            log["weights"] = dict(file=Path(weights).name, sha256=hashlib.sha256(Path(weights).read_bytes()).hexdigest())
        if final:
            log["mode"] = "final"                                          # показателей нет, в таблицы журнал не идёт
        else:
            log.update(metrics=evaluate(), floor=floors([units[i] for i in tr], ev_units, codes, bundle["sizes"], comps, ok), n_unseen=len(un))
        if comps and un:                                                   # уровни сравнения на записях невиданных единиц
            log["floor_unseen"] = floors([units[i] for i in tr], un_units, codes, bundle["sizes"], comps, ok)
    log.update(time_s=round(time.time() - t0, 2), env=dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__))
    return log


def grid_sets(g):
    return [[d, lr] for d in g["d"] for lr in g["lr"]]                     # номер набора — место в этом списке


def grid_choice(cfg, fold, logs, split=None):
    """Сетка п. 7.2 по правилу письма 0012 консультанта_1: в фолде берётся набор (слой, шаг обучения) с наибольшим средним
    первичного показателя внутренней проверки базового варианта по трём зёрнам фолда. Значение зерна — показатель на его
    лучшей эпохе. Равными считаются средние, совпавшие до 1e-9; при равенстве меньший слой, затем меньший шаг.
    В серии с разбиениями по жестам набор выбирается в каждой паре «фолд, разбиение» (письмо 0018 консультанта_1).
    logs — папка журналов серии. -> (номер набора, средние по наборам)."""
    g, sets, mean = cfg["grid"], grid_sets(cfg["grid"]), []
    for i, (d, lr) in enumerate(sets):
        best = []
        for seed in SEEDS:
            p = Path(logs) / f"{g['base']}_f{fold}_s{seed}{'' if split is None else f'_r{split}'}_g{i}_select.json"
            if not p.exists():
                raise SystemExit(f"сетка не закончена: нет журнала {p.name}")
            s = json.loads(p.read_text(encoding="utf-8"))
            have = dict(s["config"], primary=s["primary"])
            want = dict(d_base=d, lr=lr, batch=cfg.get("batch"), epochs=cfg["epochs"], primary=cfg.get("primary", PRIMARY))
            drift = {k: (have[k], v) for k, v in want.items() if have[k] != v}
            if drift:
                raise SystemExit(f"журнал сетки {p.name} получен при других настройках: {drift}")
            best.append(max(s["curve"]))
        mean.append(round(float(np.mean(best)), 9))
    return max(range(len(sets)), key=lambda i: (mean[i], -sets[i][0], -sets[i][1])), mean


def final_settings(cfg, logs, names):
    """Настройки итоговой модели варианта (письмо 0017 консультанта_1) по журналам его основных прогонов names — всех, что
    стоят в плане серии. Если хотя бы одного нет (письмо 0020) или в папке есть основные прогоны варианта вне плана (письмо
    0022), модель не обучается. Число эпох — медиана лучших эпох (при чётном числе прогонов нижняя из двух средних); набор
    сетки — выбранный в большинстве прогонов, при равенстве меньший слой, затем меньший шаг. -> (эпохи, слой, шаг)."""
    paths = [Path(logs) / f"{n}.json" for n in names]
    missing = sum(not p.exists() for p in paths)
    if missing:
        raise SystemExit(f"итоговая модель обучается после серии: из {len(names)} основных прогонов варианта {cfg['arm']} по плану серии в папке {logs} нет {missing}")
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    main = lambda g: g.get("arm") == cfg["arm"] and "metrics" in g         # основной прогон этого варианта
    extra = sum(p.stem not in names and main(json.loads(p.read_text(encoding="utf-8"))) for p in Path(logs).glob(f"{cfg['arm']}_f*.json"))
    if extra:                                                              # назван план меньше того, по которому шла серия (письмо 0022)
        raise SystemExit(f"в папке {logs} есть основные прогоны варианта {cfg['arm']} вне названного плана: {extra}; план задают те же ключи --folds, --splits и --seeds, что у серии")
    votes = Counter((g["config"]["d_base"], g["config"]["lr"]) for g in runs)
    d, lr = min(votes, key=lambda k: (-votes[k], k))
    return statistics.median_low(g["config"]["epochs"] for g in runs), d, lr


def final_run(cfg, out, names):
    """Итоговая модель варианта на всех исполнителях: после своей серии, зерно 0, файл весов рядом с журналом.
    names — основные прогоны варианта по плану серии; запуск: python seriya.py configs/<серия> --final <вариант>."""
    logs = Path(out) / cfg["series"]
    path = logs / f"{cfg['arm']}_final.json"
    if path.exists():
        raise SystemExit(f"журнал уже есть: {path}")
    if cfg.get("sign_by") == "fusion":
        raise SystemExit("для позднего объединения правило итоговой модели не задано")
    epochs, d, lr = final_settings(cfg, logs, names)
    cfg.update(d=d, lr=lr, epochs=epochs, epochs_from=f"медиана лучших эпох по {len(names)} основным прогонам варианта")
    log = run(cfg, None, 0, final=True, weights=path.with_suffix(".pt"))
    path.write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{path.stem}: эпох {epochs}, слой {d}, шаг {lr}, обучающих записей {log['n_train']} -> {path}")


def main(argv=None, bundle=None):
    """bundle — функция (конфиг, идёт ли внутренняя проверка) -> набор: так серия К8 запускает прогоны этой же командой (k8.py)."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--split", type=int)
    ap.add_argument("--select", action="store_true", help="внутренняя проверка: выбор числа эпох")
    ap.add_argument("--grid", type=int, help="номер набора сетки: внутренняя проверка базового варианта при этом наборе")
    ap.add_argument("--out", default=str(HERE / "runs"))
    a = ap.parse_args(argv)
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    stem, tag, g = f"{cfg['arm']}_f{a.fold}_s{a.seed}" + (f"_r{a.split}" if a.split is not None else ""), "", cfg.get("grid")
    if g or a.grid is not None:                                            # сетка шага обучения и слоя (п. 7.2, письмо 0012 консультанта_1)
        sets = grid_sets(g) if g else []
        if a.grid is None:                                                 # набор фолда (пары «фолд, разбиение») — по журналам сетки базового варианта
            point, mean = grid_choice(cfg, a.fold, Path(a.out) / cfg["series"], a.split)
            cfg["grid_from"] = dict(base=g["base"], chosen=point, sets=sets, mean=mean)
        elif a.select and g and cfg["arm"] == g["base"] and 0 <= a.grid < len(sets):
            point, cfg["grid_from"] = a.grid, dict(base=g["base"], point=a.grid)
        else:
            raise SystemExit("--grid — номер набора сетки из конфига; только для внутренней проверки (--select) базового варианта")
        cfg["d"], cfg["lr"] = sets[point]
        tag = f"_g{point}" if cfg["arm"] == g["base"] else ""              # у базового варианта внутренняя проверка своя при каждом наборе
    name = stem + (tag + "_select" if a.select else "")
    path = Path(a.out) / cfg["series"] / f"{name}.json"
    if path.exists():                                                      # журналы не переписываются (п. 10)
        raise SystemExit(f"журнал уже есть: {path}")
    sel = path.with_name(f"{stem}{tag}_select.json")
    if not a.select and sel.exists():                                      # П3: число эпох (и λ для Ж3) — из внутренней проверки
        s = json.loads(sel.read_text(encoding="utf-8"))
        drift = {k: (s["config"][k], v) for k, v in (("d_base", cfg["d"]), ("lr", cfg["lr"]), ("batch", cfg.get("batch"))) if s["config"][k] != v}
        if drift:
            raise SystemExit(f"журнал внутренней проверки {sel.name} получен при других настройках: {drift}")
        cfg.update(epochs=s["best_epoch"], epochs_from=sel.name)
        if s.get("best_lambda") is not None:
            cfg["lambda"] = s["best_lambda"]
    path.parent.mkdir(parents=True, exist_ok=True)
    log = run(cfg, a.fold, a.seed, a.split, a.select, bundle=bundle and bundle(cfg, a.select), weights=path.with_suffix(".pt"))   # внутренняя проверка весов не пишет
    path.write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{name}: параметров {log['config']['n_params']}, время {log['time_s']} с -> {path}")


if __name__ == "__main__":
    main()
