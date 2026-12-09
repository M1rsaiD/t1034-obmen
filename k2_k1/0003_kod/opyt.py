"""Один прогон по конфигу: обучение, оценка, журнал прогона (письмо 0001: Д5, Д6, Д7 и п. 10).
Запуск: python opyt.py --config configs/<вариант>.json --fold 0 --seed 0 [--split 0] [--select] [--out runs]
Данные: "synthetic" — синтетика самопроверки. Корпус подключается через adapter.py после отчёта К-0."""
import argparse
import json
import os
import platform
import subprocess
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:2")               # детерминизм GRU на CUDA (документация torch.nn.RNN)

import numpy as np
import torch
from torch import nn

import komponent_tajriba as kt

LAMBDAS = (0, 0.25, 0.5, 1, 2)                                            # п. 7.1, вариант Ж3
HERE = Path(__file__).resolve().parent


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
    return dict(X=X, unit=unit, signer=signer, codes=D["lex"], sizes=D["nv"], d=3, two=False,
                folds={0: dict(test=["s0"], inner=["s2"])}, unseen={0: list(D["unseen"])},
                version="synthetic", base_version="selftest", prep_hash="selftest")


def load_bundle(cfg):
    if cfg["data"] == "synthetic":
        return synthetic_bundle()
    raise NotImplementedError("корпус подключается через adapter.py после отчёта К-0")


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


def select(bundle, fold, split=None, hold_inner=False):
    """Индексы записей: обучение, проверка на виденных единицах, проверка на невиданных единицах.
    hold_inner=True — внутренняя проверка: тестовый исполнитель не участвует вовсе (п. 5.5.4)."""
    f = bundle["folds"][fold]
    test, inner = set(f["test"]), set(f["inner"])
    unseen = set()
    if split is not None:
        unseen = set(bundle.get("unseen", {}).get(split) or kt.split_unseen(bundle["codes"], bundle.get("frac", 0.2), split)[1])
    away, out = (test | inner, inner) if hold_inner else (test, test)
    coded = [i for i, u in enumerate(bundle["unit"]) if u in bundle["codes"]]   # только размеченные единицы (п. 5.5.1)
    who = bundle["signer"]
    train = [i for i in coded if who[i] not in away and bundle["unit"][i] not in unseen]   # записи без исполнителя остаются в обучении
    ev_seen = [i for i in coded if who[i] in out and bundle["unit"][i] not in unseen]
    ev_unseen = [i for i in coded if who[i] in out and bundle["unit"][i] in unseen]
    return train, ev_seen, ev_unseen, sorted(unseen)


def tensors(bundle, idx, cap, mu=None, sd=None):
    """Стандартизация по обучающей части (п. 5.5.5) и пакет с нулями справа."""
    seqs = [torch.as_tensor(bundle["X"][i][:cap]) for i in idx]
    if mu is None:
        flat = torch.cat(seqs)
        mu, sd = flat.mean(0), flat.std(0) + 1e-6
    X, L = pad_batch([(s - mu) / sd for s in seqs])
    return X, L, mu, sd


# ---------------------------------------------------------------- модель и обучение
def build(cfg, sizes, d_in, bundle):
    """Головы по компонентам и, если задано, голова жеста "sign" (Д7). encoder: "shared" или "channel"."""
    route = None
    if cfg["encoder"] == "channel":
        ch = kt.channels(bundle["d"], bundle["two"])
        route = {k: ch[cfg.get("route", {}).get(k, k)] for k in sizes}     # компонент -> канал, п. 7.1
    return kt.MultiHead(d_in, sizes, d=cfg["d"], route=route)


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
def predict(model, X, L, device, bs=512):
    outs = [model(X[i:i + bs, :int(L[i:i + bs].max())].to(device), L[i:i + bs]) for i in range(0, len(X), bs)]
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


def zero_shot(out_un, units_un, out_seen, units_seen, codes, comps, unseen):
    """П. 8: словарь из невиданных единиц и словарь из всех размеченных; строгий счёт и счёт «до группы»."""
    every = list(codes)
    res = {"nonunique_share": 1 - kt.uniqueness({s: {k: codes[s][k] for k in comps} for s in every})}
    for mode in ("strict", "group"):
        r = {}
        for name, vocab in (("unseen", unseen), ("all", every)):
            S, pos = rule_scores(out_un, vocab, codes, comps), {s: i for i, s in enumerate(vocab)}
            if mode == "group":
                S, pos = by_group(S, vocab, codes, comps)
            y = [pos[u] for u in units_un]
            if name == "unseen":
                r[name] = ranks(S, y)
                continue
            a = kt.topk(S, y, 1)
            S2 = rule_scores(out_seen, vocab, codes, comps)
            S2, pos2 = by_group(S2, vocab, codes, comps) if mode == "group" else (S2, pos)
            b = kt.topk(S2, [pos2[u] for u in units_seen], 1) if units_seen else float("nan")
            r[name] = dict(top1_unseen=a, mrr_unseen=kt.mrr(S, y), top1_seen=b, hmean=2 * a * b / (a + b) if a + b else 0.0)
        res[mode] = r
    return res


def sign_scores(out, cfg, vocab, codes, comps, lam):
    """Оценки жестов по словарю обучающих единиц: голова жеста, правило (2.5) или их сумма с весом λ (Ж3)."""
    how = cfg["sign_by"]
    head = out["sign"].numpy() if how in ("head", "fusion") else 0
    rule = rule_scores(out, vocab, codes, comps) if how in ("rule", "fusion") else 0
    return head + (lam if how == "fusion" else 1) * rule


def sign_metrics(S, units, signers, vocab):
    """Macro top-1 и top-5: сначала по каждому исполнителю, затем среднее по исполнителям, как в [30]."""
    pos = {s: i for i, s in enumerate(vocab)}
    keep = [i for i, u in enumerate(units) if u in pos]                    # запись учитывается, если её класс есть в обучении
    per = {}
    for who in sorted({signers[i] for i in keep}):
        rows = [i for i in keep if signers[i] == who]
        y = [pos[units[i]] for i in rows]
        per[who] = dict(top1=kt.topk(S[rows], y, 1), top5=kt.topk(S[rows], y, 5), n=len(rows))
    mean = {k: float(np.mean([v[k] for v in per.values()])) for k in ("top1", "top5")} if per else {}
    return {**mean, "by_signer": per}


# ---------------------------------------------------------------- прогон
def commit():
    git = lambda *a: subprocess.run(["git", *a], cwd=HERE, capture_output=True, text=True).stdout.strip()
    return (git("rev-parse", "--short", "HEAD") or "нет") + ("+правки" if git("status", "--porcelain") else "")


def run(cfg, fold, seed, split=None, select_mode=False, bundle=None):
    """Один прогон. select_mode=True — внутренняя проверка: выбор числа эпох (и λ для Ж3) без тестового исполнителя."""
    t0 = time.time()
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    bundle = bundle or load_bundle(cfg)
    device = torch.device(cfg.get("device", "cpu"))
    codes, units, who = bundle["codes"], bundle["unit"], bundle["signer"]
    comps = [k for k in bundle["sizes"]] if cfg["heads"] in ("components", "both") else []
    tr, ev, un, unseen = select(bundle, fold, split, hold_inner=select_mode)
    cap = length_cap([len(x) for x in bundle["X"]])
    Xtr, Ltr, mu, sd = tensors(bundle, tr, cap)
    vocab = list(dict.fromkeys(units[i] for i in tr))                      # обучающие единицы в порядке появления
    sizes = {k: bundle["sizes"][k] for k in comps}
    Y = {k: torch.tensor([codes[units[i]][k] for i in tr]) for k in comps}
    ok, rare = {}, {}
    for k in comps:                                                        # редкие значения: меньше пяти записей в обучении фолда
        vals, cnt = np.unique(Y[k].numpy(), return_counts=True)
        ok[k] = vals[cnt >= cfg.get("min_count", 5)]
        few = ~torch.isin(Y[k], torch.as_tensor(ok[k]))
        rare[k] = dict(values=int((cnt < cfg.get("min_count", 5)).sum()), train=int(few.sum()))
        Y[k][few] = -100                                                   # не участвуют в потерях этой головы
    if cfg["heads"] in ("sign", "both"):
        sizes["sign"] = len(vocab)
        Y["sign"] = torch.tensor([vocab.index(units[i]) for i in tr])
    torch.manual_seed(seed)
    model = build(cfg, sizes, Xtr.shape[2], bundle).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    Xev, Lev = tensors(bundle, ev, cap, mu, sd)[:2]
    ev_units, ev_who = [units[i] for i in ev], [who[i] for i in ev]

    def evaluate(lam=None):
        out, m = predict(model, Xev, Lev, device), {}
        if comps:
            m["comp"] = comp_metrics(out, ev_units, codes, comps, ok)
        if cfg.get("sign_by"):
            m["sign"] = sign_metrics(sign_scores(out, cfg, vocab, codes, comps, cfg.get("lambda", 1) if lam is None else lam), ev_units, ev_who, vocab)
        return m, out

    log = dict(series=cfg["series"], arm=cfg["arm"], fold=fold, seed=seed, split=split, commit=commit(),
               corpus_version=bundle["version"], base_version=bundle["base_version"], prep_hash=bundle["prep_hash"],
               config=dict(d=cfg["d"], lr=cfg["lr"], epochs=cfg["epochs"], batch=cfg.get("batch"), n_params=n_params),
               n_train=len(tr), n_test=len(ev), n_units_train=len(vocab), n_units_test=len(set(ev_units)),
               eval_signers=sorted({w for w in ev_who if w is not None}), rare=rare)
    if select_mode:                                                        # кривая первичного показателя по эпохам
        key = (lambda m: m["sign"]["top1"]) if cfg.get("primary") == "sign_top1" else (lambda m: m["comp"]["mean"]["acc"])
        grid = LAMBDAS if cfg.get("sign_by") == "fusion" else (None,)
        curve = []
        train(model, Xtr, Ltr, Y, cfg, seed, device, cfg["epochs"], on_epoch=lambda ep: curve.append([key(evaluate(lam)[0]) for lam in grid]))
        best = int(np.argmax([max(c) for c in curve]))                     # первая эпоха с наибольшим значением
        log.update(mode="select", curve=[max(c) for c in curve], best_epoch=best + 1,
                   best_lambda=grid[int(np.argmax(curve[best]))], primary=cfg.get("primary", "comp_acc"))
    else:
        train(model, Xtr, Ltr, Y, cfg, seed, device, cfg["epochs"])
        m, out = evaluate()
        if comps and un:
            Xun, Lun = tensors(bundle, un, cap, mu, sd)[:2]
            m["zero_shot"] = zero_shot(predict(model, Xun, Lun, device), [units[i] for i in un], out, ev_units, codes, comps, unseen)
        log.update(metrics=m, floor=floors([units[i] for i in tr], ev_units, codes, bundle["sizes"], comps, ok), n_unseen=len(un))
    log.update(time_s=round(time.time() - t0, 2), env=dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__))
    return log


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--split", type=int)
    ap.add_argument("--select", action="store_true", help="внутренняя проверка: выбор числа эпох")
    ap.add_argument("--out", default=str(HERE / "runs"))
    a = ap.parse_args(argv)
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    name = f"{cfg['arm']}_f{a.fold}_s{a.seed}" + (f"_r{a.split}" if a.split is not None else "") + ("_select" if a.select else "")
    path = Path(a.out) / cfg["series"] / f"{name}.json"
    if path.exists():                                                      # журналы не переписываются (п. 10)
        raise SystemExit(f"журнал уже есть: {path}")
    log = run(cfg, a.fold, a.seed, a.split, a.select)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{name}: параметров {log['config']['n_params']}, время {log['time_s']} с -> {path}")


if __name__ == "__main__":
    main()
