"""Таблицы CSV из журналов прогонов (письмо 0001: Д9, п. 8 и п. 10).
Запуск: python tablitsy.py K2 --set primary --metric comp.mean.bal_acc --pairs В1:В0 [--holm] [--runs runs] [--out reports/tables]
Числа берутся только из журналов. Если прогонов не хватает, в таблице стоит «нет данных».
--set — набор сравнений (primary или secondary); метка входит в имя файла, чтобы наборы одной серии не затирали друг друга.
Диагностика К3: python tablitsy.py K3 --cross — таблица «канал × компонент» из диагностических журналов с ключом cross.
Сетка шага обучения и слоя: python tablitsy.py K2 --grid — какой набор выбран в каждом фолде (письмо 0012 консультанта_1).
Разбивка К5: python tablitsy.py K5 --counts — top-1 жеста по числу обучающих записей класса; разбивка К6: --neighbors.
Пара «вариант:0» в --pairs сравнивает показатель варианта с нулём; вместе с показателем вида «a~b» это сравнение с уровнем.
Если показателя нет в журналах части исполнителей (у исполнителя нет записей букв или запросов поиска, серия К7), сравнение
даёт «нет данных», а таблица по исполнителям перечисляет тех, у кого показатель есть.
Любая таблица строится, только если журналы серии получены на одной версии корпуса, одной базе кодов и одном виде устройства,
а у каждого варианта одна подготовка признаков."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

import komponent_tajriba as kt

SEEDS = (0, 1, 2)                                                          # п. 3.6: три зерна на фолд
ALPHA = 0.01                                                               # уровень вердикта: интервал 99 % (п. 8)
COLS = ["metric", "arm_a", "arm_b", "mean_a", "mean_b", "diff", "ci_lo", "ci_hi", "n_pos_of_10", "verdict", "p_boot", "p_flip", "holm"]
HERE = Path(__file__).resolve().parent


def read(series, runs):
    """Все журналы серии. Серия считается на одной версии корпуса, одной базе кодов, одном расчётном коде (code_hash) и одном
    виде устройства, а у каждого варианта одна подготовка признаков (письма 0013, 0017 и 0018 консультанта_1): иначе числа
    несравнимы, и таблицы не строятся."""
    logs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((Path(runs) / series).glob("*.json"))]
    seen = {}
    for g in logs:
        for name, v in (("версия корпуса", g.get("corpus_version")), ("версия базы кодов", g.get("base_version")), ("расчётный код", g.get("code_hash")),
                        ("устройство", (g.get("config") or {}).get("device")), (f"подготовка признаков варианта {g.get('arm')}", g.get("prep_hash"))):
            seen.setdefault(name, Counter())[str(v)] += 1
    mixed = {name: dict(c) for name, c in seen.items() if len(c) > 1}
    if mixed:
        raise ValueError(f"журналы серии {series} получены в разных условиях (значение: число журналов): {mixed}")
    return logs


def load(series, runs):
    return [g for g in read(series, runs) if "metrics" in g and not g.get("diagnostic")]   # внутренняя проверка и диагностика в таблицы не идут


def value(log, metric):
    """Показатель по пути через точки. «a~b» — разность двух показателей одного журнала: сравнение вариантов по ней говорит,
    у какой группы прирост больше (серия К5)."""
    if "~" in metric:
        a, b = metric.split("~")
        return value(log, a) - value(log, b)
    v = log["metrics"]
    for key in metric.split("."):
        v = v[key]
    return float(v)


def by_fold(logs, arm, metric, seeds=SEEDS):
    """-> ({фолд: (значение, исполнители)}, [фолды без полного набора прогонов]).
    Значение: сначала среднее по зёрнам, затем по разбиениям по жестам, если они есть."""
    cell, who = {}, {}
    for g in logs:
        if g["arm"] == arm:
            try:
                v = value(g, metric)
            except KeyError:                                               # у исполнителя нет записей для показателя (буквы, запросы поиска; К7)
                continue
            cell.setdefault(g["fold"], {}).setdefault(g["split"], {})[g["seed"]] = v
            who[g["fold"]] = "+".join(g.get("eval_signers") or [str(g["fold"])])
    splits = set().union(*[set(s) for s in cell.values()]) if cell else set()
    done, missing = {}, []
    for fold, per in sorted(cell.items()):
        if set(per) == splits and all(set(s) >= set(seeds) for s in per.values()):
            done[fold] = (float(np.mean([np.mean([s[z] for z in seeds]) for s in per.values()])), who[fold])
        else:
            missing.append(fold)
    return done, missing


def boot_p(d, n=20000, seed=0):
    """Двусторонняя вероятность по тому же пересэмплированию исполнителей, что в bootstrap_ci."""
    x, rng = np.asarray(d, float), np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(min(1.0, 2 * min((m <= 0).mean(), (m >= 0).mean())))


def flip_p(d):
    """Точный двусторонний тест перестановки знаков (П4 письма 0007): все 2^n наборов знаков разностей,
    статистика — средняя разность. Наименьшее возможное значение 2 / 2^n; при десяти исполнителях 2/1024."""
    x = np.asarray(d, float)
    signs = 1 - 2 * ((np.arange(2 ** len(x))[:, None] >> np.arange(len(x))) & 1)
    return float((np.abs(signs @ x) >= abs(x.sum()) - 1e-12 * np.abs(x).sum()).mean())


def holm(ps, alpha=ALPHA):
    """Поправка Холма (п. 8.6): какие сравнения остаются значимыми на уровне alpha."""
    keep, ok = [False] * len(ps), True
    for rank, i in enumerate(np.argsort(ps)):
        ok = ok and ps[i] <= alpha / (len(ps) - rank)
        keep[i] = bool(ok)
    return keep


def compare(logs, metric, a, b, n_folds=10, seeds=SEEDS):
    """Строка таблицы сравнения: попарные разности по исполнителям, интервал 99 %, вердикт (п. 8)."""
    row = dict.fromkeys(COLS, "")
    row.update(metric=metric, arm_a=a, arm_b=b, verdict="нет данных")
    va, ma = by_fold(logs, a, metric, seeds)
    vb, mb = ({f: (0.0, who) for f, (_, who) in va.items()}, []) if b == "0" else by_fold(logs, b, metric, seeds)   # «вариант:0» — сравнение с нулём
    for arm, found in ((a, va or ma), (b, vb or mb or b == "0")):
        if not found and any(g["arm"] == arm for g in logs):               # не «нет данных», а ошибка в имени показателя
            raise KeyError(f"показателя {metric} нет ни в одном журнале варианта {arm}")
    folds = sorted(set(va) & set(vb))
    if len(folds) != n_folds or ma or mb or len(va) != len(vb):
        return row
    xa, xb = np.array([va[f][0] for f in folds]), np.array([vb[f][0] for f in folds])
    d = xa - xb
    lo, hi = kt.bootstrap_ci(d, n=20000, level=0.99)
    row.update(mean_a=xa.mean(), mean_b=xb.mean(), diff=d.mean(), ci_lo=lo, ci_hi=hi, n_pos_of_10=int((d > 0).sum()),
               verdict="установлено" if lo > 0 else "хуже" if hi < 0 else "не установлено", p_boot=boot_p(d), p_flip=flip_p(d))
    return row


def tables(series, metrics, pairs, runs, out, use_holm=False, n_folds=10, label="primary"):
    logs = load(series, runs)
    rows = [compare(logs, m, a, b, n_folds) for m in metrics for a, b in pairs]
    if use_holm:                                                           # несколько первичных сравнений: вердикт только после поправки по p_flip
        most = int(ALPHA * 2 ** (n_folds - 1))                             # при большем семействе порог ALPHA/m ниже наименьшего p_flip
        if len(rows) > most:
            raise ValueError(f"в семействе {len(rows)} сравнений: при {n_folds} исполнителях и уровне {ALPHA} поправку Холма "
                             f"не пройдёт ни одно; первичных сравнений должно быть не больше {most}")
        keeps = holm([1.0 if r["verdict"] == "нет данных" else r["p_flip"] for r in rows])   # сравнение без данных остаётся в семействе
        for r, keep in zip(rows, keeps):
            if r["verdict"] != "нет данных":
                r["holm"] = "да" if keep else "нет"
                r["verdict"] = r["verdict"] if keep else "не установлено"
    signers = [dict(signer_code=who, arm=arm, metric=m, value=v) for m in metrics for arm in sorted({g["arm"] for g in logs})
               for v, who in by_fold(logs, arm, m)[0].values()]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, cols, data in ((f"{series}_{label}_compare.csv", COLS, rows),
                             (f"{series}_{label}_by_signer.csv", ["signer_code", "arm", "metric", "value"], signers)):
        with open(out / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(data)
    return rows, signers


def cross(series, runs, out):
    """Диагностика К3 (п. 9 письма 0001): голова компонента на «чужом» канале. Берутся диагностические журналы серии с
    ключом cross — компонентом, на канал которого смотрели все головы. -> <серия>_cross.csv: в строках каналы, в столбцах
    компоненты, в ячейке доля верных, среднее по прогонам канала; последняя строка — уровень самого частого класса.
    У всех каналов должен быть один набор прогонов (фолд, зерно, разбиение), иначе строки несравнимы."""
    rows = {}
    for g in read(series, runs):
        if g.get("diagnostic") and g.get("cross") and "metrics" in g:
            rows.setdefault(g["cross"], {})[g["fold"], g["seed"], g["split"]] = g
    if not rows:
        raise ValueError(f"в серии {series} нет диагностических журналов с ключом cross")
    if len({frozenset(v) for v in rows.values()}) > 1:
        raise ValueError(f"у каналов разный набор прогонов: { {c: len(v) for c, v in rows.items()} }")
    first = list(next(iter(rows.values())).values())
    comps = [k for k in first[0]["metrics"]["comp"] if k != "mean"]
    mean = lambda logs, get: float(np.mean([get(g) for g in logs]))
    order = [c for c in comps if c in rows] + sorted(set(rows) - set(comps))   # как столбцы: своя ячейка стоит на диагонали
    table = [[c, len(rows[c])] + [mean(rows[c].values(), lambda g: g["metrics"]["comp"][k]["acc"]) for k in comps] for c in order]
    table.append(["самый частый класс", len(first)] + [mean(first, lambda g: g["floor"][k]["majority_acc"]) for k in comps])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{series}_cross.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["канал компонента", "прогонов"] + comps)
        w.writerows(table)
    return table


def grid(series, runs, out):
    """Сетка шага обучения и слоя (п. 7.2; письмо 0012 консультанта_1): какой набор выбран в каждом фолде и среднее первичного
    показателя внутренней проверки базового варианта по зёрнам при каждом наборе. Берётся из журналов прогонов (config.grid,
    его пишет opyt.py); если у прогонов одного фолда выбор разный, таблица не строится. -> <серия>_setka.csv."""
    per = {}
    for g in read(series, runs):
        c = (g.get("config") or {}).get("grid") or {}
        if "chosen" in c:                                                  # у журналов точек сетки выбора ещё нет
            per.setdefault((g["fold"], g.get("split")), []).append(c)
    if not per:
        raise ValueError(f"в серии {series} нет журналов с выбором по сетке")
    rows, splits = [], any(split is not None for _, split in per)            # столбец разбиения — только у серий с разбиениями по жестам
    for (fold, split), cs in sorted(per.items(), key=lambda kv: (kv[0][0], -1 if kv[0][1] is None else kv[0][1])):
        if any(c != cs[0] for c in cs):
            raise ValueError(f"в фолде {fold}" + (f", разбиении {split}" if splits else "") + " у прогонов разный выбор по сетке")
        rows += [[fold] + ([split] if splits else []) + [d, lr, m, "да" if i == cs[0]["chosen"] else ""] for i, ((d, lr), m) in enumerate(zip(cs[0]["sets"], cs[0]["mean"]))]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{series}_setka.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["фолд"] + (["разбиение"] if splits else []) + ["слой", "шаг обучения", "среднее по зёрнам", "выбран"])
        w.writerows(rows)
    return rows


COUNT_NAMES = dict(n1="1", n2="2", n3_4="3–4", ge5="5 и больше", le4="до 4")


NEIGHBOR_NAMES = dict(n0="0", n1_2="1–2", n3plus="3 и больше")


def group_table(series, runs, out, where, names, file, head):
    """Разбивка top-1 по группам из журналов: where — путь к словарю {группа: {top1, n}} в показателях. У исполнителя в группе
    может не быть записей, поэтому по каждой группе даются число фолдов и записей; top-1 — среднее по фолдам, внутри фолда
    по зёрнам и разбиениям; записи считаются по одному прогону фолда."""
    cell = {}
    for g in load(series, runs):
        v = g["metrics"]
        for key in where.split("."):
            v = (v or {}).get(key)
        for name, x in (v or {}).items():
            cell.setdefault((g["arm"], name), {}).setdefault(g["fold"], []).append(x)
    if not cell:
        raise ValueError(f"в журналах серии {series} нет разбивки {where}")
    order = list(names)
    rows = [[arm, names[name], len(f), sum(v[0]["n"] for v in f.values()), float(np.mean([np.mean([x["top1"] for x in v]) for v in f.values()]))]
            for (arm, name), f in sorted(cell.items(), key=lambda kv: (kv[0][0], order.index(kv[0][1])))]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{series}_{file}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["вариант", head, "фолдов", "записей", "top1"])
        w.writerows(rows)
    return rows


def counts(series, runs, out):
    """Разбивка К5 (раздел 9 письма 0001): top-1 жеста по числу обучающих записей класса, как в [30]. -> <серия>_by_count.csv."""
    return group_table(series, runs, out, "sign.by_count", COUNT_NAMES, "by_count", "обучающих записей у класса")


def neighbors(series, runs, out):
    """Разбивка К6: top-1 на невиданных жестах по числу соседей единицы (формула 2.3). -> <серия>_by_neighbors.csv."""
    return group_table(series, runs, out, "zero_shot.by_neighbors", NEIGHBOR_NAMES, "by_neighbors", "соседей у единицы")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("series")
    ap.add_argument("--cross", action="store_true", help="таблица диагностики К3: головы компонентов на чужих каналах")
    ap.add_argument("--grid", action="store_true", help="таблица выбора по сетке шага обучения и слоя")
    ap.add_argument("--counts", action="store_true", help="разбивка К5: top-1 жеста по числу обучающих записей класса")
    ap.add_argument("--neighbors", action="store_true", help="разбивка К6: top-1 на невиданных жестах по числу соседей единицы")
    ap.add_argument("--metric", nargs="+")
    ap.add_argument("--pairs", nargs="+", help="пары вариантов вида А:Б, разность считается как А − Б")
    ap.add_argument("--set", dest="label", help="набор сравнений: метка в имени файла (primary, secondary или своя)")
    ap.add_argument("--holm", action="store_true", help="поправка Холма по p_flip для набора первичных сравнений")
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--runs", default=str(HERE / "runs"))
    ap.add_argument("--out", default=str(HERE / "reports" / "tables"))
    a = ap.parse_args(argv)
    if a.cross or a.grid or a.counts or a.neighbors:
        for r in (cross if a.cross else grid if a.grid else counts if a.counts else neighbors)(a.series, a.runs, a.out):
            print(*r)
        return
    if not (a.metric and a.pairs and a.label):
        ap.error("для таблиц сравнения нужны --metric, --pairs и --set")
    for r in tables(a.series, a.metric, [p.split(":") for p in a.pairs], a.runs, a.out, a.holm, a.folds, a.label)[0]:
        print(r["metric"], r["arm_a"], "−", r["arm_b"], "|", r["verdict"], "|", r["diff"], r["ci_lo"], r["ci_hi"], "| p_flip", r["p_flip"])


if __name__ == "__main__":
    main()
