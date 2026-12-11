"""Серия К8: открытый набор ASL Citizen с метками семи компонентов из ASL-LEX 2.0 (письма 0016, 0024, 0025 и 0026 консультанта_1).
Запуск: python k8.py spisok <папка набора> [train val test]   имена видео по частям: список для tochki.py nabor --spisok
        python k8.py chisla <папка набора> [signdata.csv]      числа отчёта о готовности: файлы разбиения и таблица ASL-LEX
        python k8.py select <папки конфигов> [--jobs N]        все прогоны на проверочной части: сетка, число эпох
        python k8.py vybor <папки конфигов>                    файл выбора: набор сетки и число эпох каждого основного прогона
        python k8.py test <папки конфигов> [--jobs N]          основные прогоны: оценка на тестовой части, один раз
        python k8.py itog <папки конфигов>                     таблица первичных сравнений по исполнителям тестовой части
Папка набора — распакованный архив ASL Citizen: videos/ и splits/train.csv, val.csv, test.csv со столбцами COLUMNS.
Жест набора — его Code в ASL-LEX 2.0; коды жестов по семи компонентам даёт asl_lex.py. Команды spisok и chisla видео не
открывают; числа о метках считаются только по обучающей части (письмо 0024).
Опыты (черновик плана в письме 0026): разбиение авторов набора; прогон считает opyt.py той же командой, что серии корпуса, с
набором из файлов точек (tochki.py nabor). Ключи конфига сверх ключей opyt.py: data = "asl_citizen"; nabor — папка набора;
tochki — папка файлов точек; table — таблица ASL-LEX (по умолчанию asl_lex.TABLE); splits — число разбиений по жестам.
Точки считаются одним запуском для всех трёх частей (письмо 0027): им не нужны ни метки, ни выходы модели.
Порядок: select — загружаются только обучающая и проверочная части; vybor пишет рядом с папкой журналов файл
<серия>_vybor.json (в нём же — в скольких проверочных прогонах лучшая эпоха равна пределу); test без него не идёт, сверяет по нему расчётный код и журналы проверочной части и загружает обучающую и
тестовую части: основной прогон учится только на обучающей. Готовые журналы не переписываются: каждый прогон оценивается один раз."""
import argparse
import collections
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import asl_lex

HERE = Path(__file__).resolve().parent
PARTS = ("train", "val", "test")
COLUMNS = ("Participant ID", "Video file", "Gloss", "ASL-LEX Code")           # столбцы файлов разбиения
sha = lambda *paths: hashlib.sha256(b"".join(Path(p).read_bytes() for p in paths)).hexdigest()


def records(root, parts=PARTS):
    """Файлы разбиения -> записи dict(part, signer, video, gloss, code) в порядке частей и строк файлов."""
    out = []
    for part in parts:
        with open(Path(root) / "splits" / f"{part}.csv", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows or not set(COLUMNS) <= set(rows[0]):
            raise SystemExit(f"в splits/{part}.csv нужны столбцы {', '.join(COLUMNS)}; там: {', '.join(rows[0]) if rows else 'строк нет'}")
        out += [dict(zip(("signer", "video", "gloss", "code"), (r[c].strip() for c in COLUMNS)), part=part) for r in rows]
    return out


def kod(rows=None):
    """Метки К8 в виде для опытов, как у razmetka.load_kod: ({Code: {компонент: номер значения с нуля}}, {компонент: число
    значений}, {компонент: значения по порядку номеров}). Номера идут по алфавиту значений среди всех жестов с кодом."""
    c = asl_lex.codes(asl_lex.table() if rows is None else rows)
    values = {k: sorted({v[k] for v in c.values()}) for k in asl_lex.FIELDS}
    return {s: {k: values[k].index(v[k]) for k in values} for s, v in c.items()}, {k: len(v) for k, v in values.items()}, values


def chisla(root, table=asl_lex.TABLE):
    """Числа отчёта о готовности (п. 4 раздела 4 письма 0016, п. 4 раздела 5 письма 0024): видео, жесты и исполнители по
    частям; в обучающей части — сколько жестов находят строку ASL-LEX по Code, сколько из них с кодом, сколько жестов и
    видео остаются без кода и почему; описание меток жестов обучающей части (asl_lex.describe)."""
    recs, rows = records(root), asl_lex.table(table)
    reason, coded = {r["Code"]: asl_lex.skipped(r) for r in rows}, asl_lex.codes(rows)
    parts = {p: [r for r in recs if r["part"] == p] for p in PARTS}
    out = dict(parts={p: dict(videos=len(v), signs=len({r["gloss"] for r in v}), codes=len({r["code"] for r in v} - {""}), signers=len({r["signer"] for r in v}))
                      for p, v in parts.items()})
    why = lambda code: "нет строки ASL-LEX" if code not in reason else reason[code] or "с кодом"
    signs = collections.Counter(why(code) for gloss, code in {(r["gloss"], r["code"]) for r in parts["train"]})
    videos = collections.Counter(why(r["code"]) for r in parts["train"])
    mine = {r["code"] for r in parts["train"]} & set(coded)
    out["train"] = dict(signs=dict(signs), videos=dict(videos), labels=asl_lex.describe({c: coded[c] for c in sorted(mine)}) if mine else None)
    return out


# ---------------------------------------------------------------- набор для опытов
def journal(folder):
    """zhurnal.csv папки точек -> {имя видео: строка журнала} по видео, у которых есть файл точек."""
    with open(Path(folder) / "zhurnal.csv", encoding="utf-8", newline="") as f:
        return {r["video"]: r for r in csv.DictReader(f) if r["status"] == "готово"}


def bundle(cfg, select):
    """Набор для opyt.run из файлов точек. select=True — выбор сетки и числа эпох: обучающая и проверочная части; иначе оценка:
    обучающая и тестовая, проверочная не загружается, поэтому основной прогон учится только на обучающей части.
    Жесты — Code с кодом (kod), у которых есть запись в обучающей части: словарь не зависит от меток других частей.
    Ведущая рука — правило письма 0010 (adapter.lefties) по долям кадров с кистями из журнала извлечения, у всех исполнителей.
    Признаки считает тот же код, что для корпуса (adapter.prepare, kt.features); они лежат в кэше. Предел длины записи —
    99-й процентиль длин обучающей части, один и тот же при выборе и при оценке. base_version следует за самими метками."""
    import numpy as np

    import adapter
    import opyt
    import tochki
    root, points = HERE / cfg["nabor"], HERE / cfg["tochki"]
    recs, log = records(root), journal(points)
    codes, sizes, _ = kod(asl_lex.table(HERE / cfg["table"]) if cfg.get("table") else None)
    signers = {p: sorted({r["signer"] for r in recs if r["part"] == p}) for p in PARTS}
    if len(set().union(*signers.values())) != sum(map(len, signers.values())):
        raise SystemExit("исполнитель записан в двух частях разбиения")
    codes = {c: codes[c] for c in sorted({r["code"] for r in recs if r["part"] == "train"} & set(codes))}
    who = {r["video"]: r["signer"] for r in recs}
    left = adapter.lefties((who[v], float(j["right_hand"]), float(j["left_hand"])) for v, j in log.items() if v in who)
    version = "asl_citizen:" + sha(*(root / "splits" / f"{p}.csv" for p in PARTS))[:12]

    def fps(video):
        f = float(log[video]["fps"])
        if f > 0:
            return f
        with np.load(points / (Path(video).stem + ".npz"), allow_pickle=False) as z:   # частоты кадров в видео нет: берётся из времени кадров
            return float(1000 / np.median(np.diff(z["t_ms"])))

    def load(video):
        with np.load(points / (Path(video).stem + ".npz"), allow_pickle=False) as z:
            e = dict(xyz=z["xyz"], fps=fps(video), width=int(log[video]["width"]), height=int(log[video]["height"]))
        return adapter.prepare(tochki.raw(e), left=who[video] in left)

    get, key = adapter.feature_cache(dict(max_gap=cfg.get("max_gap", 8), two=True, place2d=True, corpus=version, left=sorted(left)), load=load,
                                     root=HERE / cfg.get("cache", "cache"))
    parts = PARTS[:2] if select else (PARTS[0], PARTS[2])
    mine = [r for r in recs if r["part"] in parts and r["code"] in codes]
    keep = [r for r in mine if r["video"] in log]
    if not any(r["part"] == "train" for r in keep):
        raise SystemExit("в обучающей части нет ни одной записи жеста с кодом и файлом точек: проверьте папку набора, папку точек и таблицу")
    X = [get(r["video"]) for r in keep]
    return dict(X=X, unit=[r["code"] for r in keep], signer=[r["signer"] for r in keep], fps=[fps(r["video"]) for r in keep], codes=codes, sizes=sizes,
                d=3, two=True, place2d=True, changes=True, version=version, prep_hash=key,
                base_version="asl_lex2:" + hashlib.sha256(json.dumps(codes, sort_keys=True).encode()).hexdigest()[:12],
                cap=opyt.length_cap([len(x) for x, r in zip(X, keep) if r["part"] == "train"]), left=sorted(left), no_points=len(mine) - len(keep),
                folds={0: dict(test=["нет"] if select else signers["test"], inner=signers["val"])})


# ---------------------------------------------------------------- порядок серии: выбор, затем тест
def series(folder):
    """Папка конфигов серии -> ({путь: конфиг}, имя серии, шаги seriya.plan при одном «фолде»: сетка, проверка, основные)."""
    import seriya
    from tablitsy import SEEDS
    cfgs = {p: json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(folder).glob("*.json"))}
    first = next(iter(cfgs.values()), {})
    if not cfgs or len({json.dumps([c.get(k) for k in ("series", "grid", "splits", "primary")], sort_keys=True) for c in cfgs.values()}) != 1:
        raise SystemExit(f"в папке {folder} должны лежать конфиги одной серии с одной сеткой, одним числом разбиений и одним первичным показателем")
    return cfgs, first["series"], seriya.plan(cfgs, 1, first.get("splits"), SEEDS)


def launch(args, out):
    return subprocess.run([sys.executable, str(HERE / "k8.py"), "run", *args, "--out", str(out)], capture_output=True, text=True)


def go(step, logs, out, jobs):
    """Прогоны шага, у которых ещё нет журнала; шаг читает журналы предыдущего, поэтому упавший прогон останавливает команду."""
    todo = [args for name, args in step if not (logs / f"{name}.json").exists()]
    with ThreadPoolExecutor(jobs) as pool:
        done = list(pool.map(lambda args: launch(args, out), todo))
    bad = [r for r in done if r.returncode]
    print(f"{logs.name}: прогонов {len(step)}, уже были {len(step) - len(todo)}, посчитано {len(done) - len(bad)}, не прошли {len(bad)}", flush=True)
    if bad:
        raise SystemExit((bad[0].stderr.strip() or bad[0].stdout.strip() or "прогон не прошёл").splitlines()[-1])


def select(folders, out, jobs=1):
    for folder in folders:
        cfgs, name, steps = series(folder)
        for step in steps[:-1]:
            go(step, Path(out) / name, out, jobs)


def vybor(folders, out):
    """Файл выбора серии: у каждого основного прогона набор сетки и число эпох, как их возьмёт opyt.main из журналов
    проверочной части; контрольные суммы этих журналов и code_hash. Пишется один раз. at_limit (письмо 0027): в скольких
    проверочных прогонах лучшая эпоха равна пределу эпох и сколько из них задают число эпох основным прогонам."""
    import opyt
    for folder in folders:
        cfgs, name, steps = series(folder)
        logs, path, runs = Path(out) / name, Path(out) / f"{name}_vybor.json", {}
        if path.exists():
            raise SystemExit(f"файл выбора уже есть: {path}")
        for run_name, args in steps[-1]:
            cfg, split = cfgs[Path(args[1])], int(args[args.index("--split") + 1]) if "--split" in args else None
            g, tag = cfg.get("grid"), ""
            d, lr = cfg["d"], cfg["lr"]
            if g:
                point, _ = opyt.grid_choice(cfg, 0, logs, split)
                (d, lr), tag = opyt.grid_sets(g)[point], f"_g{point}" if cfg["arm"] == g["base"] else ""
            sel = logs / f"{run_name}{tag}_select.json"
            if not sel.exists():
                raise SystemExit(f"проверочные прогоны не закончены: нет журнала {sel.name}")
            runs[run_name] = dict(d=d, lr=lr, epochs=json.loads(sel.read_text(encoding="utf-8"))["best_epoch"], select=sel.name)
        sels = {p.name: json.loads(p.read_text(encoding="utf-8")) for p in sorted(logs.glob("*_select.json"))}
        hit = {n for n, s in sels.items() if s["best_epoch"] == s["config"]["epochs"]}
        at_limit = dict(select=len(hit), runs=sum(r["select"] in hit for r in runs.values()))
        text = json.dumps(dict(series=name, created=time.strftime("%Y-%m-%d %H:%M:%S"), code_hash=opyt.code_hash(), runs=runs, at_limit=at_limit,
                               journals={n: sha(logs / n) for n in sels}), ensure_ascii=False, indent=1)
        path.write_text(text, encoding="utf-8")
        print(f"{name}: основных прогонов {len(runs)}, журналов проверочной части {len(sels)}; лучшая эпоха равна пределу в {at_limit['select']} из них, "
              f"в том числе в {at_limit['runs']} из {len(runs)} взятых основными прогонами -> {path}")


def check(out, name):
    """Файл выбора есть, расчётный код тот же, журналы проверочной части те же и новых нет. -> содержимое файла."""
    import opyt
    path, logs = Path(out) / f"{name}_vybor.json", Path(out) / name
    if not path.exists():
        raise SystemExit(f"тестовая часть открывается после файла выбора: сначала python k8.py vybor; файла {path} нет")
    v = json.loads(path.read_text(encoding="utf-8"))
    if v["code_hash"] != opyt.code_hash():
        raise SystemExit("расчётный код изменился после файла выбора: оценка на тестовой части не идёт")
    now = {p.name: sha(p) for p in logs.glob("*_select.json")}
    if now != v["journals"]:
        raise SystemExit(f"журналы проверочной части не те, что в файле выбора: {sorted(set(now) ^ set(v['journals'])) or sorted(n for n in now if now[n] != v['journals'][n])}")
    return v


def test(folders, out, jobs=1):
    """Основные прогоны серий: оценка на тестовой части. Серия, у которой все результаты есть, не трогается; если результаты
    есть у всех названных серий, команда отказывает. После обрыва досчитываются только недостающие прогоны."""
    todo = []
    for folder in folders:
        cfgs, name, steps = series(folder)
        v = check(out, name)
        if not all((Path(out) / name / f"{n}.json").exists() for n, _ in steps[-1]):
            todo.append((name, steps[-1], v))
    if not todo:
        raise SystemExit("результаты уже есть: тестовая часть оценивается один раз")
    for name, step, v in todo:
        go(step, Path(out) / name, out, jobs)
        for n, _ in step:                                                  # прогон взял ровно то, что записано в файле выбора
            c = json.loads((Path(out) / name / f"{n}.json").read_text(encoding="utf-8"))["config"]
            if (c["d_base"], c["lr"], c["epochs"]) != (v["runs"][n]["d"], v["runs"][n]["lr"], v["runs"][n]["epochs"]):
                raise SystemExit(f"прогон {n} посчитан не с теми настройками, что в файле выбора")


def run(argv):
    """Один прогон К8 командой opyt.main с набором bundle; «фолд» один, с номером 0. Основной прогон идёт только по файлу выбора."""
    import opyt
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=str(HERE / "runs"))
    ap.add_argument("--select", action="store_true")
    a, _ = ap.parse_known_args(argv)
    if not a.select:
        check(a.out, json.loads(Path(a.config).read_text(encoding="utf-8"))["series"])
    return opyt.main(argv if "--fold" in argv else ["--fold", "0", *argv], bundle=bundle)


def by_signer(logs):
    """Основные журналы К8 -> по журналу на исполнителя тестовой части: единица статистики — исполнитель, а модель на всех одна."""
    out = []
    for g in logs:
        m = g["metrics"]
        sign, rest = (m.get("sign") or {}).get("by_signer", {}), m.get("by_signer", {})
        out += [dict(arm=g["arm"], fold=s, seed=g["seed"], split=g["split"], eval_signers=[s], metrics=dict(rest.get(s, {}), **({"sign": sign[s]} if s in sign else {})))
                for s in sorted(set(sign) | set(rest))]
    return out


def itog(folders, out, tables):
    """Первичные сравнения К8: в каждой серии «вариант − базовый вариант сетки» по первичному показателю конфига; показатель
    исполнителя — среднее по зёрнам и разбиениям; интервал, вердикт и точный тест перестановки знаков — tablitsy.compare;
    поправка Холма по p_flip на все названные серии."""
    import tablitsy
    rows, per = [], []
    for folder in folders:
        cfgs, name, _ = series(folder)
        first = next(iter(cfgs.values()))
        arms = sorted(c["arm"] for c in cfgs.values() if c["arm"] != first["grid"]["base"])
        logs = by_signer(tablitsy.load(name, out))
        n = len({g["fold"] for g in logs})
        rows += [dict(tablitsy.compare(logs, first["primary"], a, first["grid"]["base"], n_folds=n), series=name, signers=n) for a in arms]
        per += [dict(series=name, signer=s, arm=c["arm"], metric=first["primary"], value=v) for c in cfgs.values()
                for s, (v, _) in tablitsy.by_fold(logs, c["arm"], first["primary"])[0].items()]
    keeps = tablitsy.holm([1.0 if r["verdict"] == "нет данных" else r["p_flip"] for r in rows])
    for r, keep in zip(rows, keeps):
        if r["verdict"] != "нет данных":
            r.update(holm="да" if keep else "нет", verdict=r["verdict"] if keep else "не установлено")
    Path(tables).mkdir(parents=True, exist_ok=True)
    for file, cols, data in (("K8_primary_compare.csv", ["series", "signers", *tablitsy.COLS], rows), ("K8_primary_by_signer.csv", ["series", "signer", "arm", "metric", "value"], per)):
        with open(Path(tables) / file, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(data)
    return rows


def main(argv=None):
    a = sys.argv[1:] if argv is None else list(argv)
    if len(a) >= 2 and a[0] == "spisok":
        print("\n".join(dict.fromkeys(r["video"] for r in records(a[1], a[2:] or PARTS))))
    elif len(a) in (2, 3) and a[0] == "chisla":
        d = chisla(*a[1:])
        for p, v in d["parts"].items():
            print(f"{p}: видео {v['videos']}, жестов {v['signs']} (разных Code {v['codes']}), исполнителей {v['signers']}")
        t = d["train"]
        print("обучающая часть, жесты:", "; ".join(f"{k} — {n}" for k, n in sorted(t["signs"].items())))
        print("обучающая часть, видео:", "; ".join(f"{k} — {n}" for k, n in sorted(t["videos"].items())))
        if t["labels"]:
            L = t["labels"]
            for k, v in L["values"].items():
                print(f"{k}\tзначений {len(v)}\tиз них меньше чем у 5 жестов {L['rare'][k]}")
            print("тройки mu и число жестов:", "; ".join(f"{v} — {n}" for v, n in L["values"]["mu"].most_common()))
            print(f"жестов с кодом {L['signs']}, разных кодов {L['codes']}, жестов с единственным кодом {L['single']} ({L['single'] / L['signs']:.1%}), наибольшая группа {L['largest']}")
            print("жестов в группе: число групп —", ", ".join(f"{g}: {n}" for g, n in sorted(L["sizes"].items())))
        return d
    elif a and a[0] == "run":
        return run(a[1:])
    elif a and a[0] in ("select", "vybor", "test", "itog"):
        ap = argparse.ArgumentParser(prog=f"k8.py {a[0]}")
        ap.add_argument("configs", nargs="+", help="папки конфигов серий, например configs/K8a configs/K8b")
        ap.add_argument("--jobs", type=int, default=1, help="сколько прогонов идёт одновременно")
        ap.add_argument("--out", default=str(HERE / "runs"))
        ap.add_argument("--tables", default=str(HERE / "reports" / "tables"))
        o = ap.parse_args(a[1:])
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
        if a[0] == "itog":
            rows = itog(o.configs, o.out, o.tables)
            for r in rows:
                print(f"{r['series']}: {r['arm_a']} − {r['arm_b']} по {r['metric']}, исполнителей {r['signers']}: {r['verdict']}")
            return rows
        return dict(select=lambda: select(o.configs, o.out, o.jobs), vybor=lambda: vybor(o.configs, o.out), test=lambda: test(o.configs, o.out, o.jobs))[a[0]]()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
