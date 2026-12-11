"""Все прогоны серии одной командой и в нужном порядке: сетка на базовом варианте, внутренняя проверка, основной прогон
(п. 7.2 письма 0001, П3 письма 0007, письмо 0012 консультанта_1).
Запуск: python seriya.py configs/<серия> [--folds 10] [--splits 5] [--seeds 3] [--jobs 1] [--out runs] [--final <вариант> ...]
В папке по одному конфигу на вариант; серия и сетка у всех одни. Прогон, у которого журнал уже есть, пропускается: серию можно
продолжить после остановки. --jobs — сколько прогонов идёт одновременно; на порядок шагов и на журналы это не влияет.
Каждый прогон — отдельный запуск opyt.py в один поток (если OMP_NUM_THREADS не задан иначе).
--final — вместо прогонов серии обучить итоговые модели названных вариантов на всех исполнителях (письмо 0017 консультанта_1):
после серии и с теми же --folds, --splits и --seeds. Если в папке нет хотя бы одного основного прогона варианта из плана
серии, модель не обучается (письмо 0020)."""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tablitsy import SEEDS

HERE = Path(__file__).resolve().parent


def plan(cfgs, folds, splits=None, seeds=SEEDS):
    """{путь конфига: конфиг} -> шаги; шаг — список (имя журнала, аргументы opyt.py). Шаг читает журналы предыдущего:
    набор сетки фолда нужен внутренней проверке остальных вариантов, число эпох — основному прогону."""
    grid = next(iter(cfgs.values())).get("grid")
    steps = [[], [], []]
    for path, c in cfgs.items():
        for f in range(folds):
            for s in seeds:
                for r in range(splits) if splits else [None]:
                    name = f"{c['arm']}_f{f}_s{s}" + ("" if r is None else f"_r{r}")
                    args = ["--config", str(path), "--fold", str(f), "--seed", str(s)] + ([] if r is None else ["--split", str(r)])
                    if grid and c["arm"] == grid["base"]:                  # базовый вариант: внутренняя проверка при каждом наборе сетки
                        steps[0] += [(f"{name}_g{g}_select", args + ["--select", "--grid", str(g)]) for g in range(len(grid["d"]) * len(grid["lr"]))]
                    else:
                        steps[1].append((f"{name}_select", args + ["--select"]))
                    steps[2].append((name, args))
    return [s for s in steps if s]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("configs", help="папка с конфигами вариантов серии")
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--splits", type=int, help="число разбиений по жестам (серии со строгим режимом)")
    ap.add_argument("--seeds", type=int, default=len(SEEDS), help="сколько зёрен считать, с нулевого; меньше трёх — только для серий без сетки")
    ap.add_argument("--jobs", type=int, default=1, help="сколько прогонов идёт одновременно")
    ap.add_argument("--out", default=str(HERE / "runs"))
    ap.add_argument("--final", nargs="+", metavar="ВАРИАНТ", help="после серии: итоговые модели названных вариантов на всех исполнителях")
    a = ap.parse_args(argv)
    cfgs = {p: json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(a.configs).glob("*.json"))}
    same = lambda key: len({json.dumps(c.get(key), sort_keys=True) for c in cfgs.values()}) == 1
    if not cfgs or not same("series") or not same("grid") or len({c["arm"] for c in cfgs.values()}) != len(cfgs):
        raise SystemExit("в папке должны лежать конфиги одной серии с одной сеткой, по одному на вариант")
    if a.seeds < len(SEEDS) and next(iter(cfgs.values())).get("grid"):
        raise SystemExit("набор сетки выбирается по среднему трёх зёрен: серии с сеткой нужны все три зерна")
    logs = Path(a.out) / next(iter(cfgs.values()))["series"]
    os.environ.setdefault("OMP_NUM_THREADS", "1")                          # и прогонам серии, и итоговой модели
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    if a.final:                                                            # план тот же, по которому считалась серия
        import opyt
        for arm in a.final:
            path = next((p for p, c in cfgs.items() if c["arm"] == arm), None)
            if path is None:
                raise SystemExit(f"варианта {arm} в папке {a.configs} нет")
            opyt.final_run(dict(cfgs[path]), a.out, [name for name, _ in plan({path: cfgs[path]}, a.folds, a.splits, SEEDS[:a.seeds])[-1]])
        return
    run = lambda args: subprocess.run([sys.executable, str(HERE / "opyt.py"), *args, "--out", str(a.out)], capture_output=True, text=True)
    t0 = time.time()
    for i, step in enumerate(plan(cfgs, a.folds, a.splits, SEEDS[:a.seeds]), 1):
        todo = [args for name, args in step if not (logs / f"{name}.json").exists()]
        print(f"шаг {i}: прогонов {len(step)}, уже были {len(step) - len(todo)}", flush=True)
        with ThreadPoolExecutor(a.jobs) as pool:
            done = list(pool.map(run, todo))
        bad = [r for r in done if r.returncode]
        print(f"шаг {i}: посчитано {len(done) - len(bad)}, не прошли {len(bad)}; {time.time() - t0:.0f} с от начала", flush=True)
        if bad:                                                            # следующий шаг читает журналы этого
            raise SystemExit((bad[0].stderr.strip() or bad[0].stdout.strip()).splitlines()[-1])


if __name__ == "__main__":
    main()
