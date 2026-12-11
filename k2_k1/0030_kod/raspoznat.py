"""Распознавание записи по сохранённым весам (задача М2 письма 0014 консультанта_1).
Запуск: python raspoznat.py runs/<серия>/<имя журнала>.pt <запись> [--top 5] [--all] [--unmirror]
<запись> — идентификатор записи корпуса [30]: признаки строит adapter.py тем же путём, что при обучении (кэш признаков или
вход [30]). Для весов, обученных на синтетике, — номер записи синтетического набора.
<запись> может быть и файлом видео с одним жестом (М2б письма 0017): точки считает tochki.py с настройками корпуса, признаки —
тот же код, что при обучении; исполнитель считается правшой; --unmirror — видео снято зеркально.
Печатает значения компонентов с вероятностями и лучшие жесты с оценками. Жесты ранжируются так же, как в evaluate() варианта:
по голове жеста, по правилу (2.5) или по их сумме с весом λ; у вариантов без головы жеста (В0–В2) — по правилу (2.5).
Словарь — обучающие единицы прогона; с ключом --all — все размеченные единицы базы, включая невиданные в обучении, оценка тогда
по правилу (2.5). Единицы с одинаковым кодом получают по правилу (2.5) равные оценки.
Считает на устройстве прогона (ключ device конфига), если оно есть на машине: тогда выходы совпадают с обученной моделью
точно. Без видеокарты веса, обученные на ней, читаются на процессоре, и выходы расходятся в четвёртом знаке."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import komponent_tajriba as kt
import opyt
import razmetka


def load(path):
    """Файл весов -> (модель, всё остальное, что сохранил прогон: подготовка входа, словарь, коды, конфиг)."""
    w = torch.load(path, weights_only=True)
    m = dict(json.loads(w["meta"]), mu=w["mu"], sd=w["sd"])
    want = m["cfg"].get("device", "cpu")                                   # на устройстве прогона выходы совпадают с обученной моделью точно,
    m["device"] = torch.device(want if want == "cpu" or torch.cuda.is_available() else "cpu")   # на другом — до четвёртого знака
    model = kt.MultiHead(m["n_in"], m["sizes"], d=m["d"], route=m["route"])
    model.load_state_dict(w["state"])
    return model.to(m["device"]), m


def outputs(model, m, X, fps):
    """Записи (векторы входа без разностей) -> выходы голов. Подготовка та же, что в opyt.run: предел длины, разности,
    стандартизация по обучающей части фолда."""
    b = dict(X=X, fps=fps, changes=m["changes"], d=m["dims"], two=m["two"], place2d=m["place2d"])
    Xt, L = opyt.tensors(b, range(len(X)), m["cap"], m["mu"], m["sd"])[:2]
    return opyt.predict(model, Xt, L, m["device"])


def recognize(model, m, x, fps=1.0, top=5, every=False):
    """Одна запись -> {components: {компонент: (номер значения, вероятность)}, signs: [(единица, оценка)], by: способ}.
    every=True — словарь из всех размеченных единиц базы, включая невиданные в обучении; оценка по правилу (2.5)."""
    if every and not m["comps"]:
        raise SystemExit("по всем размеченным единицам жесты ранжируются по правилу (2.5), а у этих весов нет голов компонентов")
    out, cfg = outputs(model, m, [x], [fps]), m["cfg"]
    by = "rule" if every else cfg.get("sign_by") or ("rule" if m["comps"] else "head")
    vocab = list(m["codes"]) if every else m["vocab"]
    S = opyt.sign_scores(out, dict(cfg, sign_by=by), vocab, m["codes"], m["comps"], cfg.get("lambda", 1))[0]
    best = np.argsort(-S, kind="stable")[:top]                             # при равных оценках — порядок словаря
    return dict(components={k: (int(out[k][0].argmax()), float(torch.softmax(out[k][0], 0).max())) for k in m["comps"]},
                signs=[(vocab[i], float(S[i])) for i in best], by=by)


def video_input(m, video, unmirror=False):
    """Файл видео -> (вектор входа, частота кадров). Признаки считает тот же код, что готовил записи корпуса к обучению;
    если с тех пор он изменился, команда останавливается."""
    import adapter                                                         # здесь, а не сверху: синтетике ни корпус, ни видео не нужны
    import tochki
    cfg, run = m["cfg"], m["run"]
    if cfg["data"] == "synthetic" or cfg.get("input") == "30":             # shortcut: вход [30] из видео не строится; понадобится — перенести сюда выбор его 118 точек
        raise SystemExit("вход из видео есть только у весов, обученных на корпусе по каналам § 2.4")
    settings = dict(max_gap=cfg.get("max_gap", 8), two=True, place2d=True, corpus=run["corpus_version"])   # как в opyt.corpus_input
    if adapter.prep_hash(settings) != run["prep_hash"]:
        raise SystemExit(f"веса обучены с подготовкой признаков {run['prep_hash']}; код признаков с тех пор изменился")
    e = tochki.extract(video, unmirror)
    raw = tochki.raw(e)
    if not len(e["xyz"]) or max(adapter.found(raw)) == 0:
        raise SystemExit(f"в видео {video} не найдена ни одна кисть")
    return kt.features(adapter.prepare(raw), max_gap=settings["max_gap"], two=True, place2d=True), e["fps"]


def record(m, rec, unmirror=False):
    """-> (вектор входа записи, частота кадров, её единица, функция «единица -> слово или буква»). Запись корпуса готовится
    тем же путём, что при обучении; другая версия корпуса или другая подготовка признаков останавливают команду.
    Файл видео вместо идентификатора записи: единицы у него нет (None)."""
    cfg, run = m["cfg"], m["run"]
    if Path(rec).is_file():
        return (*video_input(m, rec, unmirror), None, str)
    if cfg["data"] == "synthetic":
        b = opyt.synthetic_bundle()
        return b["X"][int(rec)], b["fps"][int(rec)], b["unit"][int(rec)], str
    import adapter                                                         # здесь, а не сверху: синтетике корпус не нужен
    version = adapter.version()["sha256"][:12]
    get, key = opyt.corpus_input(cfg, version)
    if (version, key) != (run["corpus_version"], run["prep_hash"]):
        raise SystemExit(f"веса обучены на версии корпуса {run['corpus_version']} с подготовкой признаков {run['prep_hash']}; сейчас версия {version}, подготовка {key}")
    r = next((r for r in adapter.list_recordings() if r["rec_id"] == rec), None)
    if r is None:
        raise SystemExit(f"в корпусе нет записи {rec}")
    return get(rec), r["fps"], r["unit_id"], adapter.label


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("weights", help="файл весов, который основной прогон opyt.py пишет рядом с журналом")
    ap.add_argument("record", help="идентификатор записи корпуса или файл видео; для весов с синтетики — номер записи")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--all", action="store_true", help="словарь — все размеченные единицы базы, включая невиданные в обучении; оценка по правилу (2.5)")
    ap.add_argument("--unmirror", action="store_true", help="файл видео снят зеркально: кадр до поиска точек отражается по горизонтали")
    a = ap.parse_args(argv)
    model, m = load(a.weights)
    x, fps, unit, label = record(m, a.record, a.unmirror)
    r, run = recognize(model, m, x, fps, a.top, a.all), m["run"]
    names = razmetka.value_names(opyt.HERE / m["cfg"]["codes"], run["base_version"]) if m["cfg"]["data"] != "synthetic" else None
    what = f"видео {a.record}" if unit is None else f"запись {a.record}, в наборе это {label(unit)}"
    print(f"{what}; веса: серия {run['series']}, вариант {run['arm']}, фолд {run['fold']}, зерно {run['seed']}")
    if r["components"]:
        print("компонент", "значение", "вероятность", sep="\t")
    for k, (v, p) in r["components"].items():                              # в алфавите номера с единицы; 0 у второй кисти — «пусто»
        print(k, names.get((k, v + (k != "h2")), razmetka.NONE) if names else v, f"{p:.3f}", sep="\t")
    how = dict(head="голова жеста", rule="правило (2.5)", fusion=f"голова жеста + {m['cfg'].get('lambda', 1)} · правило (2.5)")[r["by"]]
    print("жест", "оценка: " + how + (", словарь — все размеченные единицы" if a.all else ""), sep="\t")
    for u, s in r["signs"]:
        print(label(u), f"{s:.4f}", sep="\t")
    return r


if __name__ == "__main__":
    main()
