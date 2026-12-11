"""Серия К8: открытый набор ASL Citizen с метками семи компонентов из ASL-LEX 2.0 (письма 0016, 0024, 0025 и 0026 консультанта_1).
Запуск: python k8.py spisok <папка набора> [train val test]   имена видео по частям: список для tochki.py nabor --spisok
        python k8.py chisla <папка набора> [signdata.csv]      числа отчёта о готовности: файлы разбиения и таблица ASL-LEX
Папка набора — распакованный архив ASL Citizen: videos/ и splits/train.csv, val.csv, test.csv со столбцами COLUMNS.
Жест набора — его Code в ASL-LEX 2.0; коды жестов по семи компонентам даёт asl_lex.py. Видео эти команды не открывают. Числа о
метках считаются только по обучающей части (письмо 0024); по остальным частям — только число видео, жестов и исполнителей."""
import collections
import csv
import sys
from pathlib import Path

import asl_lex

PARTS = ("train", "val", "test")
COLUMNS = ("Participant ID", "Video file", "Gloss", "ASL-LEX Code")           # столбцы файлов разбиения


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
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
