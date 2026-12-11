"""Метки К8: коды жестов по семи компонентам из открытой таблицы ASL-LEX 2.0 (письма 0024 и 0025 консультанта_1).
Запуск: python asl_lex.py [signdata.csv]   описание меток: значения компонентов, редкие значения, тройки μ, число разных кодов
Таблица по умолчанию: ../ext/asl_lex2/signdata.csv (откуда она взята — VOSPROIZVEDENIE.md, раздел 6); кодировка latin-1.
Соответствие: τ — SignType.2.0, h — Handshape.2.0, h2 — NonDominantHandshape.2.0, l — MajorLocation.2.0, m — Movement.2.0,
μ — тройка FlexionChange.2.0 / SpreadChange.2.0 / UlnarRotation.2.0, ρ — RepeatedMovement.2.0; ориентации кисти в таблице нет.
Значения берутся как записаны в таблице, кроме одного: NA («неприменимо») в FlexionChange.2.0 и SpreadChange.2.0 считается
за 0, потому что следует из формы кисти, а не из движения. В коды не входят: жесты, у которых число морфем больше 1 (поля
описывают первую морфему, а запись показывает жест целиком); жесты с пустой клеткой в поле компонента; жесты из SKIP."""
import collections
import csv
import sys
from pathlib import Path

TABLE = Path(__file__).resolve().parent.parent / "ext" / "asl_lex2" / "signdata.csv"
FIELDS = dict(tau=("SignType.2.0",), h=("Handshape.2.0",), h2=("NonDominantHandshape.2.0",), l=("MajorLocation.2.0",), m=("Movement.2.0",),
              mu=("FlexionChange.2.0", "SpreadChange.2.0", "UlnarRotation.2.0"), rho=("RepeatedMovement.2.0",))
NA_IS_0 = ("FlexionChange.2.0", "SpreadChange.2.0")
SKIP = ("one_more_1", "one_more_2")   # EntryID: авторы разметки предупреждают, что метка этих двух жестов может быть неполной


def table(path=TABLE):
    with open(path, encoding="latin-1", newline="") as f:
        return list(csv.DictReader(f))


def skipped(r, fields=FIELDS):
    """Почему жест не входит в коды; None — входит."""
    if r["NumberOfMorphemes.2.0"] != "1":
        return "число морфем больше 1"
    if r["EntryID"] in SKIP:
        return "метка может быть неполной (" + ", ".join(SKIP) + ")"
    if not all(r[c] for cols in fields.values() for c in cols):
        return "пустая клетка в поле компонента"


def codes(rows, fields=FIELDS):
    """Строки таблицы -> {Code жеста: {компонент: значение}}; у μ три поля через «/»."""
    kept = [r for r in rows if not skipped(r, fields)]
    out = {r["Code"]: {k: "/".join("0" if c in NA_IS_0 and r[c] == "NA" else r[c] for c in cols) for k, cols in fields.items()} for r in kept}
    if len(out) != len(kept):
        raise SystemExit("Code в таблице повторяется")
    return out


def describe(codes, rare=5):
    values = {k: collections.Counter(c[k] for c in codes.values()) for k in next(iter(codes.values()))}
    groups = collections.Counter(tuple(c.values()) for c in codes.values())
    return dict(signs=len(codes), values=values, rare={k: sum(n < rare for n in v.values()) for k, v in values.items()},
                codes=len(groups), single=sum(n == 1 for n in groups.values()), largest=max(groups.values()), sizes=collections.Counter(groups.values()))


def main(path=TABLE):
    rows = table(path)
    d = describe(codes(rows))
    line = lambda d: f"разных кодов {d['codes']}, жестов с единственным кодом {d['single']} ({d['single'] / d['signs']:.1%}), наибольшая группа с одним кодом {d['largest']}"
    why = collections.Counter(filter(None, map(skipped, rows)))
    print(f"жестов в таблице {len(rows)}, в кодах {d['signs']}; не входят: " + "; ".join(f"{k} — {n}" for k, n in why.items()))
    for k, v in d["values"].items():
        print(f"{k}\tзначений {len(v)}\tиз них меньше чем у 5 жестов {d['rare'][k]}")
    print("тройки mu (FlexionChange/SpreadChange/UlnarRotation) и число жестов:")
    for value, n in d["values"]["mu"].most_common():
        print(f"{value}\t{n}")
    print("коды по семи компонентам:", line(d))
    print("то же с MinorLocation.2.0 на месте MajorLocation.2.0:", line(describe(codes(rows, dict(FIELDS, l=("MinorLocation.2.0",))))))
    print("группы жестов с одним кодом, «жестов в группе: число групп»:", ", ".join(f"{g}: {n}" for g, n in sorted(d["sizes"].items())))
    print(f"предел точности жеста по одному только коду (компоненты без ошибок, записей у жестов поровну): {d['codes'] / d['signs']:.1%}")
    return d


if __name__ == "__main__":
    main(*sys.argv[1:2])
