"""Метки К8: коды жестов по семи компонентам из открытой таблицы ASL-LEX 2.0 (письмо 0024 консультанта_1, раздел 4).
Запуск: python asl_lex.py [signdata.csv]   описание меток: значения компонентов, редкие значения, тройки μ, число разных кодов
Таблица по умолчанию: ../ext/asl_lex2/signdata.csv (откуда она взята — VOSPROIZVEDENIE.md, раздел 6); кодировка latin-1.
Соответствие: τ — SignType.2.0, h — Handshape.2.0, h2 — NonDominantHandshape.2.0, l — MajorLocation.2.0, m — Movement.2.0,
μ — тройка FlexionChange.2.0 / SpreadChange.2.0 / UlnarRotation.2.0, ρ — RepeatedMovement.2.0; ориентации кисти в таблице нет.
Значения берутся как записаны в таблице и не объединяются: NA — отдельное значение, пустая клетка — значение «пусто».
Жесты, у которых число морфем больше 1, в коды не входят: поля описывают первую морфему, а запись показывает жест целиком."""
import collections
import csv
import sys
from pathlib import Path

TABLE = Path(__file__).resolve().parent.parent / "ext" / "asl_lex2" / "signdata.csv"
FIELDS = dict(tau=("SignType.2.0",), h=("Handshape.2.0",), h2=("NonDominantHandshape.2.0",), l=("MajorLocation.2.0",), m=("Movement.2.0",),
              mu=("FlexionChange.2.0", "SpreadChange.2.0", "UlnarRotation.2.0"), rho=("RepeatedMovement.2.0",))


def table(path=TABLE):
    with open(path, encoding="latin-1", newline="") as f:
        return list(csv.DictReader(f))


def codes(rows, fields=FIELDS):
    """Строки таблицы -> {Code жеста: {компонент: значение}} для жестов с одной морфемой; у μ три поля через «/»."""
    one = [r for r in rows if r["NumberOfMorphemes.2.0"] == "1"]
    out = {r["Code"]: {k: "/".join(r[c] or "пусто" for c in cols) for k, cols in fields.items()} for r in one}
    if len(out) != len(one):
        raise SystemExit("Code в таблице повторяется")
    return out


def describe(codes, rare=5):
    """Коды -> dict: signs — число жестов; values — по компонентам Counter значений; rare — сколько значений компонента встречается
    меньше чем у rare жестов; codes — число разных кодов; single — число жестов, код которых больше ни у одного жеста не встречается;
    largest — наибольшая группа жестов с одним кодом."""
    values = {k: collections.Counter(c[k] for c in codes.values()) for k in next(iter(codes.values()))}
    groups = collections.Counter(tuple(c.values()) for c in codes.values())
    return dict(signs=len(codes), values=values, rare={k: sum(n < rare for n in v.values()) for k, v in values.items()},
                codes=len(groups), single=sum(n == 1 for n in groups.values()), largest=max(groups.values()))


def main(path=TABLE):
    rows = table(path)
    d = describe(codes(rows))
    line = lambda d: f"разных кодов {d['codes']}, жестов с единственным кодом {d['single']} ({d['single'] / d['signs']:.1%}), наибольшая группа с одним кодом {d['largest']}"
    print(f"жестов в таблице {len(rows)}, с числом морфем больше 1 (в коды не входят) {len(rows) - d['signs']}, в кодах {d['signs']}")
    for k, v in d["values"].items():
        print(f"{k}\tзначений {len(v)}\tиз них меньше чем у 5 жестов {d['rare'][k]}")
    print("тройки mu (FlexionChange/SpreadChange/UlnarRotation) и число жестов:")
    for value, n in d["values"]["mu"].most_common():
        print(f"{value}\t{n}")
    print("коды по семи компонентам:", line(d))
    print("то же с MinorLocation.2.0 на месте MajorLocation.2.0:", line(describe(codes(rows, dict(FIELDS, l=("MinorLocation.2.0",))))))
    return d


if __name__ == "__main__":
    main(*sys.argv[1:2])
