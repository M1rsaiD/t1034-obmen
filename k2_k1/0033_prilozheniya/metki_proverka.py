"""Пересчёт чисел письма 0033 по таблице ASL-LEX 2.0 без модуля asl_lex.py: столбцы берутся по номерам.
Запуск: python -I metki_proverka.py signdata.csv"""
import csv
import sys
from collections import Counter

with open(sys.argv[1], "rb") as f:
    lines = list(csv.reader(f.read().decode("latin-1").splitlines(keepends=True)))
head, body = lines[0], lines[1:]
assert len(set(head)) == len(head) and all(len(r) == len(head) for r in body), "таблица читается не по столбцам"
ix = {name: i for i, name in enumerate(head)}
v = lambda r, name: r[ix[name]]
show = lambda c: ", ".join(f"{k}: {n}" for k, n in sorted(c.items(), key=lambda kn: (-kn[1], str(kn[0]))))
FC, SC, UR = "FlexionChange.2.0", "SpreadChange.2.0", "UlnarRotation.2.0"
COMP = [("tau", ["SignType.2.0"]), ("h", ["Handshape.2.0"]), ("h2", ["NonDominantHandshape.2.0"]), ("l", ["MajorLocation.2.0"]), ("m", ["Movement.2.0"]), ("mu", [FC, SC, UR]), ("rho", ["RepeatedMovement.2.0"])]
USED = [name for _, cols in COMP for name in cols]

many = {v(r, "Code") for r in body if int(v(r, "NumberOfMorphemes.2.0")) > 1}
empty = {v(r, "Code") for r in body if v(r, "Code") not in many and any(v(r, name) == "" for name in USED)}
named = {v(r, "Code") for r in body if v(r, "EntryID") in ("one_more_1", "one_more_2")}
print("строк", len(body), "; разных Code", len({v(r, "Code") for r in body}))
print("число морфем больше 1:", len(many), "; пустая клетка в поле компонента (среди остальных):", len(empty), "; one_more_1 и one_more_2:", len(named), "; пересечения:", len(many & named), len(empty & named))
for r in body:
    if v(r, "Code") in empty | named:
        print("  не входит:", v(r, "EntryID"), "| Code", v(r, "Code"), "| морфем", v(r, "NumberOfMorphemes.2.0"), "| FlexionChange", repr(v(r, FC)), "| SpreadChange", repr(v(r, SC)))
rows = [r for r in body if v(r, "Code") not in many | empty | named]
print("в кодах:", len(rows))


def value(r, name):
    x = v(r, name)
    return "0" if x == "NA" and name in (FC, SC) else x


def report(comp, full=False):
    for k, cols in comp:
        c = Counter("/".join(value(r, name) for name in cols) for r in rows)
        if full:
            print(k, ": значений", len(c), "; меньше чем у 5 жестов", sum(n <= 4 for n in c.values()), "; три самых частых:" if len(c) > 8 else "; все:", show(Counter(dict(c.most_common(3))) if len(c) > 8 else c))
    groups = Counter(tuple(value(r, name) for _, cols in comp for name in cols) for r in rows)
    sizes = Counter(groups.values())
    print("разных кодов", len(groups), "; жестов с единственным кодом", sizes[1], f"({100 * sizes[1] / len(rows):.1f} %)", "; наибольшая группа", max(sizes),
          "; жестов, делящих код с другим жестом:", len(rows) - sizes[1], f"({100 * (len(rows) - sizes[1]) / len(rows):.1f} %)")
    return groups, sizes


print("== семь компонентов, место MajorLocation ==")
groups, sizes = report(COMP, full=True)
print("жестов в группе: число групп ->", ", ".join(f"{g}: {n}" for g, n in sorted(sizes.items())))
print("проверка сумм: групп", sum(sizes.values()), "; жестов", sum(g * n for g, n in sizes.items()))
print("групп из двух и более жестов:", sum(n for g, n in sizes.items() if g > 1), "; жестов в них:", sum(g * n for g, n in sizes.items() if g > 1))
print(f"предел точности жеста по одному только коду при равном числе записей у жестов: {len(groups)}/{len(rows)} = {100 * len(groups) / len(rows):.1f} %")
print("код наибольшей группы:", max(groups, key=groups.get))
print("== то же с MinorLocation на месте MajorLocation ==")
c = Counter(v(r, "MinorLocation.2.0") for r in rows)
print("значений места", len(c), "; из них меньше чем у 5 жестов", sum(n <= 4 for n in c.values()), "; пустых клеток", c.get("", 0), "; NA", c.get("NA", 0))
report([(k, ["MinorLocation.2.0"] if k == "l" else cols) for k, cols in COMP])
print("== NA, оставшееся в полях компонентов ==")
print(", ".join(f"{name}: {sum(v(r, name) == 'NA' for r in rows)}" for name in USED))
print("NonDominantHandshape = NA и OneHanded сразу:", sum(v(r, "NonDominantHandshape.2.0") == "NA" and v(r, "SignType.2.0") == "OneHanded" for r in rows),
      "; OneHanded:", sum(v(r, "SignType.2.0") == "OneHanded" for r in rows))
