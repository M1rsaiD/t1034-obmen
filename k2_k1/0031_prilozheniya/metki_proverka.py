"""Пересчёт чисел письма 0031 (разделы 3-5) по таблице ASL-LEX 2.0 без модуля asl_lex.py: столбцы берутся по номерам.
Запуск: python -I metki_proverka.py signdata.csv"""
import csv
import sys
from collections import Counter, defaultdict

with open(sys.argv[1], "rb") as f:
    lines = list(csv.reader(f.read().decode("latin-1").splitlines(keepends=True)))
head, body = lines[0], lines[1:]
assert len(set(head)) == len(head) and all(len(r) == len(head) for r in body), "таблица читается не по столбцам"
ix = {name: i for i, name in enumerate(head)}
v = lambda r, name: r[ix[name]]
show = lambda c: ", ".join(f"{k or 'пусто'}: {n}" for k, n in sorted(c.items(), key=lambda kn: (-kn[1], kn[0])))
FC, SC, UR, HS, SF = "FlexionChange.2.0", "SpreadChange.2.0", "UlnarRotation.2.0", "Handshape.2.0", "SelectedFingers.2.0"

print("== раздел 4: число морфем ==")
many = [r for r in body if int(v(r, "NumberOfMorphemes.2.0")) > 1]
one = [r for r in body if int(v(r, "NumberOfMorphemes.2.0")) == 1]
m2 = [name for name in head if "M2." in name]
coded = [r for r in body if any(v(r, name) not in ("", "NA") for name in m2)]
print("строк", len(body), "столбцов", len(head), "разных Code", len({v(r, "Code") for r in body}))
print("число морфем больше 1:", len(many), "; одна морфема:", len(one))
print("из", len(many), ": Compound=1", sum(v(r, "Compound.2.0") == "1" for r in many), "; FingerspelledLoanSign=1", sum(v(r, "FingerspelledLoanSign.2.0") == "1" for r in many),
      "; оба", sum(v(r, "Compound.2.0") == "1" and v(r, "FingerspelledLoanSign.2.0") == "1" for r in many), "; ни один", sum(v(r, "Compound.2.0") != "1" and v(r, "FingerspelledLoanSign.2.0") != "1" for r in many))
print("среди жестов с одной морфемой: Compound=1", sum(v(r, "Compound.2.0") == "1" for r in one), "; FingerspelledLoanSign=1", sum(v(r, "FingerspelledLoanSign.2.0") == "1" for r in one))
print("заполнено хотя бы одно поле второй морфемы:", len(coded), "; морфем больше 1, а поля второй все NA:", [(v(r, "EntryID"), v(r, "NumberOfMorphemes.2.0")) for r in many if r not in coded])
print("grandparents, one_more:", [(v(r, "EntryID"), v(r, "NumberOfMorphemes.2.0")) for r in body if v(r, "EntryID") == "grandparents" or v(r, "EntryID").startswith("one_more")])

print("== раздел 3: NA и пустые клетки, жесты с одной морфемой ==")
for name in (FC, SC):
    print(name, "->", show(Counter(v(r, name) for r in one)))
thumb = [r for r in one if v(r, SF) == "t"]
single = [r for r in one if len(v(r, SF)) == 1]
print("FlexionChange = NA:", sum(v(r, FC) == "NA" for r in one), "; из них выбран только большой палец:", sum(v(r, FC) == "NA" for r in thumb))
print("выбран только большой палец:", len(thumb), "; FlexionChange у них ->", show(Counter(v(r, FC) for r in thumb)), "; Flexion ->", show(Counter(v(r, "Flexion.2.0") for r in thumb)))
print("SpreadChange = NA:", sum(v(r, SC) == "NA" for r in one), "; из них один выбранный палец:", sum(v(r, SC) == "NA" for r in single))
print("один выбранный палец:", len(single), "; SpreadChange у них ->", show(Counter(v(r, SC) for r in single)))
rest = [r for r in one if v(r, SC) == "NA" and len(v(r, SF)) > 1]
print("SpreadChange = NA при нескольких выбранных пальцах:", len(rest), "; формы ->", show(Counter(v(r, HS) for r in rest)), "; Spread ->", show(Counter(v(r, "Spread.2.0") for r in rest)))
for name in (SC, FC):
    by = defaultdict(Counter)
    for r in one:
        by[v(r, HS)][v(r, name) == "NA"] += 1
    print(name, ": стоит ли NA, угадывается по форме кисти у", sum(max(c.values()) for c in by.values()), "из", len(one))
print("пустая клетка:", [(v(r, "EntryID"), "FlexionChange" * (v(r, FC) == ""), "SpreadChange" * (v(r, SC) == "")) for r in one if "" in (v(r, FC), v(r, SC))])
print("NonDominantHandshape = NA:", sum(v(r, "NonDominantHandshape.2.0") == "NA" for r in one), "; OneHanded:", sum(v(r, "SignType.2.0") == "OneHanded" for r in one),
      "; оба сразу:", sum(v(r, "NonDominantHandshape.2.0") == "NA" and v(r, "SignType.2.0") == "OneHanded" for r in one))

COMP = [("tau", ["SignType.2.0"]), ("h", [HS]), ("h2", ["NonDominantHandshape.2.0"]), ("l", ["MajorLocation.2.0"]), ("m", ["Movement.2.0"]), ("mu", [FC, SC, UR]), ("rho", ["RepeatedMovement.2.0"])]


def report(rows, comp, na0=False, full=False):
    get = lambda r, name: "0" if na0 and name in (FC, SC) and v(r, name) == "NA" else (v(r, name) or "пусто")
    out = {}
    for k, cols in comp:
        c = Counter("/".join(get(r, name) for name in cols) for r in rows)
        out[k] = (len(c), sum(n <= 4 for n in c.values()))
        if full:
            print(k, ": значений", len(c), "; меньше чем у 5 жестов", out[k][1], "; два самых частых:" if k in ("h", "h2") else "; все:", show(Counter(dict(c.most_common(2))) if k in ("h", "h2") else c))
    groups = Counter(tuple(get(r, name) for _, cols in comp for name in cols) for r in rows)
    sizes = sorted(groups.values(), reverse=True)
    return dict(signs=len(rows), mu=out["mu"], codes=len(groups), single=sizes.count(1), share=round(100 * sizes.count(1) / len(rows), 1), largest=sizes[0])


print("== раздел 5: компоненты, 2 461 жест, значения как в файле ==")
print("итог:", report(one, COMP, full=True))
minor = [(k, ["MinorLocation.2.0"] if k == "l" else cols) for k, cols in COMP]
c = Counter(v(r, "MinorLocation.2.0") for r in one)
print("MinorLocation на месте MajorLocation:", report(one, minor), "; значений места", len(c), "; из них меньше чем у 5 жестов", sum(n <= 4 for n in c.values()))
print("== раздел 5: варианты ==")
drop = {"1_dollar", "uncle", "one_more_1", "one_more_2"}
less = [r for r in one if v(r, "EntryID") not in drop]
assert len(one) - len(less) == 4
for name, rows, na0 in (("как в файле", one, False), ("NA вместе с 0", one, True), ("как в файле, без 4 жестов", less, False), ("NA вместе с 0, без 4 жестов", less, True)):
    print(name, "->", report(rows, COMP, na0))
print("тройки при NA вместе с 0 ->", show(Counter("/".join("0" if name != UR and v(r, name) == "NA" else (v(r, name) or "пусто") for name in (FC, SC, UR)) for r in one)))
