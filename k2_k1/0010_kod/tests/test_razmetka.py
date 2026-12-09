"""Д8: пилот, файлы разметчиков, приём, согласованность, итоговые коды. Три искусственных файла с известными расхождениями."""
import csv
from pathlib import Path

import pytest
from openpyxl import load_workbook

import razmetka as rz

TEMPLATE = Path(__file__).resolve().parent.parent / "Belgilash_shablon_v1.xlsx"
AL = rz.alphabet(TEMPLATE)
V = {c: [v for _, v in AL[col]] for c, col in rz.COMP_COL.items()}             # значения по компонентам, как в шаблоне
CATS = [v for _, v in AL["C"]]                                                 # слово, латинская буква, кириллическая буква, цифра


def recs_table():
    """Игрушечный корпус: 3 буквы, 2 цифры, 6 слов с разным числом исполнителей и записей."""
    out = []

    def add(unit, label, cat, signers, source="уроки"):
        for s in signers:
            out.append(dict(rec_id=f"r{len(out) + 1:03d}", unit_id=unit, label=label, category=cat, signer=s, source=source,
                            link=f"https://example.org/{unit}" if source != "пилот" else None))

    for i, ch in enumerate("ABD"):
        add(f"L{i}", ch, CATS[1], ["p1"])
    for i in range(2):
        add(f"D{i}", str(i), CATS[3], ["p1", "p2"])
    add("W1", "uy", CATS[0], ["p1", "p2", "p3", "p1"])                         # 3 исполнителя, 4 записи
    add("W2", "non", CATS[0], ["p1", "p2", "p2"])                              # 2 исполнителя, 3 записи
    add("W3", "suv", CATS[0], ["p1", "p2"])                                    # 2 исполнителя, 2 записи: без предпочтения
    add("W4", "kitob", CATS[0], ["p1", "p1", "p1", "p1", "p1"])                # 1 исполнитель, 5 записей: без предпочтения
    add("W5", "ona", CATS[0], [None, "p3", "p3"], source="пилот")              # 1 исполнитель и запись без исполнителя
    add("W6", "ota", CATS[0], ["p1", "p2", "p3"])                              # 3 исполнителя, 3 записи
    return out


def fill(path, rows):
    """rows: {единица: {компонент или столбец: значение}} — заполнить столбцы E–Q файла разметчика."""
    wb = load_workbook(path)
    ws = wb["Belgilash"]
    for r in range(2, ws.max_row + 1):
        for key, val in rows.get(ws.cell(r, 1).value, {}).items():
            ws.cell(r, rz.LETTERS.index(rz.COMP_COL.get(key, key)) + 1).value = val
    wb.save(path)


def base_row(code, o):
    return dict(tau=V["tau"][0], h=V["h"][0], l=V["l"][0], o=o, m=V["m"][0], mu=V["mu"][0], rho=V["rho"][1], N="aniq", P=code, Q="2026-12-09")


@pytest.fixture()
def three(tmp_path):
    """Десять единиц, три разметчика. Ориентация: r1 = AAAAABBBBB, r2 = AAAABBBBBA, r3 = r1 (пример из самопроверки)."""
    units = [dict(unit_id=f"U{i}", label=f"s{i}", category=CATS[0],
                  recs=[dict(rec_id=f"r{i}", source="уроки", link=f"https://example.org/{i}")]) for i in range(10)]
    paths = rz.make_files(units, TEMPLATE, ["B1", "B2", "B3"], tmp_path)
    A, B = V["o"][0], V["o"][1]
    marks = {"B1": [A] * 5 + [B] * 5, "B2": [A] * 4 + [B] * 5 + [A], "B3": [A] * 5 + [B] * 5}
    for p, code in zip(paths, marks):
        fill(p, {f"U{i}": base_row(code, marks[code][i]) for i in range(10)})
    return paths, [u["unit_id"] for u in units]


def test_pilot_order_and_report():
    recs = recs_table()
    chosen = rz.pilot(recs, size=8)
    ids = [u["unit_id"] for u in chosen]
    assert set(ids[:5]) == {"L0", "L1", "L2", "D0", "D1"}                      # все буквы и цифры
    assert ids[5:] == ["W1", "W6", "W2"]                                       # слова: 3 исп. и 4 записи; 3 и 3; 2 и 3
    assert [u["unit_id"] for u in rz.pilot(recs, size=11)][5:] == ["W1", "W6", "W2", "W3", "W4", "W5"]   # затем без предпочтения
    assert [u["unit_id"] for u in rz.pilot(recs, size=8, skip={"D0", "W6"})][3:] == ["D1", "W1", "W2", "W3", "W4"]   # единицы вне пилота заменяются словами
    rep = rz.pilot_report(chosen, recs)
    assert rep["units"] == {CATS[0]: 3, CATS[1]: 3, CATS[3]: 2} and rep["recordings"] == 17 and abs(rep["share"] - 17 / 27) < 1e-12
    assert rep["by_signer"] == {"p1": 9, "p2": 6, "p3": 2} and rep["no_signer"] == 0
    assert rep["by_records"] == {"1": 3, "2": 2, "3–4": 3, "5 и больше": 0} and rep["by_signers"] == {1: 3, 2: 3, 3: 2}   # П10 письма 0008
    big = rz.pilot_report(rz.pilot(recs, size=11), recs)
    assert big["by_records"] == {"1": 3, "2": 3, "3–4": 4, "5 и больше": 1} and big["by_signers"] == {1: 5, 2: 4, 3: 2}
    w5 = next(u for u in rz.pilot(recs, size=11) if u["unit_id"] == "W5")
    assert rz.source_of(w5) == w5["recs"][0]["rec_id"] and rz.source_of(chosen[5]).startswith("https://")   # у пилота только идентификатор
    assert rz.pilot_report(rz.pilot(recs, size=11), recs)["no_signer"] == 1


def test_files_keep_template(three):
    paths, units = three
    assert [p.name for p in paths] == ["Belgilash_B1_v0.1.xlsx", "Belgilash_B2_v0.1.xlsx", "Belgilash_B3_v0.1.xlsx"]
    wb, tpl = load_workbook(paths[0]), load_workbook(TEMPLATE)
    assert len(wb["Belgilash"].data_validations.dataValidation) == len(tpl["Belgilash"].data_validations.dataValidation) == 10
    assert [[c.value for c in r] for r in wb["Alifbo"].iter_rows()] == [[c.value for c in r] for r in tpl["Alifbo"].iter_rows()]
    rows = rz.read_file(paths[0])
    assert [r["A"] for r in rows] == units and rows[0]["D"] == "https://example.org/0" and "N-0000" not in [r["A"] for r in rows]
    assert rz.alphabet(paths[0]) == AL
    fresh = rz.read_file(rz.make_files([dict(unit_id="Z1", label="z", category=CATS[0], recs=[dict(rec_id="r1", source="пилот")])],
                                        TEMPLATE, ["B7"], paths[0].parent / "fresh")[0])
    assert len(fresh) == 1 and fresh[0]["D"] == "r1" and not any(fresh[0][c] for c in "EFGHIJKLMNOPQ")   # от образца ничего не осталось
    big = [dict(unit_id=f"X{i}", label="x", category=CATS[0], recs=[dict(rec_id="r", source="пилот")]) for i in range(501)]
    with pytest.raises(ValueError):                                            # в шаблоне 500 строк со списками
        rz.make_files(big, TEMPLATE, ["B9"], paths[0].parent / "big")


def test_check_accepts_clean_and_finds_errors(three):
    paths, units = three
    assert rz.check(paths[0], units) == []
    two_handed = V["tau"][1]
    fill(paths[1], {"U0": dict(o="xato qiymat"),                               # значения нет в списке
                    "U1": dict(l=None),                                        # обязательный столбец пуст
                    "U2": dict(h2=V["h"][1]),                                  # одноручный с формой второй кисти
                    "U3": dict(tau=two_handed),                                # двуручный без формы второй кисти
                    "U4": dict(tau=two_handed, h2=V["h"][2])})                 # верно: двуручный с формой
    wb = load_workbook(paths[1])
    wb["Belgilash"].cell(11, 1).value = "U8"                                   # повтор U8 вместо U9
    wb.save(paths[1])
    errs = rz.check(paths[1], units)
    got = {(e["unit"], e["column"], e["problem"]) for e in errs}
    assert ("U0", "J", "значения «xato qiymat» нет в списке листа Alifbo") in got and ("U1", "H", "не заполнено: место") in got
    assert ("U2", "G", "одноручный жест с формой второй кисти") in got and ("U3", "G", "двуручный жест без формы второй кисти") in got
    assert any(e["unit"] == "U8" and e["problem"].startswith("повтор") and e["row"] == 11 for e in errs)
    assert ("U9", "A", "единицы пилота нет в файле") in got
    assert not any(e["unit"] == "U4" for e in errs) and len(errs) == 6
    assert any(e["problem"] == "единицы нет в списке пилота" and e["unit"] == "U9" for e in rz.check(paths[0], units[:-1]))


def test_kappa_matches_hand_calculation(three, tmp_path):
    paths, _ = three
    two = rz.agree(paths[:2], tmp_path / "t2", n_boot=200)
    assert abs(two["o", "все"] - 0.6) < 1e-9                                   # согласие 0,8, ожидаемое 0,5
    all3 = rz.agree(paths, tmp_path / "t3", n_boot=200)
    assert abs(all3["o", "все"] - 11 / 15) < 1e-9                              # каппа Флейсса: (13/15 − 1/2) / (1/2)
    with open(tmp_path / "t3" / "K0_kappa.csv", encoding="utf-8") as f:
        table = {(r[0], r[1]): r for r in list(csv.reader(f))[1:]}
    o = table["o", "все"]
    assert o[2] == "10" and float(o[4]) <= 11 / 15 <= float(o[5]) and o[7] == "да" and table["o", "слова"][7] == ""
    assert table["h", "все"][3] == "nan" and table["h", "все"][7] == "нет"       # одно значение у всех: каппа не определена
    with open(tmp_path / "t3" / "K0_confusion_o.csv", encoding="utf-8") as f:
        conf = list(csv.reader(f))
    assert sum(int(x) for r in conf[1:] for x in r[1:]) == 30                  # 10 единиц, 3 пары разметчиков
    with open(tmp_path / "t3" / "K0_disagreements.csv", encoding="utf-8") as f:
        dis = list(csv.reader(f))[1:]
    assert [(r[0], r[2]) for r in dis] == [("U4", "o"), ("U9", "o")]


def test_disagreement_notes_and_second_hand(three, tmp_path):
    paths, _ = three
    note = "kaft yaxshi ko'rinmaydi"
    fill(paths[1], {"U4": dict(N="shubhali", O=note), "U6": dict(tau=V["tau"][1], h2=V["h"][3])})
    res = rz.agree(paths, tmp_path / "t", n_boot=50)
    with open(tmp_path / "t" / "K0_disagreements.csv", encoding="utf-8") as f:
        dis = {(r[0], r[2]): r for r in list(csv.reader(f))[1:]}
    assert dis["U4", "o"][-2] == "B2" and dis["U4", "o"][-1] == note
    assert dis["U6", "h2"][3:6] == [rz.NONE, V["h"][3], rz.NONE] and ("U6", "tau") in dis   # пустая вторая кисть — отдельное значение
    assert res["h2", "все"] < 0.67


def test_second_hand_kappa_on_two_handed_units(three, tmp_path):
    """П9 письма 0008: рядом с общей каппой формы второй кисти — каппа на единицах, которым хотя бы один разметчик
    указал двуручный тип или форму второй кисти. Ручной расчёт для двух разметчиков."""
    paths, _ = three
    two, other, (X, Y) = V["tau"][1], V["tau"][4], V["h2"][:2]
    fill(paths[0], {**{u: dict(tau=two, h2=X) for u in ("U6", "U7", "U8")}, "U9": dict(tau=two, h2=Y),
                    "U3": dict(tau=other)})                                    # тип «другое» без формы: единица не входит
    fill(paths[1], {"U4": dict(tau=two),                                       # двуручный тип без формы: единица входит по типу
                    "U5": dict(tau=other, h2=X),                               # тип «другое» с формой: единица входит по форме
                    "U6": dict(tau=two, h2=X), "U7": dict(tau=two, h2=X), "U8": dict(tau=two, h2=Y)})
    res = rz.agree(paths[:2], tmp_path / "t", n_boot=50)
    assert abs(res["h2", "все"] - 4 / 9) < 1e-9                                # согласие 0,7, ожидаемое 0,46: пустые значения совпадают
    assert abs(res["h2", "двуручные"] - 2 / 11) < 1e-9                         # U4–U9: согласие 1/2, ожидаемое 7/18
    with open(tmp_path / "t" / "K0_kappa.csv", encoding="utf-8") as f:
        table = {(r[0], r[1]): r for r in list(csv.reader(f))[1:]}
    assert table["h2", "двуручные"][2] == "6" and table["h2", "двуручные"][7] == "" and table["h2", "все"][7] == "нет"   # порог — только к общей
    assert [k for k in table if k[1] == "двуручные"] == [("h2", "двуручные")]


def test_rare_values_before_meeting(three, tmp_path):
    """П10 письма 0008: сколько значений компонента имеют не меньше пяти записей в обучающей части каждого фолда."""
    paths, _ = three
    A, B, C = V["o"][:3]
    fill(paths[0], {f"U{i}": dict(o=v) for i, v in enumerate([A] * 4 + [B] * 3 + [C] * 3)})
    recs = []

    def add(unit, **by_signer):
        recs.extend(dict(unit_id=unit, signer=s) for s, n in by_signer.items() for _ in range(n))

    for u in ("U0", "U1", "U2", "U3"):
        add(u, p1=1, p2=1, p3=1)                                               # A: по 4 записи у каждого исполнителя
    add("U4", p1=5), add("U5", p2=3), add("U6", p3=1)                          # B: 5, 3, 1 — без p1 остаётся 4
    add("U7", p1=3), add("U8", p2=5), add("U9", p3=1)                          # C: 3, 5, 1 — без p2 остаётся 4
    folds = {i: dict(test=[s], inner=[]) for i, s in enumerate(("p1", "p2", "p3"))}
    rows = {(r[0], r[1]): r[2:] for r in rz.rare_values(paths[:1], recs, folds, tmp_path / "t")}
    assert rows["B1", "o"] == [3, 1, 2, 2]                                     # значений 3; в каждом фолде проходит A; в худшем фолде два; ниже порога B и C
    assert rows["B1", "h2"] == [1, 1, 1, 0] and len(rows) == 8                 # пустая вторая кисть — одно значение
    recs.append(dict(unit_id="U9", signer=None))                               # запись без исполнителя остаётся в обучении каждого фолда
    assert rz.rare_values(paths[:1], recs, folds, tmp_path / "t")[4][2:] == [3, 2, 2, 1]
    assert rz.rare_values(paths[:1], recs[:-1], folds, tmp_path / "t", min_count=4)[4][2:] == [3, 3, 3, 0]
    with open(tmp_path / "t" / "K0_rare_values.csv", encoding="utf-8") as f:
        assert len(list(csv.reader(f))) == 9


def test_final_codes(three, tmp_path):
    paths, units = three
    fill(paths[0], {"U3": dict(tau=V["tau"][3], h2=V["h"][4], o=V["o"][5])})
    rows = rz.kod(paths[0], tmp_path / "baza")
    assert rows[0] == ["U0", 1, 1, "", 1, 1, 1, 1, 2] and rows[3] == ["U3", 4, 1, 5, 1, 6, 1, 1, 2] and len(rows) == 10
    with open(tmp_path / "baza" / "alifbo_v1.0.csv", encoding="utf-8") as f:
        al = list(csv.reader(f))[1:]
    assert [r for r in al if r[0] == "o"][5] == ["o", "6", V["o"][5]]
    assert len([r for r in al if r[0] == "h"]) == len([r for r in al if r[0] == "h2"]) == 8
    with open(tmp_path / "baza" / "kod_v1.0.csv", encoding="utf-8") as f:
        assert next(csv.reader(f)) == ["единица", "tau", "h", "h2", "l", "o", "m", "mu", "rho"]
    fill(paths[0], {"U5": dict(o="xato")})
    with pytest.raises(ValueError):
        rz.kod(paths[0], tmp_path / "baza2")


def test_pilot_command(tmp_path, monkeypatch):
    """Этап 1: команда pilot берёт таблицу записей у адаптера и пишет список пилота и сводку. Корпус искусственный."""
    import adapter
    from test_adapter import mini_corpus
    local, _ = mini_corpus(tmp_path / "corpus")
    monkeypatch.setattr(adapter, "LOCAL", local)
    adapter.reset()
    assert rz.WORD == adapter.CATEGORIES[0]
    rz.main(["pilot", "--size", "4", "--out", str(tmp_path / "rep")])
    with open(tmp_path / "rep" / "pilot_spisok.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [r["unit_id"] for r in rows] == ["harf:" + chr(0x448), "harf:b", "raqam:5", "olma"]       # буквы и цифры, затем слова
    assert rows[3]["label"] == "olma" and rows[3]["records"] == "2" and rows[3]["signers"] == "1" and rows[2]["signers"] == "0"
    with open(tmp_path / "rep" / "tables" / "pilot_svodka.csv", encoding="utf-8") as f:
        s = {(r[0], r[1]): r[2] for r in list(csv.reader(f))[1:]}
    assert s["единиц", "всего"] == "4" and s["единиц", "so‘z"] == "1" and s["записей покрыто", ""] == "5" and float(s["доля корпуса", ""]) == 1.0
    assert s["записей без исполнителя", ""] == "2" and s["записей исполнителя", "S01"] == "2"
    assert s["единиц по числу записей", "1"] == "3" and s["единиц по числу записей", "2"] == "1" and s["единиц по числу исполнителей", "0"] == "1"
    rz.main(["pilot", "--size", "3", "--out", str(tmp_path / "rep3")])
    with open(tmp_path / "rep3" / "pilot_spisok.csv", encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 3
    adapter.reset()


def test_load_kod_reads_what_kod_writes(three, tmp_path):
    """База кодов для опытов: файлы kod и alifbo читаются обратно; номера значений начинаются с нуля, пустая вторая кисть — 0."""
    paths, _ = three
    fill(paths[0], {"U3": dict(tau=V["tau"][3], h2=V["h"][4], o=V["o"][5])})
    rz.kod(paths[0], tmp_path / "baza")
    codes, sizes = rz.load_kod(tmp_path / "baza")
    assert sizes == dict(tau=5, h=8, h2=9, l=5, o=6, m=7, mu=3, rho=2) and len(codes) == 10
    assert codes["U0"] == dict(tau=0, h=0, h2=0, l=0, o=0, m=0, mu=0, rho=1) and codes["U3"] == dict(tau=3, h=0, h2=5, l=0, o=5, m=0, mu=0, rho=1)


def test_pilot_leaves_out_numbers_above_ten(tmp_path, monkeypatch):
    """Письмо 0010: числа больше десяти в пилот не идут, их места занимают слова; буквы и цифры остаются."""
    import adapter
    rec = lambda unit, label, cat, signer: dict(rec_id=unit + signer, unit_id=unit, label=label, category=cat, signer=signer, source="уроки")
    recs = [rec("raqam:5", "5", CATS[3], "a"), rec("raqam:10", "10", CATS[3], "a"), rec("raqam:25", "25", CATS[3], "a"), rec("raqam:300", "300", CATS[3], "a"),
            rec("harf:b", "B", CATS[1], "a")] + [rec(w, w, CATS[0], s) for w in ("olma", "non", "suv") for s in ("a", "b", "c")]
    monkeypatch.setattr(adapter, "list_recordings", lambda: recs)
    rz.main(["pilot", "--size", "5", "--out", str(tmp_path)])
    with open(tmp_path / "pilot_spisok.csv", encoding="utf-8") as f:
        ids = [r["unit_id"] for r in csv.DictReader(f)]
    assert ids == ["harf:b", "raqam:10", "raqam:5", "non", "olma"]            # 25 и 300 нет; вместо них слова
