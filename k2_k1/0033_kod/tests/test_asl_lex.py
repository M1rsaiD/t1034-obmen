"""Метки К8 из таблицы ASL-LEX 2.0 (письма 0024 и 0025 консультанта_1): NA в двух полях изменения считается за 0, остальные
значения берутся как записаны; жесты с числом морфем больше 1, с пустой клеткой в поле компонента и два жеста с неполной меткой
в коды не входят; описание меток считается по этим кодам."""
import collections
import csv

import pytest

import asl_lex

needs_table = pytest.mark.skipif(not asl_lex.TABLE.exists(), reason="нет таблицы ASL-LEX 2.0 в ../ext/asl_lex2")
BASE = {"EntryID": "x", "NumberOfMorphemes.2.0": "1", "SignType.2.0": "OneHanded", "Handshape.2.0": "5", "NonDominantHandshape.2.0": "NA", "MajorLocation.2.0": "Head",
        "MinorLocation.2.0": "Chin", "Movement.2.0": "Straight", "FlexionChange.2.0": "0", "SpreadChange.2.0": "NA", "UlnarRotation.2.0": "0", "RepeatedMovement.2.0": "1"}
ROWS = [dict(BASE, Code="A"), dict(BASE, Code="B", **{"MinorLocation.2.0": "Forehead", "SpreadChange.2.0": "0"}),
        dict(BASE, Code="C", **{"FlexionChange.2.0": "NA", "SpreadChange.2.0": "1", "Handshape.2.0": "1"}),
        dict(BASE, Code="D", **{"NumberOfMorphemes.2.0": "2", "Handshape.2.0": "8"}), dict(BASE, Code="E", **{"FlexionChange.2.0": "", "Handshape.2.0": "8"}),
        dict(BASE, Code="F", EntryID="one_more_1", **{"Handshape.2.0": "8"})]


def test_na_counts_as_zero_in_the_two_change_fields_and_nowhere_else():
    c = asl_lex.codes(ROWS)
    assert c["A"] == dict(tau="OneHanded", h="5", h2="NA", l="Head", m="Straight", mu="0/0/0", rho="1")   # NA в SpreadChange стало 0, в h2 осталось
    assert c["A"] == c["B"] and c["C"]["mu"] == "0/1/0"                       # NA и 0 дают один код; NA в FlexionChange тоже 0
    assert asl_lex.codes([dict(BASE, Code="U", **{"UlnarRotation.2.0": "NA"})])["U"]["mu"] == "0/0/NA"   # третье поле тройки берётся как записано
    with pytest.raises(SystemExit):
        asl_lex.codes([ROWS[0], ROWS[0]])                                      # повтор Code


def test_signs_with_several_morphemes_an_empty_cell_or_a_listed_name_are_left_out():
    assert list(asl_lex.codes(ROWS)) == ["A", "B", "C"] and asl_lex.SKIP == ("one_more_1", "one_more_2")
    why = [asl_lex.skipped(r) for r in ROWS]
    assert why[:3] == [None, None, None] and all(why[3:]) and len(set(why[3:])) == 3   # D: две морфемы; E: пустая клетка; F: имя из SKIP
    assert all(asl_lex.skipped(dict(BASE, **{"NumberOfMorphemes.2.0": n})) == why[3] for n in "2346")   # любое число морфем, кроме одной
    assert asl_lex.skipped(dict(BASE, Code="one_more_1")) is None             # имя сверяется с EntryID, а не с Code
    row, minor = dict(BASE, Code="G", **{"MinorLocation.2.0": ""}), dict(asl_lex.FIELDS, l=("MinorLocation.2.0",))
    assert asl_lex.skipped(row) is None and asl_lex.skipped(row, minor)        # пустая клетка мешает только в поле, из которого берётся компонент
    assert list(asl_lex.codes([row])) == ["G"] and asl_lex.codes([row], minor) == {}


def test_description_counts_values_rare_values_and_groups_of_equal_codes():
    d = asl_lex.describe(asl_lex.codes(ROWS), rare=2)
    assert (d["signs"], d["codes"], d["single"], d["largest"], d["sizes"]) == (3, 2, 1, 2, {1: 1, 2: 1})   # A и B: один код; C: свой
    assert d["values"]["h"] == {"5": 2, "1": 1} and d["rare"] == dict(tau=0, h=1, h2=0, l=0, m=0, mu=1, rho=0)
    minor = asl_lex.describe(asl_lex.codes(ROWS, dict(asl_lex.FIELDS, l=("MinorLocation.2.0",))))
    assert (minor["codes"], minor["single"], minor["largest"]) == (3, 3, 1)   # подробное место различает A и B


def test_table_is_read_in_its_encoding_and_described(tmp_path, capsys):
    with open(tmp_path / "t.csv", "w", encoding="latin-1", newline="") as f:
        w = csv.DictWriter(f, ["Code", "Note", *BASE])
        w.writeheader()
        w.writerows(dict(r, Note="caf\xe9") for r in ROWS)
    rows = asl_lex.table(tmp_path / "t.csv")
    assert rows[0]["Note"] == "caf\xe9" and asl_lex.codes(rows) == asl_lex.codes(ROWS)
    d, out = asl_lex.main(tmp_path / "t.csv"), capsys.readouterr().out
    assert d["signs"] == 3 and "жестов в таблице 6, в кодах 3; не входят: число морфем больше 1 — 1; пустая клетка в поле компонента — 1; метка может" in out
    assert "разных кодов 2, жестов с единственным кодом 1 (33.3%), наибольшая группа с одним кодом 2" in out and "жестов в группе: число групп»: 1: 1, 2: 1" in out
    assert "записей у жестов поровну): 66.7%" in out and "на месте MajorLocation.2.0: разных кодов 3," in out


@needs_table
def test_table_gives_the_numbers_for_the_preregistration(capsys):
    rows = asl_lex.table()
    d = asl_lex.main()
    out = capsys.readouterr().out
    assert len(rows) == 2723 and d["signs"] == 2457
    assert sorted(collections.Counter(filter(None, map(asl_lex.skipped, rows))).values()) == [2, 2, 262]
    assert {r["EntryID"] for r in rows if asl_lex.skipped(r) and r["NumberOfMorphemes.2.0"] == "1"} == {"one_more_1", "one_more_2", "1_dollar", "uncle"}
    assert {k: len(v) for k, v in d["values"].items()} == dict(tau=6, h=57, h2=56, l=6, m=8, mu=8, rho=2)
    assert d["rare"] == dict(tau=0, h=12, h2=15, l=1, m=0, mu=1, rho=0)
    assert d["values"]["mu"] == {"0/0/0": 1515, "0/0/1": 401, "1/0/0": 340, "1/1/0": 146, "0/1/0": 28, "1/0/1": 13, "1/1/1": 12, "0/1/1": 2}
    assert d["values"]["h2"]["NA"] == d["values"]["tau"]["OneHanded"]          # формы второй кисти нет ровно у одноручных жестов
    assert (d["codes"], d["single"], d["largest"]) == (1593, 1165, 17)
    assert d["sizes"] == {1: 1165, 2: 232, 3: 101, 4: 36, 5: 29, 6: 13, 7: 3, 8: 6, 9: 3, 10: 1, 11: 2, 13: 1, 17: 1}
    assert sum(d["sizes"].values()) == 1593 and sum(g * n for g, n in d["sizes"].items()) == 2457
    assert "на месте MajorLocation.2.0: разных кодов 1863, жестов с единственным кодом 1531 (62.3%), наибольшая группа с одним кодом 17" in out
    assert "записей у жестов поровну): 64.8%" in out
