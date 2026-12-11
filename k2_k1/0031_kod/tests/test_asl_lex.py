"""Метки К8 из таблицы ASL-LEX 2.0 (письмо 0024 консультанта_1, раздел 4): поля берутся как записаны, NA и пустая клетка —
отдельные значения, жесты с числом морфем больше 1 в коды не входят; описание меток считается по этим кодам."""
import csv

import pytest

import asl_lex

needs_table = pytest.mark.skipif(not asl_lex.TABLE.exists(), reason="нет таблицы ASL-LEX 2.0 в ../ext/asl_lex2")
BASE = {"NumberOfMorphemes.2.0": "1", "SignType.2.0": "OneHanded", "Handshape.2.0": "5", "NonDominantHandshape.2.0": "NA", "MajorLocation.2.0": "Head",
        "MinorLocation.2.0": "Chin", "Movement.2.0": "Straight", "FlexionChange.2.0": "0", "SpreadChange.2.0": "NA", "UlnarRotation.2.0": "0", "RepeatedMovement.2.0": "1"}
ROWS = [dict(BASE, Code="A"), dict(BASE, Code="B", **{"MinorLocation.2.0": "Forehead"}), dict(BASE, Code="C", **{"FlexionChange.2.0": "", "Handshape.2.0": "1"}),
        dict(BASE, Code="D", **{"NumberOfMorphemes.2.0": "2", "Handshape.2.0": "8"})]


def test_codes_take_fields_as_written_and_skip_signs_with_several_morphemes():
    c = asl_lex.codes(ROWS)
    assert list(c) == ["A", "B", "C"]                                          # D: две морфемы, в коды не входит
    assert c["A"] == dict(tau="OneHanded", h="5", h2="NA", l="Head", m="Straight", mu="0/NA/0", rho="1")
    assert c["C"]["mu"] == "пусто/NA/0"                                        # пустая клетка не равна ни NA, ни 0
    with pytest.raises(SystemExit):
        asl_lex.codes([ROWS[0], ROWS[0]])                                      # повтор Code


def test_description_counts_values_rare_values_and_groups_of_equal_codes():
    d = asl_lex.describe(asl_lex.codes(ROWS), rare=2)
    assert (d["signs"], d["codes"], d["single"], d["largest"]) == (3, 2, 1, 2)   # A и B: один код; C: свой
    assert d["values"]["h"] == {"5": 2, "1": 1} and d["rare"] == dict(tau=0, h=1, h2=0, l=0, m=0, mu=1, rho=0)
    minor = asl_lex.describe(asl_lex.codes(ROWS, dict(asl_lex.FIELDS, l=("MinorLocation.2.0",))))
    assert (minor["codes"], minor["single"], minor["largest"]) == (3, 3, 1)   # подробное место различает A и B


def test_table_is_read_in_its_encoding(tmp_path):
    with open(tmp_path / "t.csv", "w", encoding="latin-1", newline="") as f:
        w = csv.DictWriter(f, ["Code", "EntryID", *BASE])
        w.writeheader()
        w.writerows(dict(r, EntryID="caf\xe9") for r in ROWS)
    rows = asl_lex.table(tmp_path / "t.csv")
    assert rows[0]["EntryID"] == "caf\xe9" and asl_lex.codes(rows) == asl_lex.codes(ROWS)


@needs_table
def test_table_gives_the_numbers_of_the_readiness_report(capsys):
    rows = asl_lex.table()
    d = asl_lex.main()
    assert len(rows) == 2723 and d["signs"] == 2461                           # 262 жеста с числом морфем больше 1
    assert {k: len(v) for k, v in d["values"].items()} == dict(tau=6, h=57, h2=56, l=6, m=8, mu=17, rho=2)
    assert d["rare"] == dict(tau=0, h=12, h2=15, l=1, m=0, mu=4, rho=0)
    assert d["values"]["mu"].most_common(4) == [("0/0/0", 864), ("0/NA/0", 552), ("0/0/1", 224), ("1/0/0", 206)]
    assert d["values"]["h2"]["NA"] == d["values"]["tau"]["OneHanded"] == 901   # формы второй кисти нет ровно у одноручных жестов
    assert (d["codes"], d["single"], d["largest"]) == (1609, 1183, 17)
    assert "на месте MajorLocation.2.0: разных кодов 1876, жестов с единственным кодом 1547 (62.9%), наибольшая группа с одним кодом 17" in capsys.readouterr().out
