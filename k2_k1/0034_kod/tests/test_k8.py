"""Серия К8: чтение файлов разбиения открытого набора, список видео для извлечения, метки в виде для опытов и числа отчёта
о готовности (k8.py; письма 0016, 0024 и 0026 консультанта_1). Набор здесь искусственный: настоящего архива на ПК ещё нет."""
import csv

import pytest

import asl_lex
import k8

BASE = {"EntryID": "x", "NumberOfMorphemes.2.0": "1", "SignType.2.0": "OneHanded", "Handshape.2.0": "5", "NonDominantHandshape.2.0": "NA", "MajorLocation.2.0": "Head",
        "MinorLocation.2.0": "Chin", "Movement.2.0": "Straight", "FlexionChange.2.0": "0", "SpreadChange.2.0": "NA", "UlnarRotation.2.0": "0", "RepeatedMovement.2.0": "1"}
TABLE = [dict(BASE, Code="A_01"), dict(BASE, Code="B_01", **{"Handshape.2.0": "1", "UlnarRotation.2.0": "1"}), dict(BASE, Code="C_01", **{"Handshape.2.0": "1"}),
         dict(BASE, Code="D_01", **{"NumberOfMorphemes.2.0": "2"}), dict(BASE, Code="E_01", **{"SignType.2.0": "SymmetricalOrAlternating", "NonDominantHandshape.2.0": "5"})]
SPLITS = dict(train=[("P1", "a1.mp4", "APPLE", "A_01"), ("P1", "b1.mp4", "BOOK", "B_01"), ("P2", " a2.mp4 ", "APPLE", "A_01"), ("P2", "d1.mp4", "DOOR", "D_01"),
                     ("P2", "x1.mp4", "XYLO", ""), ("P1", "y1.mp4", "YARN", "Y_99"), ("P1", "z1.mp4", "ZEBRA", "")],
              val=[("P3", "a3.mp4", "APPLE", "A_01"), ("P3", "c3.mp4", "CAT", "C_01")],
              test=[("P4", "a4.mp4", "APPLE", "A_01"), ("P5", "e5.mp4", "EGG", "E_01"), ("P5", "b5.mp4", "BOOK", "B_01")])


def write_set(root, splits=SPLITS, columns=k8.COLUMNS, table=TABLE):
    (root / "splits").mkdir(parents=True, exist_ok=True)
    for part, rows in splits.items():
        with open(root / "splits" / f"{part}.csv", "w", encoding="utf-8", newline="") as f:
            csv.writer(f).writerows([columns, *rows])
    with open(root / "signdata.csv", "w", encoding="latin-1", newline="") as f:
        w = csv.DictWriter(f, ["Code", *BASE])
        w.writeheader()
        w.writerows(table)
    return root


def test_split_files_give_records_in_the_order_of_parts_and_rows(tmp_path, capsys):
    root = write_set(tmp_path)
    recs = k8.records(root)
    assert [r["video"] for r in recs] == ["a1.mp4", "b1.mp4", "a2.mp4", "d1.mp4", "x1.mp4", "y1.mp4", "z1.mp4", "a3.mp4", "c3.mp4", "a4.mp4", "e5.mp4", "b5.mp4"]
    assert recs[2] == dict(part="train", signer="P2", video="a2.mp4", gloss="APPLE", code="A_01") and recs[-1]["part"] == "test"
    assert [r["video"] for r in k8.records(root, ["val"])] == ["a3.mp4", "c3.mp4"]
    k8.main(["spisok", str(root), "val", "train"])                             # порядок частей — как назван
    assert capsys.readouterr().out.split() == ["a3.mp4", "c3.mp4", "a1.mp4", "b1.mp4", "a2.mp4", "d1.mp4", "x1.mp4", "y1.mp4", "z1.mp4"]
    k8.main(["spisok", str(root)])
    assert capsys.readouterr().out.split()[-3:] == ["a4.mp4", "e5.mp4", "b5.mp4"]   # без частей: обучающая, проверочная, тестовая


def test_split_file_with_other_columns_is_refused(tmp_path):
    root = write_set(tmp_path, columns=("user", "file", "gloss", "code"))
    with pytest.raises(SystemExit, match="ASL-LEX Code"):
        k8.records(root)
    (root / "splits" / "train.csv").write_text(chr(0xFEFF) + ",".join(k8.COLUMNS) + "\nP1,a1.mp4,APPLE,A_01\n", encoding="utf-8")
    assert k8.records(root, ["train"])[0]["signer"] == "P1"                    # метка порядка байтов в начале файла не мешает


def test_labels_for_training_are_numbers_in_the_alphabet_of_values():
    codes, sizes, values = k8.kod(TABLE)
    assert list(codes) == ["A_01", "B_01", "C_01", "E_01"] and list(sizes) == list(asl_lex.FIELDS)   # D_01: две морфемы, кода нет
    assert sizes == dict(tau=2, h=2, h2=2, l=1, m=1, mu=2, rho=1) and values["h"] == ["1", "5"] and values["mu"] == ["0/0/0", "0/0/1"]
    assert codes["A_01"] == dict(tau=0, h=1, h2=1, l=0, m=0, mu=0, rho=0) and codes["B_01"]["mu"] == 1 and codes["E_01"] == dict(tau=1, h=1, h2=0, l=0, m=0, mu=0, rho=0)
    assert all(0 <= v < sizes[k] for c in codes.values() for k, v in c.items())
    assert {s: tuple(values[k][i] for k, i in c.items()) for s, c in codes.items()} == {s: tuple(c.values()) for s, c in asl_lex.codes(TABLE).items()}


def test_readiness_numbers_use_split_files_and_only_training_labels(tmp_path, capsys):
    root = write_set(tmp_path)
    d = k8.chisla(root, root / "signdata.csv")
    assert d["parts"] == dict(train=dict(videos=7, signs=6, codes=4, signers=2), val=dict(videos=2, signs=2, codes=2, signers=1), test=dict(videos=3, signs=3, codes=3, signers=2))
    assert d["train"]["signs"] == {"с кодом": 2, "число морфем больше 1": 1, "нет строки ASL-LEX": 3}   # XYLO и ZEBRA без Code, у YARN Code не из таблицы
    assert d["train"]["videos"] == {"с кодом": 3, "число морфем больше 1": 1, "нет строки ASL-LEX": 3}
    L = d["train"]["labels"]
    assert (L["signs"], L["codes"], L["single"], L["largest"]) == (2, 2, 2, 1) and L["values"]["h"] == {"5": 1, "1": 1}   # только APPLE и BOOK
    other = write_set(tmp_path / "drugoy", dict(SPLITS, test=[("P9", "z.mp4", "CAT", "C_01")] * 4, val=[("P8", "q.mp4", "EGG", "E_01")]))
    assert k8.chisla(other, other / "signdata.csv")["train"] == d["train"]     # метки считаются по обучающей части: другие части на них не влияют
    k8.main(["chisla", str(root), str(root / "signdata.csv")])
    out = capsys.readouterr().out
    assert "train: видео 7, жестов 6 (разных Code 4), исполнителей 2" in out and "test: видео 3, жестов 3 (разных Code 3), исполнителей 2" in out
    assert "обучающая часть, жесты: нет строки ASL-LEX — 3; с кодом — 2; число морфем больше 1 — 1" in out
    assert "жестов с кодом 2, разных кодов 2, жестов с единственным кодом 2 (100.0%), наибольшая группа 1" in out
    with pytest.raises(SystemExit):
        k8.main(["neizvestno"])


@pytest.mark.skipif(not asl_lex.TABLE.exists(), reason="нет таблицы ASL-LEX 2.0 в ../ext/asl_lex2")
def test_labels_from_the_table_have_seven_heads():
    codes, sizes, values = k8.kod()
    assert len(codes) == 2457 and sizes == dict(tau=6, h=57, h2=56, l=6, m=8, mu=8, rho=2)
    assert values["mu"] == ["0/0/0", "0/0/1", "0/1/0", "0/1/1", "1/0/0", "1/0/1", "1/1/0", "1/1/1"] and "NA" in values["h2"]
