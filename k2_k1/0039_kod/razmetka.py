"""Разметка и база кодов (письмо 0001: Д8, Д10, п. 5.4, серии К0 и К1).
Запуск: python razmetka.py pilot [--size 400] | files <коды разметчиков> | check <файлы> --pilot список.csv [--before <файлы
разметчиков>] | rare <файлы> | agree <файлы> | meet <файлы> | kod <согласованный файл> | k1. Команды pilot, files, rare и k1
берут записи корпуса у adapter.py. Файлы разметчиков со ссылками, файл для встречи экспертов, список расхождений и список
групп единиц пишутся в local/ и остаются на лабораторном ПК.
В пакет files идут единицы с открытой записью; рядом пишутся paket_spisok.csv (список для check) и otlozheno.csv."""
import argparse
import csv
import re
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from openpyxl.styles import PatternFill

import komponent_tajriba as kt
import opyt

HERE = Path(__file__).resolve().parent
LETTERS = "ABCDEFGHIJKLMNOPQ"                                              # столбцы листа Belgilash
COMP_COL = dict(tau="E", h="F", h2="G", l="H", o="J", m="K", mu="L", rho="M")   # приложение Б письма 0001
REQUIRED = dict(E="тип жеста", F="форма ведущей кисти", H="место", J="ориентация", K="траектория", L="внутреннее движение",
                M="повтор", N="уверенность", P="код разметчика", Q="дата")
WORD = "so‘z"                                                              # категория «слово» в шаблоне
NONE = "—"                                                                 # пустая форма второй кисти как значение
MARK = PatternFill("solid", fgColor="FFFF00")                              # жёлтая клетка файла для встречи: её заполняют эксперты
SAMPLE_NOTE = "2-satri"                                                    # строка листа Yoriqnoma с просьбой удалить строку-образец
SIDES_RULE = ("Tomonlar qoidasi: «chapga» va «o‘ngga» ijrochining o‘ziga nisbatan olinadi, tomoshabinga nisbatan emas. "
              "Belgilar imo-ishora o‘ng qo‘l bilan bajarilgan holat uchun yoziladi: yetakchi qo‘l – o‘ng qo‘l. "
              "Videoda ijrochi chap qo‘l bilan bajargan bo‘lsa, tomonlarni o‘ng qo‘lga moslab yozing va izohda «chap qo‘l» deb ko‘rsating.")           # правило сторон для экспертов: текст письма 0017 консультанта_1


def write_csv(path, cols, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)


def neighbor_counts(codes):
    """Число соседей каждой единицы по формуле (2.3): единицы, отличающиеся не больше чем одним компонентом."""
    comps = list(next(iter(codes.values())))
    table = {k: {v: i for i, v in enumerate(sorted({c[k] for c in codes.values()}, key=str))} for k in comps}
    M = np.array([[table[k][c[k]] for k in comps] for c in codes.values()])
    return {s: int(((M != M[i]).sum(1) <= 1).sum()) - 1 for i, s in enumerate(codes)}       # без самой единицы


def base_tables(codes, units, out, local=None):
    """Серия К1. codes: {единица: {компонент: значение}} — база; units: {единица: (категория, число записей)} — весь корпус.
    Пишет K1_coverage.csv, K1_values.csv, K1_summary.csv и возвращает сводку; K1_groups.csv с именами единиц — в local."""
    out = Path(out)
    comps = list(next(iter(codes.values())))
    cats = sorted({c for c, _ in units.values()})
    cov = [[cat, sum(c == cat for c, _ in units.values()), sum(units[u][0] == cat for u in codes),
            sum(units[u][1] for u in codes if units[u][0] == cat)] for cat in cats]
    cov.append(["всего", len(units), len(codes), sum(units[u][1] for u in codes)])
    write_csv(out / "K1_coverage.csv", ["категория", "единиц в корпусе", "единиц в базе", "записей покрыто"], cov)
    vals = [[k, v, sum(c[k] == v for c in codes.values()), sum(units[u][1] for u, c in codes.items() if c[k] == v)]
            for k in comps for v in sorted({c[k] for c in codes.values()}, key=str)]
    write_csv(out / "K1_values.csv", ["компонент", "значение", "единиц", "записей"], vals)
    groups = {}
    for u, c in codes.items():
        groups.setdefault(tuple(c[k] for k in comps), []).append(u)
    same = sorted((g for g in groups.items() if len(g[1]) > 1), key=lambda g: -len(g[1]))
    write_csv(Path(local or out) / "K1_groups.csv", ["группа", "размер", "код", "единицы"],
              [[i + 1, len(us), " | ".join(map(str, code)), "; ".join(us)] for i, (code, us) in enumerate(same)])
    nb = np.array(list(neighbor_counts(codes).values()))
    q1, med, q3 = np.percentile(nb, [25, 50, 75])
    summary = dict(units=len(codes), U=kt.uniqueness(codes), neighbors_q1=float(q1), neighbors_median=float(med), neighbors_q3=float(q3),
                   groups=len(same), largest_group=max((len(us) for _, us in same), default=1))
    write_csv(out / "K1_summary.csv", ["показатель", "значение"],
              [["единиц в базе", summary["units"]], ["U, доля единиц с уникальным кодом (2.4)", summary["U"]],
               ["число соседей (2.3): первый квартиль", summary["neighbors_q1"]], ["число соседей: медиана", summary["neighbors_median"]],
               ["число соседей: третий квартиль", summary["neighbors_q3"]], ["групп единиц с одинаковым кодом", summary["groups"]],
               ["размер наибольшей группы", summary["largest_group"]]])
    return summary


# ---------------------------------------------------------------- п. 5.4: пилот и файлы разметчиков
def pilot(recs, size=400, skip=()):
    """Шаг 1. recs — таблица записей адаптера (unit_id, label, category, signer, source, rec_id).
    Все буквы и цифры корпуса, затем слова: сначала классы с двумя и более исполнителями и тремя и более записями,
    внутри — по числу исполнителей, затем по числу записей, по убыванию. Единицы из skip в пилот не идут. -> список единиц."""
    units = {}
    for r in (r for r in recs if r["unit_id"] not in skip):
        u = units.setdefault(r["unit_id"], dict(unit_id=r["unit_id"], label=r["label"], category=r["category"], signers=set(), recs=[]))
        u["recs"].append(r)
        if r["signer"] is not None:
            u["signers"].add(r["signer"])
    fixed = sorted((u for u in units.values() if u["category"] != WORD), key=lambda u: (u["category"], u["unit_id"]))
    words = sorted((u for u in units.values() if u["category"] == WORD),
                   key=lambda u: (not (len(u["signers"]) >= 2 and len(u["recs"]) >= 3), -len(u["signers"]), -len(u["recs"]), u["unit_id"]))
    return fixed + words[:max(0, size - len(fixed))]


def count_bin(n):
    """Группа единицы по числу записей: те же границы, что в [30] и в серии К5."""
    return "1" if n == 1 else "2" if n == 2 else "3–4" if n <= 4 else "5 и больше"


def pilot_report(chosen, recs):
    """Сводка пилота для отчёта: единицы по категориям, покрытые записи, доля корпуса, записи по исполнителям;
    распределение единиц по числу записей и по числу исполнителей (П10 письма 0008)."""
    cats = sorted({u["category"] for u in chosen})
    covered = [r for u in chosen for r in u["recs"]]
    who = sorted({r["signer"] for r in covered if r["signer"] is not None})
    bins = [count_bin(len(u["recs"])) for u in chosen]
    n_who = [len(u["signers"]) for u in chosen]
    return dict(units={c: sum(u["category"] == c for u in chosen) for c in cats}, recordings=len(covered),
                share=len(covered) / len(recs), by_signer={w: sum(r["signer"] == w for r in covered) for w in who},
                no_signer=sum(r["signer"] is None for r in covered),
                by_records={b: bins.count(b) for b in ("1", "2", "3–4", "5 и больше")}, by_signers={n: n_who.count(n) for n in sorted(set(n_who))})


def source_of(unit, link=lambda r: r.get("link")):
    """Где эксперт посмотрит жест: открытая ссылка, если она есть; для записей пилота — только идентификатор записи.
    link(запись) -> ссылка или None. Запись с пометкой doubt (вопрос к владельцу корпуса или неверная метка) берётся,
    только если других нет."""
    recs = [r for r in unit["recs"] if not r.get("doubt")] or unit["recs"]
    return next((x for x in (link(r) for r in recs if r.get("source") != "пилот") if x), recs[0]["rec_id"])


def make_files(units, template, annotators, out_dir, sources=None):
    """Шаг 2. Копия шаблона на разметчика: заполнены столбцы A–D, строка-образец убрана, на листе Yoriqnoma вместо просьбы
    удалить её стоит правило сторон; лист Alifbo не тронут.
    По ссылке в столбце «источник» можно щёлкнуть; время записи в видео остаётся в тексте ячейки."""
    out_dir, sources = Path(out_dir), sources or [source_of(u) for u in units]
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for code in annotators:
        wb = load_workbook(template)
        ws = wb["Belgilash"]
        if len(units) > ws.max_row - 1:
            raise ValueError(f"в шаблоне {ws.max_row - 1} строк с выпадающими списками, единиц {len(units)}")
        for c in range(1, len(LETTERS) + 1):
            ws.cell(2, c).value = None                                     # строка-образец N-0000
        for c in (c for row in wb["Yoriqnoma"].iter_rows() for c in row if SAMPLE_NOTE in str(c.value)):
            c.value = SIDES_RULE                                           # образца в копии нет: просьба удалить строку 2 стёрла бы первую единицу
        for i, (u, src) in enumerate(zip(units, sources), start=2):
            for c, v in enumerate((u["unit_id"], u["label"], u["category"], src), start=1):
                ws.cell(i, c).value = v
            if v.startswith("http"):
                ws.cell(i, 4).hyperlink = v.split()[0]
        paths.append(out_dir / f"Belgilash_{code}_v0.1.xlsx")
        wb.save(paths[-1])
    return paths


# ---------------------------------------------------------------- п. 5.4: приём файлов
def alphabet(xlsx):
    """Допустимые значения по столбцам листа Belgilash: из выпадающих списков, которые ссылаются на лист Alifbo.
    -> {столбец: [(номер значения, значение)]}; номер — «Tartib raqami» листа Alifbo."""
    wb = load_workbook(xlsx)
    ws, al = wb["Belgilash"], wb["Alifbo"]
    out = {}
    for dv in ws.data_validations.dataValidation:
        m = re.fullmatch(r"=?Alifbo!\$C\$(\d+):\$C\$(\d+)", str(dv.formula1 or ""))
        if not m:
            continue
        rows = [r for r in range(int(m[1]), int(m[2]) + 1) if al.cell(r, 3).value not in (None, "")]
        vals = [(int(al.cell(r, 2).value or i + 1), str(al.cell(r, 3).value).strip()) for i, r in enumerate(rows)]
        for ref in str(dv.sqref).split():
            out[re.match(r"[A-Z]+", ref)[0]] = vals
    return out


def read_file(xlsx):
    """Строки листа Belgilash: {столбец: текст}, без пустых строк и без образца N-0000."""
    ws = load_workbook(xlsx, read_only=True)["Belgilash"]
    rows = []
    for n, vals in enumerate(ws.iter_rows(min_row=2, max_col=len(LETTERS), values_only=True), start=2):
        row = {c: "" if v is None else str(v).strip() for c, v in zip(LETTERS, vals)}
        if any(row.values()) and row["A"] != "N-0000":
            rows.append(dict(row, _row=n))
    return rows


def check(xlsx, pilot_units, before=()):
    """Шаг 3. Список ошибок файла разметчика; значения не исправляются. before — файлы разметчиков до встречи экспертов:
    у согласованного файла клетки компонентов, в которых разметчики совпали, должны остаться прежними (письмо 0027)."""
    al, was = alphabet(xlsx), [{r["A"]: r for r in read_file(f)} for f in before]
    allowed = {c: [v for _, v in vals] for c, vals in al.items()}
    kinds = {v: n for n, v in al["E"]}                                     # тип жеста: 1 одноручный, 2–4 двуручные, 5 другое
    errs, first = [], {}
    bad = lambda r, col, msg: errs.append(dict(file=Path(xlsx).name, row=r["_row"], unit=r["A"], column=col, problem=msg))
    for r in read_file(xlsx):
        if not r["A"]:
            bad(r, "A", "нет идентификатора единицы")
        for col, vals in allowed.items():
            if r[col] and r[col] not in vals:
                bad(r, col, f"значения «{r[col]}» нет в списке листа Alifbo")
        for col, name in REQUIRED.items():
            if not r[col]:
                bad(r, col, f"не заполнено: {name}")
        kind = kinds.get(r["E"])
        if kind in (2, 3, 4) and not r["G"]:
            bad(r, "G", "двуручный жест без формы второй кисти")
        if kind == 1 and r["G"]:
            bad(r, "G", "одноручный жест с формой второй кисти")
        if was and all(r["A"] in d for d in was):
            for col in COMP_COL.values():
                old = {d[r["A"]][col] for d in was}
                if len(old) == 1 and r[col] not in old:
                    bad(r, col, f"клетка, в которой разметчики совпали, изменена: было «{min(old) or NONE}», стало «{r[col] or NONE}»")
        if r["A"] in first:
            bad(r, "A", f"повтор идентификатора, первая строка {first[r['A']]}")
        first.setdefault(r["A"], r["_row"])
    extra = [(u, "единицы пилота нет в файле") for u in sorted(set(pilot_units) - set(first))]
    extra += [(u, "единицы нет в списке пилота") for u in sorted(set(first) - set(pilot_units)) if u]
    return errs + [dict(file=Path(xlsx).name, row="", unit=u, column="A", problem=msg) for u, msg in extra]


def no_second_hand(xlsx, before):
    """Письмо 0028 консультанта_1. Единицы согласованного файла с типом жеста «другое», у которых форма второй кисти пуста
    в клетке, где разметчики разошлись (в файле для встречи она жёлтая): приём не отличает решение «второй кисти нет» от
    забытой клетки. Это не ошибка: список идёт в предупреждение, которое подтверждают у экспертов."""
    kinds = {v: n for n, v in alphabet(xlsx)["E"]}                         # тип жеста: 5 — другое
    was = [{r["A"]: r for r in read_file(f)} for f in before]
    return [r["A"] for r in read_file(xlsx)
            if kinds.get(r["E"]) == 5 and not r["G"] and len({d[r["A"]]["G"] for d in was if r["A"] in d}) > 1]


# ---------------------------------------------------------------- п. 5.4, серия К0: согласованность
def kappa(M):
    """M[единицы, разметчики]: каппа Коэна для двух разметчиков, Флейсса для трёх и более; nan, если значение одно."""
    M = np.asarray(M)
    with np.errstate(divide="ignore", invalid="ignore"):
        k = kt.cohen_kappa(M[:, 0], M[:, 1]) if M.shape[1] == 2 else kt.fleiss_kappa(M)
    return float(k) if np.isfinite(k) else float("nan")


def kappa_ci(M, n_boot=2000, level=0.95, seed=0):
    """Каппа и интервал бутстрепом по единицам."""
    M, rng = np.asarray(M), np.random.default_rng(seed)
    ks = np.array([kappa(M[rng.integers(0, len(M), len(M))]) for _ in range(n_boot)])
    lo, hi = np.nanpercentile(ks, [50 * (1 - level), 50 * (1 + level)]) if np.isfinite(ks).any() else (float("nan"),) * 2
    return kappa(M), float(lo), float(hi)


def agree(files, out, threshold=0.67, n_boot=2000, local=None):
    """Шаг 4 и серия К0: каппа по компонентам и категориям, таблицы сопряжённости, список расхождений.
    Считается по единицам, которые есть у всех разметчиков. Пустая форма второй кисти — отдельное значение.
    Для формы второй кисти справочно даётся каппа на единицах, которым хотя бы один разметчик указал двуручный тип
    или форму второй кисти (П9 письма 0008); порог применяется только к общей. Список расхождений с комментариями
    разметчиков пишется в local: он остаётся на лабораторном ПК (письмо 0008)."""
    out = Path(out)
    data = [{r["A"]: r for r in read_file(f)} for f in files]
    cat_no = {v: n for n, v in alphabet(files[0])["C"]}                    # 1 слово, 2 и 3 буквы, 4 цифра
    common = sorted(set.intersection(*[set(d) for d in data]))
    groups = {"все": common, "слова": [], "буквы": [], "цифры": []}
    for u in common:
        name = {1: "слова", 2: "буквы", 3: "буквы", 4: "цифры"}.get(cat_no.get(data[0][u]["C"]))
        if name:
            groups[name].append(u)
    label = lambda d, u, col: d[u][col] or NONE
    kinds = {v: n for n, v in alphabet(files[0])["E"]}                     # тип жеста: 2–4 двуручные
    two = [u for u in common if any(kinds.get(d[u]["E"]) in (2, 3, 4) or d[u]["G"] for d in data)]
    rows, result = [], {}
    for comp, col in COMP_COL.items():
        for name, units in {**groups, **({"двуручные": two} if comp == "h2" else {})}.items():
            if len(units) < 2:
                continue
            k, lo, hi = kappa_ci([[label(d, u, col) for d in data] for u in units], n_boot)
            rows.append([comp, name, len(units), k, lo, hi, threshold, ("да" if k >= threshold else "нет") if name == "все" else ""])
            result[comp, name] = k
        vals = sorted({label(d, u, col) for d in data for u in common})
        table = {a: dict.fromkeys(vals, 0) for a in vals}
        for u in common:
            for i in range(len(data)):
                for j in range(i + 1, len(data)):
                    table[label(data[i], u, col)][label(data[j], u, col)] += 1
        write_csv(out / f"K0_confusion_{comp}.csv", ["разметчик i / разметчик j"] + vals, [[a] + [table[a][b] for b in vals] for a in vals])
    write_csv(out / "K0_kappa.csv", ["компонент", "категория", "число единиц", "каппа", "нижняя граница 95 %", "верхняя граница 95 %", "порог", "принят"], rows)
    codes = [next(iter(d.values()))["P"] if d else "" for d in data]
    dis = [[u, data[0][u]["B"], comp] + [label(d, u, col) for d in data] +
           ["; ".join(c for c, d in zip(codes, data) if d[u]["N"] == "shubhali"), " | ".join(d[u]["O"] for d in data if d[u]["O"])]
           for u in common for comp, col in COMP_COL.items() if len({label(d, u, col) for d in data}) > 1]
    write_csv(Path(local or out) / "K0_disagreements.csv", ["единица", "слово или буква", "компонент"] + [f"разметчик {c}" for c in codes] + ["пометка shubhali", "комментарии"], dis)
    return result


def meet(files, out=None):
    """После agree, до встречи экспертов (письмо 0027 консультанта_1): файл для встречи — копия первого файла разметчика.
    Клетки компонентов, в которых разметчики совпали, стоят как были; расходящиеся очищены и закрашены, значения разметчиков
    записаны в столбец комментария. Уверенность очищена и закрашена в строке с расхождением и там, где разошлись сами
    пометки: её эксперты ставят заново. Уточнение места и комментарии разметчиков сохранены с кодами, код разметчика — коды
    через «+», даты — обе. Единицы сопоставляются по идентификатору, не по номеру строки. Файлы разметчиков не меняются,
    готовый файл для встречи не переписывается. -> (путь, единиц, единиц с расхождением, закрашенных клеток)."""
    rows = [read_file(f) for f in files]
    data = [{r["A"]: r for r in rs} for rs in rows]
    if len(files) < 2 or any(len(d) != len(rs) for d, rs in zip(data, rows)) or len({frozenset(d) for d in data}) != 1:
        raise ValueError("нужны файлы хотя бы двух разметчиков с одними и теми же единицами без повторов: файлы должны пройти check")
    codes = [rs[0]["P"] if rs else "" for rs in rows]
    out = Path(out or Path(files[0]).parent / f"Belgilash_{'+'.join(codes)}_v0.1.xlsx")
    if out.exists():
        raise ValueError(f"файл для встречи уже есть и не переписывается: {out}")
    wb = load_workbook(files[0])
    ws = wb["Belgilash"]
    cell = lambda n, col: ws.cell(n, LETTERS.index(col) + 1)
    units = split = marked = 0
    for n in range(2, ws.max_row + 1):
        u = "" if cell(n, "A").value is None else str(cell(n, "A").value).strip()
        if u not in data[0]:
            continue
        mine = [d[u] for d in data]
        differ = lambda col: len({r[col] for r in mine}) > 1
        both = lambda col: "; ".join(f"{c}: {r[col]}" for c, r in zip(codes, mine) if r[col])
        apart = [col for col in COMP_COL.values() if differ(col)]
        notes = [f"{cell(1, col).value}: " + ", ".join(f"{c} «{r[col] or NONE}»" for c, r in zip(codes, mine)) for col in apart]
        for col in apart + (["N"] if apart or differ("N") else []):
            cell(n, col).value, cell(n, col).fill = None, MARK
            marked += 1
        if differ("I"):
            cell(n, "I").value = both("I")
        if differ("Q"):
            cell(n, "Q").value = " / ".join(dict.fromkeys(r["Q"] for r in mine if r["Q"]))
        cell(n, "O").value = "; ".join(notes + [both("O")] * bool(both("O"))) or None
        cell(n, "P").value = "+".join(codes)
        units, split = units + 1, split + bool(apart)
    out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out)
    return out, units, split, marked


def rare_values(files, recs, folds, out, min_count=5):
    """П10 письма 0008, после check и до встречи экспертов. По каждому файлу и компоненту: сколько значений встречается;
    сколько из них имеют не меньше min_count записей в обучающей части каждого фолда; наименьшее по фолдам число таких
    значений; сколько значений ниже порога хотя бы в одном фолде. Обучающая часть — та же, что в опытах (opyt.select).
    recs — таблица записей адаптера (unit_id, signer); folds — {фолд: {"test": [исполнители], ...}}."""
    rows = []
    for f in files:
        data = {r["A"]: r for r in read_file(f)}
        code = next(iter(data.values()))["P"] if data else ""
        b = dict(unit=[r["unit_id"] for r in recs], signer=[r["signer"] for r in recs], codes=data, folds=folds)
        train = [[data[b["unit"][i]] for i in opyt.select(b, k)[0]] for k in folds]
        for comp, col in COMP_COL.items():
            vals = sorted({r[col] or NONE for r in data.values()})
            ok = np.array([[sum((r[col] or NONE) == v for r in t) for v in vals] for t in train]) >= min_count   # [фолды, значения]
            rows.append([code, comp, len(vals), int(ok.all(0).sum()), int(ok.sum(1).min()), int((~ok.all(0)).sum())])
    write_csv(Path(out) / "K0_rare_values.csv", ["разметчик", "компонент", "значений", "проходят порог в каждом фолде",
                                                  "наименьшее по фолдам число проходящих", "ниже порога хотя бы в одном фолде"], rows)
    return rows


# ---------------------------------------------------------------- п. 5.4, шаг 5: итоговые коды
def kod(xlsx, out, version="1.0"):
    """Согласованный файл -> alifbo_v<версия>.csv и kod_v<версия>.csv. Номер значения — его порядок в листе Alifbo."""
    out, al = Path(out), alphabet(xlsx)
    num = {c: {v: n for n, v in al[col]} for c, col in COMP_COL.items()}
    write_csv(out / f"alifbo_v{version}.csv", ["компонент", "номер значения", "значение"],
              [[c, n, v] for c, col in COMP_COL.items() for n, v in al[col]])
    rows = []
    for r in read_file(xlsx):
        wrong = [c for c, col in COMP_COL.items() if r[col] and r[col] not in num[c]]
        if wrong:
            raise ValueError(f"строка {r['_row']}, единица {r['A']}: значения нет в листе Alifbo: {wrong}; файл должен пройти check")
        rows.append([r["A"]] + [num[c].get(r[col], "") for c, col in COMP_COL.items()])
    write_csv(out / f"kod_v{version}.csv", ["единица"] + list(COMP_COL), rows)
    return rows


def load_kod(folder, version="1.0"):
    """База кодов для опытов: kod_v<версия>.csv и alifbo_v<версия>.csv -> ({единица: {компонент: номер значения с нуля}},
    {компонент: число значений}). У формы второй кисти номер 0 значит «пусто», значений на одно больше, чем в алфавите."""
    folder = Path(folder)
    with open(folder / f"alifbo_v{version}.csv", encoding="utf-8") as f:
        n = {}
        for comp, *_ in list(csv.reader(f))[1:]:
            n[comp] = n.get(comp, 0) + 1
    with open(folder / f"kod_v{version}.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    sizes = {c: n[c] + (c == "h2") for c in rows[0] if c != "единица"}
    codes = {r["единица"]: {c: int(r[c] or 0) - (c != "h2") for c in sizes} for r in rows}
    bad = [(u, c) for u, code in codes.items() for c, v in code.items() if not 0 <= v < sizes[c]]
    if bad:
        raise ValueError(f"в базе кодов значение вне алфавита или пустое: {bad[:5]}")
    return codes, sizes


def value_names(folder, version="1.0"):
    """{(компонент, номер значения в алфавите): значение} из alifbo_v<версия>.csv."""
    with open(Path(folder) / f"alifbo_v{version}.csv", encoding="utf-8") as f:
        return {(c, int(n)): v for c, n, v in list(csv.reader(f))[1:]}


def read_ids(path):
    """Идентификаторы единиц из списка пилота: первый столбец CSV, первая строка — заголовок."""
    with open(path, encoding="utf-8") as f:
        return [r[0] for r in list(csv.reader(f))[1:]]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    tables, local = str(HERE / "reports" / "tables"), str(HERE / "local")
    p = sub.add_parser("pilot", help="список пилота и сводка по корпусу")
    p.add_argument("--size", type=int, default=400)
    p.add_argument("--out", default=str(HERE / "reports"))
    p = sub.add_parser("files", help="файлы для разметчиков; остаются на лабораторном ПК")
    p.add_argument("annotators", nargs="+", help="коды разметчиков")
    p.add_argument("--pilot", default=str(HERE / "reports" / "pilot_spisok.csv"))
    p.add_argument("--template", default=str(HERE / "Belgilash_shablon_v1.xlsx"))
    p.add_argument("--out", default=str(HERE / "local" / "razmetka"))
    p = sub.add_parser("check", help="приём файлов разметчиков и согласованного файла")
    p.add_argument("files", nargs="+")
    p.add_argument("--pilot", required=True, help="CSV со списком единиц пилота, первый столбец — идентификатор")
    p.add_argument("--before", nargs="+", default=[], metavar="ФАЙЛ",
                   help="файлы разметчиков до встречи: в согласованном файле клетки, где они совпали, должны остаться прежними; "
                        "о пустой жёлтой клетке формы второй кисти при типе «другое» печатается предупреждение")
    p = sub.add_parser("rare", help="редкие значения по файлам разметчиков, до встречи экспертов")
    p.add_argument("files", nargs="+")
    p.add_argument("--min-count", type=int, default=5)
    p.add_argument("--out", default=tables)
    p = sub.add_parser("agree", help="согласованность, серия К0")
    p.add_argument("files", nargs="+")
    p.add_argument("--out", default=tables)
    p.add_argument("--local", default=local, help="папка для списка расхождений: он остаётся на лабораторном ПК")
    p = sub.add_parser("meet", help="файл для встречи экспертов из принятых файлов разметчиков; остаётся на лабораторном ПК")
    p.add_argument("files", nargs="+")
    p.add_argument("--out", help="по умолчанию рядом с первым файлом: Belgilash_<коды разметчиков через +>_v0.1.xlsx")
    p = sub.add_parser("kod", help="итоговые коды из согласованного файла")
    p.add_argument("file")
    p.add_argument("--out", default=str(HERE / "baza"))
    p = sub.add_parser("k1", help="показатели базы кодов, серия К1")
    p.add_argument("--baza", default=str(HERE / "baza"))
    p.add_argument("--version", default="1.0")
    p.add_argument("--out", default=tables)
    p.add_argument("--local", default=local, help="папка для списка групп единиц: он остаётся на лабораторном ПК")
    a = ap.parse_args(argv)
    if a.cmd in ("pilot", "files", "rare", "k1"):
        import adapter                                                     # здесь, а не сверху: adapter сам берёт write_csv отсюда
        recs = adapter.list_recordings()
    if a.cmd == "pilot":
        above_ten = {r["unit_id"] for r in recs if r["category"] == adapter.CATEGORIES[3] and r["label"].isdigit() and int(r["label"]) > 10}
        chosen = pilot(recs, a.size, skip=above_ten)                       # письмо 0010: числа больше десяти заменяются словами
        rep = pilot_report(chosen, recs)
        write_csv(Path(a.out) / "pilot_spisok.csv", ["unit_id", "label", "category", "records", "signers"],
                  [[u["unit_id"], u["label"], u["category"], len(u["recs"]), len(u["signers"])] for u in chosen])
        rows = [["единиц", "всего", len(chosen)]] + [["единиц", c, n] for c, n in rep["units"].items()]
        rows += [["записей покрыто", "", rep["recordings"]], ["доля корпуса", "", rep["share"]], ["записей без исполнителя", "", rep["no_signer"]]]
        for name, key in (("записей исполнителя", "by_signer"), ("единиц по числу записей", "by_records"), ("единиц по числу исполнителей", "by_signers")):
            rows += [[name, k, n] for k, n in rep[key].items()]
        write_csv(Path(a.out) / "tables" / "pilot_svodka.csv", ["показатель", "группа", "значение"], rows)
        print(f"пилот: {len(chosen)} единиц, записей {rep['recordings']}, доля корпуса {rep['share']:.3f}")
    elif a.cmd == "files":
        wrong = adapter.wrong_labels()
        recs = [dict(r, doubt=r["suspect"] or r["rec_id"] in wrong) for r in recs]
        by, ids = {u["unit_id"]: u for u in pilot(recs, size=len(recs))}, read_ids(a.pilot)      # by: все единицы корпуса с их записями
        if set(ids) - set(by):
            raise ValueError(f"единиц списка пилота нет в корпусе: {sorted(set(ids) - set(by))[:5]}")
        units = [by[i] for i in ids]
        sources = [source_of(u, lambda r: adapter.link_of(r["rec_id"])) for u in units]
        pack = [(u, s) for u, s in zip(units, sources) if s.startswith("http")]   # письмо 0011 консультанта_1: без открытой записи единица откладывается
        paths = make_files([u for u, _ in pack], a.template, a.annotators, a.out, [s for _, s in pack])
        row = lambda u: [u["unit_id"], u["label"], u["category"]]
        write_csv(Path(a.out) / "paket_spisok.csv", ["unit_id", "label", "category"], [row(u) for u, _ in pack])       # список для check
        write_csv(Path(a.out) / "otlozheno.csv", ["unit_id", "label", "category", "запись"],
                  [row(u) + [s] for u, s in zip(units, sources) if not s.startswith("http")])
        print(f"файлов {len(paths)} в папке {a.out}; единиц в списке пилота {len(units)}: в пакете {len(pack)}, отложено без открытой записи {len(units) - len(pack)}")
    elif a.cmd == "check":
        errs = [e for f in a.files for e in check(f, read_ids(a.pilot), a.before)]
        for e in errs:
            print(e["file"], e["row"], e["unit"], e["column"], e["problem"], sep=" | ")
        for f in a.files:
            ask = no_second_hand(f, a.before)
            if ask:                                                        # письмо 0028 консультанта_1: в счёт ошибок не идёт
                print(f"{Path(f).name} | предупреждение, не ошибка: тип «другое», жёлтая клетка формы второй кисти пуста — "
                      f"единиц {len(ask)}: {', '.join(ask)}; подтвердите у экспертов: второй кисти нет")
        print(f"ошибок: {len(errs)}")
    elif a.cmd == "rare":
        folds = {s: dict(test=[s], inner=[]) for s in sorted(adapter.folds())}   # обучающая часть фолда: записи всех, кроме тестового исполнителя
        for r in rare_values(a.files, recs, folds, a.out, a.min_count):
            print(*r, sep=" | ")
    elif a.cmd == "agree":
        for (comp, name), k in agree(a.files, a.out, local=a.local).items():
            print(comp, name, round(k, 3))
    elif a.cmd == "meet":
        path, units, split, marked = meet(a.files, a.out)
        print(f"файл для встречи: {path}; единиц {units}, с расхождением {split}, жёлтых клеток {marked}")
    elif a.cmd == "kod":
        print(f"единиц в базе: {len(kod(a.file, a.out))}")
    else:
        codes, _ = load_kod(a.baza, a.version)
        name = value_names(a.baza, a.version)
        units = {}
        for r in recs:
            units[r["unit_id"]] = (r["category"], units.get(r["unit_id"], (None, 0))[1] + 1)
        if set(codes) - set(units):
            raise ValueError(f"единиц базы нет в корпусе: {sorted(set(codes) - set(units))[:5]}")
        named = {u: {c: name.get((c, v + (c != "h2")), NONE) for c, v in code.items()} for u, code in codes.items()}   # значения словами листа Alifbo
        for k, v in base_tables(named, units, a.out, local=a.local).items():
            print(k, v)


if __name__ == "__main__":
    main()
