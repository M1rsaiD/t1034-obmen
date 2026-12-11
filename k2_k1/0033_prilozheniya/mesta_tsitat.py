"""Где в описании разметки ASL-LEX 2.0 и в статье авторов стоят приведённые в письмах цитаты: заголовок раздела и номер абзаца.
Запуск: python -I mesta_tsitat.py Supplementary_Materials_Phonological_Coding.docx PMC7977685.xml"""
import hashlib
import re
import sys
import zipfile
import xml.etree.ElementTree as ET

docx, paper = sys.argv[1:3]
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
print("== описание разметки ==")
print("sha256", hashlib.sha256(open(docx, "rb").read()).hexdigest())
root = ET.fromstring(zipfile.ZipFile(docx).read("word/document.xml"))
paras = []
for p in root.iter(W + "p"):
    style = p.find(f"{W}pPr/{W}pStyle")
    text = "".join(t.text or "" for t in p.iter(W + "t")).strip()
    runs = [r for r in p.iter(W + "r") if "".join(t.text or "" for t in r.iter(W + "t")).strip()]
    bold = bool(runs) and all(r.find(f"{W}rPr/{W}b") is not None for r in runs)
    if text:
        paras.append((text, style.get(W + "val") if style is not None else "", bold))
print("непустых абзацев", len(paras))
head = ""
for i, (text, style, bold) in enumerate(paras, 1):
    if style.lower().startswith("heading") or (bold and len(text) < 80):
        head = text
    if re.search(r"ONE[_ ]MORE|GRANDPARENTS", text):
        print(f"абзац {i} из {len(paras)}; ближайший заголовок выше: [{head}]; стиль [{style}]")
        print("   ", text)
print("== статья ==")
print("sha256", hashlib.sha256(open(paper, "rb").read()).hexdigest())
tree = ET.parse(paper)
strip = lambda tag: tag.split("}")[-1]
quotes = ["to provide a value for every feature for every sign", "Flexion was coded as NA if the selected finger was the thumb", "Flexion change is coded as NA if Flexion is NA",
          "Spread change was coded as NA if abduction was NA", "225 signs with multiple sequential morphemes", "uniquely identifies", "of a fingerspelled sign was coded for hand configuration features",
          "The other features were only coded once"]
norm = lambda s: re.sub(r"\s+", " ", s.replace(chr(0x201c), '"').replace(chr(0x201d), '"'))


def walk(node, titles):
    if strip(node.tag) == "sec":
        t = node.find("./{*}title")
        titles = titles + [norm("".join(t.itertext())) if t is not None else "?"]
        for n, p in enumerate([c for c in node if strip(c.tag) == "p"], 1):
            text = norm("".join(p.itertext()))
            for q in quotes:
                if q in text:
                    k = text.index(q)
                    print(f"[{q}] -> раздел {' > '.join(titles)}; абзац {n} раздела")
                    print("    ...", text[max(0, k - 60):k + len(q) + 160], "...")
    for c in node:
        walk(c, titles)


walk(tree.getroot(), [])
body = tree.getroot().find(".//{*}body")
print("знаков в тексте статьи (body):", len(norm("".join(body.itertext()))))
