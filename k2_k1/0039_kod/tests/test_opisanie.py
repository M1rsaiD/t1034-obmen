"""Описание воспроизведения (задача М3 письма 0014 консультанта_1) не расходится с кодом и окружением."""
import importlib.metadata
import importlib.util
import re
from pathlib import Path

import numpy as np
import openpyxl
import pytest
import torch

import tochki

ROOT = Path(__file__).resolve().parent.parent


def test_description_names_existing_commands_and_tested_versions():
    text = (ROOT / "VOSPROIZVEDENIE.md").read_text(encoding="utf-8")
    scripts = set(re.findall(r"python (\w+\.py)", text))
    assert scripts >= {"komponent_tajriba.py", "seriya.py", "tablitsy.py", "raspoznat.py", "adapter.py", "razmetka.py"}
    assert all((ROOT / s).exists() for s in scripts) and {p.name for p in (ROOT / "configs" / "proba").glob("*.json")} == {"В1.json", "В2.json"}
    pins = dict(p.split("==") for p in re.search(r"pip install (.+)", text).group(1).split())
    have = dict(numpy=np.__version__, torch=torch.__version__.split("+")[0], openpyxl=openpyxl.__version__, pytest=pytest.__version__)
    assert pins == have                                                        # описание называет версии, на которых идут тесты
    video = dict(p.split("==") for p in re.search(r"pip install (mediapipe.+)", text).group(1).split())
    assert set(video) == {"mediapipe", "opencv-contrib-python"} and tochki.MODEL_SHA256 in text and {"tochki.py", "asl_lex.py", "k8.py"} <= scripts
    assert re.search(r"python k8\.py spisok \S+ +> local/k8_spisok\.txt", text)   # письмо 0027: список для извлечения точек — все три части
    if importlib.util.find_spec("mediapipe"):                                  # вход из видео: те же версии, что записаны в файлах точек корпуса
        assert video == {k: importlib.metadata.version(k) for k in video}
