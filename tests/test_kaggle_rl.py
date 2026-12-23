"""the training job is code in a string, so at least make sure it parses and keeps its guards"""
import ast

from floodcheck import kaggle_rl as k


def test_worker_and_template_parse():
    ast.parse(k.WORKER)
    ast.parse(k.TEMPLATE.replace("__FILES__", "{}").replace("__WORKERS__", "['base']"))


def test_warmup_is_five_percent():
    assert k.TRAIN["warmup_steps"] == 8 and k.TRAIN["max_steps"] == 150


def test_no_silent_failures():
    assert "raise SystemExit" in k.WORKER
    assert "sys.exit(" in k.TEMPLATE
