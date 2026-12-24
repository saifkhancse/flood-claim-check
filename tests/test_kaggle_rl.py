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


def test_gaming_stops_the_run():
    assert "callbacks=[Tripwire()]" in k.WORKER
    assert k.WORKER.index('raise SystemExit(meta["stopped_early"])') < k.WORKER.index("fast_generate(")


def test_copied_reward_runs_alone():
    ns = {"__name__": "rw"}
    exec(compile(k.pure_reward_source(), "rw.py", "exec"), ns)
    assert ns["R3"]["version"] == ns["R3_FLAT"]["version"] == "r3" and callable(ns["tripwire"])
