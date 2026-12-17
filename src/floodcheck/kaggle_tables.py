"""Build the graded place tables on a Kaggle CPU session.

The job downloads every input itself from the original publishers (config/sources.json), checks
each file against the sha256 in our local manifest, builds the council caches and the tables,
and returns only the tables. Nothing from data/ is uploaded. The kernel is private.

    python -m floodcheck.kaggle_tables            -> outputs/kaggle_jobs/tables-graded/
    python kr.py run outputs/kaggle_jobs/tables-graded
"""
from __future__ import annotations

import base64
import gzip
import io
import json
import tarfile
from pathlib import Path

from . import geo

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ["river_current", "river_mrfs", "river_hefs", "coastal_current", "coastal_mrfs",
           "coastal_hefs", "afa_boundaries", "geonames_ie", "geonames_ie_altnames",
           "local_authorities", "cso_urban_areas"]

JOB = r'''# %% [markdown]
# Graded place tables for the map reward (CPU only)

# %%
import base64, gzip, io, json, os, subprocess, sys, tarfile, time
t0 = time.time()
W = "/kaggle/working"
CODE = "/kaggle/tmp/fcc"
os.makedirs(CODE, exist_ok=True)
tarfile.open(fileobj=io.BytesIO(gzip.decompress(base64.b64decode(BLOB)))).extractall(CODE)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "geopandas>=1.0", "pyogrio>=0.9",
                "pyproj>=3.6", "shapely>=2.0", "requests"], check=False)
env = {**os.environ, "PYTHONPATH": CODE + "/src", "PYTHONWARNINGS": "ignore"}
def run(*a, log):
    with open(f"{W}/{log}", "a") as f:
        r = subprocess.run([sys.executable, *a], cwd=CODE, env=env, stdout=f, stderr=subprocess.STDOUT)
    print(a[:3], "exit", r.returncode, round(time.time() - t0), "s", flush=True)
    return r.returncode

# %%
run("-m", "floodcheck.download", *SOURCES, log="download.log")
man = json.load(open(f"{CODE}/data/raw/manifest.json"))
check = {n: {"sha_ok": man.get(n, {}).get("sha256") == LOCAL_SHA.get(n), "bytes": man.get(n, {}).get("bytes")}
         for n in SOURCES}
json.dump(check, open(f"{W}/sha_check.json", "w"), indent=1)
print(json.dumps(check))

# %%
script = """
import sys, time
from floodcheck import geo, reward
for a in %r:
    t = time.time(); geo.study_area(a); geo.build_area_cache(a); geo.gazetteer(a); geo.urban_areas(a)
    print('cache', a, round(time.time() - t), 's', flush=True)
    t = time.time(); reward.write_tables([a], force=True)
    print('table', a, round(time.time() - t), 's', flush=True)
""" % (AREAS,)
run("-c", script, log="build.log")
os.makedirs(f"{W}/tables", exist_ok=True)
import shutil
for f in os.listdir(f"{CODE}/outputs/rl/tables"):
    shutil.copy(f"{CODE}/outputs/rl/tables/{f}", f"{W}/tables/{f}")
print(sorted(os.listdir(f"{W}/tables")), round(time.time() - t0), "s")
'''


def blob() -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for p in sorted((ROOT / "src" / "floodcheck").glob("*.py")):
            tar.add(p, arcname=f"src/floodcheck/{p.name}")
        tar.add(ROOT / "config" / "sources.json", arcname="config/sources.json")
    return base64.b64encode(gzip.compress(buf.getvalue())).decode()


def build(out: Path = ROOT / "outputs" / "kaggle_jobs" / "tables-graded") -> Path:
    man = json.loads((ROOT / "data" / "raw" / "manifest.json").read_text())
    sha = {n: man[n]["sha256"] for n in SOURCES}
    head = (f"BLOB = {blob()!r}\nSOURCES = {SOURCES!r}\nLOCAL_SHA = {sha!r}\n"
            f"AREAS = {list(geo.ALL_AREAS)!r}\n")
    job = JOB.replace("# %%\nimport base64", "# %%\n" + head + "import base64", 1)
    out.mkdir(parents=True, exist_ok=True)
    (out / "job.py").write_text(job, encoding="utf-8")
    (out / "job.json").write_text(json.dumps({"slug": "fcc-tables-graded", "title": "fcc tables graded",
                                              "datasets": [], "gpu": False, "internet": True}, indent=1))
    return out


if __name__ == "__main__":
    p = build()
    print(p, round((p / "job.py").stat().st_size / 1e3), "kB")
