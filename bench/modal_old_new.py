"""Compare two commits of the decoder in one H100 container."""
import inspect
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import modal

from modal_app import DATA, ROOT, _download_results, volume
from modal_batch import VERIFY, batch_bf16, batch_cpu, batch_gpu_options, prepare_batch
from modal_dflash import CACHE
from modal_dspark import compile_cache

app = modal.App("spec-decoding-old-new")
OLD_REF = os.environ.get("OLD_REF", "9fd6042")
NEW_REF = os.environ.get("NEW_REF", "HEAD")
ORDER = ("old", "new", "new", "old")
TREES = {"old": Path("/opt/old"), "new": Path("/opt/new")}
cpu_image = batch_cpu.add_local_python_source("modal_batch")
gpu_image = batch_bf16.add_local_python_source("modal_batch")


def _commit(ref):
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--verify", f"{ref}^{{commit}}"],
            cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except subprocess.CalledProcessError:
        raise ValueError(f"Unknown ref {ref!r}") from None


def _resolve_refs(old, new):
    old_hash, new_hash = _commit(old), _commit(new)
    if old_hash == new_hash:
        raise ValueError(f"old and new are the same commit {old_hash}")
    return old_hash, new_hash


def _unpack(commit):
    dest = Path(tempfile.mkdtemp(prefix=f"old-new-{commit[:8]}-"))
    data = subprocess.check_output(["git", "archive", commit], cwd=ROOT)
    with tarfile.open(fileobj=BytesIO(data), mode="r:") as archive:
        members = [member for member in archive.getmembers()
                   if member.name == "bench" or member.name.startswith("bench/")
                   or ("/" not in member.name and member.name.endswith(".py"))]
        archive.extractall(dest, members=members, filter="data")
    return dest


def _use_tree(tree):
    tree = Path(tree).resolve()
    kept = []
    for entry in sys.path:
        if not entry:
            continue
        folder = Path(entry)
        if (folder / "batch.py").is_file() or (folder / "modal_batch.py").is_file():
            continue
        kept.append(entry)
    sys.path[:] = [str(tree / "bench"), str(tree), *kept]


if modal.is_local():
    OLD_HASH, NEW_HASH = _resolve_refs(OLD_REF, NEW_REF)
    gpu_image = (gpu_image
                 .add_local_dir(_unpack(OLD_HASH), "/opt/old")
                 .add_local_dir(_unpack(NEW_HASH), "/opt/new"))


_CHILD = inspect.getsource(_use_tree) + """
import json
import sys
from pathlib import Path

import modal

tree, run_id, prompts_path, batch_size, requests, ks = sys.argv[1:]
modal.Volume.reload = lambda self, *args, **kwargs: None
modal.Volume.commit = lambda self, *args, **kwargs: None
_use_tree(tree)
import batch, dflash, dspark, grouped, modal_batch, modal_probe_attention
loaded = dict(batch=batch, dflash=dflash, dspark=dspark, grouped=grouped,
              modal_batch=modal_batch, modal_probe_attention=modal_probe_attention)
root = Path(tree).resolve()
for name, module in loaded.items():
    path = Path(module.__file__).resolve()
    assert path.is_relative_to(root), (name, str(path), str(root))
prompts = json.loads(Path(prompts_path).read_text())
modal_probe_attention.guesses.local(run_id, prompts, int(batch_size), int(requests), json.loads(ks))
"""


@app.function(image=cpu_image, volumes={str(DATA): volume}, timeout=3600, memory=32768)
def prepare():
    return prepare_batch.local()


def _run_child(tree, run_id, prompts_path, batch, requests, ks):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    subprocess.run(
        [sys.executable, "-c", _CHILD, str(tree), run_id, str(prompts_path),
         str(batch), str(requests), json.dumps(ks)],
        check=True, cwd="/tmp", env=env)


@app.function(image=gpu_image, **{**batch_gpu_options, "gpu": "H100",
                                  "volumes": {str(DATA): volume, CACHE: compile_cache}})
def run(run_id: str, prompts: list, batch: int, requests: int, ks: list, old: str, new: str):
    import torch

    volume.reload()
    compile_cache.reload()
    folder = DATA / "results" / run_id
    folder.mkdir(parents=True, exist_ok=True)
    meta = dict(old=old, new=new, order=list(ORDER),
                gpu_name=torch.cuda.get_device_name())
    (folder / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    volume.commit()
    prompts_path = Path("/tmp/old-new-prompts.json")
    prompts_path.write_text(json.dumps(prompts))
    try:
        for index, version in enumerate(ORDER, 1):
            try:
                _run_child(TREES[version], f"{run_id}-{index}-{version}",
                           prompts_path, batch, requests, ks)
            finally:
                volume.commit()
    finally:
        compile_cache.commit()


@app.local_entrypoint()
def main(batch: int = 64, requests: int = 768, ks: str = "3"):
    counts = [int(item) for item in ks.split(",")]
    if len(set(counts)) != len(counts) or not all(1 <= k < VERIFY for k in counts):
        raise ValueError(f"ks must be different values from 1 to {VERIFY - 1}, got {ks!r}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"oldnew-H100-{stamp}-{uuid4().hex[:8]}"
    local = ROOT / "results" / run_id
    local.mkdir(parents=True)
    print(f"Results: {local}")
    try:
        prompts = prepare.remote()
        run.remote(run_id, prompts, batch, requests, counts, OLD_HASH, NEW_HASH)
    finally:
        _download_results(run_id, local)
        for index, version in enumerate(ORDER, 1):
            dest = local / f"{index}-{version}"
            dest.mkdir(exist_ok=True)
            _download_results(f"{run_id}-{index}-{version}", dest)
            for path in dest.glob("*.json"):
                path.write_text(json.dumps(json.loads(path.read_text())) + "\n")
        print(f"Results: {local}")
