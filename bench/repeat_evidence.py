"""Integrity checks for DSpark repeat measurements. Digests are not signatures."""
import hashlib
from importlib.util import find_spec
import json
import math
from pathlib import Path
import re
import subprocess


# Frozen input sets used by the two published tables. Neither has a launch record.
HISTORICAL = {
    "repeat-bf16-20261226T105105Z-c3531ed1": "e9e3f3b5582b936cbf78cf5ba1c9671d5939957db6d3efbcaefbc1b05176b9fd",
    "repeat-int4-g32-20261226T111039Z-dce4132b": "7d631ffcab2e620650e825f2ac5844c265edd96c52fe5078fd6cc1881970c51f",
}


def digest(value):
    if not isinstance(value, bytes):
        value = json.dumps(value, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(value).hexdigest()


def launch(root, precision):
    def git(*args):
        return subprocess.check_output(["git", "--no-replace-objects", *args], cwd=root)

    commit = git("rev-parse", "HEAD").decode().strip()
    files = ["specdec.py", "dflash.py", "dspark.py", "bench/modal_app.py", "bench/modal_fast.py",
             "bench/modal_dflash.py", "bench/modal_dspark.py", "bench/modal_repeat.py",
             "bench/repeat_evidence.py", "bench/prompts48.json"]
    if precision != "bf16":
        files.append("int4.py")
    if git("status", "--porcelain", "--untracked-files=all", "--", *files):
        raise ValueError("Commit experiment source and prompt changes before dispatch")
    hashes = {name: digest(git("show", f"{commit}:{name}")) for name in files}
    if any(digest((root / name).read_bytes()) != sha for name, sha in hashes.items()):
        raise ValueError("Commit experiment source and prompt changes before dispatch")
    return {"commit": commit, "files": hashes}


def check_worker(source, launcher):
    for name, expected in source["files"].items():
        if name.endswith(".json"):
            continue  # The CPU preparation worker checks the prompt file.
        path = Path(launcher) if name == "bench/modal_repeat.py" else Path(find_spec(Path(name).stem).origin)
        if digest(path.read_bytes()) != expected:
            raise ValueError(f"Worker source mismatch: {name}")


def prompt_records(prompts):
    return [{"prompt": prompt, "kind": kind, "seed": seed, "input_sha256": digest(ids)}
            for seed, (prompt, kind, ids) in enumerate(prompts)]


def seal(folder, config, workers):
    record = dict(run=folder.name, config=config, workers=workers)
    with (folder / "manifest.json").open("x") as stream:
        json.dump(dict(record, sha256=digest(record)), stream, indent=2)


def check_record(folder, hashes, repeats, names, precision, k):
    if folder.name in HISTORICAL:
        if digest(hashes) != HISTORICAL[folder.name]:
            raise ValueError("Historical result files changed")
        return {"status": "historical_only", "files_sha256": digest(hashes)}
    path = folder / "manifest.json"
    if not path.is_file():
        raise ValueError("Missing repeat manifest")
    record = json.loads(path.read_text())
    checksum = record.pop("sha256")
    if checksum != digest(record) or record["run"] != folder.name:
        raise ValueError("Manifest mismatch")
    config = record["config"]
    if (config["precision"] != precision or config["k"] != k
            or config["repeats"] != len(repeats) or len(record["workers"]) != len(repeats)
            or config["limit"] != (32 if config["small"] else 128)):
        raise ValueError("Run configuration mismatch")
    for revision in (config["source"]["commit"], config["target_revision"], config["draft_revision"]):
        if not re.fullmatch("[a-f0-9]{40}", revision):
            raise ValueError("Invalid revision")
    if (not config["source"]["files"]
            or not all(re.fullmatch("[a-f0-9]{64}", sha) for sha in config["source"]["files"].values())):
        raise ValueError("Invalid source manifest")
    prompts = config["prompts"]
    for seed, prompt in enumerate(prompts):
        if prompt["seed"] != seed or not re.fullmatch("[a-f0-9]{64}", prompt["input_sha256"]):
            raise ValueError("Invalid prompt identity")
    expected = {}
    for name, rep, worker in zip(names, repeats, record["workers"], strict=True):
        if not worker["device"] or not worker["packages"]:
            raise ValueError("Missing worker environment")
        if worker["run"] != f"{folder.name}-{name}" or worker["config_sha256"] != digest(config):
            raise ValueError("Worker identity mismatch")
        for rows in rep.values():
            if len(rows) != len(prompts):
                raise ValueError("Prompt coverage mismatch")
            for row, prompt in zip(rows, prompts, strict=True):
                if (row["prompt"] != prompt["prompt"] or row["kind"] != prompt["kind"]
                        or row["seed"] != prompt["seed"] or row["tokens"] > config["limit"]):
                    raise ValueError("Prompt or token limit mismatch")
        for filename, sha in worker["files"].items():
            expected[f"{name}/{filename}"] = sha
    if expected != hashes:
        raise ValueError("Downloaded result files differ from worker")
    return {"status": "manifest_checked", "manifest_sha256": checksum, "config": config}


def check_row(row, backend, k):
    variant = "spec" if k else "plain"
    if (type(k) is not int or not 0 <= k <= 7 or type(row["k"]) is not int or row["k"] != k
            or row["backend"] != backend or backend not in ("hf", "hf-compiled")
            or (k and backend != "hf-compiled") or row["variant"] != variant
            or row["target"] != "Qwen3-8B" or row["draft"] != "dspark_qwen3_8b_block7"
            or row["precision"] not in ("bf16", "int4-g32", "int4-g32-hqq")
            or type(row["temperature"]) not in (int, float) or row["temperature"] != 0):
        raise ValueError("Invalid row configuration")
    ids, count = row["token_ids"], row["tokens"]
    if (not isinstance(ids, list) or type(count) is not int or count <= 0 or count != len(ids)
            or any(type(t) is not int or not 0 <= t < 151936 for t in ids)):
        raise ValueError("Invalid output token count or IDs")
    seconds, rate = row["decode_seconds"], row["decode_tokens_per_second"]
    if (type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0
            or type(rate) not in (int, float) or not math.isfinite(rate)
            or not math.isclose(rate, count / seconds, rel_tol=1e-10)):
        raise ValueError("Invalid decode timing or throughput")
    accepted, drafted, rounds = row["accepted"], row["drafted"], row["rounds"]
    if (any(type(v) is not int for v in (accepted, drafted, rounds))
            or not 0 <= accepted <= drafted <= k * rounds or not 0 <= rounds <= count
            or count - accepted - rounds not in ((0, 1) if k else (0,))):
        raise ValueError("Invalid acceptance counts")
