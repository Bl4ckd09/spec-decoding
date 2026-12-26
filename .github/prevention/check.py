"""Compare selected behavior on isolated source copies, including a negative control."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def normalize(value):
    # Preserve JSON types while treating both signs of floating zero equally.
    if type(value) is float and value == 0:
        return 0.0
    if isinstance(value, list):
        return [normalize(v) for v in value]
    if isinstance(value, dict):
        return {k: normalize(v) for k, v in value.items()}
    return value


def canonical(value):
    return json.dumps(normalize(value), allow_nan=False, sort_keys=True, separators=(",", ":"))


def probe(source, spec, mode):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in spec["files"]:
            path = source / name
            if not path.resolve(strict=True).is_relative_to(source) or path.is_symlink():
                raise ValueError("Unexpected source path " + name)
            dest = root / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(path.read_bytes())
        env = dict(PATH=os.environ["PATH"], HOME=tmp, TMPDIR=tmp, CUDA_VISIBLE_DEVICES="",
                   OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", TZ="UTC")
        if spec["probe"].endswith(".cjs"):
            command = ["node", "--require", HERE / "offline.cjs", HERE / spec["probe"], mode]
        else:
            command = [sys.executable, "-IB", HERE / spec["probe"], mode]
        out = subprocess.run(command, cwd=root, env=env, check=True, timeout=90,
                             stdout=subprocess.PIPE, text=True)
        result = json.loads(out.stdout)
        if not isinstance(result, dict) or result.keys() != spec["expected"].keys():
            raise ValueError("Missing or unexpected result fields")
        canonical(result)
        return result


def verify(candidate, base):
    for spec in json.loads((HERE / "cases.json").read_text()):
        clean = probe(candidate, spec, "clean")
        control = probe(candidate, spec, "mutant")
        key = spec["control"]
        expected = spec["expected"]
        if canonical(clean[key]) != canonical(expected[key]) or canonical(control) != canonical(
            {**clean, key: spec["rejected"]}
        ) or canonical(control) == canonical(clean):
            raise ValueError("Invalid negative control for " + key)
        previous = probe(base, spec, "clean") if spec["debt"] else {}
        for name, target in expected.items():
            if canonical(clean[name]) == canonical(target):
                continue
            if name in spec["advisory"]:
                print("Advisory", name)
            elif (name in spec["debt"] and canonical(clean[name]) ==
                  canonical(spec["debt"][name]) == canonical(previous[name])):
                print("Existing failure", name)
            else:
                raise ValueError("Regression in " + name)
        print("Caught negative control for", key)


if __name__ == "__main__":
    verify(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
