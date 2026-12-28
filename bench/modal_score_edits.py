import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import modal

from code_tasks import _fenced_blocks
from modal_app import HF_REVISIONS, ROOT, TARGET


app = modal.App("spec-decoding-score-edits")
KINDS = ("plain", "dspark", "copy")
TIMEOUT = 60
SCORE_CHUNK = 10
EDITS = ROOT / "bench" / "edits.json"
EDITS_TESTS = ROOT / "bench" / "edits_tests.json"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "numpy==1.26.4",
        "pandas==2.2.3",
        "scipy==1.14.1",
        "scikit-learn==1.5.2",
        "autograd==1.7.0",
        "z3-solver==4.13.4.0",
    )
    .pip_install("torch==2.7.1+cpu", index_url="https://download.pytorch.org/whl/cpu")
    .add_local_python_source("code_tasks", "modal_app")
)


def extract_answer_code(text: str) -> str:
    blocks = _fenced_blocks(text)
    return blocks[-1] if blocks else text


def build_program(code: str, tests: str) -> str:
    return f"{code}\n{tests}"


def code_hash(code: str) -> str:
    return hashlib.sha256(code.encode()).hexdigest()


def last_error_lines(error: str, n: int = 8) -> str:
    return "\n".join((error or "").splitlines()[-n:])


def share_programs(items):
    unique = {}
    mapping = {}
    for key, program in items:
        digest = hashlib.sha256(program.encode()).hexdigest()
        unique.setdefault(digest, program)
        mapping[key] = digest
    return [(digest, program) for digest, program in unique.items()], mapping


def require_ids(got, expected, label):
    got_ids = [str(item) for item in got]
    expected_ids = [str(item) for item in expected]
    if got_ids != expected_ids:
        raise ValueError(
            f"Problem ids mismatch for {label}: got {got_ids[:8]}..., expected {expected_ids[:8]}..."
        )


def first_runs(payload):
    runs = {}
    for run in payload.get("runs") or []:
        kind = run.get("kind")
        if kind in KINDS and kind not in runs:
            runs[kind] = run
    missing = [kind for kind in KINDS if kind not in runs]
    if missing:
        raise ValueError(f"Missing first run of {missing}")
    return runs


def load_lookup(folder: Path):
    path = Path(folder) / "edits.json"
    if not path.is_file():
        raise ValueError(f"Missing {path}")
    payload = json.loads(path.read_text())
    prompts = payload.get("prompts") or []
    if not prompts:
        raise ValueError(f"No prompts in {path}")
    ids = [str(row["id"]) for row in prompts]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate problem ids in {path}")
    runs = first_runs(payload)
    for kind, run in runs.items():
        outputs = run.get("outputs") or []
        if len(outputs) != len(prompts):
            raise ValueError(f"{path} {kind} has {len(outputs)} outputs for {len(prompts)} prompts")
    return ids, prompts, runs


def load_problems():
    before = {str(row["id"]): row["before"] for row in json.loads(EDITS.read_text())["problems"]}
    tests = {str(row["id"]): row for row in json.loads(EDITS_TESTS.read_text())["problems"]}
    return before, tests


def decode_outputs(outputs, decode):
    return [decode(ids) for ids in outputs]


def load_model_answers(folder, expected_ids):
    folder = Path(folder)
    if not folder.is_dir():
        raise ValueError(f"Missing {folder}")
    files = sorted(path for path in folder.glob("*.json") if path.is_file())
    if not files:
        raise ValueError(f"No model answers in {folder}")
    loaded = {}
    for path in files:
        payload = json.loads(path.read_text())
        rows = payload.get("problems") if isinstance(payload, dict) else payload
        if not rows:
            raise ValueError(f"No problems in {path}")
        require_ids([row["id"] for row in rows], expected_ids, path.name)
        loaded[path.stem] = {str(row["id"]): row for row in rows}
    return loaded


def answer_ids(folder):
    path = next(iter(sorted(Path(folder).glob("*.json"))), None)
    if path is None:
        raise ValueError(f"No model answers in {folder}")
    ids = [str(row["id"]) for row in json.loads(path.read_text())["problems"]]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(f"Missing or duplicate problem ids in {path}")
    return ids


def collect_jobs(folders, decode, answers_folder=None):
    before, tests = load_problems()
    loaded = []
    ids = None
    for folder in folders:
        folder_ids, prompts, runs = load_lookup(folder)
        if ids is None:
            ids = folder_ids
        else:
            require_ids(folder_ids, ids, folder)
        loaded.append((str(folder), prompts, runs))
    if ids is None:
        ids = answer_ids(answers_folder)
    missing = [pid for pid in ids if pid not in before or pid not in tests]
    if missing:
        raise ValueError(f"Problem ids missing from edits data: {missing}")

    jobs = []
    answers = {folder: {kind: {} for kind in KINDS} for folder, _, _ in loaded}
    for pid in ids:
        jobs.append((("reference", pid), build_program(tests[pid]["after"], tests[pid]["tests"])))
        jobs.append((("before", pid), build_program(before[pid], tests[pid]["tests"])))
    for folder, prompts, runs in loaded:
        by_id = {str(row["id"]): i for i, row in enumerate(prompts)}
        for kind in KINDS:
            texts = decode_outputs(runs[kind]["outputs"], decode)
            for pid in ids:
                code = extract_answer_code(texts[by_id[pid]])
                answers[folder][kind][pid] = code
                jobs.append(((folder, kind, pid), build_program(code, tests[pid]["tests"])))
    model_answers = {}
    if answers_folder:
        for name, rows in load_model_answers(answers_folder, ids).items():
            model_answers[name] = {}
            for pid in ids:
                code = extract_answer_code(rows[pid]["text"])
                model_answers[name][pid] = dict(code=code, truncated=bool(rows[pid].get("truncated")))
                jobs.append((("model", name, pid), build_program(code, tests[pid]["tests"])))
    return ids, jobs, answers, model_answers


def assemble_scores(ids, folders, answers, mapping, results, model_answers=None):
    problems = []
    model_answers = model_answers or {}
    for pid in ids:
        ref_status, ref_error = results[mapping[("reference", pid)]]
        before_status, before_error = results[mapping[("before", pid)]]
        row = dict(
            id=pid,
            reference_failed=ref_status != "passed",
            reference=dict(status=ref_status, error=last_error_lines(ref_error)),
            before=dict(status=before_status, error=last_error_lines(before_error)),
            runs={},
        )
        for folder in folders:
            row["runs"][folder] = {}
            for kind in KINDS:
                status, error = results[mapping[(folder, kind, pid)]]
                code = answers[folder][kind][pid]
                row["runs"][folder][kind] = dict(
                    status=status,
                    error=last_error_lines(error),
                    code_hash=code_hash(code),
                )
        if model_answers:
            row["models"] = {}
            for name, by_id in model_answers.items():
                status, error = results[mapping[("model", name, pid)]]
                code = by_id[pid]["code"]
                row["models"][name] = dict(
                    status=status,
                    error=last_error_lines(error),
                    code_hash=code_hash(code),
                    truncated=by_id[pid]["truncated"],
                )
        problems.append(row)
    scores = dict(folders=list(folders), problems=problems)
    if model_answers:
        scores["models"] = list(model_answers)
    return scores


def _run_unique(programs):
    mapped = []
    chunks = [programs[i:i + SCORE_CHUNK] for i in range(0, len(programs), SCORE_CHUNK)]
    for chunk_result in run_tests.map(chunks):
        mapped.extend(chunk_result)
    return {key: (status, error) for key, status, error in mapped}


@app.function(
    image=image,
    block_network=True,
    restrict_modal_access=True,
    cpu=1,
    memory=4096,
    timeout=900,
    max_containers=10,
)
def run_tests(programs):
    from code_tasks import run_program

    return [(key, *run_program(program, timeout=TIMEOUT)) for key, program in programs]


@app.local_entrypoint()
def main(folders: str = "", answers: str = ""):
    from transformers import AutoTokenizer

    folder_list = [item.strip() for item in folders.split(",") if item.strip()]
    answers_folder = answers.strip() or None
    if not folder_list and not answers_folder:
        raise ValueError("give folders (comma separated results/lookup-* folders), answers or both")

    tokenizer = AutoTokenizer.from_pretrained(f"Qwen/{TARGET}", revision=HF_REVISIONS[TARGET])

    def decode(ids):
        return tokenizer.decode(list(ids), skip_special_tokens=True)

    ids, jobs, answers_by_folder, model_answers = collect_jobs(
        folder_list, decode, answers_folder,
    )
    unique, mapping = share_programs(jobs)

    ref_programs = [(digest, program) for digest, program in unique
                    if any(mapping[key] == digest and key[0] == "reference" for key, _ in jobs)]
    print(f"Running {len(ref_programs)} reference programs")
    results = _run_unique(ref_programs)
    for pid in ids:
        status, error = results[mapping[("reference", pid)]]
        if status != "passed":
            print(f"reference_failed {pid} {status}: {last_error_lines(error)}")

    rest = [(digest, program) for digest, program in unique if digest not in results]
    print(f"Running {len(rest)} remaining programs")
    results.update(_run_unique(rest))

    scores = assemble_scores(
        ids, folder_list, answers_by_folder, mapping, results, model_answers,
    )
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / "results" / f"edits-score-{stamp}-{uuid4().hex[:8]}"
    out.mkdir(parents=True)
    path = out / "scores.json"
    path.write_text(json.dumps(scores, indent=2) + "\n")
    print(f"Wrote {path}")
