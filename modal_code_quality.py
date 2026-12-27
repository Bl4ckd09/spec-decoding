import json
from datetime import datetime, timezone
from time import perf_counter
from uuid import uuid4

import modal

from modal_app import ROOT, _download_results, gpu_options
from modal_dspark import int4_image as dspark_int4_image


app = modal.App("spec-decoding-code-quality")
# Same GPU image as modal_quality, plus the sources this app imports.
image = dspark_int4_image.add_local_python_source(
    "modal_dspark", "report_quality", "modal_quality", "code_tasks"
)
quality_gpu_options = {
    **gpu_options,
    "gpu": "A10",
    "timeout": 4500,
    "retries": 0,
    "max_containers": 2,
}
cpu_image = modal.Image.debian_slim(python_version="3.12").add_local_python_source(
    "modal_app", "modal_dflash", "modal_dspark", "code_tasks"
)
SCORE_CHUNK = 40
# Half the GSM8K batch sizes: 32 of the longest code prompts run out of memory in bf16 on an A10.
PASSES = ((16, 512), (8, 1536))


def _select_tasks(tasks, limit):
    if limit <= 0:
        return tasks
    humaneval = [task for task in tasks if task["dataset"] == "humaneval"][:limit]
    mbpp = [task for task in tasks if task["dataset"] == "mbpp"][:limit]
    return humaneval + mbpp


@app.function(image=image, **quality_gpu_options)
def eval_code(run_id: str, precision: str, limit: int = 0):
    from code_tasks import load_tasks
    from modal_quality import PRECISIONS, _eval_prompts

    if precision not in PRECISIONS:
        raise ValueError(f"Unsupported precision={precision!r}; expected one of {tuple(PRECISIONS)}")

    start = perf_counter()
    tasks = _select_tasks(load_tasks(), limit)
    print(f"[{precision}] Loaded {len(tasks)} code tasks ({perf_counter() - start:.1f}s)")
    prompts = [[{"role": "user", "content": task["prompt"]}] for task in tasks]

    def extra_fields(index, text):
        task = tasks[index]
        return dict(
            dataset=task["dataset"],
            task_id=task["task_id"],
            entry_point=task["entry_point"],
            correct=None,
        )

    _eval_prompts(run_id, precision, prompts, "code", extra_fields, PASSES)


@app.function(
    image=cpu_image,
    block_network=True,
    restrict_modal_access=True,
    cpu=1,
    memory=1024,
    timeout=900,
    max_containers=10,
)
def run_tests(programs):
    from code_tasks import run_program

    return [(key, *run_program(program)) for key, program in programs]


def _row_files(folder):
    files = sorted(
        path for path in folder.glob("*.json")
        if path.name not in {"exec.json", "code_quality_summary.json"}
    )
    if not files:
        raise ValueError(f"No result files found in {folder}")
    return files


def _programs_from_rows(folder):
    from code_tasks import build_program, extract_code, load_tasks

    tasks = {(task["dataset"], task["task_id"]): task for task in load_tasks()}
    programs = []
    for path in _row_files(folder):
        rows = json.loads(path.read_text())
        for row in rows:
            task = tasks[(row["dataset"], row["task_id"])]
            code = extract_code(row["text"], row["entry_point"])
            programs.append(((row["precision"], row["index"]), build_program(task, code)))
    return programs


@app.local_entrypoint()
def main(limit: int = 0, precisions: str = "bf16,int4-g32", wait: bool = True):
    from modal_quality import _parse_precisions

    if limit < 0:
        raise ValueError(f"limit must be >= 0, got {limit}")
    prec_list = _parse_precisions(precisions)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"code-{stamp}-{uuid4().hex[:8]}"
    local = ROOT / "results" / run_id
    local.mkdir(parents=True)
    print(f"Results: {local}")

    if not wait:
        for precision in prec_list:
            print(f"{precision}: {eval_code.spawn(run_id, precision, limit).object_id}")
        return

    errors = []
    try:
        outcomes = list(
            eval_code.starmap(
                [(run_id, p, limit) for p in prec_list],
                return_exceptions=True,
            )
        )
        errors.extend(item for item in outcomes if isinstance(item, Exception))
    finally:
        _download_results(run_id, local)
    if errors:
        raise ExceptionGroup("Code quality evaluation failures", errors)


@app.local_entrypoint()
def fetch(run_id: str):
    local = ROOT / "results" / run_id
    local.mkdir(parents=True, exist_ok=True)
    _download_results(run_id, local)


@app.local_entrypoint()
def score(run_id: str):
    local = ROOT / "results" / run_id
    local.mkdir(parents=True, exist_ok=True)
    _download_results(run_id, local)
    programs = _programs_from_rows(local)
    mapped = []
    chunks = [programs[i:i + SCORE_CHUNK] for i in range(0, len(programs), SCORE_CHUNK)]
    for chunk_result in run_tests.map(chunks):
        mapped.extend(chunk_result)
    by_key = {tuple(key) if not isinstance(key, tuple) else key: (status, error)
              for key, status, error in mapped}
    exec_rows = []
    for (precision, index), _program in programs:
        status, error = by_key[(precision, index)]
        exec_rows.append(dict(precision=precision, index=index, status=status, error=error))
    (local / "exec.json").write_text(json.dumps(exec_rows, indent=2) + "\n")
    print(f"Wrote {local / 'exec.json'} ({len(exec_rows)} rows)")


@app.local_entrypoint()
def check_reference():
    import sys

    from code_tasks import build_program, load_tasks

    tasks = load_tasks()
    programs = [(task["index"], build_program(task, task["reference"])) for task in tasks]
    failed = []
    chunks = [programs[i:i + SCORE_CHUNK] for i in range(0, len(programs), SCORE_CHUNK)]
    by_index = {task["index"]: task for task in tasks}
    for chunk_result in run_tests.map(chunks):
        for key, status, error in chunk_result:
            if status != "passed":
                task = by_index[key]
                failed.append(task)
                print(f"{task['dataset']} {task['task_id']} {status}: {error}")
    if failed:
        print(f"{len(failed)}/{len(tasks)} reference solutions failed")
        sys.exit(1)
    print(f"All {len(tasks)} reference solutions passed")
