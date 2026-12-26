import ast
import gzip
import hashlib
import json
import os
import re
import secrets
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen

HUMANEVAL_URL = (
    "https://raw.githubusercontent.com/openai/human-eval/"
    "b9453e8f1865df0a0057a1383767caa400acfbcf/data/HumanEval.jsonl.gz"
)
HUMANEVAL_SHA256 = "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef"
MBPP_URL = (
    "https://raw.githubusercontent.com/google-research/google-research/"
    "f82046ba5aabbbb427dbfd38a254d26bff08b533/mbpp/sanitized-mbpp.json"
)
MBPP_SHA256 = "ca95deaa9a01ef0a6f439f88bcf0dd3db3563d22f22aad6cae04ebb9a8d8c8e9"
_FENCE_OPEN = re.compile(r"```[^\n`]*\n?")


def _download(url: str, expected: str) -> bytes:
    with urlopen(url, timeout=60) as response:
        raw = response.read()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected:
        raise ValueError(f"sha256 mismatch for {url}: expected {expected}, got {digest}")
    return raw


def _he_preamble(prompt: str, entry_point: str) -> str:
    lines = prompt.splitlines(keepends=True)
    kept = []
    needle = f"def {entry_point}("
    for line in lines:
        if line.startswith(needle):
            break
        kept.append(line)
    return "".join(kept)


def _mbpp_entry_point(code: str, test_list: list[str]) -> str:
    tree = ast.parse(code)
    names = [node.name for node in tree.body if isinstance(node, ast.FunctionDef)]
    blob = "\n".join(test_list)
    called = [name for name in names if re.search(rf"\b{re.escape(name)}\s*\(", blob)]
    if len(called) != 1:
        raise ValueError(f"Could not find a unique MBPP entry point in {names} for tests {test_list!r}")
    return called[0]


def load_tasks() -> list[dict]:
    humaneval = [
        json.loads(line)
        for line in gzip.decompress(_download(HUMANEVAL_URL, HUMANEVAL_SHA256)).decode("utf-8").splitlines()
        if line.strip()
    ]
    mbpp = json.loads(_download(MBPP_URL, MBPP_SHA256).decode("utf-8"))
    tasks = []
    for item in humaneval:
        entry = item["entry_point"]
        tasks.append(dict(
            index=len(tasks),
            dataset="humaneval",
            task_id=item["task_id"],
            entry_point=entry,
            prompt=(
                "Complete the following Python function and return the full function "
                "in one ```python block.\n\n" + item["prompt"]
            ),
            preamble=_he_preamble(item["prompt"], entry),
            tests=item["test"] + f"\ncheck({entry})\n",
            reference=item["prompt"] + item["canonical_solution"],
        ))
    for item in mbpp:
        entry = _mbpp_entry_point(item["code"], item["test_list"])
        tests_text = "\n".join(item["test_list"])
        tasks.append(dict(
            index=len(tasks),
            dataset="mbpp",
            task_id=str(item["task_id"]),
            entry_point=entry,
            prompt=(
                f"{item['prompt']}\n\n{tests_text}\n\n"
                "Write the function in one ```python block."
            ),
            preamble="",
            tests="\n".join([*item["test_imports"], *item["test_list"]]),
            reference=item["code"],
        ))
    if len(tasks) != 591:
        raise ValueError(f"Expected 591 tasks, got {len(tasks)}")
    return tasks


def _fenced_blocks(text: str) -> list[str]:
    blocks = []
    pos = 0
    while True:
        match = _FENCE_OPEN.search(text, pos)
        if match is None:
            break
        body_start = match.end()
        close = text.find("```", body_start)
        if close < 0:
            blocks.append(text[body_start:])
            break
        blocks.append(text[body_start:close])
        pos = close + 3
    return blocks


def extract_code(text: str, entry_point: str) -> str:
    blocks = _fenced_blocks(text)
    if not blocks:
        return text
    defines = re.compile(rf"def\s+{re.escape(entry_point)}\s*\(")
    for block in reversed(blocks):
        if defines.search(block):
            return block
    return blocks[-1]


def build_program(task: dict, code: str) -> str:
    return "\n".join([task["preamble"], code, task["tests"]])


def _read_tail(path: Path, nbytes: int) -> str:
    with path.open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        size = handle.tell()
        handle.seek(max(0, size - nbytes))
        return handle.read().decode("utf-8", errors="replace")


def run_program(program: str, timeout: float = 10):
    marker = secrets.token_hex(16)
    source = program.rstrip() + f"\nprint({marker!r})\n"
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        script = work / "program.py"
        script.write_text(source)
        stdout_path = work / "stdout.txt"
        stderr_path = work / "stderr.txt"
        env = {"PATH": "/usr/bin:/bin:/usr/local/bin", "HOME": tmp, "TMPDIR": tmp}
        with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
            proc = subprocess.Popen(
                [sys.executable, "-I", str(script)],
                cwd=tmp,
                stdin=subprocess.DEVNULL,
                stdout=stdout,
                stderr=stderr,
                env=env,
                start_new_session=True,
            )
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
                return "timeout", _read_tail(stderr_path, 1200)[-300:]
        stderr_tail = _read_tail(stderr_path, 1200)[-300:]
        stdout_tail = _read_tail(stdout_path, 8192).rstrip("\n")
        last = stdout_tail.splitlines()[-1] if stdout_tail else ""
        if proc.returncode == 0 and last == marker:
            return "passed", stderr_tail
        return "failed", stderr_tail
