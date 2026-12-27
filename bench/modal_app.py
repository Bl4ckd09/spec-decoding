import json
import re
import subprocess
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryFile
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import Request, urlopen
from uuid import uuid4

import modal


ROOT = Path(__file__).resolve().parent
if ROOT.name == "bench":
    ROOT = ROOT.parent
DATA = Path("/data")
PROMPTS = "/opt/prompts.json"
TARGET = "Qwen3-8B"
DRAFTS = ("Qwen3-0.6B", "Qwen3-1.7B")
KS = (2, 4, 6, 8)
HF_REVISIONS = {
    TARGET: "b968826d9c46dd6066d109eabc6255188de91218",
    DRAFTS[0]: "c1899de289a04d12100db370d81485cdf75e47ca",
    DRAFTS[1]: "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
}
GGUF_REVISIONS = {
    TARGET: "7c41481f57cb95916b40956ab2f0b139b296d974",
    DRAFTS[0]: "23749fefcc72300e3a2ad315e1317431b06b590a",
    DRAFTS[1]: "90862c4b9d2787eaed51d12237eafdfe7c5f6077",
}
LLAMA_REVISION = "4d2408eae12dd2c937c6ee5d3325f2fcbcd9b009"
LLAMA_IMAGE = (
    "ghcr.io/ggml-org/llama.cpp:full-cuda@"
    "sha256:95028004ae090c08b80552e836af8520131105fd7cabd5394fc0af9d636a6a61"
)
HF_PINS = ("transformers==4.57.6", "huggingface-hub==0.36.0", "numpy==1.26.4")

app = modal.App("spec-decoding")
volume = modal.Volume.from_name("spec-decoding", create_if_missing=True)
base = modal.Image.debian_slim(python_version="3.12")
cpu_base_image = (
    base.apt_install("git")
    .pip_install("torch==2.7.1+cpu", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install(*HF_PINS, "sentencepiece==0.2.1", "protobuf==4.25.8", "tqdm==4.67.1")
    .run_commands("git init /opt/llama", "git -C /opt/llama fetch --depth 1 "
                  f"https://github.com/ggml-org/llama.cpp.git {LLAMA_REVISION}",
                  "git -C /opt/llama checkout --detach FETCH_HEAD")
)
cpu_image = cpu_base_image.add_local_file(ROOT / "bench" / "prompts.json", PROMPTS)
hf_image = (
    base.pip_install("torch==2.7.1", "accelerate==1.8.1", *HF_PINS)
    .add_local_python_source("specdec")
)
llama_image = modal.Image.from_registry(LLAMA_IMAGE, add_python="3.12").entrypoint([])
gpu_options = dict(gpu="L4", volumes={str(DATA): volume}, timeout=3600,
                   retries=0, max_containers=2)


def _hf_path(model):
    return DATA / "hf" / model / HF_REVISIONS[model]


def _gguf_path(model, precision):
    if precision == "bf16":
        folder = DATA / "gguf" / LLAMA_REVISION / HF_REVISIONS[model]
        return folder / f"{model}-bf16.gguf"
    return DATA / "gguf" / GGUF_REVISIONS[model] / f"{model}-Q8_0.gguf"


@app.function(image=cpu_image, volumes={str(DATA): volume}, timeout=2400, memory=32768)
def prepare(drafts, small, with_llama):
    from huggingface_hub import hf_hub_download, snapshot_download

    models = (TARGET, *drafts)
    for model in models:
        snapshot_download(f"Qwen/{model}", revision=HF_REVISIONS[model],
                          local_dir=_hf_path(model), allow_patterns=["*.json", "*.safetensors",
                                                                    "*.txt", "*.jinja"])
        volume.commit()
    encoded = _encode(_prompts(1 if small else 8))
    if not with_llama:
        return None, encoded
    for model in models:
        path = _gguf_path(model, "bf16")
        if path.is_file():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{uuid4().hex}.tmp")
        try:
            subprocess.run(["python", "/opt/llama/convert_hf_to_gguf.py", str(_hf_path(model)),
                            "--outtype", "bf16", "--outfile", str(tmp)], check=True)
            tmp.replace(path)
        except subprocess.CalledProcessError as error:
            tmp.unlink(missing_ok=True)
            print(f"bf16 conversion failed for {model} ({error.returncode}). Using official Q8_0.")
            for fallback in models:
                fallback_path = _gguf_path(fallback, "Q8_0")
                hf_hub_download(f"Qwen/{fallback}-GGUF", fallback_path.name,
                                revision=GGUF_REVISIONS[fallback], local_dir=fallback_path.parent)
                volume.commit()
            return "Q8_0", encoded
        volume.commit()
    return "bf16", encoded


def _prompts(limit):
    groups = json.loads(Path(PROMPTS).read_text())
    return [(f"{kind}-{i}", kind, text) for kind, prompts in groups.items()
            for i, text in enumerate(prompts[:limit])]


def _encode(prompts):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(_hf_path(TARGET), local_files_only=True)
    return [(prompt, kind, tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=True,
        add_generation_prompt=True, enable_thinking=False,
    )) for prompt, kind, text in prompts]


def _save(run_id, backend, draft, variant, k, temperature, rows):
    folder = DATA / "results" / run_id
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{backend}-{draft}-{variant}-k{k}-t{temperature}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, indent=2) + "\n")
    tmp.replace(path)
    volume.commit()


def _download_results(run_id, local):
    prefix = f"results/{run_id}"
    for entry in volume.listdir("results"):
        if entry.path.strip("/") == prefix:
            for file in volume.listdir(prefix):
                with (local / Path(file.path).name).open("wb") as out:
                    for chunk in volume.read_file(file.path):
                        out.write(chunk)
            break


def _row(backend, draft, precision, variant, k, temperature, prompt, kind, tokens, stats):
    return dict(backend=backend, target=TARGET, draft=draft, precision=precision, variant=variant,
                k=k, temperature=temperature, prompt=prompt, kind=kind, tokens=tokens, **stats,
                decode_tokens_per_second=tokens / stats["decode_seconds"])


@app.function(image=hf_image, **gpu_options)
def sweep(draft: str, run_id: str, prompts: list, small: bool = False):
    import torch
    from transformers import AutoModelForCausalLM

    from specdec import HFModel, generate_plain, generate_spec

    def load(model):
        return AutoModelForCausalLM.from_pretrained(
            _hf_path(model), local_files_only=True, dtype=torch.bfloat16,
            attn_implementation="sdpa", device_map="cuda",
        )

    target_model, draft_model = load(TARGET), load(draft)
    eos = target_model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos)
    target, proposer = HFModel(target_model), HFModel(draft_model)
    limit, ks = (32, KS[:1]) if small else (128, KS)
    baseline = {}

    def generate(ids, count, k, temperature, seed, gaps=None):
        gen = torch.Generator(device="cuda").manual_seed(seed)
        if k:
            return generate_spec(target, proposer, ids, count, k, temperature, gen, eos,
                                 logit_gaps=gaps)
        proposer.crop(0)
        return generate_plain(target, ids, count, temperature, gen, eos, logit_gaps=gaps)

    def config(variant, k, temperature):
        rows, comparisons = [], []
        for seed, (prompt, kind, ids) in enumerate(prompts):
            target.crop(0)
            proposer.crop(0)
            torch.cuda.reset_peak_memory_stats()
            output, stats = generate(ids, limit, k, temperature, seed)
            stats["decode_seconds"] = stats.pop("seconds")
            stats["peak_vram_bytes"] = torch.cuda.max_memory_allocated()
            row = _row("hf", draft, "bf16", variant, k, temperature, prompt, kind, len(output), stats)
            if temperature == 0:
                row["token_ids"] = output
                if variant == "plain_start":
                    baseline[prompt] = output
                elif variant == "spec":
                    row["first_mismatch"] = None
                    if baseline[prompt] != output:
                        comparisons.append((row, ids, seed))
            rows.append(row)
        _save(run_id, "hf", draft, variant, k, temperature, rows)
        if variant != "spec" or temperature != 0:
            return
        for row, ids, seed in comparisons:
            reference, actual = baseline[row["prompt"]], row["token_ids"]
            position = next((i for i, (a, b) in enumerate(zip(reference, actual)) if a != b),
                            min(len(reference), len(actual)))
            count = position + 1
            gaps = []
            plain, _ = generate(ids, count, 0, temperature, seed, gaps)
            replay_changed = plain != reference[:count]
            if replay_changed:
                row["replay_changed"] = True
            row["first_mismatch"] = dict(
                position=position,
                plain_token=reference[position] if position < len(reference) else None,
                spec_token=actual[position] if position < len(actual) else None,
                plain_top2_logit_gap=gaps[position] if not replay_changed and position < len(gaps) else None,
            )
        _save(run_id, "hf", draft, variant, k, temperature, rows)

    temperatures = (0.0, 0.8)
    warm = prompts[0][2]
    for temperature in temperatures:
        generate(warm, 16, 0, temperature, 0)
        generate(warm, 16, ks[-1], temperature, 0)
    for temperature in temperatures:
        config("plain_start", 0, temperature)
    for k in ks:
        for temperature in temperatures:
            config("spec", k, temperature)
    for temperature in temperatures:
        config("plain_end", 0, temperature)


def _http(route, payload=None, timeout=180):
    request = Request(f"http://127.0.0.1:8080{route}",
                      data=None if payload is None else json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        return response.read().decode()


@contextmanager
def _server(binary, flags):
    with TemporaryFile() as log:
        child = subprocess.Popen([binary, *flags], stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = monotonic() + 180
            while child.poll() is None:
                try:
                    if json.loads(_http("/health", timeout=2))["status"] == "ok":
                        break
                except (URLError, TimeoutError):
                    pass
                if monotonic() >= deadline:
                    raise TimeoutError("llama-server did not become healthy")
                sleep(0.5)
            else:
                raise RuntimeError(f"llama-server exited with status {child.returncode}")
            yield
        except Exception:
            log.seek(0, 2)
            log.seek(max(0, log.tell() - 12000))
            print(log.read().decode(errors="replace"))
            raise
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


def _completion(tokens, count):
    return json.loads(_http("/completion", dict(
        prompt=tokens, n_predict=count, temperature=0.0, seed=0, cache_prompt=False,
        return_tokens=True, stream=False,
    )))


@app.function(image=llama_image, **gpu_options)
def llamacpp(draft: str, run_id: str, precision: str, prompts: list, small: bool = False):
    binary = "/app/llama-server"
    version = subprocess.check_output([binary, "--version"], stderr=subprocess.STDOUT, text=True)
    help_text = subprocess.check_output([binary, "--help"], stderr=subprocess.STDOUT, text=True)
    required = ("--model", "--gpu-layers", "--ctx-size", "--parallel", "--fit",
                "--no-cache-prompt", "--spec-type", "draft-simple", "-md", "--spec-draft-ngl",
                "--spec-draft-n-max", "--spec-draft-p-min", "--host", "--port")
    missing = [flag for flag in required if not re.search(
        rf"(?<![\w-]){re.escape(flag)}(?![\w-])", help_text
    )]
    if missing:
        raise RuntimeError(f"llama-server {version.strip()} is missing {missing}")
    limit, ks = (32, KS[:1]) if small else (128, KS)
    context = max(512, max(len(ids) for _, _, ids in prompts) + limit + max(ks) + 8)
    base_flags = ["--model", str(_gguf_path(TARGET, precision)), "--gpu-layers", "all",
                  "--fit", "off", "--ctx-size", str(context), "--parallel", "1",
                  "--no-cache-prompt", "--host", "127.0.0.1", "--port", "8080"]
    for variant, k in [("plain_start", 0), *(("spec", k) for k in ks), ("plain_end", 0)]:
        flags = base_flags
        if k:
            flags = base_flags + ["--spec-type", "draft-simple", "-md", str(_gguf_path(draft, precision)),
                                  "--spec-draft-ngl", "all", "--spec-draft-n-max", str(k),
                                  "--spec-draft-p-min", "0"]
        rows = []
        with _server(binary, flags):
            _completion(prompts[0][2], 16)
            for prompt, kind, ids in prompts:
                result = _completion(ids, limit)
                timings = result["timings"]
                stats = dict(decode_seconds=timings["predicted_ms"] / 1000,
                             prefill_seconds=timings["prompt_ms"] / 1000,
                             drafted=timings.get("draft_n", 0),
                             accepted=timings.get("draft_n_accepted", 0),
                             llama_version=version.strip(), llama_revision=LLAMA_REVISION,
                             token_ids=result["tokens"])
                rows.append(_row("llama.cpp", draft, precision, variant, k, 0.0, prompt, kind,
                                 timings["predicted_n"], stats))
        if k and sum(row["drafted"] for row in rows) == 0:
            raise RuntimeError(f"llama.cpp / {draft} / K={k} drafted no tokens")
        _save(run_id, "llama.cpp", draft, variant, k, 0.0, rows)


def _run(drafts, small, backend):
    if backend not in ("both", "hf", "llama"):
        raise ValueError("Choose a backend: both, hf or llama")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{'smoke-' if small else ''}{stamp}-{uuid4().hex[:8]}"
    local = ROOT / "results" / run_id
    local.mkdir(parents=True)
    print(f"Results: {local}")
    precision, encoded = prepare.remote(drafts, small, backend != "hf")
    errors = []
    try:
        if backend != "llama":
            errors.extend(x for x in sweep.starmap(
                [(draft, run_id, encoded, small) for draft in drafts], return_exceptions=True
            ) if isinstance(x, Exception))
        if backend != "hf":
            errors.extend(x for x in llamacpp.starmap(
                [(draft, run_id, precision, encoded, small) for draft in drafts], return_exceptions=True
            ) if isinstance(x, Exception))
    finally:
        _download_results(run_id, local)
    if errors:
        raise ExceptionGroup("Benchmark failures", errors)


@app.local_entrypoint()
def main(backend: str = "both"):
    _run(DRAFTS, False, backend)


@app.local_entrypoint()
def smoke(draft: str = DRAFTS[0], backend: str = "both"):
    if draft not in DRAFTS:
        raise ValueError(f"Choose one of {DRAFTS}")
    _run((draft,), True, backend)
