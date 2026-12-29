"""Time and profile plain decoding in vLLM. Runs in vLLM's own environment."""
import json
import sys
from pathlib import Path
from time import perf_counter

from report_profile_gap import DELAY, LONG, STEPS, time_steps


def main(job_path, out_path):
    import torch
    import vllm
    from vllm import LLM, SamplingParams

    job = json.loads(Path(job_path).read_text())
    # The batch repeats prompts, so prefix caching has to stay off.
    llm = LLM(model=job["model_path"], dtype="bfloat16", max_model_len=job["max_len"],
              max_num_seqs=job["slots"], enable_prefix_caching=False,
              gpu_memory_utilization=0.85,
              profiler_config=dict(profiler="torch", torch_profiler_dir=job["trace_dir"],
                                   torch_profiler_with_stack=False))
    prompts = [dict(prompt_token_ids=ids) for ids in job["prompts"]]

    def answer(count):
        params = SamplingParams(temperature=0, max_tokens=count, repetition_penalty=1.0,
                                ignore_eos=True, detokenize=False)
        start = perf_counter()
        outputs = llm.generate(prompts, params, use_tqdm=False)
        seconds = perf_counter() - start
        if any(len(item.outputs[0].token_ids) != count for item in outputs):
            raise RuntimeError(f"vLLM did not write {count} tokens for every request")
        return seconds

    # None when vLLM picked the backend itself.
    backend = llm.llm_engine.vllm_config.attention_config.backend
    record = dict(vllm=vllm.__version__, torch=torch.__version__,
                  gpu_name=torch.cuda.get_device_name(), slots=job["slots"],
                  attention_backend=None if backend is None else backend.name,
                  delay_iterations=DELAY, **time_steps(answer))
    Path(out_path).write_text(json.dumps(record) + "\n")
    print(f"vllm {record['step_ms']:.2f} ms per step", flush=True)
    # The prompts take a few iterations at most, so step 64 is plain decoding of every row.
    llm.start_profile(delay_iterations=DELAY, max_iterations=STEPS)
    answer(LONG)
    llm.stop_profile()


if __name__ == "__main__":
    main(*sys.argv[1:])
