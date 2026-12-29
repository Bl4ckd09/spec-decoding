"""Time one vLLM setup with a full queue. Runs in vLLM's own environment."""
import json
import sys
from pathlib import Path
from time import perf_counter


def main(job_path, out_path):
    import torch
    import vllm
    from vllm import LLM, SamplingParams

    job = json.loads(Path(job_path).read_text())
    options = dict(speculative_config=job["speculative_config"]) if job["speculative_config"] else {}
    # The queue repeats 48 prompts, so prefix caching has to stay off.
    llm = LLM(model=job["model_path"], dtype="bfloat16", max_model_len=job["max_len"],
              max_num_seqs=job["slots"], enable_prefix_caching=False,
              gpu_memory_utilization=0.85, **options)
    params = SamplingParams(temperature=0, max_tokens=job["max_new"], repetition_penalty=1.0,
                            stop_token_ids=job["eos"], detokenize=False)
    prompts = [dict(prompt_token_ids=ids) for ids in job["prompts"]]

    def answer(batch):
        start = perf_counter()
        outputs = llm.generate(batch, params, use_tqdm=False)
        return perf_counter() - start, [list(item.outputs[0].token_ids) for item in outputs]

    answer(prompts[:2 * job["slots"]])
    runs = []
    for _ in range(job["repeats"]):
        seconds, outputs = answer(prompts)
        runs.append(dict(total_seconds=seconds, tokens=sum(map(len, outputs)), outputs=outputs))
        print(f"{job['name']} {runs[-1]['tokens'] / seconds:.0f} tok/s", flush=True)
    Path(out_path).write_text(json.dumps(dict(
        name=job["name"], engine=f"vllm {vllm.__version__}", torch=torch.__version__,
        gpu_name=torch.cuda.get_device_name(), slots=job["slots"], requests=len(prompts),
        speculative_config=job["speculative_config"], runs=runs)) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
