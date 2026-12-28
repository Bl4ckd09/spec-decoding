"""Time one vLLM setup, one request at a time. Runs in vLLM's own environment."""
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
    llm = LLM(model=job["model_path"], dtype="bfloat16", max_model_len=job["max_len"],
              max_num_seqs=1, enable_prefix_caching=False, gpu_memory_utilization=0.92, **options)
    params = SamplingParams(temperature=0, max_tokens=job["max_new"], repetition_penalty=1.0,
                            stop_token_ids=job["eos"], detokenize=False)

    def answer(row):
        start = perf_counter()
        output = llm.generate([dict(prompt_token_ids=row["prompt_ids"])], params, use_tqdm=False)
        seconds = perf_counter() - start
        return seconds, list(output[0].outputs[0].token_ids), output[0].outputs[0].finish_reason

    rows = job["rows"]
    for row in rows[:2]:
        answer(row)
    repeats = []
    for repeat in range(job["repeats"]):
        repeats.append([answer(row) for row in rows])
        print(f"{job['name']} repeat {repeat + 1}/{job['repeats']}", flush=True)
    tokenizer = llm.get_tokenizer()
    first = repeats[0]
    Path(out_path).write_text(json.dumps(dict(
        variant=job["name"],
        engine=f"vllm {vllm.__version__}",
        torch=torch.__version__,
        gpu_name=torch.cuda.get_device_name(),
        speculative_config=job["speculative_config"],
        problems=[dict(id=row["id"], text=tokenizer.decode(ids, skip_special_tokens=True),
                       token_ids=ids, n_tokens=len(ids), truncated=reason == "length")
                  for row, (_, ids, reason) in zip(rows, first)],
        # Whole time per request. vLLM does not split off prompt reading here.
        runs=[dict(stats=[dict(seconds=seconds, prefill_seconds=0.0, tokens=len(ids))
                          for seconds, ids, _ in repeat]) for repeat in repeats],
        identical=all([ids for _, ids, _ in repeat] == [ids for _, ids, _ in first]
                      for repeat in repeats),
    )) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
