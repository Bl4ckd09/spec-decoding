# Brief 29: smaller batches when it is quiet

The batched decoder runs all 16 slots in every round, also when two requests are active. Let it run the smallest of 1, 2, 4, 8 or 16 rows that holds the active requests.

- `batch.py`: one compiled graph per size over the first rows of the same caches. A request in a higher row moves to a free lower row. `generate_batch(..., sizes=None)` stays as it is by default.
- `bench/modal_arrivals.py::main --small-batches`: the same 96 requests, two random timings and three rates as before, bf16 on an L4. Plain decoding gets the small batches too, so that the comparison stays fair. Fixed and small batches run in the same container, in mirrored order.
- `bench/report_arrivals.py`: medians per kind, the mean batch size, requests that finish sooner and answers that differ.
- Outputs must equal plain decoding on tiny models, with and without arrivals, also when rows move.
