#!/usr/bin/env python3
"""Two-replica serving bench: one worker alone against the replica router over two workers.

Start one worker per node and the router (`strix serve MODEL --pair --replica URL --replica URL`), then:

    python3 scripts/bench/pair/replica_serve_bench.py --one WORKER_A --front ROUTER \
        --workers WORKER_A WORKER_B --concurrency 1,8 --trials 3 --max-tokens 128 --exact

Per concurrency C, strict alternation (one, pair / pair, one) for --trials rounds. Each arm sends C requests together
(a barrier releases them) and reports generated tokens / wall seconds. With --exact every response's token IDs must
equal the C1 reference of WORKER_A for the same prompt (EXACT is batch-invariant), on each worker alone and through
the router. Output: JSON lines per request, then `RESULT` and `EXACT` summary lines. Exit 3 on an ID mismatch,
2 on a precondition failure.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from statistics import median
import sys
from threading import Barrier
from time import perf_counter
from urllib.request import Request, urlopen

PROMPTS = [
    "Write a detailed essay about the history of the printing press and its effect on science.",
    "Explain step by step how a hash table handles collisions, with examples.",
    "Describe the water cycle in depth for a high school student.",
    "Write a long story about a lighthouse keeper who finds a message in a bottle.",
    "Explain how public key cryptography works and why it is secure.",
    "Describe the main causes and consequences of the industrial revolution.",
    "Write a thorough guide to planting and caring for a vegetable garden.",
    "Explain the theory of plate tectonics and the evidence that supports it.",
    "Write a detailed review of the ideas behind functional programming.",
    "Describe how the human immune system responds to a viral infection.",
    "Explain how a compiler turns source code into machine instructions.",
    "Write a long letter from a sailor describing a voyage across the Atlantic.",
    "Describe the life cycle of a star from nebula to its final state.",
    "Explain the principles of supply and demand with several examples.",
    "Write a detailed account of how bread is made from wheat to loaf.",
    "Explain how neural networks learn, including gradient descent.",
]


def fetch(origin, path, body=None, api_key=None, timeout=600):
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = Request(origin.rstrip("/") + path, None if body is None else json.dumps(body).encode(), headers)
    with urlopen(req, timeout=timeout) as response:
        return json.load(response), response.headers.get("X-Strix-Replica")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--one", required=True, help="worker URL measured alone")
    parser.add_argument("--front", required=True, help="router URL")
    parser.add_argument("--workers", required=True, nargs=2)
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--concurrency", default="1,8")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--prompts", type=Path, help="JSON array of distinct prompts (default: 16 built in)")
    parser.add_argument("--api-key-file", type=Path)
    parser.add_argument("--exact", action="store_true", help="require equal token IDs everywhere")
    args = parser.parse_args()
    levels = [int(c) for c in args.concurrency.split(",")]
    prompts = json.loads(args.prompts.read_text(encoding="utf-8")) if args.prompts else PROMPTS
    if args.trials < 3 or min(levels) < 1 or len(set(prompts)) < max(levels):
        parser.error("need --trials >= 3 and at least max(concurrency) distinct prompts")
    key = args.api_key_file.read_text(encoding="utf-8").strip() if args.api_key_file else None

    status, _ = fetch(args.front, "/router/status", api_key=key)
    healthy = sum(bool(r.get("healthy")) for r in status.get("replicas", []))
    print(json.dumps({"router_status_before": status}))
    if healthy != 2:
        print(f"PRECONDITION router reports {healthy} healthy replicas, need 2")
        return 2

    def request(origin, prompt, barrier=None):
        if barrier is not None:
            barrier.wait(timeout=60)
        out, replica = fetch(origin, "/v1/completions", {"model": args.model, "prompt": prompt, "temperature": 0,
                                                         "max_tokens": args.max_tokens, "return_token_ids": True}, key)
        stats = out.get("strix", {})
        ids = stats.get("token_ids") or []
        if not ids:
            raise RuntimeError(f"{origin}: completion returned no token IDs")
        return ids, replica, stats

    for node in {args.one, args.front, *args.workers}:
        request(node, "Count from one to five.")
    width = max(levels)
    reference = [request(args.one, p)[0] for p in prompts[:width]]
    checked = 0
    if args.exact:
        for node in args.workers:
            for i, prompt in enumerate(prompts[:width]):
                if request(node, prompt)[0] != reference[i]:
                    print(f"EXACT MISMATCH worker {node} request {i} (C1)")
                    return 3
                checked += 1

    origins = {"one": args.one, "pair": args.front}
    for count in levels:
        rates = {"one": [], "pair": []}
        placed = {}
        for trial in range(args.trials):
            for arm in (("one", "pair") if trial % 2 == 0 else ("pair", "one")):
                barrier = Barrier(count + 1)
                with ThreadPoolExecutor(max_workers=count) as pool:
                    work = [pool.submit(request, origins[arm], p, barrier) for p in prompts[:count]]
                    barrier.wait(timeout=60)
                    start = perf_counter()
                    results = [f.result() for f in work]
                    elapsed = perf_counter() - start
                tokens = 0
                for i, (ids, replica, stats) in enumerate(results):
                    same = ids == reference[i]
                    if args.exact and not same:
                        print(f"EXACT MISMATCH {arm} C{count} trial {trial + 1} request {i}")
                        return 3
                    checked += same
                    tokens += len(ids)
                    if arm == "pair":
                        placed[replica] = placed.get(replica, 0) + 1
                    print(json.dumps({"arm": arm, "c": count, "trial": trial + 1, "request": i, "replica": replica,
                                      "tokens": len(ids), "ids_equal_c1": same, "queue_ms": stats.get("queue_ms"),
                                      "prefill_ms": stats.get("prefill_ms"), "decode_ms": stats.get("decode_ms")}))
                rates[arm].append(tokens / elapsed)
        one, pair = median(rates["one"]), median(rates["pair"])
        print(f"RESULT c={count} one_tok_s={one:.1f} pair_tok_s={pair:.1f} ratio={pair / one:.3f} "
              f"one_runs={','.join(f'{r:.1f}' for r in rates['one'])} pair_runs={','.join(f'{r:.1f}' for r in rates['pair'])} "
              f"placed={json.dumps(placed, sort_keys=True)}")
    print(f"EXACT {'checked' if args.exact else 'observed'} {checked} responses equal to the C1 reference")
    status, _ = fetch(args.front, "/router/status", api_key=key)
    print(json.dumps({"router_status_after": status}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
