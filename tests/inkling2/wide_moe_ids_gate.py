#!/usr/bin/env python3
"""Compare complete greedy IDs across arrival orders on one running Inkling HIP server."""

import argparse
import contextlib
import http.client
import json
from pathlib import Path


def decode_batch(port, prompts, order, count):
    with contextlib.ExitStack() as stack:
        connections = {}
        for request_id in order:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
            stack.callback(conn.close)
            body = json.dumps(dict(prompt=prompts[request_id], max_tokens=count, temperature=0,
                                   return_token_ids=True))
            conn.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
            connections[request_id] = conn

        results = {}
        for request_id, conn in connections.items():
            with conn.getresponse() as response:
                reply = json.load(response)
                if response.status != 200:
                    raise RuntimeError(f"request {request_id} HTTP {response.status}: {reply}")
            ids = reply.get("strix", {}).get("token_ids")
            usage = reply["usage"]
            if (not isinstance(ids, list) or len(ids) < 2 or len(ids) != usage["completion_tokens"]
                    or usage["prompt_tokens"] != len(prompts[request_id])):
                raise RuntimeError(f"incomplete token receipt for request {request_id}")
            results[request_id] = ids
        return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--prompts", type=Path, required=True, help="JSON array of token-ID arrays")
    parser.add_argument("--widths", type=int, nargs="+", required=True, help="cohort widths after the lone probe")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--server-log", type=Path, required=True, help="fresh stderr with STRIX_HIP_MOE_ROUND_TRACE=1")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    prompts = json.loads(args.prompts.read_text(encoding="utf-8"))
    if not isinstance(prompts, list) or not prompts or any(
        not isinstance(prompt, list) or len(prompt) < 2 for prompt in prompts
    ):
        parser.error("each prompt must contain at least two token IDs")
    if not all(2 <= width <= len(prompts) for width in args.widths):
        parser.error("each cohort width must have a prompt for every request")
    if args.max_tokens < 2:
        parser.error("at least two generated tokens are needed to exercise decode")

    reference = {}
    with args.out.open("x", encoding="utf-8") as evidence:
        orders = [[0]]
        for width in args.widths:
            orders.extend([list(range(width)), list(reversed(range(width)))])
        for order in orders:
            results = decode_batch(args.port, prompts, order, args.max_tokens)
            print(json.dumps(dict(arrival=order, ids=results)), file=evidence, flush=True)
            for request_id, ids in results.items():
                expected = reference.setdefault(request_id, ids)
                if ids != expected:
                    diff = next((i for i, pair in enumerate(zip(ids, expected)) if pair[0] != pair[1]),
                                min(len(ids), len(expected)))
                    raise RuntimeError(f"request {request_id} differs at token {diff} in order {order}")

        widths = set()
        routes = set()
        for line in args.server_log.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.startswith("strix-wide-moe-width/v1 "):
                continue
            fields = dict(field.split("=", 1) for field in line.split()[1:])
            if fields["policy"] != "grouped-bf16-expert-decode-slot-policy@1":
                raise RuntimeError(f"unexpected expert policy: {line}")
            widths.add(int(fields["rows"]))
            routes.add(fields["arithmetic"])
        if 1 not in widths or not any(rows > 1 for rows in widths):
            raise RuntimeError(f"no evidence of both a lone and co-batched pass: {sorted(widths)}")
        if max(args.widths) >= 8 and max(widths) < 8:
            raise RuntimeError(f"no pass crossed the old eight-row threshold: {sorted(widths)}")
        if len(routes) != 1:
            raise RuntimeError(f"expert program changed with the pass: {sorted(routes)}")
        print(json.dumps(dict(physical_widths=sorted(widths), arithmetic=sorted(routes))), file=evidence)
    print(f"PASS permuted arrival and different widths, {len(reference)} request IDs compared")


if __name__ == "__main__":
    main()
