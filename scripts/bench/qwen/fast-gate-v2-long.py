#!/usr/bin/env python3
"""Bind Qwen HIP tiled teacher captures to long-window gate v2 promotion specs."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "tools/strix-gate")]
from long_windows import BANDS, MIN_ROWS, NAME, ids_sha, read_ids, write_json
from tools.qualification.turbo_bar.run_logits import FIXED, clean_env

ARMS = ("REF", "NULL", "NULLF", "FAST", "FASTF")
EXACT = "hc-splitk-f32+q51-q80-a8-down+q5k-a8-gateup+dense-a8-v1"
FAST = "fast-prefill-f16wmma-v1"
# The explicit all-rows diagnostic does not acquire the automatic C1 v5 organisation.
# These are the remaining v5 flags beyond the D1 and wave8 GDN flags in FIXED.
V5 = [
    "--q51-slot-parallel-down", "--batched-moe-activation", "--q4k-a8g32-gate-up", "--grouped-exact-q51-down",
    "--parallel-moe-router", "--wave-moe-router-topk", "--wave8-q8-qsa-output",
    "--prefetch-q8-lm-head", "--wave8-q8-lm-head", "--virtual-q8-lm-head",
    "--prefetch-q8-qsa-input", "--prefetch-q8-shared-expert", "--parallel-hyper-mix", "--staged-hyper-projections",
    "--fused-staged-hyper-mix", "--typed-fused-hyper-projections", "--prefetch-typed-hyper-rows",
    "--prefetch-q8-hyper-output", "--lane-chain-hyper-output",
]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def tile(tokens):
    return 8192 if tokens < 32768 else 16384


def capture_args(tokens, fast):
    return [*FIXED, *V5, "--profile", "fast" if fast else "exact", "--numerical-profile", EXACT,
            "--prefill-numerical-profile", FAST if fast else EXACT,
            "--known-prefix-expert-union", "--known-window-router-rows",
            "--known-prefix-prefill-rows", str(tile(tokens)), "--known-prefix-output-policy", "all-rows",
            "--context", str(tokens), "--unqualified-context",
            *(["--allow-pending"] if fast else ["--prefill-exact-fp16"])]


def prepare(a):
    a.out.mkdir(parents=True, exist_ok=True)
    for tokens in BANDS:
        name = f"b{tokens // 1024}"
        window_dir = a.windows.resolve() / name
        provenance = read_json(window_dir / "provenance.json")
        classes = read_json(window_dir / "classes.json")
        documents = read_json(window_dir / "documents.json")
        rows = provenance["head_rows"]
        if (provenance["tokens"] != tokens or classes.keys() != documents.keys()
                or not classes or not all(NAME.fullmatch(case) for case in classes)
                or min(provenance["scored_rows_per_class"].values()) < MIN_ROWS):
            raise ValueError(f"{name}: insufficient or inconsistent held-out evidence")
        band_out = a.out.resolve() / name
        command = shlex.join([sys.executable, str(Path(__file__).resolve()), "capture",
                              "--binary", str(a.binary.resolve()), "--model", str(a.model.resolve()),
                              "--windows", str(window_dir), "--timeout", str(a.timeout)])
        command += " --case {case} --arm {arm} --out {out}"
        spec = {"schema": "strix-promotion-band/v1", "id": f"qwen-hip-o070-{name}",
                "source": "long-heldout", "lever": "prefill_f16wmma", "tier": "fast", "phase": "prefill",
                "device": "gfx1151", "contexts": [tokens, tokens], "lanes": [1, 1], "noise": 0,
                "revision": a.revision, "out": str(band_out),
                "capture": {"format": "spool-tail", "head_rows": rows, "cases": list(classes),
                            "classes": classes, "documents": documents,
                            "manifest": str(window_dir / "windows.tsv"), "commands": dict.fromkeys(ARMS, command),
                            "arms": {"ref": "REF", "null": ["NULL"], "null_free": "NULLF",
                                     "cand": "FAST", "cand_free": "FASTF"}},
                "execution": {"binary": str(a.binary.resolve()), "pack": str(a.model.resolve()),
                                                 "configs": {"reference": {"argv": capture_args(tokens, False), "STRIX_MTP": "0"},
                                          "candidate": {"argv": capture_args(tokens, True), "STRIX_MTP": "0"}},
                              "controls": {"NULL": "stderr", "NULLF": "stderr"}}}
        write_json(a.out / f"{name}.json", spec)


def capture(a):
    provenance = read_json(a.windows / "provenance.json")
    tokens, rows = provenance["tokens"], provenance["head_rows"]
    window = provenance["windows"][a.case]
    ids = a.windows / f"{a.case}.ids"
    if ids_sha(read_ids(ids)) != window["ids_sha256"]:
        raise ValueError(f"{a.case}: prompt differs from the cut receipt")
    logits, routes = a.out / "logits", a.out / "routes"
    for directory in (logits, routes):
        directory.mkdir(parents=True, exist_ok=True)
    target = logits / f"{a.case}.{a.arm}.bin"
    temp = target.with_suffix(".bin.partial")
    reference_route = routes / f"{a.case}.REF.rte"
    arm_route = routes / f"{a.case}.{a.arm}.rte"
    positions = logits / f"{a.case}.{a.arm}.positions"
    positions.write_text("".join(f"{i}\n" for i in range(tokens - rows, tokens - 1)), encoding="ascii")
    environment = {"STRIX_MTP": "0"}
    if a.arm in ("NULL", "NULLF"):
        environment["STRIX_MOE_ROUTE_NULL"] = "0:1"
    if a.arm in ("NULL", "FAST"):
        if not reference_route.is_file():
            raise ValueError(f"{a.case}: reference route file is missing")
        environment["STRIX_MOE_ROUTES_IN"] = str(reference_route)
    else:
        environment["STRIX_MOE_ROUTES_OUT"] = str(arm_route)
    fast = a.arm.startswith("FAST")
    args = [str(a.binary), str(a.model), "--prompt-ids", str(ids), *capture_args(tokens, fast),
            "--teacher-logits-file", str(temp), "--teacher-logits-rows", str(positions)]
    # promote.py captures stderr for its route witness and leaves stdout for the engine receipt.
    proc = subprocess.run(args, env=clean_env(environment), stdout=subprocess.PIPE,
                          text=True, timeout=a.timeout, check=True)
    (a.out / "log").mkdir(exist_ok=True)
    (a.out / "log" / f"{a.case}.{a.arm}.stdout").write_text(proc.stdout, encoding="utf-8")
    receipt = json.loads(proc.stdout)
    if (receipt.get("teacher_forced_route") != "tiled-known-prefix-prefill"
            or receipt.get("teacher_forced_tiled_rows_numerical_profile") != (FAST if fast else EXACT)
            or receipt.get("teacher_forced_tiled_input_rows") != tokens
            or receipt.get("teacher_logits_rows") != rows - 1
            or not receipt.get("known_prefix_routed_expert_union_dispatches", 0)):
        raise ValueError(f"{a.case}.{a.arm}: wrong tiled prefill, expert union or selected-logit receipt")
    temp.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    setup = sub.add_parser("prepare")
    setup.add_argument("--revision", required=True)
    run = sub.add_parser("capture")
    run.add_argument("--case", required=True)
    run.add_argument("--arm", choices=ARMS, required=True)
    for command in (setup, run):
        for name in ("binary", "model", "windows", "out"):
            command.add_argument("--" + name, type=Path, required=True)
        command.add_argument("--timeout", type=int, default=1200)
    args = parser.parse_args()
    try:
        (prepare if args.command == "prepare" else capture)(args)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
