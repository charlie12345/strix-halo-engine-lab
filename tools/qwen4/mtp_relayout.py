#!/usr/bin/env python3
"""Re-lay a published Qwen4 MTP GGUF into the engine's MTP sidecar census, losslessly.

The engine binds an MTP sidecar only in the closed census of src/qwen35/mtp/mtp_sidecar_binding.cpp specs() (the
form tools/qwen4/convert.py --mtp-out writes). A published MTP GGUF of the same release can carry the same weights in
another packaging; this tool maps it onto a TEMPLATE sidecar (any engine sidecar of the same model, e.g. an earlier
convert.py --mtp-out output) by byte copy only, no dequantise / requantise:
  - metadata: every key/value entry of TEMPLATE copied byte for byte (architecture, geometry, rope, tokenizer and the
    `nextn_shared_target_tensors` flag), except `general.source`, which names this re-layout;
  - tensors: TEMPLATE's tensor infos in TEMPLATE's order; each tensor's data bytes come from PUBLISHED:
      * same name, same ggml type and dimensions: copied unchanged;
      * `P_down.weight` / `P_inject.weight` from a fused `P_down_inject.weight` (rows = down rows then inject rows,
        same row width and type): a whole-row byte slice, so each part keeps its exact quantised blocks;
  - PUBLISHED tensors left over are refused, except `token_embd.weight` / `output.weight` when TEMPLATE declares the
    shared target tensors (the engine borrows the target's embedding and head at load);
  - norm convention: a 1-D F32 tensor whose mean differs from TEMPLATE's by >= 0.5 is refused (a +1 re-base applied
    by one converter and not the other moves the mean by 1; a fine-tune of the same weights does not).
The receipt (JSON) lists every tensor with its source name, row range and the sha256 of its bytes, read back from OUT.

  python tools/qwen4/mtp_relayout.py PUBLISHED.gguf TEMPLATE.gguf OUT.gguf [--receipt OUT.json] [--plan-only]
"""
import argparse, hashlib, json, os, struct, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gguf_join import GEOMETRY, Header, Refused, pad  # noqa: E402

SOURCE_KEY = "general.source"
SHARED_KEY_SUFFIX = ".nextn_shared_target_tensors"
SHARED_TARGET_TENSORS = ("token_embd.weight", "output.weight")
FUSED_PARTS = (("_down.weight", 0), ("_inject.weight", 1))
NORM_MEAN_LIMIT = 0.5


def row_bytes(t):
    be, bb = GEOMETRY[t["type"]]
    return t["dims"][0] // be * bb


def rows_of(t):
    n = 1
    for d in t["dims"][1:]:
        n *= d
    return n


def kv_string(key, value):
    k, v = key.encode("utf-8"), value.encode("utf-8")
    return struct.pack("<Q", len(k)) + k + struct.pack("<I", 8) + struct.pack("<Q", len(v)) + v


def f32_mean(path, data_start, t):
    with open(path, "rb") as f:
        f.seek(data_start + t["offset"])
        b = f.read(t["nbytes"])
    vals = struct.unpack("<%df" % (len(b) // 4), b)
    return sum(vals) / len(vals)


def plan(published, template):
    pub, tpl = Header(published), Header(template)
    if pub.alignment != tpl.alignment:
        raise Refused("PUBLISHED and TEMPLATE disagree on the alignment")
    by_name = {t["name"]: t for t in pub.tensors}
    used, items = set(), []
    for t in tpl.tensors:
        src, r0 = by_name.get(t["name"]), 0
        if src is None:
            for suffix, part in FUSED_PARTS:
                if not t["name"].endswith(suffix):
                    continue
                fused_name = t["name"][:-len(suffix)] + "_down_inject.weight"
                sibling_name = t["name"][:-len(suffix)] + FUSED_PARTS[1 - part][0]
                fused, sibling = by_name.get(fused_name), next((x for x in tpl.tensors if x["name"] == sibling_name), None)
                if fused is None or sibling is None:
                    break
                if (len(fused["dims"]) != 2 or fused["type"] != t["type"] or sibling["type"] != t["type"] or
                        fused["dims"][0] != t["dims"][0] or sibling["dims"][0] != t["dims"][0] or len(t["dims"]) != 2 or
                        len(sibling["dims"]) != 2):
                    raise Refused("fused %s does not split into %s by whole rows" % (fused_name, t["name"]))
                down, inject = (t, sibling) if part == 0 else (sibling, t)
                if rows_of(down) + rows_of(inject) != rows_of(fused):
                    raise Refused("fused %s has %d rows, the template parts %d + %d"
                                  % (fused_name, rows_of(fused), rows_of(down), rows_of(inject)))
                src, r0 = fused, (0 if part == 0 else rows_of(down))
                break
        if src is None:
            raise Refused("PUBLISHED has no source for template tensor " + t["name"])
        if src["name"] == t["name"] and (src["type"] != t["type"] or src["dims"] != t["dims"]):
            raise Refused("%s: type/dims %d %s differ from the template's %d %s"
                          % (t["name"], src["type"], src["dims"], t["type"], t["dims"]))
        if t["type"] == 0 and len(t["dims"]) == 1:
            dm = abs(f32_mean(published, pub.data_start, src) - f32_mean(template, tpl.data_start, t))
            if dm >= NORM_MEAN_LIMIT:
                raise Refused("%s: mean differs from the template's by %.3f (norm convention, e.g. +1 re-base)"
                              % (t["name"], dm))
        used.add(src["name"])
        rb = row_bytes(t)
        items.append({"name": t["name"], "type": t["type"], "dims": t["dims"], "nbytes": t["nbytes"],
                      "source": src["name"], "rows": [r0, r0 + rows_of(t)],
                      "src_offset": pub.data_start + src["offset"] + r0 * rb})
    shared = any(k.endswith(SHARED_KEY_SUFFIX) and v == 1 for k, _, _, v in tpl.kv)
    for t in pub.tensors:
        if t["name"] in used:
            continue
        if not (shared and t["name"] in SHARED_TARGET_TENSORS):
            raise Refused("PUBLISHED tensor %s has no place in the template census" % t["name"])
    source = kv_string(SOURCE_KEY, "published MTP GGUF %s re-laid by tools/qwen4/mtp_relayout.py"
                       % os.path.basename(published))
    kv = [(k, source if k == SOURCE_KEY else raw) for k, _, raw, _ in tpl.kv]
    if all(k != SOURCE_KEY for k, _ in kv):
        kv.append((SOURCE_KEY, source))
    off = 0
    for it in items:
        off += pad(off, tpl.alignment)
        it["out_offset"] = off
        off += it["nbytes"]
    dropped = sorted(t["name"] for t in pub.tensors if t["name"] not in used)
    return pub, tpl, kv, items, off, dropped


def write(published, template, out, receipt_path=None, plan_only=False):
    pub, tpl, kv, items, data_bytes, dropped = plan(published, template)
    a = tpl.alignment
    head = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(items), len(kv)))
    for _, raw in kv:
        head += raw
    for it in items:
        name = it["name"].encode("utf-8")
        head += struct.pack("<Q", len(name)) + name + struct.pack("<I", len(it["dims"]))
        head += struct.pack("<%dQ" % len(it["dims"]), *it["dims"]) + struct.pack("<IQ", it["type"], it["out_offset"])
    head += b"\0" * pad(len(head), a)
    total = len(head) + data_bytes
    summary = {"tool": "tools/qwen4/mtp_relayout.py", "published": os.path.basename(published),
               "published_bytes": pub.size, "template": os.path.basename(template), "tensors": len(items),
               "kv": len(kv), "alignment": a, "dropped_shared_target_tensors": dropped,
               "out": os.path.basename(out), "out_bytes": total}
    if plan_only:
        print(json.dumps(summary))
        return summary
    if os.path.abspath(out) in (os.path.abspath(published), os.path.abspath(template)):
        raise Refused("OUT must not be an input")
    rows = []
    with open(out, "wb") as w, open(published, "rb") as src:
        w.write(head)
        for it in items:
            w.write(b"\0" * (len(head) + it["out_offset"] - w.tell()))
            src.seek(it["src_offset"])
            left, hs = it["nbytes"], hashlib.sha256()
            while left:
                chunk = src.read(min(left, 64 << 20))
                if not chunk:
                    raise Refused("PUBLISHED truncated at " + it["name"])
                hs.update(chunk)
                w.write(chunk)
                left -= len(chunk)
            rows.append({"name": it["name"], "source": it["source"], "rows": it["rows"], "type": it["type"],
                         "dims": it["dims"], "bytes": it["nbytes"], "sha256": hs.hexdigest()})
    o = Header(out)
    if [(t["name"], t["type"], t["dims"]) for t in o.tensors] != [(t["name"], t["type"], t["dims"]) for t in tpl.tensors]:
        raise Refused("read-back tensor list differs from the template census")
    with open(out, "rb") as f:
        for t, r in zip(o.tensors, rows):
            f.seek(o.data_start + t["offset"])
            hs, left = hashlib.sha256(), t["nbytes"]
            while left:
                chunk = f.read(min(left, 64 << 20))
                hs.update(chunk)
                left -= len(chunk)
            if hs.hexdigest() != r["sha256"]:
                raise Refused("read-back bytes differ for " + t["name"])
    summary["read_back"] = "template census; every tensor byte-identical to its published rows"
    summary["tensor_rows"] = rows
    if receipt_path:
        with open(receipt_path, "w") as f:
            json.dump(summary, f, indent=1)
    print("mtp_relayout: %d tensors (%d dropped shared target tensors) -> %s (%d bytes), read back byte-identical"
          % (len(rows), len(dropped), out, total))
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("published")
    ap.add_argument("template")
    ap.add_argument("out")
    ap.add_argument("--receipt")
    ap.add_argument("--plan-only", action="store_true")
    args = ap.parse_args(argv)
    try:
        write(args.published, args.template, args.out, args.receipt, args.plan_only)
    except Refused as e:
        print("mtp_relayout: refused: %s" % e, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
