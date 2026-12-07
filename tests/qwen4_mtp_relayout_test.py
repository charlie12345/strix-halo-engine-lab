#!/usr/bin/env python3
"""Host test of tools/qwen4/mtp_relayout.py on synthetic GGUF files (no model needed).

Invariant: the output has the TEMPLATE census (names, order, types, dims) and metadata (bar general.source), and every
tensor's bytes are exactly the PUBLISHED bytes it maps to (a fused down_inject splits by whole rows: down rows first,
then inject rows); anything that would need a value change (norm re-base) or has no place in the census is refused."""
import os, struct, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "tools", "qwen4"))
import mtp_relayout as R  # noqa: E402
from gguf_join import Header, Refused  # noqa: E402
from qwen4_join_test import kv_str, kv_u32, rnd, s, write_part  # noqa: E402

W = 64  # row width: two Q8_0 blocks (68 bytes per row)
RB = W // 32 * 34


def kv_bool(k, v):
    return s(k) + struct.pack("<IB", 7, 1 if v else 0)


def f32(vals):
    return struct.pack("<%df" % len(vals), *vals)


def norm(mean):
    return f32([mean + 0.01 * i for i in range(W)])


def files(d, shift=0.0, extra=None, shared=True, down_rows=6, bad_dims=False):
    tpl, pub = os.path.join(d, "tpl.gguf"), os.path.join(d, "pub.gguf")
    meta = [kv_str("general.architecture", "qwen4exp"), kv_str("general.source", "convert.py"),
            kv_u32("qwen4exp.block_count", 2)] + ([kv_bool("qwen4exp.nextn_shared_target_tensors", True)] if shared else [])
    write_part(tpl, meta, [
        ("blk.2.attn_q.weight", 8, [W, 3], rnd(3 * RB, "old-q")),
        ("blk.2.hc_attn_down.weight", 8, [W, 6], rnd(6 * RB, "old-d")),
        ("blk.2.hc_attn_inject.weight", 8, [W, 2], rnd(2 * RB, "old-i")),
        ("blk.2.hc_attn_norm.weight", 0, [W], norm(1.5)),
        ("blk.2.nextn.enorm.weight", 0, [W], norm(0.2)),
    ])
    pub_tensors = [
        ("output.weight", 8, [W, 4], rnd(4 * RB, "out")),
        ("token_embd.weight", 8, [W, 4], rnd(4 * RB, "emb")),
        ("blk.2.attn_q.weight", 8, [W, 4 if bad_dims else 3], rnd((4 if bad_dims else 3) * RB, "new-q")),
        ("blk.2.hc_attn_down_inject.weight", 8, [W, down_rows + 2], rnd((down_rows + 2) * RB, "new-di")),
        ("blk.2.hc_attn_norm.weight", 0, [W], norm(1.45 + shift)),
        ("blk.2.nextn.enorm.weight", 0, [W], norm(0.21 + shift)),
    ] + (extra or [])
    write_part(pub, [kv_str("general.architecture", "qwen4exp"), kv_str("general.quantized_by", "x")], pub_tensors)
    return tpl, pub, {t[0]: t[3] for t in pub_tensors}


def tensor_bytes(path, h, name):
    t = next(x for x in h.tensors if x["name"] == name)
    with open(path, "rb") as f:
        f.seek(h.data_start + t["offset"])
        return f.read(t["nbytes"])


def refused(fn):
    try:
        fn()
    except Refused as e:
        return str(e)
    raise AssertionError("expected a refusal")


def main():
    with tempfile.TemporaryDirectory() as d:
        tpl, pub, src = files(d)
        out = os.path.join(d, "out.gguf")
        summary = R.write(pub, tpl, out, os.path.join(d, "r.json"))
        o, t = Header(out), Header(tpl)
        assert [(x["name"], x["type"], x["dims"]) for x in o.tensors] == [(x["name"], x["type"], x["dims"]) for x in t.tensors]
        assert [k for k, *_ in o.kv] == [k for k, *_ in t.kv], "metadata keys and order are the template's"
        for (k, _, raw, v), (k2, _, raw2, _) in zip(o.kv, t.kv):
            assert (raw == raw2) == (k != "general.source"), k
        assert "mtp_relayout.py" in o.meta("general.source")
        di = src["blk.2.hc_attn_down_inject.weight"]
        assert tensor_bytes(out, o, "blk.2.hc_attn_down.weight") == di[:6 * RB], "down = the first rows"
        assert tensor_bytes(out, o, "blk.2.hc_attn_inject.weight") == di[6 * RB:], "inject = the rows after down"
        for name in ("blk.2.attn_q.weight", "blk.2.hc_attn_norm.weight", "blk.2.nextn.enorm.weight"):
            assert tensor_bytes(out, o, name) == src[name], name
        assert summary["dropped_shared_target_tensors"] == ["output.weight", "token_embd.weight"]
    with tempfile.TemporaryDirectory() as d:  # a +1 norm re-base is a value change: refused
        tpl, pub, _ = files(d, shift=1.0)
        assert "norm convention" in refused(lambda: R.write(pub, tpl, os.path.join(d, "o.gguf")))
    with tempfile.TemporaryDirectory() as d:  # unknown published tensor: no place in the census
        tpl, pub, _ = files(d, extra=[("blk.2.mystery.weight", 0, [W], norm(0.0))])
        assert "no place" in refused(lambda: R.write(pub, tpl, os.path.join(d, "o.gguf")))
    with tempfile.TemporaryDirectory() as d:  # the head copies are dropped only when the template borrows the target's
        tpl, pub, _ = files(d, shared=False)
        msg = refused(lambda: R.write(pub, tpl, os.path.join(d, "o.gguf")))
        assert "output.weight" in msg or "token_embd.weight" in msg, msg
    with tempfile.TemporaryDirectory() as d:  # fused row count must equal down + inject
        tpl, pub, _ = files(d, down_rows=5)
        assert "rows" in refused(lambda: R.write(pub, tpl, os.path.join(d, "o.gguf")))
    with tempfile.TemporaryDirectory() as d:  # same name, other dims
        tpl, pub, _ = files(d, bad_dims=True)
        assert "differ" in refused(lambda: R.write(pub, tpl, os.path.join(d, "o.gguf")))
    print("qwen4_mtp_relayout_test: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
