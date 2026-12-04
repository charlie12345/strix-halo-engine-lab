#!/usr/bin/env python3
"""tools/qwen4/convert.py + hf_tokenizer.py on a synthetic release: every engine tensor is the named release tensor in
the engine's order (tiled GDN value heads, split HC down/inject, gate|up experts, q|k indexer, [embedding | hidden]
MTP fusion, +1 norm gains, numeric PLE shard order), the packs agree, the tokenizer merge rule, and the refusals."""
import base64
import json
import os
import struct
import sys
import tempfile

try:
    import numpy as np
except ImportError:  # the converter needs numpy; CTest reads 77 as skipped
    print("SKIP qwen4 convert tests: numpy is not installed")
    sys.exit(77)

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "tools", "qwen4"))
import convert as cv  # noqa: E402
import hf_tokenizer as ht  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, "tools", "weight"))
import ggml_ref_quant as gq_quant  # noqa: E402

base = cv.base
LM = cv.LM


def read_gguf(path):
    """metadata dict and tensors name -> (ggml type, torch-order shape, raw bytes)."""
    data = open(path, "rb").read()
    pos = [0]

    def take(fmt):
        v = struct.unpack_from("<" + fmt, data, pos[0])
        pos[0] += struct.calcsize("<" + fmt)
        return v[0] if len(v) == 1 else v

    def s():
        n = take("Q")
        v = data[pos[0]:pos[0] + n].decode("utf-8")
        pos[0] += n
        return v

    scal = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def val(t):
        if t == 8:
            return s()
        if t == 9:
            et, n = take("I"), take("Q")
            return [val(et) for _ in range(n)]
        return take(scal[t])
    assert data[:4] == b"GGUF"
    pos[0] = 4
    _, nt, nkv = take("I"), take("Q"), take("Q")
    meta = {}
    for _ in range(nkv):
        k = s()
        meta[k] = val(take("I"))
    infos = []
    for _ in range(nt):
        name = s()
        nd = take("I")
        ne = [take("Q") for _ in range(nd)]
        infos.append((name, take("I"), tuple(reversed(ne)), take("Q")))
    start = (pos[0] + 31) // 32 * 32
    tensors = {}
    for name, ty, shape, off in infos:
        n = cv.nbytes(shape, ty)
        tensors[name] = (ty, shape, data[start + off:start + off + n])
    return meta, tensors


def f32_of(t):
    ty, shape, raw = t
    if ty == cv.GGML_F32:
        return np.frombuffer(raw, np.float32).reshape(shape)
    if ty == cv.GGML_BF16:
        return base.as_f32(np.frombuffer(raw, np.uint16).reshape(shape))
    q = np.frombuffer(raw, np.uint8).reshape(-1, 34)
    d = q[:, :2].copy().view(np.float16).astype(np.float32)
    return (q[:, 2:].view(np.int8).astype(np.float32) * d).reshape(shape)


def check(ok, what):
    if not ok:
        raise AssertionError(what)


def test_layout(tmp):
    hf = os.path.join(tmp, "hf")
    tc = cv.synthetic_hf(hf)
    st = base.SafeTensors(hf)
    R = lambda n: base.as_f32(st.read(n))  # noqa: E731
    out, mtp = os.path.join(tmp, "m.gguf"), os.path.join(tmp, "mtp.gguf")
    rec = cv.convert(hf, out, "bf16", mtp, os.path.join(tmp, "r.json"))
    meta, T = read_gguf(out)
    G = lambda n: f32_of(T[n])  # noqa: E731
    check(meta["general.architecture"] == "qwen4exp" and meta["qwen4exp.block_count"] == 4, "main header")
    check(meta["qwen4exp.attention.recurrent_layers"] == [True, True, True, False], "recurrent layers")
    check(meta["tokenizer.ggml.pre"] == "qwen4", "pre name")
    check(meta["qwen4exp.ple.layers"] == [1] and meta["qwen4exp.ple.layer_multipliers"] == [3, 5, 7], "ple meta")
    tt = meta["tokenizer.ggml.token_type"]
    n_base = 296
    check(tt[n_base:n_base + 4] == [3, 3, 3, 4] and tt[n_base + 4] == 5, "special types (fim user-defined)")
    # GDN tiled value heads
    perm, vrows = cv.tiled(tc)
    check(list(perm) == [0, 2, 1, 3], "tiled perm 4 v heads / 2 k heads")
    g = LM + "layers.0.linear_attn."
    qkv = R(g + "in_proj_qkv.weight")
    check(np.array_equal(G("blk.0.attn_qkv.weight")[:64], qkv[:64]), "q,k rows unchanged")
    check(np.array_equal(G("blk.0.attn_qkv.weight")[64:], qkv[64:][vrows]), "v rows tiled")
    check(np.array_equal(G("blk.0.attn_qkv.weight")[64 + 16:64 + 32], qkv[64 + 32:64 + 48]), "v head 1 = release 2")
    check(np.array_equal(G("blk.0.attn_gate.weight"), R(g + "in_proj_z.weight")[vrows]), "z tiled")
    check(np.array_equal(G("blk.0.ssm_beta.weight"), R(g + "in_proj_b.weight")[perm]), "beta tiled")
    check(np.array_equal(G("blk.0.ssm_alpha.weight"), R(g + "in_proj_a.weight")[perm]), "alpha tiled")
    check(np.array_equal(G("blk.0.ssm_out.weight"), R(g + "out_proj.weight")[:, vrows]), "out columns tiled")
    check(np.array_equal(G("blk.0.ssm_conv1d.weight")[64:], R(g + "conv1d.weight")[64:, 0][vrows]), "conv tiled")
    check(np.array_equal(G("blk.0.ssm_a"), (-np.exp(R(g + "A_log").astype(np.float64))).astype(np.float32)[perm]),
          "ssm_a = -exp(A_log) tiled")
    check(np.array_equal(G("blk.0.ssm_dt.bias"), R(g + "dt_bias")[perm]), "dt tiled")
    check(np.array_equal(G("blk.0.ssm_norm.weight"), R(g + "norm.weight")), "gated norm gain as stored")
    # HC split + norms
    hcp = LM + "layers.2.mlp_hyper_connection."
    check(np.array_equal(G("blk.2.hc_ffn_down.weight"), R(hcp + "input_mix_weight_down.weight")), "hc down")
    check(np.array_equal(G("blk.2.hc_ffn_inject.weight"), R(hcp + "block_inject_weight.weight")), "hc inject")
    check(np.array_equal(G("blk.2.hc_ffn_norm.weight"), R(hcp + "hc_norm.weight") + 1), "hc norm +1")
    check("output_hc_inject.weight" not in T and "output_hc_down.weight" in T, "output mix has no inject")
    # MoE
    gu = R(LM + "layers.3.mlp.experts.gate_up_proj")
    check(np.array_equal(G("blk.3.ffn_gate_exps.weight"), gu[:, :32]), "expert gate = first half")
    check(np.array_equal(G("blk.3.ffn_up_exps.weight"), gu[:, 32:]), "expert up = second half")
    check(G("blk.3.ffn_gate_inp_shexp.weight").shape == (tc["hidden_size"],), "shared gate is a vector")
    # attention + indexer
    a = LM + "layers.3.self_attn."
    qk = R(a + "indexer.index_qk_proj.weight")
    check(np.array_equal(G("blk.3.indexer.q_proj.weight"), qk[:64]) and
          np.array_equal(G("blk.3.indexer.k_proj.weight"), qk[64:]), "indexer q|k")
    check(T["blk.3.indexer.q_proj.weight"][0] == cv.GGML_BF16, "indexer stays BF16")
    check(np.array_equal(G("blk.3.attn_q_norm.weight"), R(a + "q_norm.weight") + 1), "q norm +1")
    check("blk.0.attn_q.weight" not in T and "blk.3.attn_qkv.weight" not in T, "layer kinds")
    # PLE: numeric shard order (shard_10 after shard_9, not after shard_1)
    shards = [R(LM + "layers.1.ple.ple_embedding.ngram_embedding.shard_%d.weight" % i) for i in range(12)]
    check(np.array_equal(G("per_layer_token_embd.weight"), np.concatenate(shards)), "PLE shards in numeric order")
    check(np.array_equal(G("blk.1.ple_norm_conv.weight"), R(LM + "layers.1.ple.norm_conv.weight") + 1), "ple +1")
    check("blk.0.ple_key.weight" not in T and "blk.1.ple_key.weight" in T, "PLE on the layer before ple_layer_ids")
    # MTP file
    mm, M = read_gguf(mtp)
    check(mm["qwen4exp.block_count"] == 5 and mm["qwen4exp.nextn_predict_layers"] == 1, "mtp header")
    eh = f32_of(M["blk.4.nextn.eh_proj.weight"])
    hs = tc["hidden_size"]
    check(np.array_equal(eh[:, :hs], R("mtp.fc_embedding.weight")) and np.array_equal(eh[:, hs:], R("mtp.fc_hidden.weight")),
          "eh_proj = [embedding | hidden]")
    check(np.array_equal(f32_of(M["blk.4.nextn.hnorm.weight"]), R("mtp.pre_fc_norm_hidden.weight") + 1), "hnorm +1")
    check(np.array_equal(f32_of(M["token_embd.weight"]), G("token_embd.weight")), "mtp shares the embedding")
    check(rec["skipped_vision"] == 1 and rec["skipped_mtp"] == 0, "receipt skips")
    # Q8_0 pack: same layout, matrices quantized with the shared reference quantizer, gains identical
    out8 = os.path.join(tmp, "m8.gguf")
    cv.convert(hf, out8, "q8_0")
    _, T8 = read_gguf(out8)
    check(set(T8) == set(T), "packs hold the same tensors")
    check(T8["blk.0.attn_qkv.weight"][2] == base.quant_q8_0(G("blk.0.attn_qkv.weight")), "q8_0 = reference quant")
    check(T8["blk.0.ssm_a"][2] == T["blk.0.ssm_a"][2] and T8["per_layer_token_embd.weight"][0] == cv.GGML_BF16,
          "gains and PLE table unchanged by the pack")
    err = np.abs(f32_of(T8["blk.3.ffn_down_exps.weight"]) - G("blk.3.ffn_down_exps.weight")).max()
    check(err < 0.01, "q8_0 dequant close (%g)" % err)
    # Q4_K product pack: routed gate/up Q4_K, down Q5_1, everything else as the q8_0 pack
    out4 = os.path.join(tmp, "m4.gguf")
    cv.convert(hf, out4, "q4_k")
    _, T4 = read_gguf(out4)
    check(T4["blk.0.ffn_gate_exps.weight"][0] == cv.GGML_Q4_K and T4["blk.0.ffn_up_exps.weight"][0] == cv.GGML_Q4_K
          and T4["blk.0.ffn_down_exps.weight"][0] == cv.GGML_Q5_1, "product expert types")
    check(all(T4[n] == T8[n] for n in T8 if "_exps" not in n), "non-expert tensors equal the q8_0 pack")
    gq = gq_quant.dequant_q4_k(T4["blk.0.ffn_gate_exps.weight"][2], 4 * 32, tc["hidden_size"]).reshape(4, 32, -1)
    err4 = np.abs(gq - G("blk.0.ffn_gate_exps.weight")).max()
    check(err4 < 0.06, "q4_k dequant close (%g)" % err4)


def test_refusals(tmp):
    hf = os.path.join(tmp, "hf")
    cv.synthetic_hf(hf)
    st_files = sorted(f for f in os.listdir(hf) if f.endswith(".safetensors"))
    # a stray release tensor (not vision, not mapped) is refused
    extra = os.path.join(hf, "model-extra.safetensors")
    cv._write_st(extra, {LM + "layers.0.unknown.weight": np.zeros((2, 2), np.uint16)})
    try:
        cv.convert(hf, os.path.join(tmp, "x.gguf"), "bf16", plan_only=True)
        raise AssertionError("stray tensor accepted")
    except cv.Refused as e:
        check("no engine tensor" in str(e), "stray refusal message")
    os.remove(extra)
    # a release whose layer kinds differ from the config is refused (a GDN tensor is missing on an attention layer)
    cfg = json.load(open(os.path.join(hf, "config.json")))
    cfg["text_config"]["full_attention_interval"] = 2
    cfg["text_config"]["layer_types"] = ["linear_attention", "full_attention"] * 2
    json.dump(cfg, open(os.path.join(hf, "config.json"), "w"))
    try:
        cv.convert(hf, os.path.join(tmp, "x.gguf"), "bf16", plan_only=True)
        raise AssertionError("missing tensor accepted")
    except cv.Refused as e:
        check("release tensor missing: " + LM + "layers.1.self_attn." in str(e), "missing refusal: %s" % e)
    check(len(st_files) == 2, "synthetic shards")


def test_tokenizer_merge_rule(tmp):
    d = os.path.join(tmp, "tok")
    os.makedirs(d)
    toks = [bytes([b]) for b in range(256)] + [b"ab", b"xyz", b"xy", b"pqr", b"abab"]
    with open(os.path.join(d, "tiktoken.model"), "w") as f:
        for r, t in enumerate(toks):
            f.write("%s %d\n" % (base64.b64encode(t).decode(), r))
    json.dump({"text_config": {"vocab_size": len(toks) + ht.RESERVED_SPECIALS}}, open(os.path.join(d, "config.json"), "w"))
    json.dump({"added_tokens_decoder": {}, "eos_token": None}, open(os.path.join(d, "tokenizer_config.json"), "w"))
    t = ht.build(d)
    bu = ht.byte_unicode()
    m = lambda a, b: "".join(bu[x] for x in a) + " " + "".join(bu[x] for x in b)  # noqa: E731
    # ab: one merge; xyz: no lower-rank pair -> last step of full-vocabulary encoding (xy ranks above xyz);
    # xy: one merge; pqr: no merge at all; abab: ab + ab
    check(t["merges"] == [m(b"a", b"b"), m(b"xy", b"z"), m(b"x", b"y"), m(b"ab", b"ab")], "merge rule %r" % t["merges"])
    check(t["tokens"][len(toks)] == "[PAD%d]" % len(toks) and t["token_type"][len(toks)] == 5, "reserved slots")


def test_ref_quantizers(tmp):
    rng = np.random.default_rng(3)
    x = rng.standard_normal((8, 512)).astype(np.float32)
    x[1] = 0.0  # flat block
    x[2] = np.abs(x[2]) + 1.0  # all positive: min clamps to 0 in Q4_K
    r5 = gq_quant.quant_q5_1(x)
    check(len(r5) == 8 * 16 * 24, "q5_1 size")
    y5 = gq_quant.dequant_q5_1(r5, 8, 512)
    step = (x.reshape(-1, 32).max(1) - x.reshape(-1, 32).min(1)) / 31
    check(np.all(np.abs(y5 - x).reshape(-1, 32).max(1) <= step * 0.52 + 1e-3), "q5_1 within half a step (+ fp16 d, m rounding)")
    r4 = gq_quant.quant_q4_k(x)
    check(len(r4) == 8 * 2 * 144, "q4_k size")
    y4 = gq_quant.dequant_q4_k(r4, 8, 512)
    check(np.all(y4[1] == 0), "q4_k flat block is zero")
    rel = np.sqrt(((y4 - x) ** 2).mean()) / np.sqrt((x ** 2).mean())
    check(rel < 0.12, "q4_k relative rms error %g" % rel)
    # the searched scale is never worse than the plain min/max scale (weighted error, per sub-block)
    X = x.reshape(-1, 32)
    W = np.sqrt((X * X).sum(1) / 32)[:, None] + np.abs(X)
    sc, mn, L = gq_quant._make_qkx2(X, W)
    lo = np.minimum(X.min(1), 0)
    rng_ = np.where(X.max(1) > lo, X.max(1) - lo, 1)
    L0 = np.clip(np.rint(15 / rng_[:, None] * (X - lo[:, None])), 0, 15)
    e0 = (W * (rng_[:, None] / 15 * L0 + lo[:, None] - X) ** 2).sum(1)
    e1 = (W * (sc[:, None] * L - mn[:, None] - X) ** 2).sum(1)
    check(np.all(e1 <= e0 + 1e-4), "make_qkx2 search does not lose to its start")


def test_golden_compare(tmp):
    import golden_compare as gc
    g = {"gen": [5, 6, 7, 8], "steps": [{"margin": 1.0}, {"margin": 0.01}, {"margin": 2.0}, {"margin": 2.0}]}
    check(gc.compare(g, [5, 6, 7, 8], 0.05)["cls"] == "equal", "equal ids")
    r = gc.compare(g, [5, 9, 1, 1], 0.05)
    check(r["cls"] == "near-tie" and r["ok"] and r["first_diff"] == 1, "divergence at a near tie passes")
    r = gc.compare(g, [5, 6, 9, 8], 0.05)
    check(r["cls"] == "DIVERGED" and not r["ok"] and r["match"] == 2, "confident divergence fails")
    check(not gc.compare(g, [5, 6], 0.05)["ok"], "short output fails")


def main():
    for fn in (test_golden_compare, test_ref_quantizers, test_layout, test_refusals, test_tokenizer_merge_rule):
        with tempfile.TemporaryDirectory() as tmp:
            fn(tmp)
        print("PASS", fn.__name__)
    print("qwen4 convert tests: PASS")


if __name__ == "__main__":
    main()
