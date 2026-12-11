# GLM prefill BF16 wire

`STRIX_GLM_PF_WIRE_BF16=1` is an explicit-only FAST/TURBO opt-in. It is default OFF in every tier and has no native
qualification or timing claim yet. EXACT refuses it through the shared profile resolver.

## What changes

The TP2 sequence-parallel prefill sends two message classes per sublayer: the all-gather (AG) of the normalized rows
and the reduce-scatter (RS) of the projection partials. With the switch on, both travel as BF16 images, rounded to
nearest even by the shared xport codec (`ExchangeFormat::bf16`, identity `rne-v1`):

- **AG.** The owner packs its normalized rows into the coherent BF16 image; the transport writes the peer rows beside
  them. Owner and peer rows are both widened from their images, so the two ranks project the same full-row image.
- **RS.** The peer rows of the partial are packed straight into the channel's TX slot (`hip::send_packed`, the pack
  kernel's last block publishes; no staging copy). Each row is summed only by its owner. The owner rounds its own
  term in place (`hip::enqueue_round<bf16>`, only the owner half of the tile) and widens the peer's image, so every
  row sum is `rne(rank 0) + rne(rank 1)` whichever rank owns it and whatever the tile layout. Peer rows of the local
  partial are never read again and are not touched.
- **Final hidden gathers stay FP32.** The gathers that feed the LM head, the MTP prompt cache (layer-45 teacher forcing)
  and the drafter seed pass `pair::NormImage::fp32` explicitly, as do the score-dump and grouped-prompt gathers. The
  residual materialization of the last row also keeps its FP32 contract. Decode therefore sees the same hidden
  precision as before; only the trunk's per-layer exchanges are rounded.

An independent wire plan refuses a mismatched FP32 peer. The pack and round kernels count finite overflows in one
shared counter. Each layer range clears it on entry and reads it after its existing exit synchronization (no extra
side-queue synchronization), then clears it again, so a counted overflow fails that prefill only; a serving engine
continues with the next request.

## Cost

The coherent AG image costs 2 bytes per full-row element and the widened RS peer image 4; admission includes both in
the sequence-parallel workspace. The rings keep FP32 capacity because the final hidden gathers are FP32. Each AG/RS
payload is half its FP32 bytes; for 2,048 rows of width 4,096 that is 16 MiB rather than 32 MiB. This is a byte-count
calculation, not measured bandwidth or throughput.

## Identity and qualification

The policy has the versioned identity `glm-pf-wire-bf16-v1`, no automatic tier value and no ladder row. It is an
additive profile row: at its builtin value it is left out of the pair fingerprint and of ladder keys, so recorded
keys and fingerprints are unchanged while it is off. The rank's prefill identity line composes it with the
arithmetic identity (for example `glm-pf-wmma-x FAST + glm-pf-wire-bf16-v1`).

Before promotion it needs compiler, native execution, FAST gate v2 with MoE route replay and held-out content classes,
MTP acceptance counts on at least 20 prompts of distinct classes, and complete-workload ABAB evidence (prefill plus
at least 256 MTP decode tokens). Until then it is not a default in any regime.

Set the switch to `0` (or leave it unset) and restart both ranks to restore the incumbent FP32 messages and
codec-free consumer.

The former `kda_state16` declaration was removed because it never had an execution consumer; no state precision was
changed. Its off value is registered as a retired execution-key entry, so the recorded GLM TURBO key keeps its
literal spelling.

Home: the BF16 codec, `send_packed`, `enqueue_widen` and `enqueue_round` live in the shared xport join family
(`src/xport/exchange_join_hip.hpp`); GLM binds its sequence-parallel exchange and mHC consumer to them. No kernel
family is copied here.
