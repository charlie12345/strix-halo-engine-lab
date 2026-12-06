# Teacher-forced scoring over the tiled prefill

`--teacher-forced-score` (with or without `--teacher-logits-file`) runs on the serial eager route, or on the
tiled known-prefix prefill when the run also selects it:

```
--known-prefix-window --known-prefix-full-rows --known-prefix-prefill-rows T
--known-prefix-output-policy all-rows          (the default; terminal-row and state-only are rejected)
```

plus the usual tiled-prefill budgets (`--known-prefix-workspace-budget-bytes`,
`--known-prefix-host-metadata-budget-bytes`, `--known-prefix-uma-budget-bytes`,
`--known-prefix-host-headroom-bytes`). Any other known-prefix selection with teacher forcing is rejected
at option parsing. `--generate 1` and every other teacher-forced restriction are unchanged. As for any
known-prefix route with a numerical profile, the run states the full v5 organization flags explicitly
(a bare `--numerical-profile` is rejected there); the serial route resolves the same organization
automatically, and both produce the same logits.

## Qualifying the automatic prompt route

Use `--teacher-forced-score=prompt --generate 1` to score the route selected by
the shared prompt resolver for the model, profile and lever settings. Supply
the server's admitted `--context` when comparing its tile policy. The scorer
uses the same block ladder, including merged or balanced blocks, and computes
every row's R1 head. A refusal of automatic admission fails the command.
The `strix-teacher-prompt/v1` stderr receipt records the admitted tile and
the number of tiled and total input rows. A short unpadded suffix can still
be scored by the serial decode path.

For the Qwen prompt MoE WMMA gate, `tools/qwen4/gate_capture.py engine
--native-reference` emits the EXACT recording and null arms and the FAST
replay and free-running arms using the same pack. Set
`STRIX_QWEN_PROMPT_CAPABILITY=1`, `STRIX_QWEN_PROMPT_GROUPED_MOE=1` and
`STRIX_QWEN_PROMPT_MOE_WMMA=1` on all arms for a grouped EXACT reference.
The WMMA switch applies only to admitted FAST or TURBO routes. Pass
`--require-prompt-moe-wmma` to `tools/strix-gate/gate_v2.py qual` with
`--format spool-tail`. The gate requires tiled coverage in the scoring
window, matching tile and row coverage across arms, an execution witness in
both FAST arms, and the normal route-file replay evidence.

Without the switch, FAST and TURBO select the K-quant WMMA envelope by
regime: prompts (or the serving context bound) of at least 8,192 tokens on
a K-quant expert file. `STRIX_QWEN_PROMPT_MOE_WMMA=0` keeps the exact
grouped chain; `=1` forces the envelope at any length. The receipt shows
`moe_wmma=kquant-f16-fast-auto-8k` for the automatic choice. H32 IQ4_NL
experts stay an explicit opt-in; with the switch on, their prefill union
admits the type 201 triplet and runs the FP16 H32 grouped form, and any
row set the envelope declines takes the per-token wave rows.

The `moe_route_bf16` request (`--prefill-moe-route-bf16`,
`STRIX_QPF2K_MOE_ROUTE_BF16`, on by default in the FAST profile row) also
covers this envelope: its down stores the slot dots as BF16 (2 bytes per
value instead of 4) and the ordered merge reads them with the same slot
order and FP32 chain. The effective configuration reports
`prompt_moe_kquant_route16`, and the prefill identity carries the storage.
The BF16 code operand keeps the FP32 image.

On the same capability prompt route, `STRIX_QWEN_CAPABILITY_PROMPT_F16=1`
under FAST or TURBO runs the
dense projections (GDN in/out, QSA q|k|v/out, shared expert) on the FP16
WMMA forms (`launch_dense_f16`, or its same-bits `STRIX_QPF2K_DENSE` tiled
form) for each family whose widths those kernels take and whose sites reach
them without dense A8 (the QSA output needs the decode wave8 Q8_0 output
organization). An engaged family runs FP16 on every whole 32-row group of the
prompt at any row count, independent of `STRIX_QPF2K_DENSE` and the dense A8
row width; the 8..24-row remainder keeps the exact rows, as in the fast
prefill profile. HC is admitted only for a geometry the HC launcher compiles
WMMA forms for, and the launcher gates it at run time (fast path: split-K +
lane-chain wide rows; prompt-only geometry: Q8_0 packs and the out16 or
output-2 WMMA output). EXACT and quality never take it. The `qwen prompt
capability` stderr line and the `qwen.capability_prompt_f16` route-receipt
lever list every family as `engaged`, `launcher-gated:<gate>` (HC) or
`declined:<reason>`; the arithmetic has its own profile-pair identity.

With a capability HC family admitted, `STRIX_PREFILL_HC_INJECT_NORM=1`
requests the fused MoE combine, residual injection and next HC RMS normalization.
It defaults to 0. The fused kernel writes the BF16 residual streams and FP32
normalized rows for the existing down, injection-dot and up forms. The owner
provides stream-local scratch when the arena's workspace overlaps a live
input. It submits the separate launches for small or nonuniform chunks, observable
intermediate steps, unavailable scratch, other norm forms and split or segmented
prefill. Device identity and launch-time qualification are pending.

## Execution

- Every complete T-row block runs with every row's LM head (no block is headless). The head of a block
  runs as the multi-row prefetch Q8_0 head in packs of eight rows when the serial head is the prefetch
  Q8_0 head (`--prefetch-q8-lm-head`, resolved by the automatic profile): one weight read per pack, and
  per row the leaf products, lane tree and local tree of the R1 head, so every row's logits are the R1
  head's bits. Other heads keep the R1 launcher per row. The receipt names the choice
  (`teacher_forced_tiled_lm_head`).
- After a block commits, its T full FP32 rows are downloaded with one strided copy from the block arena
  (the logits stripes already exist there; no device memory is added) into one pinned host staging
  buffer of T x vocabulary floats, retained for the run and counted in the prefill runtime payload. No
  prompt-sized buffer exists on either side.
- The rows are scored like serial rows: full-vocabulary finiteness check and the same requested-logprob
  arithmetic (`compute_requested_logprobs`, shared with the serial consumer). Rows are scored in parallel
  host threads; each row's arithmetic is unchanged. They are appended to the score ledger in position
  order before the next block starts; the block's spool append (position order, one writer) runs on a
  background thread while the next block computes, and is drained before the staging buffer is
  overwritten, before any serial row and before the receipt. A final teacher input inside a block
  completes the spool without a row. `STRIX_PREFILL_TIMING=1` prints the download, scoring and spool
  times of every block.
- The unpadded suffix (fewer than T inputs) runs as serial rows through the same consumer as the serial
  route.

The logits file and the `requested_logprobs_rows` have exactly the serial route's format, order and footer
(`TMLLOG01`/`TMLEOF01`, see the teacher-forced section of
[optimization-profile.md](../decode/optimization-profile.md)).

## Numerical profiles

Rows of complete blocks carry the arithmetic of the prefill profile (`--prefill-numerical-profile`, default
`--numerical-profile`); serial suffix rows carry the decode profile, as on every tiled route (see
[prefill-numerical-profile.md](prefill-numerical-profile.md)). With a single profile the two are the same.
With a split pair a file holds both unless T divides the number of inputs. The receipt records
`teacher_forced_route`, `teacher_forced_tiled_input_rows`, `teacher_forced_serial_input_rows`,
`teacher_forced_tiled_rows_numerical_profile` and `teacher_forced_serial_rows_numerical_profile`, next to
the existing prefill/decode profile identities.

## Exactness

On the bit-equivalent tiled route qualified in D-034, the tiled prefill reproduces the serial rows bit for bit, and the multi-row
head reproduces the R1 head per row, so the logits file is byte-identical to the serial route's file for
the same inputs. This is checked on full-model runs, not inferred; see docs/decisions/decision-register.md (D-034).
