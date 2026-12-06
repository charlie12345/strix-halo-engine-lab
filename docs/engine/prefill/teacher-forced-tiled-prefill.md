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

### Integer W4A4 expert body on the prompt MoE

On that grouped WMMA prompt MoE, `STRIX_MOE_EXPERT_GEMM=w4a4` asks the
shared expert GEMM table (`src/moe_core/expert_gemm_select.hpp`) for its
block-scaled body. For GGUF expert banks on RDNA integer WMMA (gfx11xx,
gfx115x, gfx12xx) that is the integer W4A4 g64 body
(`src/moe_core/grouped_iu4_g64.hpp`): at load each routed expert matrix
gets a 4-bit image with one FP16 scale per output and 64 inputs
(4.25 bits per weight, on top of the stored tensors), the prompt rows are
quantised to 4 bits per row and 64 inputs in the step's first launch, and
the products are exact int32 sums on `v_wmma_i32_16x16x16_iu4`.

The recipe is the model's `[moe.a4_policy]`
(`include/strix/lowprec/a4_policy.hpp`):

- `rotation` 128 selects the `h128` variant: each 128-input block of the
  activations and of every weight row is rotated by the engine's Hadamard
  transform before its quantiser. The product is preserved; an outlier no
  longer sets its group's scale alone. Rotation 0 selects `plain`.
- `weight` `mse_clip` selects the per-group clip search for the image,
  `amax` the fixed full-range rule.
- `a8_layers` keeps a layer's projection off A4. A layer whose gate/up is
  listed runs its incumbent kernels; a layer whose down is listed runs
  gate/up at A4 and the down on the K-quant FP16 kernel.
- `group`: the body's groups are 64 inputs. A policy group of 32 is not
  honoured; the load line and the receipt say `g64`.
- `smooth` `calibrated` is not implemented in this body: such a policy is
  declined.

Two switches select what is measured:

- `STRIX_MOE_W4A4_ARM=p1` (default) runs gate/up and down at A4 on every
  layer the policy leaves at A4. `p2` runs gate/up at A4 and the down on
  the K-quant FP16 kernel on every such layer, and builds no down image.
- `STRIX_MOE_W4A4_ACT=policy` (default), `h128` (also spelled `h32`) or
  `plain` replaces the policy's rotation.

The body is explicit and unqualified: the table rows are off by default
in FAST and TURBO. Each variant and arm has its own numerical identity
and its tier is whatever gate v2 gives it. It needs
`STRIX_QWEN_PROMPT_MOE_WMMA=1`, a model geometry of the class (hidden 2048
with intermediate 512, or 2560 with 640) and memory for the images
(`--print-effective-config` charges them). A layer without an image keeps
the K-quant FP16 envelope and the decline is recorded. The prompt receipt
shows for example `moe_w4a4=p1-h128.g64.mse.s0-unqualified`; the first
step prints `MoE prefill rows: integer W4A4 g64 body`.
