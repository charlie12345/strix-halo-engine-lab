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

`STRIX_MOE_EXPERT_GEMM=w4a4` asks the shared expert GEMM table
(`src/moe_core/expert_gemm_select.hpp`) for its low-bit body. On RDNA
integer WMMA (gfx11xx, gfx115x, gfx12xx) that is the integer W4A4 body:
both operands are 4-bit codes and the products are exact int32 sums on
`v_wmma_i32_16x16x16_iu4`. It runs on prefill launches only and is
reachable from the command line and the HTTP server, which share one
resolver and one loader:

- Qwen GGUF banks: the grouped WMMA prompt MoE
  (`STRIX_QWEN_PROMPT_MOE_WMMA=1`, capability route) and the fast-prefill
  MoE of the qualified route (FP16 full-row prefill profile).
- Inkling2 on HIP: the same class as `STRIX_INK_MOE_W4A4=iu4`, selected
  wherever that lever resolves to the BF16 tile.

At load each routed expert matrix gets a 4-bit image (4.25 bits per
weight). The stored tensors stay resident: decode, short prompts and the
layers the policy keeps off A4 read them. The images take the place of
the prepared direct-B planes (`STRIX_QPF2K_MOE_DIRECT_B` is declined with
`moe-w4a4-images`), so the two are never resident together.

The recipe is the model's `[moe.a4_policy]`
(`include/strix/lowprec/a4_policy.hpp`):

- `rotation` 128 with `group` 32 selects the `rot` form, the rotated
  class of `src/core/iu4a4_rot.hpp` on the grouped kernels of
  `src/core/iu4a4_dense.hpp`. Each 128-input block of the activations and
  of every weight row is rotated by the Hadamard transform. Activations
  carry one integer relative scale per 32 inputs, which costs one integer
  multiply-add per output and group; a block of 128 inputs costs one
  convert and one FMA with the weight step. Weights carry one FP32 step
  per output and 128 inputs.
- `rotation` 128 with `group` 64 selects `h128`: the same rotation with
  FP32 scales per 64 inputs on both operands. `rotation` 0 selects
  `plain`, the 64-input form without rotation.
- `weight` `mse_clip` selects the clip search for the image, `amax` the
  full-range rule.
- `a8_layers` keeps a layer's projection off A4. A layer whose gate/up is
  listed runs its incumbent kernels. A layer whose down is listed runs
  gate/up at A4 and the down on the K-quant FP16 kernel.
- `smooth_down = "calibrated"` folds a per-channel smoothing into the up
  rows and the down columns at load. `smooth_gate_up = "calibrated"`
  folds it into the gate and up columns and multiplies the prompt rows by
  its inverse in the prologue; only the `rot` form takes it.

Three switches select what is measured:

- `STRIX_MOE_W4A4_ARM=p1` (default) runs gate/up and down at A4 on every
  layer the policy leaves at A4. `p3` is `p1` with the calibrated down
  smoothing folded in. `p2` runs gate/up at A4 and the down on the
  K-quant FP16 kernel on every such layer, and builds no down image.
- `STRIX_MOE_W4A4_ACT=policy` (default), `rot` (also `g32`), `h128`
  (also `h32`) or `plain` replaces the policy's form.
- `STRIX_MOE_W4A4_SMOOTH=PREFIX` names the calibration moments of a
  smoothing fold, one file `PREFIX.L<layer>.moments` per layer. Arm `p3`
  is declined without it. A layer without a file keeps its unsmoothed
  image and the load line counts it.

On the grouped WMMA prompt MoE a full W4A4 pass runs the prompt in chunks
of 4,096 rows instead of 2,048, so each 128-row tile of an expert holds
more live rows (`STRIX_MOE_W4A4_CHUNK=2048`, `4096` or `8192`; the
scratch of the step grows with the chunk).

The moments come from a capture run: `STRIX_IU4_TAP_DIR=DIR` on the
grouped WMMA prompt MoE records every prompt row as the gate/up input and
the SwiGLU output of every slot of each fourth prompt row as the down
input, per layer. That run uses the K-quant FP16 kernels, never the W4A4
body. `strix-calib-moments-from-rows --layout diagonal` turns the rows
into the moment files.

The body is explicit and unqualified: the table rows are off by default
in FAST and TURBO. Each form and arm has its own numerical identity and
its tier is whatever gate v2 gives it. The moment files are not part of
the identity; the receipt names the recipe. It needs a model geometry of
the class (hidden 2048 with intermediate 512, or 2560 with 640) and
memory for the images (`--print-effective-config` charges them). A layer
without an image keeps its FP16 kernels and the decline is recorded. The
receipt shows for example
`moe_w4a4=p1-h128.g32.mse.s0/h128.g32.mse.s0-unqualified` (gate/up and
down recipe); the first step prints
`MoE prefill rows: integer W4A4 g32 body`.
