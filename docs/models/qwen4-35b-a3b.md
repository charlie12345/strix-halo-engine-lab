# Qwen4-35B-A3B weight packs

The Qwen4 converter takes a local BF16 release directory and writes a GGUF target.
Use `--mtp-out FILE` to emit a separate MTP drafter. Keep the matching drafter with
the selected target and check the effective configuration before comparing CLI and HTTP.
Described-model loading uses `STRIX_QWEN_DESCRIBED_MODELS=qwen4-35b-a3b` where required.
See [two-node inference](../engine/serve/two-node.md#qwen4-replicas-and-paired-prefill)
for replica admission and paired prefill.

| Pack | Stored weights | Selection |
| --- | --- | --- |
| Q8_0 | Existing Q8_0 pack and its declared PLE storage | Supply the model file for the incumbent EXACT route. |
| G5 (`qwen4-udplus-g5-q5ple-v1`) | Q5_K routed gate/up, copied Q5_K or Q6_K routed down, and a Q5_1 PLE n-gram table | The HIP TURBO launcher preset selects the adjacent `qwen4fix4-g5.gguf` when present. |
| UD+5 (`qwen4-udplus-q5ple-v1`) | Q4_K routed gate/up in blocks 0–23. Later gate/up are Q5_K. | Supply the asset explicitly. TURBO qualification remains pending. |
| Q8HC (`qwen4-strix-q8hc-v1`) | Q8_0 experts, dense weights, indexer and PLE. Block and output HC mixers are BF16. Norms, routing and other declared auxiliaries keep FP32. | Build with the recipe-capable converter and supply the asset explicitly. FAST qualification is pending. |
| H32 (`qwen4-h32-iq4-nl-v1`) | Rotated IQ4_NL for all routed expert roles with a shared signed Hadamard basis | Explicit HIP TURBO candidate when the H32 pack binding is available. |

## Run the G5 preset

Place `qwen4fix4-g5.gguf` beside the supplied asset and select the HIP preset through
the launcher.

```sh
strix run qwen4-35b-a3b --backend hip --profile turbo --asset MODEL.gguf
```

The launcher projects `--turbo-profile-model` and `--turbo-profile-model-pack`. The
decoder selects the file before discovering the drafter. It prints the selected file and
checks the declared pack against the GGUF tensor types. A missing preset file keeps the
supplied asset and emits a note. An existing preset file with a different pack is an error.

For an explicit TURBO pack comparison, pass the native weight selection after the
launcher's `--` separator.

```sh
strix run qwen4-35b-a3b --backend hip --profile turbo --asset CANDIDATE.gguf -- --turbo-weights native
```

Explicit `--turbo-weight-bits`, `--turbo-weights-pack` and
`--turbo-weights-profile-pack` also keep the supplied GGUF. Keep the pack and its
matching drafter fixed when changing a runtime switch.

## Build G5 and the Q8HC quality candidate

The following commands require the recipe-capable converter. `--plan-only` checks the
mapping and sizes before writing. G5 regenerates gate/up for blocks 0–23 from the BF16
release and copies later gate/up and all down from `G5_BASE.gguf`. The converter checks
source names, shapes, storage types and extents before copying.

```sh
python3 tools/qwen4/convert.py HF_DIR qwen4fix4-g5.gguf \
  --recipe tools/qwen4/recipes/g5.json --recipe-source G5_BASE.gguf --receipt g5.json

python3 tools/qwen4/convert.py HF_DIR qwen4-strix-q8hc-v1.gguf \
  --recipe tools/qwen4/recipes/q8hc.json --receipt q8hc.json
```

The converter in the base integration can build the same layout with the legacy
pack controls. Pass both source GGUF shards as a comma-separated `--take-from` list
and use the matching UD+5 file for reuse.

```sh
python3 tools/qwen4/convert.py HF_DIR qwen4fix4-g5.gguf --pack q4_k --ple-type q5_1 \
  --take-from EXPERTS-1.gguf,EXPERTS-2.gguf --reuse UDPLUS.gguf --expert-raise gate_up:q5_k@0-23
```

The recipe chooses the formats for the whole target. Its optional
`--mtp-out` emits the standard Q8_0 sidecar. The HIP Q8HC candidate uses the file-backed
PLE lookup for its Q8_0 table.

Evidence for these combinations is **pending integrated run**. Use the
[optimization catalog](../optimizations.md#qwen4-weight-packs) for runtime controls and the
[gate methodology](../methodology.md#tiers-and-gate-v2) for qualification.

## Block drafter

`--dflash DIR` on `strix-hip-decode-token` loads the block-diffusion drafter declared in
`[drafter.policy]` of the model file (`config.json` and `model.safetensors` in `DIR`). The
engine never fetches the drafter. It has two arms.

| Arm | Selected by | Route | Effect |
|---|---|---|---|
| speculation | `--dflash-speculate`, or `--dflash` under `--profile fast` / `turbo` (and no `--profile`) on the MTP route | MTP verify window, CLI and HTTP | each target pass commits `1 + accepted` tokens |
| acceptance | `--dflash-score-only`, or `--dflash` under `--profile exact` / `quality` | serial (`--no-mtp`), CLI only | proposals scored, never verified |

```sh
# speculation (MTP route, drafter bundle beside the model)
strix-hip-decode-token MODEL.gguf $(cat prompt.ids) --generate 256 --dflash DIR
# acceptance arm, for an A/B of the same proposals without a verify window
strix-hip-decode-token MODEL.gguf $(cat prompt.ids) --generate 256 --no-mtp --dflash DIR --dflash-score-only
```

Status: implemented, compiled and host-tested. The tap row the checkpoint was trained on is
**not established** (see [tap point](#tap-point)): no acceptance or speed number is published
for either arm, and the speculation arm should stay explicit until the acceptance arm has named
the tap point on a device.

Both arms keep the generated tokens. Every emitted id is the target's own greedy selection, so
the ids equal those of the same command without `--dflash`.

### Speculation arm

- Before each greedy cycle the drafter proposes up to `block - 1` (7) ids after the pending id
  (`HipMtpGreedyRuntime::set_block_proposer`, `strix/spec/verify/block_proposer.hpp`). The
  route's own verify window evaluates `[pending, proposal...]` in one target pass. That window
  uses the same 2/4/8-row owners, deferred GDN rows, prefix acceptance and checkpoint restore as
  MTP drafts. The cycle commits the accepted prefix plus the target's next id. A proposal
  replaces the cycle's MTP chain and context sources; the MTP predictor still reconciles from
  the committed rows. A cycle the drafter cannot serve runs the MTP drafts: a plane short of
  the anchor, a sampled request, a JSON-constrained request or a drafter failure.
- Taps reach the committed plane from every target row the request computes: serial rows of
  the target producer (`HipMtpTargetHidden::set_step_observer`), every verify-window row (the
  window owners' step observers) and every tiled prompt block row. The plane holds rows ahead
  of the frontier. At each cycle it commits by the target's frontier and drops the rejected
  rows (`spec::dflash::PostMixTapLedger`). The next proposal therefore reads the taps of the
  accepted tail.
- The window is sized from the proposals' learned per-row acceptance (external rows of the
  window controller).
- HTTP: slot 0 (the server's own request state) carries the drafter. The other slots and their
  cohort windows keep the MTP drafts, and a request served from the prefix cache starts without
  prompt taps, so its cycles keep the MTP drafts.
- Refused by name: `--no-mtp` (use `--dflash-score-only`), sampling, `--mtp-copy-wide-rows`,
  `--mtp-cohort`. The default wide copy cycle is withdrawn under this arm because its rows
  carry no drafter taps.
- Record at exit: `strix-dflash-speculation/v1`. It reports rounds, proposed, verified,
  accepted and emitted ids, restarts, declined and foreign cycles, the accepted-length
  histogram, tokens per round, and the reason proposals stopped, if any.

### Acceptance arm

- No target row reads a draft; the proposal is compared with the ids the target commits by
  itself.
- It is a single-request, eager, serial route: pass `--no-mtp`. HTTP serving and replayed
  graphs are refused by name.
- Every prompt position needs its taps, so a prompt that does not run through the serial token
  route closes the tap plane with a reason and no draft is produced.
- Record at exit: `strix-dflash-shadow/v1`. It reports rounds, the accepted-length histogram,
  tokens per round, draft wall time per round, and the reason the plane closed, if any.

### Common to both arms

- Taps are one H-wide row per capture layer; `--dflash-tap` names it (default `stream0`, see
  [tap point](#tap-point)).
- The drafter reads the pack's Q8_0 `token_embd.weight` and `output.weight` in place. A
  pack that stores either table in another format is refused. The head reads the table once
  per call (one launch scores every proposal row of a block), not once per proposal row.
- `STRIX_DFLASH_SHORTLIST_HEAD` (off by default) uses the draft values of
  `[drafter.policy.block_shortlist]`; they have no device receipt.
- `--dflash-rot-lut PACK` replaces the drafter's projection matrices with rot-lut images
  coded from `DIR/model.safetensors` (admitted by checkpoint digest; a layer is replaced
  whole). Calls of up to 16 rows use the integer evaluation, wider calls the FP16 tile
  step; these are two numerical identities of the drafter, not of the target.
- Record at start: `strix-dflash-binding/v1` (arm, layers, block, taps, `tap_point`, table and
  projection forms).

### Tap point

The target carries four residual streams, so "the hidden state after layer L" has more than one
H-wide reading. The drafter was trained on one of them, and the capture code of its publisher is
not public. `--dflash-tap` selects the row the tap plane stores:

| `--dflash-tap` | Row stored for capture layer L | Arms |
|---|---|---|
| `stream0` (default) | stream 0 of the residual after layer L's MLP injection | both |
| `mean` | mean over the four streams of that residual (a sum differs by a constant factor, which the drafter's `hidden_norm` removes) | both |
| `block-input` | the collapsed row layer L + 1 feeds its first block (its attention input mix of that residual) | acceptance |

The capture ids keep the "after layer L" reading in every form. Settle the point with the
acceptance arm, one run per value on the same prompt and pack, and compare `tokens_per_round`
and the accepted-length histogram of `strix-dflash-shadow/v1`:

```sh
strix-hip-decode-token MODEL.gguf $(cat prompt.ids) --generate 256 --no-mtp --dflash DIR --dflash-score-only --dflash-tap mean
```

`block-input` reads a step the serial route may fold or run as a runtime step; if its row is not
materialised the plane closes with a reason and the record shows no rounds. A point that is not
the trained one changes proposals only: generated ids are the target's in every form.

Home: `src/spec/dflash` (drafter, tap target, tap ledger, proposal controller),
`src/spec/mtp` (block proposer hook, serial step observer); `apps/qwen_dflash_binding.hpp`
holds only the tapped step, the two tensor names and the arm selection.
