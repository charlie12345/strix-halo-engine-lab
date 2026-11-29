# Adaptive depth and selective lookahead (quality options)

This note describes two **optional** quality levers: SCL (selective contrastive lookahead) and the
loop option for models with a native loop. Both are **off by default on every model** and belong
to the `quality` profile. They are not part of EXACT, FAST or TURBO. **EXACT never changes**: with
the options off the decoder runs the same programs and emits the same bits.

## SCL

Spend extra compute only on tokens where the model is unsure.

1. **Trigger.** After the final logits of a token, read the margin `z1 - z2`. If it is at least
   `tau` (most tokens), keep the plain pick at no extra cost.
2. **Layer contrast** (`tau_branch <= margin < tau`). The residual row of one declared intermediate
   layer, already recorded during the normal forward, is early-exited the way the final row is
   (final norm, then the head) only when the trigger fires. Among the plausible tokens
   (`p >= plausible * p_max`) the pick is `argmax(logp_final - alpha * logp_tap)`; the two
   log-normalisers are constant over that set, so only raw logits are compared.
3. **Lookahead** (`margin < tau_branch`). The `B` best candidates are each extended `D - 1` tokens
   by the model's **existing speculative drafter**. Each branch is scored in one multi-row verify
   window that keeps every row's scores and is then discarded whole (keep 0), so the committed
   state stays the plain decoder's. The branch with the best mean verified log-probability gives
   the token, which then enters the model through the plain one-row step. Today the branches run
   one window each; scoring all `B x D` rows in one pass on scratch slots is the next step.

No training and no extra weights are needed. The shared arithmetic lives in
`include/strix/quality/scl.hpp`, the decode controller in `include/strix/quality/scl_decode.hpp`
(engine-neutral: a plain decode step with host scores, a tap, a chain drafter and the verify
target's scored windows, `spec::VerifyTarget::verify_scored` / `row_scores` / `row_logprob` /
`discard`). Engines only declare data and bind those hooks.

## Loop option

Models with a native loop (for example passes = 3) can extrapolate the last pass's hidden state,
`h' = h_T + beta * (h_T - h_{T-1})` (LoopCD style). `beta = 0` leaves the bits untouched. Looping
models trained without a loop needs adapters and is out of scope here.

## Configuration

Per model, in the model specification:

```toml
[quality.adaptive]   # SCL defaults; the run-time switch decides whether they apply
tau = 1.0
tau_branch = 0.25
alpha = 0.5
plausible = 0.1
tap = 5              # Inkling 2 Mini: logical visit 5 of the recorded tap rows
branches = 2
depth = 4

[loop]               # native loop models only
loopcd_beta = 0.0
```

At run time: `--scl off|on|on:tau=..,tau_branch=..,alpha=..,plausible=..,tap=..,b=..,d=..,beta=..`
or `STRIX_SCL` (the command-line value wins). The CLI and the server resolve the same value. Bound today:
the Inkling 2 Mini command line (HIP and CUDA builds; greedy text decode). SCL runs the serial path (block speculation
does not run beside it; the drafter only extends the lookahead branches). The Inkling server resolves the value and
declines it (its cohort has no SCL epilogue).

## Measurement

A quality claim needs the paired quality gate: thinking and non-thinking strata, at least 800 rows,
a null arm and a wall-time budget (`scripts/bench/quality/`: 840 labelled rows, paired reducer). Cost is reported
per token and as wall time per task. No quality claim exists yet: the gate has not run.

Measured cost, Inkling 2 Mini, HIP, one node, FAST, greedy, chat prompt, 128 generated tokens (branch build):

| arm | decode tok/s | per-token note |
|---|---:|---|
| default (block speculation) | 44.7 | |
| serial, SCL off | 32.4 | 30.8 ms per token |
| SCL on (defaults) | 27.5 | +5.5 ms per token vs serial: 12 contrast (6 changed), 3 lookahead (1 changed) of 127 |
| contrast on every token | 26.9 | 4.2 ms per contrast token |
| lookahead on every token | 6.6 | 121 ms per lookahead token (2 branches, 5.9 scored rows) |

With SCL off the generated ids equal the build without it (FAST and EXACT prose, FAST chat), and the device code of
both backends is unchanged (HIP code object and CUDA SASS identical).

## Prior work

The pieces are known. What is ours is the integration into the shared core: the existing drafter
supplies the branches and the existing multi-row verify pass with rollback scores them.

- Margin and entropy triggers: Entropy-Aware Branching (arXiv 2503.21961); uncertainty-guided
  lookahead for code, AdaDec (arXiv 2506.08980); Entropy-Tree (arXiv 2601.15296); critical tokens
  (arXiv 2411.19943); forking paths (arXiv 2412.14009); Confident Adaptive Language Modeling
  (arXiv 2207.07061).
- Layer contrast: DoLa (arXiv 2309.03883); Contrastive Decoding (arXiv 2210.15097); Entropy Guided
  Extrapolative Decoding (arXiv 2404.09338); Active Layer-Contrastive Decoding (arXiv 2505.23657);
  SeLaR (arXiv 2604.08299).
- Multi-row verification and branching: Lookahead Decoding (arXiv 2402.02057); Chain-of-Thought
  Reasoning Without Prompting (arXiv 2402.10200).
- Recurrent and adaptive depth: recurrent-depth latent reasoning (arXiv 2502.05171); Ouro / LoopLM
  (arXiv 2510.25741); Encode-Think-Decode (arXiv 2510.07358); AdaPonderLM (arXiv 2603.01914);
  ANIRA (arXiv 2602.08864); Adaptive Depth in Looped Transformers (arXiv 2607.20519);
  Mixture-of-Depths (arXiv 2404.02258).
