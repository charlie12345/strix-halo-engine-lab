# Adaptive depth and selective lookahead (quality options)

This note describes two **optional** quality levers: SCL (selective contrastive lookahead) and the
loop option for models with a native loop. Both are **off by default on every model** and belong
to the `quality` profile. They are not part of EXACT, FAST or TURBO. **EXACT never changes**: with
the options off the decoder runs the same programs and emits the same bits.

## SCL

Spend extra compute only on tokens where the model is unsure.

1. **Trigger.** After the final logits of a token, read the margin `z1 - z2`. If it is at least
   `tau` (most tokens), keep the plain pick at no extra cost.
2. **Layer contrast** (`tau_branch <= margin < tau`). The residual of one declared intermediate
   layer is kept in the shared residual mix bank during the normal forward. It is projected by the
   head only when the trigger fires. Among the plausible tokens (`p >= plausible * p_max`) the pick is
   `argmax(logp_final - alpha * logp_tap)`.
3. **Lookahead** (`margin < tau_branch`). The `B` best candidates are each extended `D` tokens by
   the model's **existing speculative drafter**. The `B x D` rows are scored in **one multi-row
   verify pass**, the same pass speculative decode uses, on scratch slots that are rolled back
   afterwards (`state::Txn`, `FixedKvCohort::stage_slot_rows` with keep 0). The branch with the
   best mean verified log-probability gives the token. On bandwidth-bound decode the pass costs
   about one read of the weights, not `B x D` reads.

No training and no extra weights are needed. The shared arithmetic lives in
`include/strix/quality/scl.hpp`. Engines only declare data.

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
tap_layer = 32
branches = 2
depth = 4

[loop]               # native loop models only
loopcd_beta = 0.0
```

At run time: `--scl off|on|on:tau=..,tau_branch=..,alpha=..,plausible=..,tap=..,b=..,d=..,beta=..`
or `STRIX_SCL` (the command-line value wins). The CLI and the server resolve the same value.

## Measurement

A quality claim needs the paired quality gate: thinking and non-thinking strata, at least 800 rows,
a null arm and a wall-time budget. Cost is reported per token and as wall time per task. Numbers
appear here only after they are measured on main.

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
