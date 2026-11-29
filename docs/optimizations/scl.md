# SCL: selective contrastive lookahead (optional quality lever)

SCL is a training-free quality lever. It is **off on every model** and is never part of EXACT, FAST
or TURBO. With SCL off the decoder runs the same programs and emits the same bits as without it.

## What it does

After the final logits of a token exist, SCL reads the margin `z1 - z2` between the two best logits.

| Margin | Action | Extra cost |
|---|---|---|
| `>= tau` | keep the plain pick | none |
| `tau_branch <= margin < tau` | layer contrast: among tokens with `p >= plausible * p_max`, pick `argmax(logp_final - alpha * logp_tap)`; the tap is the residual of layer `tap`, kept in the shared residual mix bank and read by the same head | one head row |
| `< tau_branch` | lookahead: the `b` best candidates are each extended `d` rows by the model's drafter; all `b x d` rows are verified in one multi-row forward on scratch slots and discarded; the branch with the best mean verified log-probability gives the token | one `b x d`-row verify pass |

Models with a native loop (passes > 1) can also use the LoopCD arm: the last pass's hidden state
becomes `h_T + beta * (h_T - h_{T-1})`. `beta = 0` leaves the bits untouched.

## Switch

`--scl off|on|on:key=value,...` or `STRIX_SCL` (the command-line value wins). Keys: `tau`,
`tau_branch`, `alpha`, `plausible`, `tap`, `b` (2..4), `d` (1..8), `beta`. A model specification
declares its defaults; the switch is the only thing that turns SCL on.

## Status

See also [adaptive depth](../quality/adaptive-depth.md).

The shared arithmetic (trigger, contrast, lookahead plan and choice, LoopCD) lives in
`include/strix/quality/scl.hpp` with host tests (`strix-scl-host-tests`). It is not yet bound to an
engine's decode loop, so no quality or speed result exists. A quality claim needs the paired
quality gate with thinking and non-thinking strata, at least 800 rows, a wall-time budget and a
null arm.
