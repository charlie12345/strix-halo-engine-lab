# Gemma4 shared serving and projection bindings

## Bounded decode and verification

The cohort adapter admits a logical pass of 32 rows. Each native backend call
still has at most eight rows, and all rows of one transaction stay in one frame.
Ragged lane windows can leave unused rows in a frame. Exported scores, hidden
rows and taps are concatenated in logical row order.

Split verification is the cohort default. `STRIX_SERVE_MIXED_SINGLE_PASS=1`
restores the single-frame bound. `STRIX_G4_DRAFT_MULTI_K` caps multi-lane draft
depth at 1 through 7 (default 7); `STRIX_G4_DRAFT_MULTI=0` disables multi-lane
drafting. The Coordinator retains its eight-row native budget and measured
admission policy. A 32-row logical budget does not enlarge device workspaces.

MTP assistant matrices default to Q8_0. `STRIX_G4_MTP_Q8=0` or `off` retains
checkpoint BF16 matrices. This changes proposals; the target still verifies
every emitted greedy token.

`STRIX_G4_DECODE_ATTN=g4-dattn-f2` explicitly selects the shared split attention
and per-stream int8 KV mirror at multiple lanes under FAST or TURBO. `exact`
restores native attention; EXACT rejects the mirror form. Automatic promotion
remains limited to the recorded TURBO C1 bands. The existing FAST failure and
C1 timing evidence do not qualify automatic FAST or multi-lane defaults.

The host regression cases cover wide passes, score ordering, split verification
and profile admission. Compiler, native token/logit/state identity and workload
gates for the changed tree remain required; these contracts claim no new speed
measurement or device qualification.
