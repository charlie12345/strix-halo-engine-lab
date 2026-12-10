# Gemma4 shared serving and projection bindings

## Bounded decode and verification

The cohort adapter admits a logical pass of 32 rows. Each native backend call
still has at most eight rows, and all rows of one transaction stay in one frame.
Ragged lane windows can leave unused rows in a frame. Exported scores, hidden
rows and taps are concatenated in logical row order.

Split verification is the cohort default. `STRIX_SERVE_MIXED_SINGLE_PASS=1`
restores the single-frame bound. `STRIX_G4_DRAFT_MULTI_K` caps multi-lane draft
depth at 1 through 7. Unset, the legacy Coordinator route keeps its recorded
cap of 1 and the shared-row routes (the cohort serve route and
`STRIX_G4_LANE_SPEC=1`) use 7; `STRIX_G4_DRAFT_MULTI=0` disables multi-lane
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

## Cohort service

The opt-in cohort route binds the shared decoder, phase-program co-forward,
burst gearbox and paged lookup through family hooks. Draft offers retain their
queued submission and bounded window. `dflash` accepts `on`, `auto` and `off`.
`STRIX_SERVE_CO_FORWARD=1` requests the shared FAST/TURBO phase program; EXACT
keeps it off. Burst and paged lookup retain their shared explicit controls,
`STRIX_BLOCK_DRAFT_BURST` and `STRIX_PAGED_TRIGRAM_LOOKUP`.

`STRIX_G4_SERVE_PREFIX` defaults on for batched serving. Retention uses at most
16 entries and `STRIX_G4_SERVE_PREFIX_MB` MiB (default 4096). The adapter retains
only states whose backend prefill matches decode and whose complete payload is
known. Reuse requires a matching committed token prefix and a seedable drafter;
otherwise the request starts fresh. A byte budget never changes context or slots.
The adapter charges a state through the stream's `payload_bytes()`; the
Coordinator's prefix and turn caches keep charging through `retained_bytes()`,
which the device still reports only under native accounting, so default-route
charging and eviction are unchanged.

`--serve-route cohort` or `STRIX_G4_SERVE_COHORT=1` selects this route;
`--serve-route coordinator` or `STRIX_G4_SERVE_COHORT=0` preserves the incumbent
route. Automatic route promotion is pending complete serving tests. Thinking
budget continuation, complete-turn caching, input continuation and feature
exports retain their existing route contracts.

## Explicit rot-lut projections

`STRIX_ROT_LUT_PACK` binds a checked pack from the loaded checkpoint on the
single-device HIP route, shared by CLI and HTTP. Unset opens no pack. The tied
token embedding matrix supplies the vocabulary head; embedding lookup keeps
checkpoint rows. Layer attention, FFN and per-layer input projections bind dense
stages. Norms, scalars and embedding lookup tables are excluded.

The shared family owns pack admission, upload, activation packing and integer
projection launches. Covered matrices bypass incumbent fused linear forms so
every packed head/dense entry is consumed. The effective numerical identity
includes the pack tag. Six-bit packs require FAST/TURBO; any four-bit entry
requires TURBO. EXACT and quality refuse packs.

This binding is an explicit qualification candidate. It uses bounded decode
frames for prompt ingestion. Many-row prefill, native continuation, prefix
reuse, paired execution and EXL3 arms are excluded. Inspection opens no pack and
reports admission pending. Host tests exercise naming, stage coverage, tier
admission, stale packs and refusals; native projection, graph replay, model
fidelity and complete-workload gates remain unrun on this change.
