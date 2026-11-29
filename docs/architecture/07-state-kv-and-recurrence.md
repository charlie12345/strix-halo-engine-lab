# 07 — KV, Recurrent State and Snapshots

## Decision

Every request owns logically independent execution state.

Concurrency, speculative decoding and prefix reuse MUST preserve that independence.

## State classes

A session may contain:

- attention KV;
- recurrent state;
- convolution or short-history state;
- sparse-attention index state;
- n-gram history;
- RNG state;
- speculative checkpoints;
- accepted position;
- prompt-cache metadata.

Each class MUST have explicit lifetime and byte accounting.

## Allocation

Persistent session state SHOULD be allocated from capacity-known pools created after model admission.

Unbounded per-token allocation is forbidden.

The engine SHOULD know the maximum number of positions and sessions it can sustain before accepting traffic.

## KV layout

KV layout SHOULD optimize the dominant decode access pattern while keeping append operations simple.

The layout MUST support:

- deterministic indexing;
- prefix retention;
- rollback or truncation;
- bounded context growth;
- per-session isolation.

## Shared KV and tier policy

The shared session layer owns KV slots, their generations, lifecycle and snapshot
contracts. Family bindings supply physical row and page layouts, including the rolling
or sparse state the model needs. Prompt chunks, decode and draft verification use the
same logical slot and position. Only committed rows become visible to later requests or
prefix reuse. Cache identity and rank agreement include the effective KV precision.
[Session KV contract](../../include/strix/session/kv.hpp).

On routes that expose the shared KV control, use `--kv native|fp32|fp16|bf16|fp8|int8`
or the equivalent server configuration key `kv`. EXACT uses the native storage of the
reference, including any model-defined quantization. FAST starts with native storage
and can select a bit-changing KV lever after gate v2 and timing qualification.
TURBO can request FP8, or use an admitted eight-bit policy that prefers FP8 then
the backend's INT8 form and finally native storage. Explicit unsupported values
are refused. Inspect the effective precision, form and source in the configuration
or `strix-kv` receipt. [Shared KV precision resolver](../../include/strix/session/kv_precision.hpp).

| Format | Model-route behavior |
| --- | --- |
| BF16 | Native reference storage on Qwen3.8-27B HIP and CUDA. Use `--kv bf16` on bindings that expose it. |
| FP8 | An admitted route can use token-scaled E4M3. Dense Qwen CUDA can select the FP8 shadow and matching decode attention together in its qualified TURBO regime. |
| INT8 | Group-scaled signed KV. Dense Qwen HIP reads an Int8G16 shadow through split-K. It retains the BF16 master, so this lever reduces read bandwidth without reducing allocation. |
| INT4 | Planned as a model-route KV option. Shared quantized read fixtures already cover the format. |
| NVFP4 | Shared read fixtures exist and resident sidecars and paged reads are in integration. The model-route KV option remains planned, pending route admission and qualification. |

At the integration base, Qwen3.8-27B HIP uses the exact BF16 walk in EXACT, BF16
split-K in FAST and the Int8G16 shadow in TURBO. The incoming INT8 promotion changes
the HIP decode and speculative CLI FAST default to mixed Int8G16 and BF16 and
keeps INT8 in TURBO. It reads tiles overlapping the first 256 sink positions or
the last 256 visible positions from BF16 and reads the other tiles from INT8.
The boundary is tile-granular and follows each query's position.
`STRIX_KV8_BF16_HEAD` and `STRIX_KV8_BF16_TAIL` override the policy at runtime.
`0` for both reads the whole shadow. In FAST, `--kv bf16` keeps BF16 split-K.
`--decode-attn exact` restores the exact walk when used without a conflicting KV
request. The promoted FAST preset reports `source=fast-default`.
[HIP tier defaults and qualification scope](../models/qwen3.8-27b/README.md#tier-defaults).

The shared quantized read contract covers mapped rows, independent key/value scales
and causal and window masking. HIP binds IU8/IU4 products and CUDA binds INT8,
E4M3 and NVFP4 products where the corresponding device body is available. Model
adoption requires writer and reader bindings, capacity accounting and qualification of
serial, resumed and speculative execution under the same KV identity.
[Low-precision operations](06-quantization-and-numerics.md#shared-low-precision-operations).

## Recurrent state

Recurrent state MUST have a canonical update order.

Speculative execution MUST NOT commit recurrent state until the corresponding tokens are accepted.

Rollback design MUST compare at least these candidate strategies when recurrent state is material:

- full per-candidate snapshots;
- one pre-window snapshot plus accepted-prefix replay/recompute;
- sparse checkpoints inside a window plus bounded replay.

The comparison MUST include retained bytes, bytes written per speculative cycle, replay arithmetic, extra input retention and rejection position. Snapshot size alone is not a sufficient metric.

Where full snapshots are expensive, the preferred starting strategy is:

1. retain the minimal pre-update state needed;
2. verify candidate tokens;
3. replay or recompute accepted updates;
4. restore rejected tails without cloning the entire state per draft.

## Snapshots

Snapshots SHOULD store only valid state, not full allocated capacity.

Snapshot validity MUST include partially completed auxiliary structures such as sparse-index blocks, convolution windows, short histories and any other state whose logical boundary may lag the accepted token position.

Transient speculative state SHOULD be released when no active round needs it; retained conversation state MUST NOT keep draft-only capacity indefinitely.

Persistent snapshots MUST include enough identity to reject incompatible reuse, including:

- model identity;
- execution-layout identity;
- kernel-plan identity;
- context/chunk-plan identity;
- state-schema version.

## Prefix reuse

A retained prefix MUST correspond to a real semantic boundary in the rendered token stream.

Reuse MUST stop at the longest prefix for which all required state classes are valid.

A cached prefix that matches token IDs but not recurrent, sparse or auxiliary state MUST NOT be reused.

## Eviction

Prefix state is a bounded cache.

Eviction policy SHOULD consider:

- bytes held;
- rebuild cost;
- recency;
- session activity;
- current memory pressure.

Admission takes priority over retaining old prefixes.
