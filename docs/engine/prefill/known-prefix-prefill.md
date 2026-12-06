# Explicit known-prefix prefill

Source integration only; runtime, arithmetic and performance admission remain pending.

`--known-prefix-window --known-prefix-prefill-rows T` selects T=16..32768. Values above 8192 must be multiples of 32. It requires all four explicit setup inputs: `--known-prefix-workspace-budget-bytes N`, `--known-prefix-host-metadata-budget-bytes N`, `--known-prefix-uma-budget-bytes N`, and `--known-prefix-host-headroom-bytes N`. The first three must be positive. Headroom must cover the reported simultaneous native host and device pools; zero or insufficient headroom is refused. This applies to explicit tiled routes even under `--baseline`, which does not restore the old acceptance because these pools are reserved regardless of bundle switches. The metadata limit covers two retained arena-vector payload copies; The reservation also charges known completion-order, logit-map/view and terminal-host-row payloads at setup peak. Fixed selection metadata and allocator/driver overhead require the caller's headroom. This is a declared reservation upper bound, not measured RSS or proof of physical fit. Unknown backing views are counted conservatively, without invented alias keys.

The entire T-row striped arena is reserved before its allocation. Execution is step-major using existing closed eight/four/two-row operators and explicit serial suffixes, not complete eight-row forwards or a general GEMM implementation. Routed union scratch remains sized for eight rows. Its summary describes only the last eligible group in the last internal tile. Actual completed dispatch counters are reported separately from the eight-row selection ledger. Legacy per-window logical saving fields are zero for T, not a measured zero or a performance claim. Final-state validation remains available; state-only exports describe consumed inputs without an emitted bonus.

The old `--known-prefix-rows 2|4|8` selector and all defaults remain unchanged. T cannot be combined with that explicit selector or prompt lookup. Output policy remains explicit: all-rows is the default, terminal-row is optional, and state-only is permitted only with zero generated tokens. No padding tokens or invented terminal prediction are used.

## Measure and select single-device HIP call sizes

Sweep 1024, 2048, 4096, 8192, 16384 and 32768 rows per call with the explicit tile control. Use the same model, profile, prefill options, device and output policy. At each prompt length, record the median time for the complete prefill, including the tail. Compare outputs and state before using a measurement. T32768 remains experimental pending native qualification.

Set `STRIX_QPF2K_CALL_COSTS` to a JSON file for the automatic CLI or HTTP prefill route. Each element gives `prompt_rows`, `call_rows` and `prefill_us` as positive integers. Include the incumbent tile at every measured prompt length. For example, the following values illustrate the file format.

```json
[
  {"prompt_rows": 32768, "call_rows": 16384, "prefill_us": 20000000},
  {"prompt_rows": 32768, "call_rows": 32768, "prefill_us": 19000000}
]
```

The planner uses the largest measured prompt length that fits the CLI prompt or the HTTP owner's context. It tries tiles with lower measured cost than the incumbent, in ascending cost order. The existing admission checks still cover the arena, host metadata, UMA and GTT, and the HTTP slots. If the incumbent has no matching measurement or the faster tiles do not fit, the planner uses the incumbent ladder. Effective configuration reports the selected tile and `measured-prefill-call-cost` when selected by the sweep. Explicit prefill geometry and `STRIX_QPF2K_T16K` take precedence. `STRIX_SERVE_ROUTE=0` or `STRIX_SERVE_T16K=0` bypasses the sweep on HTTP.
