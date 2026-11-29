# Loop depth and the quality profile

A looped model runs one range of its layers several times per token (recurrent depth). The shared core describes
the loop as data in the model specification and builds the layer schedule from it at run time. No model loops by
default: the option is off everywhere, and Inkling 2 Mini keeps the native depth it was trained with.

## Model data: the `[loop]` section

```toml
[loop]
first = 6                # first looped physical layer
last = 17                # last looped physical layer (inclusive)
passes_native = 3        # depth of the checkpoint (1 for a stock model)
passes_max = 3           # largest selectable depth (at most 64)
passes_default = 3       # depth of --loop auto under the quality profile (default: passes_native)
kv = "per_pass"          # per_pass | shared_first
gdn_state = "per_pass"   # per_pass | snapshot_restore | pass0_only
exit_rule = "fixed"      # fixed | extrapolate (then omega = 0..1 is required)

[loop.adapter]           # optional sidecar beside the checkpoint
file = "loop-adapter.safetensors"

[loop.drafter]           # optional drafter calibrated for the listed depths
file = "loop-drafter.safetensors"
passes = [3]
```

- `kv = "per_pass"` gives every visit its own KV rows and recurrent state (the native Inkling layout).
  `shared_first` keeps one slot per physical layer: pass 0 writes the rows and later passes read them. With per-pass
  KV the recurrent state is also per pass.
- `strix-model-gen` emits the keys as `model_data::<model>::loop::*`. The legacy `[schedule] core_first`,
  `core_last` and `core_passes` keys are still accepted, but never together with `[loop]`.
- In a `strix-model/v2` declaration (`graph::ModelDecl`), `[loop]` builds the visit schedule at the native depth.
  When `[schedule] order` is also present, both must give the same visits. `ModelDecl::loop` keeps the parsed
  section.

`include/strix/core/loop_plan.hpp` holds `LoopSpec` (the section; parsed by `strix/core/loop_spec.hpp`) and `LoopPlan` (one resolved depth: visits, state
slots, the order string `0..5, (6..17)*3, 18..23`). The compile-time `core::LoopedLayers` used by Inkling 2 Mini is a
view of a per-pass `LoopPlan`, so the native schedule and a run-time schedule share one set of index rules.

## Run-time switch: `--loop off|N|auto`

`strix run`, `strix serve` and `strix-serve` accept `--loop`. The environment twin is `STRIX_LOOP`. The resolver
is `strix/profile/loop.hpp`, and every source goes through the same value parser (`lever::ValueDecl`).

| Value | Depth |
|---|---|
| `off` (builtin) | the native depth: 1 for a stock model, 3 for Inkling 2 Mini |
| `N` | N passes, with 1 <= N <= `loop.passes_max`; a model without `[loop]` accepts only 1 |
| `auto` | `loop.passes_default` under the quality profile, the native depth under any other profile |

Precedence: `--loop` > `STRIX_LOOP` > `presets.quality.loop` (quality profile only) > `off`. When a source sets a
value, `--print-effective-config` adds a `loop` member (value, origin, passes, native depth, reason and plan).
Default configurations print as before.

No engine runs a non-native depth in this build yet. A launch that would change the schedule is refused with the
reason; inspection (`--print-effective-config`, `--dry-run`) still reports the plan. `off` and the native depth
run the same program as before, bit for bit.

## Profile `quality`

`--profile quality` is a base tier plus a loop depth. A model opts in with a preset:

```toml
[presets.quality]
levers = "fast"   # exact or fast: the tier the engine receives
loop = "auto"     # optional; auto (default) | off | N
```

- The engine receives `--profile <levers>`. The launcher uses the word `quality` alone and never passes it to a
  native resolver, where some engines have an unrelated column with the same name.
- `presets.default` can't select `quality`. Without `[presets.quality]` and `[loop]` the profile is refused.
- Placement and `--all-on` use the base tier.
- The speed ladder (TURBO >= FAST >= EXACT) doesn't apply. Quality trades speed for accuracy and is judged by a
  quality gate in its declared regime.

## Tests

`strix-loop-plan-tests` checks the plan against the native Inkling schedule (each visit and slot), the `[loop]`
parser, the multi-valued lever rule, CLI = server = environment parity, the quality tier and every shipped model
spec (default and `off` keep the native schedule). `strix-model-decl-tests` checks that a `[loop]` section matches
the equivalent `schedule.order`.
