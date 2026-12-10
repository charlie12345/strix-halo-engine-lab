# Engine multipliers on the model families

Status: binding only. Every switch below is opt-in and unset by default, so a run without them is
the incumbent path, byte for byte: no object is built, no file is read and no line is printed. The
host suites cover the shared owners and each family adapter with no model; no device receipt, gate
or timing exists for any of them.

The mechanisms live in shared code and each family holds only its route names, its context and
drafter block, and its tensor naming map.

| shared owner | what it owns |
|---|---|
| `include/strix/paged_levers.hpp` | `STRIX_PAGED_KV_MODE` and `STRIX_PAGED_TRIGRAM_LOOKUP`, their tier gates and the per-route refusal (`require_family_kv`) |
| `include/strix/spec/draft/draft_multipliers.hpp` | the burst gear, the paged lookup stream, the chain decorators and their declines |
| `include/strix/weight/rot_lut_family.hpp` | the rot-lut pack contract of a family: tier gate, checkpoint and source verification, stage accounting |
| `include/strix/hip_rot_lut_family.hpp` | device upload of the consumed stage classes and the calls of the shared rot-lut launcher |
| `include/strix/family_unbound_levers.hpp` | the launch-time answer of a family for a multiplier it has no binding for: the refusal by name or the decline record |

## Switches

| switch | values | default | tier |
|---|---|---|---|
| `STRIX_PAGED_KV_MODE` | see [paged KV binding](paged-kv-binding.md) | `off` | per value |
| `STRIX_PAGED_TRIGRAM_LOOKUP` | `0`, `1` | `0` | FAST, TURBO |
| `STRIX_BLOCK_DRAFT_BURST` | `0`, `1` | `0` | FAST, TURBO |
| `STRIX_ROT_LUT_PACK` | path of a checked rot-lut pack | unset | FAST, TURBO (6-bit pack); TURBO (a pack with a 4-bit entry) |

A value other than the listed ones is refused at startup. A switch that is set but not admitted on
the route is recorded as a `strix-decline/v1` line with its reason; a switch that would change what
the run computes on a route that cannot honor it is refused by name instead.

## Family bindings

| family | paged KV | burst gear and paged lookup | rot-lut pack |
|---|---|---|---|
| Inkling 2 Mini (`src/inkling2/inkling2_mini_multipliers.hpp`) | refused by name: the resident decoder has no reader of the shared 64-token pages | chain arms of the command line and of the lone served lane | verified; head, dense and expert classes declined |
| Nemotron 3.5 Bolt E4B (`src/gemma4/engine/multipliers.hpp`) | refused by name: no decode attention launcher reads the shared pages | the DFlash draft session of the run, whichever arm holds it | refused by name: no binding |
| Hy4 (`src/hy4/hy4_rot_lut.hpp`) | refused by name: the forward reads its contiguous KV | declined by record: no arm takes the shared gear or the lookup stream | verified; head, dense and expert classes declined; a split GGUF is refused |
| ERNIE (`include/strix/ernie/rot_lut.hpp`) | refused by name: the forward reads its contiguous KV | declined by record: the `--draft` arms are the engine's own | verified; head, dense and expert classes declined |
| DeepSeek-V4.1 (`src/deepseek41_pair_defaults.cpp`) | refused by name | declined by record | refused by name: its rot-lut matrices come from the [hybrid overlay](hybrid-rot-lut-overlay.md) |
| GLM-5.3 (`src/glm/load/glm_rank_defaults.hpp`) | refused by name | declined by record | refused by name: hybrid overlay |
| MiniMax-M3.1 (`src/minimax/engine/mm_defaults.cpp`) | refused by name | declined by record | refused by name: hybrid overlay |
| Qwen HIP decode (`apps/qwen_effective_config.hpp`) | refused by name: no launcher reads the shared pages yet | the paged lookup is bound in the MTP bridge; the shared burst gear is declined by record (the engine has its own [burst depth](speculative/burst-depth-and-block-drafter-contract.md)) | bound: [rot-lut pack binding](rot-lut-pack-binding.md) |

Every row is one rule for the family's command line and its server: the answer is given where the
family resolves its launch (its defaults resolver, or the load hook both entry points call). A cell
that says refused or declined without a binding of its own answers through
`include/strix/family_unbound_levers.hpp`: a set switch is never ignored. For `STRIX_ROT_LUT_PACK`
the refusal is for a value that names a pack: the opt-out (`0` / `off` / `false` / `no` / `none`)
passes through, and `auto` is a decline record under FAST / TURBO, never a refusal. The CUDA entry points
(DeepSeek-V4.1 replica, Qwen) and the dense Qwen3.8-27B engine do not read these switches; the
Inkling 2 Mini binding is one file for its HIP and CUDA backends.

### Paged KV

A bound `STRIX_PAGED_KV_MODE` asks for a different KV store. A family whose attention launchers do
not read the block-tiled pages refuses the value at startup and names the route, so a run never
reports a paged identity it did not execute. `off` and unset pass through.

### Burst gear

`STRIX_BLOCK_DRAFT_BURST=1` lets the shared burst controller (`strix/spec/verify_width_optimizer.hpp`)
pick the draft depth of the block drafter per round among 4, 8 and 16 rows, capped at the
drafter's block. It decorates the block arm only and changes how many drafted tokens are offered;
the target verifies every token, so the emitted ids are the target's. The policy is structural
(promotion and demotion thresholds on accepted rows), not a measured cost model: the width cut
that needs per-device verify costs is not bound and needs a load-time calibration first. A drafter
with fewer than 5 rows has one depth only and declines.

### Paged lookup

`STRIX_PAGED_TRIGRAM_LOOKUP=1` puts the paged trigram lookup (identity `paged-trigram-lookup-v1`)
in front of the model drafter: a round whose history holds a continuation is drafted by copy and
the model drafter runs otherwise. The stream holds one slot of the shared adapter, fed with the
prompt where the route hands it over and with every committed token after that.

### Routes that draft without the chain arms

A resident device round and a served multi-lane round draft and verify inside the device program.
The two draft multipliers do not run there; the first such round records one decline per admitted
switch (`route=resident-block` or `route=served-round`). An SCL load declines them as well.

### Rot-lut pack

`STRIX_ROT_LUT_PACK=FILE` binds a checked pack to the family's checkpoint. Binding refuses, by name:
a baseline run or a tier below the pack's first gate, a pack coded from another checkpoint, an entry
the family's naming map does not declare, an expert entry of a tensor that is not a routed bank, and
an entry whose checkpoint source differs from the bytes the pack was coded from.

Each family declares the stage classes its forward executes from a pack (`stage_forms`). None does
yet, so a bound pack is verified and every class it covers is recorded as a decline
(`lever=STRIX_ROT_LUT_PACK:head|dense|moe`); nothing is uploaded and the forward is unchanged. The
receipt line states the pack identity and, per class, the entry count and `consumed` or `declined`.
A family turns a class on by binding the shared launcher through `hip_rot_lut_family.hpp` in that
stage and passing its device receipt and quality gate; the pack then enters the run's identity.

## Tests

| suite | covers |
|---|---|
| `strix-family-multipliers-tests` | gear transitions, both decorators, the lookup stream, equal ids with and without the multipliers, the declines, the family KV refusals, the Inkling 2 and Nemotron adapters |
| `strix-family-unbound-levers-tests` | the shared rule of an unbound multiplier (refusals by name, decline records, malformed values, bound multipliers left to their owner) and the Hy4, ERNIE and Nemotron routes; the DeepSeek-V4.1, GLM-5.3 and MiniMax-M3.1 resolvers are covered by `strix-deepseek41-pair-defaults-tests`, `strix-glm5-rank-defaults-cpu-tests` and `strix-minimax-defaults-tests` |
| `strix-rot-lut-family-tests` | the pack contract and its refusals, per-stage declines and receipt, the Hy4, ERNIE and Inkling 2 naming maps, one real pack through each family's request |
| `strix-hip-rot-lut-family-tests` | device upload of the consumed classes only, expert views, both calls bitwise equal to the shared launcher called directly, the argument contract (GPU fixture, synthetic pack) |
