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
| Nemotron 3.5 Bolt E4B (`src/gemma4/engine/multipliers.hpp`) | refused by name: no decode attention launcher reads the shared pages | the DFlash draft session of the run, whichever arm holds it | not bound |
| Hy4 (`src/hy4/hy4_rot_lut.hpp`) | not bound | not bound | verified; head, dense and expert classes declined; a split GGUF is refused |
| ERNIE (`include/strix/ernie/rot_lut.hpp`) | not bound | not bound | verified; head class consumed on the rank that owns the whole head (device receipt and gate pending); dense and expert classes declined; the tensor-parallel pair declines every class |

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

Each family declares the stage classes its forward executes from a pack (`stage_forms`). A class
with no form is verified and recorded as a decline (`lever=STRIX_ROT_LUT_PACK:head|dense|moe`);
nothing of it is uploaded and that stage is unchanged. The receipt line states the pack identity
and, per class, the entry count and `consumed` or `declined`. A family turns a class on by binding
the shared launcher through `hip_rot_lut_family.hpp` in that stage and passing its device receipt
and quality gate; the pack then enters the run's identity.

ERNIE declares the head class. With a pack that holds `lm_head.weight`, every head launch (decode,
verify and the last prompt row) on one node and on rank 1 of the layer pair evaluates the integer
form of the pack entry (`project_rows`) on the normalised rows, and greedy picks take the first
maximum of those scores (the screened head reads the BF16 matrix and steps aside). Rank 0 of the
layer pair uploads nothing. The drafter keeps its checkpoint head. Dense and routed entries of the
same pack stay declined, and the tensor-parallel pair declines every class by name. The form
compiles on the device target; its device execution receipt and gate v2 verdict are pending, so it
is an explicit experiment: nothing runs unless `STRIX_ROT_LUT_PACK` is set.

## Tests

| suite | covers |
|---|---|
| `strix-family-multipliers-tests` | gear transitions, both decorators, the lookup stream, equal ids with and without the multipliers, the declines, the family KV refusals, the Inkling 2 and Nemotron adapters |
| `strix-rot-lut-family-tests` | the pack contract and its refusals, per-stage declines and receipt, the Hy4, ERNIE and Inkling 2 naming maps, one real pack through each family's request |
| `strix-hip-rot-lut-family-tests` | device upload of the consumed classes only, expert views, both calls bitwise equal to the shared launcher called directly, the argument contract (GPU fixture, synthetic pack) |
