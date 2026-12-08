# Two-node inference

Run one process on each node. Use the same pack, tier, model options, context
and slot count on both nodes, with ranks 0 and 1 and a transport supported by
the selected engine. The mode is a startup option for both generation and HTTP.
See [topology and rank placement](../topology.md) for links and device budgets.

## Choosing a mode

`--pair-mode=auto` exchanges the available memory of the selected devices
before loading their model owners. Each candidate uses the deployment
admission ledger. It pays for the selected weight pack, the state reservation
for the requested context and slots, workspace, staging, other mandatory
owners and the safety margin. The ledger admits optional cache capacity from
the remainder. It keeps the requested context and slots fixed.

| Value | Selection |
| --- | --- |
| `auto` | Run an independent replica on every node that can hold the whole model. In a mixed pair, the fitting node runs its replica and the other node is idle. If neither fits, consider the engine's split route and require its assigned owners to fit on both nodes. |
| `replica` | Require an available whole-model worker and a fitting footprint. Each admitted worker serves requests independently. |
| `split` | Require the engine's bound tensor, expert or stage partition to fit on both nodes. |
| `disaggregate` | Request separate prefill and decode ownership with state handoff. The current Qwen and DeepSeek bindings refuse this value until the same handoff is available in both generation and HTTP. |

Omitting the flag keeps the engine's existing launch behavior. An explicit
mode refuses a missing executor or a failed admission. In `auto`, if an engine
lacks a replica executor, its admitted split route may run and the receipt gives
the reason. The installed RAM rating is a capacity class. Free device memory and
the admitted owners determine the route.

## Qwen4 replicas and paired prefill

At the same context and slots, a Qwen4 35B-A3B pack can fit whole on nodes in
both the 128 GiB and 192 GiB capacity classes. On each host, set `RANK` to
that host's rank and start its worker. Select a positive `--http-batch` cap
for batched workers, or `--http-batch 0` for one serial request slot.

```sh
export STRIX_QWEN_DESCRIBED_MODELS=qwen4-35b-a3b
strix-serve --model qwen4-35b-a3b --asset ./qwen4.gguf --profile exact \
    --rank "$RANK" --pair-mode=auto --bind 0.0.0.0 --port 8080 \
    -- --transport usb4auto --context 8192 --http-batch 0
```

Give the two running workers to the [HTTP router](../../router.md) with `--replica` twice, or
send requests directly to an admitted worker. A mixed pair with one admitted
replica uses that worker's URL. See [the Qwen4 pack guide](../../models/qwen4-35b-a3b.md)
for the loader and drafter assets.

To run paired prefill on a single CLI request, use the separate
[Qwen pair-prefill launch](../prefill/pair-prefill.md). Its stages cooperate on
the prompt and the handoff can continue decode on one node. For example, with
`RANK` set on each node, run the same pack and prompt on both ranks.

```sh
STRIX_QWEN_PF_PIPE=1 STRIX_QWEN_PF_PIPE_DECODE=1 \
  strix-hip-decode-token ./qwen4.gguf --rank "$RANK" --transport usb4auto \
    --profile exact --context 32768 --prompt-ids ./prompt.ids --generate 32 --no-mtp \
    --known-prefix-window --known-prefix-full-rows --known-prefix-prefill-rows 2048
```

## DeepSeek V4.1 Flash

The HIP pair uses expert parallelism and can include tensor parallel attention.
For a pack that needs more than the usable memory of a 128 GiB node but fits
in the combined rank budgets, expect split serving. This command uses the
header-sized GGUF rows route, with optional peaks omitted from the example.

```sh
STRIX_DS41_PACKS=0 strix-serve --model deepseek-v4.1-flash \
    --asset ./deepseek.gguf --profile exact --rank "$RANK" --pair-mode=auto \
    -- --transport usb4auto --context 8192 --slots 4 --prefill-path rows \
       --no-dspark --cache-profile off --session-cache off
```

Use the rank-0 HTTP listener. The same selector examines a whole model on
192 GiB nodes. If it fits, inspection reports `preferred: replica`. HIP
serving currently uses the admitted split route even in that case, because
its whole-model worker is unbound. The [DeepSeek production guide](../../models/deepseek-v4.1/production-defaults.md)
covers the full split launcher and its assets. Drafter, heterogeneous stage,
vision, trellis and some cache options require additional peak accounting
before they can be used with the selector.

## Pair options by executable

Family options go after `--` when you invoke a launcher. Check the family
executable's `--help` for the values it accepts.

| Option | Where and what it controls |
| --- | --- |
| `--pair-mode auto\|replica\|split\|disaggregate` | HIP Qwen and DeepSeek V4.1 startup selection. Qwen's server config also accepts `pair_mode`. |
| `--pair-form auto\|single\|replica\|layer-pair-serve\|tp2-resident` | Qwen resident layout and session ownership. See [resident pair forms](../prefill/pair-prefill.md#resident-pair-forms-after-the-prefill) for restrictions. |
| `--pair-cut L` | Qwen3.8 dense and Hy4 HTTP layer seam. Rank 0 owns layers through `L-1` and rank 1 starts at `L`. |
| `--pair-placement layers\|tensor` | Hy4 rank decode placement. Sets layer ownership or tensor sharding. |
| `--pair-receipt FILE` | Hy4 rank input containing measured placement bands. Use the same receipt on both ranks. |
| `--pair-split-tail auto\|PCT` | H3 Image schedules a second K/V exchange for the last percentage of rows. `0` uses one message. |
| `--pair-timing` | H3 Image prints accumulated GPU exposure per step. |
| `--pair-port N` | Qwen3.8 dense and Hy4 TCP pair link port. It is separate from the HTTP listener port. |
| `--pair-mbps N` | `strix-qwen-chain-plan` pair payload rate for the planner, in MB/s. |
| `--pair-decode-batch on\|off` | ERNIE packs ready decode slots into one forward per rank. Match both ranks. |
| `--pair-decode-shape auto\|grouped\|rotated` | ERNIE pair decode arrangement. See the [ERNIE pair guide](../../models/ernie-5.5-flash-preview/device-pair.md). |
| `--pair-model FILE` | Hy4 rank model description used by the placement binding. |

## Receipts and inspection

For a live startup, read the `pair-mode` JSON line on each rank. In
`--print-effective-config`, read the `pair_mode` object. Inspect without a
peer connection by passing `--deploy FILE` with the rank-ordered measured
inventory described in [deployment manifests](../../deployment.md). The local
probe replaces its manifest entry. An inspection without two valid device
observations reports `pending`; live startup obtains the peer's measurement.

Compare `requested`, `preferred`, `effective` and `reason`, then verify
`context`, `slots` and each node's `role`. Under `nodes[].whole` or
`nodes[].split`, confirm `free_bytes` covers `required_bytes + margin_bytes`
where `fits` is true. The same object lists weights, KV, workspace, staging
and free bytes left after admission. The split executor's `connected` and
`rank ...: weights ... loaded` lines confirm loading. The router's
`effective-multi-device` receipt and `GET /router/status` are available when
using its placement-aware launch.
