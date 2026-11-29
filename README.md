# Strix Halo engine lab

[English](README.md) · [Español](README.es.md)

Strix runs inference on one AMD Strix Halo node or two nodes linked by USB4, with optional NVIDIA RTX routes.
Placement uses declared or measured memory and bandwidth. The device catalog includes a Gorgon Halo 192 GiB
profile with adjustable rank budgets and bandwidth calibration pending. [Device topology and rank placement](docs/engine/topology.md).
It runs Qwen3.8-Flash-Next, DeepSeek V4.1 Flash, MiniMax M3.1 Flash and GLM-5.3 Flash in production.
Additional routes cover Qwen3.8-27B, Hy4-flash, Inkling 2 Mini, ERNIE 5.5 Flash Preview,
Nemotron 3.5 Bolt E4B, MiniMax H3 (audio + video) and MiniMax-H3-Image (text to image).
Models declare their forward pass, tensor roles, state and drafters as specifications on the shared core.
Each generation path binds its model's drafter by default. Compatible assets and target verification
determine whether a request can draft. The shared cohort decoder schedules independent request
lanes and selects among the proposal arms a route binds.
[Model specifications](docs/model-specification.md) · [Cohort serving](docs/engine/scheduling/multi-request-cohort.md#shared-serving-decoder) ·
[KV state](docs/architecture/07-state-kv-and-recurrence.md#shared-kv-and-tier-policy).

Qwen3.8-27B and Hy4-flash can split pair prefill by layer while keeping tensor-parallel decode. The shared
low-precision contract binds storage formats and device capabilities to backend kernels. EXACT preserves the
declared reference bits, FAST enables gains that pass gate v2, and TURBO adds measured gains by explicit opt-in.
The same build selects the tier and individual levers at runtime.
[Pair prefill](docs/engine/prefill/pair-prefill.md#layer-split-prefill-before-tensor-parallel-decode) ·
[Low-precision operations](docs/architecture/06-quantization-and-numerics.md#shared-low-precision-operations) ·
[Tiers and gate v2](docs/methodology.md#tiers-and-gate-v2).

The [adaptive depth and SCL options](docs/quality/adaptive-depth.md) default to off.
They use shared plans and model-declared settings. The default preserves each model's
native depth, including Inkling 2 Mini's trained loop.
[Q-gate](docs/quality/q-gate.md) evaluates explicit quality modes against paired controls.

## Results

The [performance ledger](docs/records/best_on_record.md) records measurements by model, route,
hardware and profile. For the latest route-specific qualification and rollout status, see
[cohort serving](docs/engine/scheduling/multi-request-cohort.md#shared-serving-decoder) and
[KV precision](docs/architecture/07-state-kv-and-recurrence.md#shared-kv-and-tier-policy).

<a id="hardware"></a>

## Different hardware

The deployment planner budgets measured device memory for the requested KV context,
workspace and supported weight formats/topologies before loading. See
[deployment on different hardware](docs/deployment.md) for inspection, TOML examples,
orchestrator APIs and current integration limits, including pending INT4 runtimes.

## Quick start

`strix-serve --model NAME --profile fast` starts the configured server. Use
`strix run --model NAME --profile fast` for CLI generation. Replace `fast` with
`exact` or `turbo` to select another column in the model TOML. When omitted,
the model's recorded preset selects the tier. FAST admits qualified levers for
the active regime.
TURBO inherits that set. Qwen3.8-27B HIP decode CLIs select Int8G16 KV in FAST.
The incoming HIP TURBO option selects Int4G16 and can be overridden with `--kv int8`
or `--kv bf16`. Dense Qwen CUDA selects E4M3 KV in admitted TURBO regimes and has
separate READY four-bit options. DeepSeek keeps its model-defined KV in every tier.
[KV defaults and qualification](docs/architecture/07-state-kv-and-recurrence.md#shared-kv-and-tier-policy).

For the short commands, put the local asset and launch arguments in
`launch/NAME.toml` in your working directory. Use one file per model on each node.
The paths in the file are relative to the working directory.

```toml
# launch/qwen3.8-flash-next.toml
[serve]
asset = "MODEL.gguf"

[run]
asset = "MODEL.gguf"
args = ["--prompt-ids", "prompt.ids", "--generate", "256"]
```

An optional `backend = "hip"` or `backend = "cuda"` selects a backend.
For a pair, put the rank and transport options in `args` on each node.
Alternatively, supply the asset and native arguments on the command line as shown below.
Add `--print-effective-config` before `--` to print the selected lever column, weight formats,
KV policy and drafter declaration, then exit. When an asset is configured or supplied,
the native resolver also prints its effective settings using the startup inputs it has.

| Model | Device | Serve | CLI |
|---|---|---|---|
| Qwen3.8 Flash Next | Strix, one node | `strix-serve --model qwen3.8-flash-next --profile fast --asset MODEL.gguf -- --prompt-ids calibration.ids --generate 64 --http-batch 8` ([calibration prompt](docs/models/qwen3.8/README.md#serving-quick-start)) | `strix run qwen3.8-flash-next --profile fast --asset MODEL.gguf -- --prompt-ids prompt.ids --generate 256` |
| Qwen3.8 Flash Next | Strix pair | Pair CLI | `strix run qwen3.8-flash-next --profile fast --asset MODEL.gguf -- --prompt-ids prompt.ids --generate 256 --deploy deploy.toml --rank R --transport usb4auto` |
| Qwen3.8 Flash Next | RTX, Windows | `strix-serve --model qwen3.8-flash-next --profile fast --backend cuda --asset MODEL.gguf -- --tables TABLES --rope-table rope_cs.bin` | — |
| Qwen3.8-27B | Strix, one node | — | `strix run qwen3.8-27b --profile fast --asset MODEL.gguf -- --prompt-ids @prompt.ids --gen 256` |
| Qwen3.8-27B | Strix pair | — | `strix run qwen3.8-27b --profile fast --asset MODEL.gguf -- --prompt-ids @prompt.ids --gen 256 --tp-rank R --tp-transport usb4auto` |
| Qwen3.8-27B | RTX, Windows | — | `strix run qwen3.8-27b --profile fast --backend cuda --asset MODEL.gguf -- --prompt-ids IDS --n-gen 256` |
| DeepSeek V4.1 Flash | Strix pair | `strix-serve --model deepseek-v4.1-flash --profile fast --asset MODEL.gguf -- --rank R --transport usb4auto` | `strix run deepseek-v4.1-flash --profile fast --asset MODEL.gguf -- --rank R --transport usb4auto` |
| DeepSeek V4.1 Flash | RTX, Windows | Imported-state worker | `strix run deepseek-v4.1-flash --profile fast --backend cuda --asset MODEL.gguf -- --receipt RECEIPT.json --import-state STATE.bin --ref GREEDY.log` |
| MiniMax M3.1 Flash | Strix pair | `strix-serve --model minimax-m3.1-flash --profile fast --asset MODEL_DIR -- --rank R --transport usb4-auto` | `strix run minimax-m3.1-flash --profile fast --asset MODEL_DIR -- R usb4-auto OUTPUT_DIR` |
| GLM-5.3 Flash | Strix pair | `strix-serve --model glm-5.3-flash --profile fast --asset MODEL_DIR -- --world 2 --rank R --transport usb4-auto` | `strix run glm-5.3-flash --profile fast --asset MODEL_DIR -- --world 2 --rank R --transport usb4-auto --prompt PROMPT.u32 --decode 64` |
| Nemotron 3.5 Bolt E4B | Strix, one node | `strix-serve --model nemotron-3.5-bolt-e4b --profile fast --asset MODEL.gguf -- --rope-tables TABLES --tokenizer tokenizer.json` | `strix run nemotron-3.5-bolt-e4b --profile fast --asset MODEL.gguf -- --rope-tables TABLES --ids prompt.ids --max-tokens 256` |
| Hy4 Flash | Strix, one node | Host inspection | `strix run hy4-flash --profile fast --asset PART1.gguf -- PART2.gguf --ids-file prompt.ids --gen 256` |
| Hy4 Flash | Strix pair | Host inspection | `strix run hy4-flash --profile fast --asset PART1.gguf -- PART2.gguf --ids-file prompt.ids --gen 256 --rank R --transport usb4auto` |

Run pair commands on both nodes and substitute `0` and `1` for `R`. The Qwen Flash Next pair command
uses a deployment file declaring a pipeline. Dashes indicate unavailable launcher routes.
Hy4 CLI receipts use BASE as the device reference. Required build targets and sidecar assets
are listed in the engine guides. [Getting started](docs/getting-started/README.md)

### Native build and launch

One node. You need the ROCm toolchain, the model GGUF and a `prompt.ids` file from the tokenizer.

```bash
git clone https://github.com/hyukudan/strix-halo-engine-lab.git
cd strix-halo-engine-lab
export PATH=/opt/rocm/core-10.1/bin:$PATH
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151 \
  -DCMAKE_HIP_COMPILER=/opt/rocm/core-10.1/bin/amdclang++ \
  -DSTRIX_ENABLE_HIP_RUNTIME=ON \
  -DSTRIX_ENABLE_EXPERIMENTAL_Q4K_A8_RUNTIME=ON \
  -DSTRIX_BUILD_EXPERIMENTAL_Q4K_A8_PROBE=ON \
  -DSTRIX_USE_OPENSSL_SHA256=ON -DBUILD_TESTING=ON
ninja -C build strix-hip-decode-token
./build/strix-hip-decode-token Qwen3.8-Flash-Next-UD-Q4_K_XL.gguf $(cat prompt.ids) --generate 256
```

The run prints a JSON receipt with token IDs and timing. Add `--print-effective-config` to see the resolved
configuration before any device work. With the [drafter bundle](docs/engine/speculative/mtp-native-cli.md#default-mtp-drafter-bundle)
beside the model this command decodes with exact MTP speculation; without it, or with
`--no-mtp` / `STRIX_MTP=0`, it decodes the same tokens one at a time.

Pair (DeepSeek). Two nodes with 128 GB each and two USB4 cables. Run on both nodes, with `--rank 1` and the other
address on the second one:

```bash
scripts/pair/ds41-pair init --rank 0 --peer user@node-b --model-dir /path/to/models
scripts/pair/ds41-pair check && scripts/pair/ds41-pair driver && scripts/pair/ds41-pair build && scripts/pair/ds41-pair fetch
scripts/pair/ds41-pair run --both    # rank 0 only
scripts/pair/ds41-pair smoke         # rank 0 only
```

The script prints root steps and never runs them silently. Details: [pair setup](docs/pair-setup.md).
Every engine's build and launch command: [getting started](docs/getting-started/README.md).

<a id="models"></a>

## Model matrix

`fast` selects qualified options for the regime. `quality` uses a higher-precision pack where one exists.

| Model | Single / pair | Profiles | Memory | Weights |
|---|---|---|---|---|
| Qwen3.8-Flash-Next (UD-Q4_K_XL) | single, two replicas behind a router or opt-in pair prefill | MTP with drafter bundle; automatic prefill; `fast` | 111 GB weights on a 128 GB node | [UD-Q4_K_XL GGUF](https://huggingface.co/hyukudan/Qwen3.8-Flash-Next-GGUF-mirror) (mirror of `unsloth`, read as published); [distilled Q8_0 MTP draft head](https://huggingface.co/hyukudan/Qwen3.8-Flash-Next-MTP-distillG-Q8_0) |
| Qwen3.8-27B (IU4 GGUF) | single or TP pair, opt-in HIP build | FAST model preset, EXACT reference, route-specific TURBO | 128 GB per node | [GGUF contract](docs/models/qwen3.8-27b/README.md) |
| Hy4-flash (Q4_K_M GGUF) | single or USB4 pair, experimental HIP build | FAST default; BASE reference | 128 GB per node | [two-part GGUF](docs/models/hy4-flash/README.md#pack) |
| DeepSeek V4.1 Flash (2-bit experts, 6.5-bit trellis dense) | pair over USB4 | FAST model preset, EXACT reference | 2 x 128 GB | [expert GGUF](https://huggingface.co/hyukudan/deepseek-v4.1-flash-gguf-mirror), [dense overlay](https://huggingface.co/hyukudan/DeepSeek-V4.1-Flash-1017-strix-dense-U6), [trellis packs](https://huggingface.co/hyukudan/DeepSeek-V4.1-Flash-1017-strix-trellis-EXL3) |
| MiniMax M3.1 Flash (EXL3 3.06 bpw) | pair TP2 | FAST model preset, EXACT reference | 2 x 128 GB | [EXL3 3.06 bpw](https://huggingface.co/hyukudan/MiniMax-M3.1-Flash-EXL3-EAQ-v1-3.06-bpw-mirror) (mirror of `Mia-AiLab`, with our EXL3 draft); [draft source](https://huggingface.co/hyukudan/MiniMax-M3.1-Flash-DFlash2-mirror) |
| GLM-5.3 Flash (EXL3 4.05 bpw) | pair TP2 | FAST model preset, EXACT reference, TURBO with admitted WMMA prefill | 2 x 128 GB | [EXL3 4.05 bpw](https://huggingface.co/hyukudan/GLM-5.3-Flash-exl3-mirror) (mirror of `turboderp`) |
| Inkling 2 Mini | single HIP or CUDA, or served replicas | EXACT model preset, FAST and TURBO by regime | Budget at load | [Checkpoint and route details](docs/models/inkling2-mini/README.md) |
| ERNIE 5.5 Flash Preview | HIP pair | EXACT model preset, automatic admitted drafting | Budget per rank | [Pair and assets](docs/models/ernie-5.5-flash-preview/device-pair.md) |
| Nemotron 3.5 Bolt E4B (Q4_K_M; EXL3 for `quality`) | single, opt-in build; opt-in pair prefill (`STRIX_G4_PAIR=1`) | exact default; `fast`; `quality` | 128 GB per node | official Q4_K_M GGUF (not mirrored by us); [EXL3 pack](https://huggingface.co/hyukudan/Nemotron-3.5-Bolt-E4B-EXL3); [MTP drafter](https://huggingface.co/hyukudan/Nemotron-3.5-Bolt-E4B-MTP-Drafter) |
| MiniMax H3 (audio + video) | single or pair, opt-in build | dense reference; FAST levers each with its own flag | 128 GB per node | not published by us; upstream [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/54472221d27c695fca9621b0c3ed52f06c4af707) ([files](docs/models/minimax-h3/README.md#install-and-run)) |
| MiniMax-H3-Image (int8 or W4A8) | single or pair (`strix-h3-image`), opt-in build | GPU VAE; `--parallel sequence` for one image, `request` for several | 128 GB per node | not published by us; upstream [Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image/tree/0bb149f51e3156ed4b90dd45d5620346bfe1df8f) |

Our weights on Hugging Face: [huggingface.co/hyukudan](https://huggingface.co/hyukudan). Mirrors keep the upstream files; revisions, file names and licenses: [models and provenance](docs/reproduce.md#models-and-provenance).

<a id="discrete-gpu"></a>

Optional RTX PRO 6000 (96 GB) routes: DeepSeek standalone, DeepSeek RTX + pair, Qwen prefill offload, Qwen serve and
GLM on one card (draft). See [using a discrete GPU](docs/discrete-gpu.md).

Every switch, its default and when other hardware wants a different value: [toggles](docs/toggles.md).
Optional quality levers (off by default, EXACT unchanged): [adaptive depth and selective lookahead](docs/quality/adaptive-depth.md).

## Image input

DeepSeek V4.1 on the two-node pair accepts images in OpenAI-style chat completions. Add an `image_url` part to a user
message. It is off by default: start the server with `--vision <vision GGUF>` on rank 0, together with
`--prefill-path device`.

```bash
curl http://localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": [
    {"type": "text", "text": "Describe this image."},
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}]}]}'
```

Limits: PNG and JPEG only; images over the row budget, video, and image requests with `session_id` are refused. Other
models do not take images yet. Details: [image input](docs/engine/vision.md).

## How it works

- One shared kernel core: GGUF and EXL3 readers, quantized matrix kernels, attention, the memory planner and the
  receipts. The core knows no model.
- Each model family is a module with its own contract, layer walk, plan and gates
  ([model families](docs/models/model-families.md)).
- The engine picks kernels by the number of rows in flight. One-row decode reads the smallest weights.
  Wide verify and prefill use the matrix-core and integer paths ([regime rule](docs/toggles.md#the-regime-rule)).
- Verified speculation includes a per-regime drafter selector on eligible routes. See the [drafter selector](docs/architecture/09-speculative-decoding.md#per-regime-drafter-selector) and [tier defaults](docs/toggles.md#profiles-and-automatic-admission).
- The pair uses direct USB4 for tensor parallelism (TP2) or a layer pipeline depending on the engine ([pair](docs/pair.md)).
- Every default has a measured gain and an off switch ([optimizations](docs/optimizations.md)).
- Adding a model: [docs/engine/adding-a-model.md](docs/engine/adding-a-model.md).
- Map of the shared cores and which model uses each: [docs/engine/shared-cores.md](docs/engine/shared-cores.md).

## Documentation

| Topic | Docs |
|---|---|
| Start | [getting started](docs/getting-started/README.md) · [engine reference](docs/getting-started/engine-reference.md) · [reproduce](docs/reproduce.md) |
| Models | [Qwen Flash-Next](docs/models/qwen3.8/README.md) · [Qwen 27B](docs/models/qwen3.8-27b/README.md) · [Hy4-flash](docs/models/hy4-flash/README.md) · [DeepSeek](docs/models/deepseek-v4.1/README.md) · [MiniMax](docs/models/minimax-m3.1/README.md) · [GLM](docs/models/glm-5.3/README.md) · [Nemotron](docs/models/nemotron-3.5-bolt-e4b/README.md) · [MiniMax H3](docs/models/minimax-h3/README.md) · [families](docs/models/model-families.md) |
| Pair and serving | [pair](docs/pair.md) · [pair setup](docs/pair-setup.md) · [serving](docs/serving.md) · [discrete GPU](docs/discrete-gpu.md) |
| Switches | [toggles](docs/toggles.md) · [optimizations](docs/optimizations.md) ([JSON](docs/optimizations.json)) |
| Numbers | [performance](docs/performance.md) · [measured gains](docs/measured-gains.md) · [methodology](docs/methodology.md) |
| Internals | [architecture](docs/architecture/README.md) · [shared cores](docs/engine/shared-cores.md) · [decision register](docs/decisions/decision-register.md) · [implementation status](docs/reference/implementation-status.md) · [sources](docs/reference/sources-ledger.md) |
| Index | [full documentation index](docs/README.md) · [AGENTS.md](AGENTS.md) |

<a id="related-repositories"></a>

## Related repositories

- [strix-halo-usb4-driver](https://github.com/hyukudan/strix-halo-usb4-driver): the Linux patch series that turns
  the Strix Halo USB4 controllers into the direct link between the two nodes.
- [strix-trellis](https://github.com/hyukudan/strix-trellis): the trellis-quantization (EXL3-style) library
  used for DeepSeek's dense weights and MiniMax inference.
- [TensorMeld](https://github.com/hyukudan/tensormeld): placement and routing across nodes and GPUs; its router
  serves the Qwen replicas.
- [tierstream](https://github.com/hyukudan/tierstream): tiered expert streaming across VRAM, pinned host memory
  and NVMe used by the standalone DeepSeek RTX route.

<a id="license"></a>

## License

The engine source is licensed under the **[Apache License 2.0](LICENSE)**, except the Linux kernel
module under `lab/direct_gpu_stream/kernel/`, which is **GPL-2.0-only** as Linux kernel code must be (its license
texts are kept in that directory). Code adopted from other projects keeps its original license and notices. Model
weights are distributed under their own licenses. **Built with MiniMax M3.1-Flash**; its model license
is non-commercial by default. Preserve model and conversion notices and review the applicable terms. Third-party references used for formats and model semantics are
listed with their licenses in [docs/reference/sources-ledger.md](docs/reference/sources-ledger.md).
