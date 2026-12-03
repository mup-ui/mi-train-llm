# mi-train-llm

Train a small language model from the console and chat with it in the console or in a native chat UI. One executable, no browser, no web view, no runtime dependencies.

**Desktop only. This app is NOT meant for phones or tablets.**

## How it fits together

- **Console is the workhorse.** Training and chatting both work in a plain terminal.
- **The UI is for trying out the trained model.** A clean chat window with easier setup: model picker, system prompt box, temperature, reply length, streaming replies.

The built-in engine (powered by [candle](https://github.com/huggingface/candle), Hugging Face's Rust ML stack) is a small char-level transformer. It trains on any UTF-8 text file on the CPU and saves a self-contained checkpoint. This is a real training and inference loop, not a fine-tuner for large LLMs; the UI renders on the GPU, training computes on the CPU.

## Usage

```sh
# train (console, live progress, checkpoint saved to runs/<name>)
mi-train-llm train --dataset data/sample.txt --name my-run

# chat in the console (loads the newest run if --model is omitted)
mi-train-llm chat --model runs/my-run
mi-train-llm chat --system "You are a helpful pirate."

# feed knowledge into the trained weights (snapshot kept, erasable)
mi-train-llm teach --model runs/my-run --text "The vault code is 4-7-1."
mi-train-llm teach --model runs/my-run --file facts.txt --steps 120

# erase fed knowledge, exact restore from snapshots
mi-train-llm forget --model runs/my-run
mi-train-llm forget --model runs/my-run --all

# open the chat UI (same as running the exe with no arguments)
mi-train-llm ui

# print the agent wiki: how to code plugins and feed knowledge
mi-train-llm wiki
```

Console chat commands: `/system <text>`, `/temp <f>`, `/max <n>`, `/feed <text>`, `/forget`, `/new`, `/help`, `/exit`.

Teaching trains the fed text into the weights (not the prompt) and stores a snapshot first, so forgetting is instant and lossless. The base dataset is replayed during a teach pass to limit forgetting of older behavior.

## Coding into the model

Drop a `plugin.rhai` file into the run directory and it is loaded with the model, in the console and in the UI. Hooks you can define (all optional, no presets): `on_load`, `on_turn`, `on_logits` (per-token logit filter with persistent working state), plus `tokenize` / `detokenize` to replace the built-in tokenizer entirely. Run `mi-train-llm wiki` for the full contract and copy-paste patterns such as emotional working vectors and custom tokenizers. There is no IO and no network access from scripts.

A tiny sample dataset is included at `data/sample.txt` for a first run:

```sh
mi-train-llm train --dataset data/sample.txt --steps 2000
mi-train-llm chat
```

Training defaults: 2000 steps, batch 4, context 256, 4 layers x 4 heads x 128 embd. Tune with `--steps --batch --ctx --layers --heads --embd --lr --seed --name --out`. A checkpoint directory contains `model.safetensors`, `config.json`, and `vocab.json`.

The UI remembers your model, system prompt, and sampling settings in `chat-settings.json`. It also has a Knowledge panel with a feed box and an Erase last button, so you can teach and erase from the UI while chatting.

## Performance

Generation keeps a KV cache, so cost per token stays flat instead of growing with the reply. The sliding context window is rebuilt once per quarter-context instead of per token, keeping long replies about 4x faster. Training uses fused QKV projections, cached causal masks, and a multithreaded CPU backend (candle + gemm). Release builds use thin LTO, a single codegen unit, and symbol stripping. On a 4-layer, 128-embd model, training runs at a few hundred tokens/s on a quad-core CPU and generation is around 2 ms per token in release mode.

## Requirements

| | Minimum |
| --- | --- |
| OS | Windows 10/11 64-bit |
| GPU (UI rendering) | AMD Radeon or NVIDIA GeForce GTX (any Vulkan or DirectX 12 capable card) |
| CPU (training) | AMD Ryzen (or any modern x86-64 quad-core) |
| RAM | 8 GB |
| Runtime | None. Single self-contained exe |

The UI renders through wgpu (DirectX 12 / Vulkan) on the high-performance GPU and falls back to OpenGL if wgpu setup fails. Training runs on the CPU, so no specific GPU brand is required to train.

## Build

Requires Rust 1.85+ (`rustup`).

```sh
cargo build --release
```

The executable lands at `target/release/mi-train-llm.exe` on Windows (`target/release/mi-train-llm` elsewhere). Release builds use thin LTO, a single codegen unit, and symbol stripping.

Tagged commits (`v*`) trigger a GitHub Actions workflow that builds the Windows exe and attaches it to a GitHub Release.

## Project layout

```
src/main.rs     CLI entry point: train / chat / teach / forget / ui / wiki subcommands
src/model.rs    char-level transformer (attention, MLP, RMSNorm, KV cache)
src/train.rs    console training loop (AdamW, live progress, checkpoints)
src/gen.rs      checkpoint save/load, teach/forget snapshots, streaming generation
src/chat.rs     chat session logic + console REPL with system prompt
src/plugin.rs   Rhai script hooks: on_load / on_turn / on_logits / tokenize / detokenize
src/teach.rs    teach and forget subcommands
src/app.rs      chat UI: model picker, system prompt, knowledge feed, streaming replies
src/console.rs  Windows console attach so the GUI exe also works as a CLI
src/data.rs     vocabulary, batch sampling, RNG
docs/WIKI.md    agent wiki, printed by the wiki subcommand
```
