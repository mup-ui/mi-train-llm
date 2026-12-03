# mi-train-llm

Train a small language model on your own PC, then chat with it in the console or in a native chat UI. One executable, no browser, no web view, no runtime dependencies.

**Desktop only. This app is NOT meant for phones or tablets.**

## Quick start

**1. Get the exe**

Download [mi-train-llm-v0.1.0-windows-x64.zip](https://github.com/mup-ui/mi-train-llm/releases/latest), extract `mi-train-llm.exe` into any folder. No install step, it runs as-is. (Prefer building it yourself? See [Build](#build).)

**2. Train a model**

Open a terminal in that folder and give it any UTF-8 text file (a book, lyrics, chat logs, anything):

```sh
mi-train-llm train --dataset mytext.txt --name my-run
```

You get live progress (loss and speed) and a checkpoint in `runs/my-run`. No dataset handy? `mi-train-llm train --dataset data/sample.txt --name my-run` uses the tiny sample bundled in the repo.

**3. Chat with it**

```sh
mi-train-llm chat                # console, loads the newest run
mi-train-llm ui                  # chat window (also the default with no arguments)
```

That is the whole loop: text file in, model out, chat with it.

## Commands

| Command | What it does |
| --- | --- |
| `mi-train-llm train --dataset <file> --name <run>` | Train a model, checkpoint saved to `runs/<run>` |
| `mi-train-llm chat --model runs/<run>` | Chat in the console (newest run if `--model` is omitted) |
| `mi-train-llm teach --model runs/<run> --text "..."` | Feed knowledge into the weights |
| `mi-train-llm teach --model runs/<run> --file facts.txt` | Feed knowledge from a file |
| `mi-train-llm forget --model runs/<run>` | Erase the last feed, exact restore from snapshots |
| `mi-train-llm forget --model runs/<run> --all` | Erase every feed |
| `mi-train-llm ui` | Open the chat UI |
| `mi-train-llm wiki` | Print the agent wiki for coding plugins |

Useful training options: `--steps --batch --ctx --layers --heads --embd --lr --seed`. Defaults are 2000 steps, batch 4, context 256, 4 layers x 4 heads x 128 embd.

Inside console chat: `/system <text>`, `/temp <f>`, `/max <n>`, `/feed <text>`, `/forget`, `/new`, `/help`, `/exit`.

## Feeding knowledge

`teach` trains the fed text into the model itself, not into a prompt, and it snapshots the weights first. So the model actually knows the fact, and `forget` undoes it instantly and exactly. The original dataset is replayed during a teach pass to keep older behavior from washing out. The UI has the same tools in the Knowledge panel: a feed box and an Erase last button.

## Coding into the model

Drop a `plugin.rhai` file into the run directory and it loads with the model, in the console and in the UI. All hooks are optional, no presets: `on_load`, `on_turn`, `on_logits` (a per-token logit filter with persistent working state), and `tokenize` / `detokenize` to replace the built-in tokenizer entirely. Run `mi-train-llm wiki` for the full contract plus copy-paste patterns like emotional working vectors and custom tokenizers. Scripts have no IO and no network access.

## Good to know

- A checkpoint is a plain folder: `model.safetensors`, `config.json`, `vocab.json`, plus `dataset.txt` and `knowledge.json` once you teach it.
- The UI remembers your model, system prompt, and sampling settings in `chat-settings.json`.
- The engine ([candle](https://github.com/huggingface/candle), Hugging Face's Rust ML stack) is a small char-level transformer. Training computes on the CPU; the UI renders on the GPU.
- Generation keeps a KV cache and rebuilds its sliding window once per quarter-context, so replies stream at roughly 2 ms per token in release mode and long replies stay about 4x faster than a naive loop. Training runs at a few hundred tokens/s on a quad-core CPU.

## Requirements

| | Minimum |
| --- | --- |
| OS | Windows 10/11 64-bit |
| GPU (UI rendering) | AMD Radeon or NVIDIA GeForce GTX (any Vulkan or DirectX 12 capable card) |
| CPU (training) | AMD Ryzen (or any modern x86-64 quad-core) |
| RAM | 8 GB |
| Runtime | None. Single self-contained exe |

The UI renders through wgpu (DirectX 12 / Vulkan) and falls back to OpenGL if that fails. Training runs on the CPU, so no specific GPU brand is required.

## Build

Requires Rust 1.85+ (`rustup`).

```sh
cargo build --release
```

The exe lands at `target/release/mi-train-llm.exe` on Windows (`target/release/mi-train-llm` elsewhere). Tagged commits (`v*`) trigger a GitHub Actions workflow that builds the Windows exe and attaches it to a GitHub Release.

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
