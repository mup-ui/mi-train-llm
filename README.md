# mi-train-llm

Native desktop console for local LLM training runs. One executable, no browser, no web view, no runtime dependencies.

**Desktop only. This app is NOT meant for phones or tablets.**

## What it does

- Configure a fine-tuning run: base model, dataset, output directory, and hyperparameters (epochs, learning rate, batch size, context length, LoRA rank, seed)
- Save and load run configs as plain JSON (`mi-train-llm.json` next to the exe)
- Start and stop runs, live progress bar, loss curve, learning rate, throughput, and ETA
- Event log with timestamps, survives tab switches
- GPU adapter readout in the status bar so you can confirm which renderer is active

The trainer loop ships as a simulated driver behind a message-passing handle (`src/trainer.rs`), so a real training backend (llama.cpp, candle, or an external trainer process) can be wired in without touching the UI layer.

## Requirements

| | Minimum |
| --- | --- |
| OS | Windows 10/11 64-bit |
| GPU | AMD Radeon or NVIDIA GeForce GTX (any Vulkan or DirectX 12 capable card) |
| CPU alternative | AMD Ryzen (or any modern x86-64 quad-core), if no discrete GPU is present |
| RAM | 8 GB |
| Runtime | None. Single self-contained exe |

The renderer requests the high-performance GPU through wgpu (DirectX 12 / Vulkan) and falls back to OpenGL if wgpu setup fails. Rendering is GPU-accelerated in all cases; the training loop itself runs on the CPU.

## Build

Requires Rust 1.80+ (`rustup`).

```sh
cargo build --release
```

The executable lands at `target/release/mi-train-llm.exe` on Windows (`target/release/mi-train-llm` elsewhere). Release builds use LTO, single codegen unit, and symbol stripping.

Tagged commits (`v*`) trigger a GitHub Actions workflow that builds the Windows exe and attaches it to a GitHub Release.

## Project layout

```
src/main.rs     entry point, wgpu setup with OpenGL fallback
src/app.rs      UI panels, loss chart, status bar
src/config.rs   TrainConfig, JSON save/load
src/trainer.rs  trainer thread, event channel, stop flag
```
