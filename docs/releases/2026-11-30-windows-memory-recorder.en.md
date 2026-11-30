# Raylight 1.19.2 — Windows memory-recorder performance fix

[简体中文](2026-11-30-windows-memory-recorder.zh-CN.md)

## Changes

- On Windows, the memory recorder now uses `psutil.Process.memory_info()` instead of scanning the process working set for the unused USS counter on every snapshot. The full query could hold the worker's Python GIL, delaying sampling on that rank and leaving its peer waiting for P2P readiness or buffer-consumed acknowledgments. The first reproduced bad revision was `476d1bf`.
- RAM, system commit, process memory, and CUDA memory reporting stay enabled at the same cadence. Non-Windows behavior, FSDP CPU offload, P2P, precision, workflows, and launch settings are unchanged. No ComfyUI, Director, or dependency update is required.

## Isolated cold-start comparison

Tested on two V100-SXM2-16GB GPUs in TCC mode, with ComfyUI `2fcb6ce`, Python 3.12, and PyTorch 2.12.0+cu126. Each configuration ran once in a fresh ComfyUI process without clearing the OS file cache. The dual-GPU A/B runs change only the memory query, leaving memory recording and FSDP CPU offload enabled and Pika settings identical. End-to-end time excludes server startup.

| Workflow | Sampler loop | End-to-end | Peak physical RAM | Peak GPU0 / GPU1 VRAM |
|---|---:|---:|---:|---:|
| O12 four steps, before → after | 199 → 90 s | 364.11 → 224.14 s | 66.51 → 66.95 GiB | 9223 / 9201 MiB, unchanged |
| Pika six steps, dual GPU before → after | 230 → 90 s | 408.14 → 220.25 s | 92.78 → 90.40 GiB | 14467 / 6587 MiB, unchanged |
| Pika six steps, native single GPU | 220 s | 308.68 s | 71.87 GiB | 16120 / 10 MiB |

Both fixtures use 864×480 at 24 fps, with 124 frames for O12 and 56 for Pika. All five files passed full decode and audio checks; both workers reported memory statistics on every dual-GPU run. Fixed dual-GPU Pika took 28.6% less end-to-end time than the native single-GPU run, while retaining a higher RAM peak. These are latency measurements for the specific fixtures, not a memory-capacity optimization or a general speed guarantee.

## Update and rollback

Restart ComfyUI after updating Raylight and continue using the existing launcher and workflows. Keep memory recording and FSDP CPU offload enabled if your workflow uses them. To roll back, stop ComfyUI and redeploy Raylight `v1.19.1`; no Director, ComfyUI, or cache rollback is needed.
