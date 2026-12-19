# The Starr Lectures in DSP

> *Working engineering notes on discrete-time signal processing, Virtual Analog (VA), Neural DSP, and deterministic real-time C++ audio systems.*

Most audio material splits into two separate worlds: research papers and notebooks that ignore hardware deadlines, or low-level plugin code that hides the signal math behind boilerplate. **The Starr Lectures in DSP** treats them as one continuous chain—**intuition first, exact relations second, real-world failure modes last**.

Written from the intersection of **Automatic Speech Recognition (ASR)** research and industry **Neural DSP / Virtual Analog VST** engineering.

---

## Syllabus Overview

| Act | Focus | Topics |
| :--- | :--- | :--- |
| **Act I** | **Signals, Clocks & Memory** | Sampling & aliasing, difference equations & state, real-time audio deadlines, `mmap` memory arenas |
| **Act II** | **Filters & Virtual Analog** | Poles/zeros & phase, Zero-Delay Feedback (ZDF/TPT) topologies, nonlinearities & antialiasing (ADAA / oversampling) |
| **Act III** | **Neural DSP & Streaming** | Receptive fields & causality, hybrid differentiable DSP, running learned models inside 128-sample callbacks |
| **Act IV** | **Plugin Architecture & Safety** | Lock-free SPSC queues, parameter smoothing, disciplined C++20 subsets (`astl`), safe C ABI / Rust FFI boundaries |

---

## Contents

* `lectures/` — Lecture notes and Markdown drafts
  * `starr_lectures_dsp_fundamentals.md` — Working notes on sampling, aliasing, LTI systems, FIR/IIR stability, phase/group delay, time–frequency trade-offs, and numerical reality
* `astl/` — Minimal, deterministic **Audio STL / C++20 subset** experiments
  * `mmap_arena.hpp` / `.cpp` — Virtual-reserved, pre-faulted bump arena with overflow-safe alignment checks
  * `astl_expr.hpp` — CRTP expression templates, non-owning `aligned_span`, and `arena_buffer` for fused SIMD-friendly DSP loops without hidden heap allocations

---

## Core Design Principles

1. **No allocations, locks, or page faults on the audio thread:** Reserve and pre-fault memory outside real-time callbacks; use bump arenas, fixed-block pools, and lock-free SPSC queues.
2. **Bounds and alignment by construction:** Pass explicit lengths (`aligned_span` / `std::span`) and validate SIMD alignment and integer overflow at boundaries.
3. **Failure modes are first-class:** Every lecture and component documents what breaks in real DAWs—zero-length buffers, `NaN`/`Inf` propagation, denormals, zipper noise, priority inversion, and sample-rate jumps.

---

## Building & Running Tests

Requirements: C++20 compiler (Clang or GCC), CMake (optional), POSIX environment (`mmap`/`munmap`).

```bash
clang++ -std=c++20 -O2 -Wall -Wextra -Wpedantic \
  -fsanitize=address,undefined \
  -Iinclude src/mmap_arena.cpp tests/test_arena.cpp -o build/test_arena
./build/test_arena
```

---

## License

*Drafting in progress — license TBD.*
