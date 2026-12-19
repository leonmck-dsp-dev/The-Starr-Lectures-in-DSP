# The Starr Lectures in DSP

## Lecture 1: Fundamentals — Time, Slices, and the Tyranny of the Clock

### 1. Intuition First: A Strobe Light on a Guitar String

Imagine you are sitting in a dark room with a guitar string vibrating at 440 Hz and a strobe light flashing at 480 Hz. Every time the strobe fires, your retina gets a single snapshot of the string's position. If you mentally stitch those snapshots together, the string does not look like it's singing an A4. It looks like a slow, ghostly wave drifting downward at 40 Hz—an impostor wearing the exact same coordinates at every flash.

That is the entire moral of DSP fundamentals before anyone writes a single integral. A signal in nature is a continuous, causal dance of air pressure or voltage; a digital signal processor only ever sees **point evaluations** indexed by an integer clock. If you have done Automatic Speech Recognition, you already know a cousin of this discomfort: phonemes are smeared, coarticulated trajectories, yet CTC and cross-entropy force you to pretend discrete frames carry clean identity. In Virtual Analog and Neural DSP, the dishonesty is even sharper—the DAC on the user's interface has to turn your numbers back into physical voltage *on time*, every single block, with no retries.

Notice what those snapshots hide: **non-uniqueness**. Given only the discrete samples, two different continuous sinusoids—one inside the Nyquist band and one above it—can pass through the exact same coordinates. Sampling doesn't *destroy* information by accident; it projects an infinite-dimensional continuous space onto a periodic quotient, and anything outside the passband folds back in with a minus sign or a phase flip.

---

### 2. Exact Relation: Sampling, LTI Invariance, and the Periodized Spectrum

Let $x_c(t)$ be a continuous-time signal and $T_s = 1 / f_s$ be the sampling period. Ideal uniform sampling gives the discrete sequence:

$$
x[n] = x_c(n T_s), \quad n \in \mathbb{Z}
$$

In the frequency domain, multiplying $x_c(t)$ by an impulse train $\sum_{k=-\infty}^{\infty} \delta(t - k T_s)$ periodizes its Fourier transform $X_c(\Omega)$ at multiples of the sampling angular frequency $\Omega_s = 2\pi f_s$:

$$
X(e^{j\omega}) = \frac{1}{T_s} \sum_{k=-\infty}^{\infty} X_c\!\left(\frac{\omega - 2\pi k}{T_s}\right), \quad \omega = \Omega T_s \in [-\pi, \pi)
$$

For a **linear time-invariant (LTI)** discrete system with impulse response $h[n]$, the input–output relation is convolution:

$$
y[n] = (x * h)[n] = \sum_{m=-\infty}^{\infty} h[m]\, x[n - m]
$$

And the core invariant of real-time DSP—the one every audio programmer violates at least once in their career—is the **deadline invariant**:

$$
\tau_{\text{exec}}(N) < \frac{N}{f_s} \quad \text{for every block } N, \text{ deterministically}
$$

Not *on average*. Not *p99*. Every block.

---

### 3. Where Reality Bites: The DAW & Streaming Zoo

Textbooks treat $X(e^{j\omega})$ as a clean bandlimited function and $h[n]$ as a stationary operator. Real systems are hostile:

* **Aliasing & nonlinearities:** Any waveshaper, saturation curve, or neural MLP with `tanh`/SiLU creates harmonics above $f_s / 2$. Without oversampling plus steep linear/minimum-phase decimation (or anti-aliased operators), those partials fold back as metallic grit that sweeps *downward* when you pitch *up*.
* **Time-varying modulation:** A chorus, tape wow, or filter cutoff LFO breaks strict LTI invariance. If you update IIR coefficients once per block, you get zipper noise; if you interpolate per sample, you pay branch/trig costs and still have to watch out for pole movement near the unit circle.
* **Denormals & NaNs:** Feedback delays and recursive filters decaying toward zero can hit IEEE-754 subnormals (`float`), triggering microcode assists that spike CPU usage 10× on older x86 cores. One `NaN` in a feedback path turns an entire track into permanent silence until the user hits panic/reset.
* **Latency & lookahead:** Linear-phase EQs, FFT convolution reverbs, and causal-ish neural denoiser windows add samples of delay. DAWs compensate, *unless* a plugin changes latency dynamically or lies about it during automation.
* **Page faults, heap allocation, and locks:** On the audio thread, `malloc`, mutex acquisition, exception unwinding, or touching an unmapped `mmap` page is a lottery ticket for an xrun. Priority inversion turns a "fast" background thread into a frame-dropper.

---

### 4. Deterministic C++20 Tie-In: Bounded Subsets & Safe FFI

When you move from a PyTorch notebook or an ASR offline decoder to a VST3/AU process callback, the goal is to make **illegal states unrepresentable on the real-time thread**:

* **Pre-allocated arenas & `std::span`:** Allocate scratch buffers, filter states, and KV/ring caches up front (or wire an `mmap`-backed arena with `mlock` outside the callback). Inside `process()`, pass non-owning `std::span<float>` or `std::mdspan`-style views—never resize a `std::vector`.
* **Fixed pools for neural/VA graphs:** If you run a small TCN, GRU, or state-space model, pre-bind weights and activation slabs to a fixed pool with explicit alignment (`alignas(64)` for cache lines / SIMD).
* **Lock-free SPSC queues at the FFI boundary:** Parameter changes, preset swaps, and telemetry cross between UI/worker threads and the audio thread via a single-producer/single-consumer ring buffer (`std::atomic` acquire/release, zero allocations). If the queue is full, drop the *old* telemetry—never block.
* **Sanitize at the seam:** Flush denormals (FTZ/DAZ where appropriate, or tiny DC/epsilon guards) and keep `extern "C"` / plugin ABI boundaries free of C++ exceptions.

```cpp
#include <array>
#include <atomic>
#include <cstddef>
#include <span>

template <typename T, std::size_t Capacity>
class SpscRing {
    static_assert((Capacity & (Capacity - 1)) == 0, "Capacity must be power of two");
public:
    bool try_push(const T& item) noexcept {
        const auto head = head_.load(std::memory_order_relaxed);
        const auto next = (head + 1) & mask_;
        if (next == tail_.load(std::memory_order_acquire)) return false;
        buf_[head] = item;
        head_.store(next, std::memory_order_release);
        return true;
    }

    bool try_pop(T& out) noexcept {
        const auto tail = tail_.load(std::memory_order_relaxed);
        if (tail == head_.load(std::memory_order_acquire)) return false;
        out = buf_[tail];
        tail_.store((tail + 1) & mask_, std::memory_order_release);
        return true;
    }

private:
    static constexpr std::size_t mask_ = Capacity - 1;
    alignas(64) std::array<T, Capacity> buf_{};
    alignas(64) std::atomic<std::size_t> head_{0};
    alignas(64) std::atomic<std::size_t> tail_{0};
};

inline void process_block(std::span<float> io, float gain) noexcept {
    for (float& s : io) {
        s *= gain;
    }
}
```

Even that trivial loop has a catch in real life: if `gain` jumps from `0.0f` to `1.0f` on sample 0 of a 64-sample block, the math is exact and the click is audible.