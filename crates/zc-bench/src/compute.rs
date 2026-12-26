//! Compute throughput.
//!
//! Only prefill (prompt processing) is compute-bound; decode is memory-bound.
//! So these numbers set time-to-first-token, not tokens/sec.
//!
//! Two primitives, because quantised inference uses two very different paths:
//!
//!   f32 FMA   the classic peak-FLOPS figure. Relevant for f16/f32 models and
//!             as a stable cross-platform reference point.
//!   int8 dot  what quantised prefill actually runs. llama.cpp's Q4_K prefill
//!             goes through `vec_dot_q4_K_q8_K`, an int8 dot product.
//!
//! Neither figure is a usable basis for predicting prefill, and we measured why
//! rather than assuming: stable Rust cannot emit ARM SDOT (see `dot_i8`), and
//! nothing here runs on the GPU at all. Prefill is therefore *fitted from real
//! runs* rather than derived from these numbers. They remain useful as relative
//! hardware signals and as the denominator the fit is expressed against.
//!
//! Both use many independent accumulator chains. With one chain you measure
//! instruction *latency* (~4 cycles) rather than throughput, which is a real
//! mistake this file made once: 16 f32 lanes gave 4 vector chains and reported
//! 25% of peak.

use std::hint::black_box;
use std::time::Instant;

/// 64 f32 is 16 independent chains on ARM (4 per register) and 8 on AVX2 (8 per
/// register). Must reach `fp_pipes * fma_latency` or the loop is latency-bound:
/// roughly 4 x 4 on Apple cores and 2 x 4 on AVX2 ones, so this covers both and
/// fits in the 32 and 16 registers they have.
const F32_LANES: usize = 64;
const F32_ITERS: u64 = 1_000_000;

/// Working set for the int8 dot. Small enough to sit in L1/L2 so we measure
/// arithmetic rather than memory — prefill GEMM is tiled to do exactly that.
const I8_LEN: usize = 16 << 10;
const I8_ROUNDS: u64 = 20_000;

#[derive(Debug, Clone)]
pub struct ComputeResult {
    pub gflops_1t: f64,
    pub gflops_nt: f64,
    /// Billions of int8 multiply-accumulate operations per second, all threads.
    /// Each MAC counts as 2 ops, matching the FLOPS convention.
    pub int8_gops_nt: f64,
    /// int8 throughput relative to f32, as measured by the portable kernel.
    /// A weak signal only — see the limitation documented on `dot_i8`.
    pub int8_ratio: f64,
    /// Which instructions produced the f32 figures. See [`F32Kernel`].
    pub f32_kernel: &'static str,
    pub threads: usize,
}

/// Which instructions the f32 benchmark ran on.
///
/// Chosen at runtime, because the compiler cannot know. A released x86-64
/// binary targets the 2003 baseline, which has no FMA instruction, so a plain
/// `mul_add` compiles to a *function call* into libm that emulates one in
/// software. That shipped: a 2.1 GHz Xeon read 2.5 GFLOPS on four threads and
/// reads 328 on the same threads with real FMA. ARM64 has FMA in its baseline,
/// which is why the Apple laptop this was written on never showed it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum F32Kernel {
    /// ARM64 FMLA. Part of the baseline, so nothing to detect.
    NeonFma,
    /// x86-64 with AVX2 and FMA3: Intel since 2013, AMD since 2015.
    Avx2Fma,
    /// A separate multiply and add. Two instructions for the same two flops,
    /// so the count stays honest on a CPU that has no FMA to use.
    MulAdd,
}

impl F32Kernel {
    /// Stable name, written into every calibration record. A prefill scale is
    /// a ratio against this benchmark, so it means nothing without knowing
    /// which benchmark it was.
    pub fn tag(self) -> &'static str {
        match self {
            F32Kernel::NeonFma => "neon-fma",
            F32Kernel::Avx2Fma => "avx2-fma",
            F32Kernel::MulAdd => "mul-add",
        }
    }

    /// The best kernel this CPU can run.
    #[cfg(target_arch = "aarch64")]
    pub fn detect() -> Self {
        F32Kernel::NeonFma
    }

    /// The best kernel this CPU can run.
    #[cfg(target_arch = "x86_64")]
    pub fn detect() -> Self {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            F32Kernel::Avx2Fma
        } else {
            F32Kernel::MulAdd
        }
    }

    /// The best kernel this CPU can run.
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    pub fn detect() -> Self {
        F32Kernel::MulAdd
    }
}

/// The timed loop, as a macro so each caller compiles its own copy under its
/// own target features. A shared function would be compiled once, for the
/// baseline, which is the bug this replaced.
macro_rules! f32_loop {
    ($iters:expr, |$v:ident, $b:ident, $c:ident| $step:expr) => {{
        let mut a = [0.0f32; F32_LANES];
        for (k, v) in a.iter_mut().enumerate() {
            *v = k as f32 * 1e-3;
        }
        let $b = black_box(1.000_000_1f32);
        let $c = black_box(1e-7f32);
        for _ in 0..$iters {
            for $v in a.iter_mut() {
                *$v = $step;
            }
        }
        a.iter().sum::<f32>()
    }};
}

#[cfg(target_arch = "aarch64")]
#[inline(never)]
fn f32_neon(iters: u64) -> f32 {
    // `v * b + c` would be two instructions, since Rust does not enable
    // fast-math contraction.
    f32_loop!(iters, |v, b, c| v.mul_add(b, c))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline(never)]
fn f32_avx2(iters: u64) -> f32 {
    f32_loop!(iters, |v, b, c| v.mul_add(b, c))
}

#[inline(never)]
fn f32_mul_add(iters: u64) -> f32 {
    f32_loop!(iters, |v, b, c| *v * b + c)
}

fn f32_kernel(kernel: F32Kernel, iters: u64) -> f32 {
    match kernel {
        #[cfg(target_arch = "aarch64")]
        F32Kernel::NeonFma => f32_neon(iters),
        #[cfg(target_arch = "x86_64")]
        F32Kernel::Avx2Fma => {
            // Re-checked here rather than trusted: the enum is public, so a
            // caller could name a kernel its CPU lacks. The check is cached.
            assert_eq!(F32Kernel::detect(), kernel, "kernel not supported by this CPU");
            // SAFETY: `detect` returned Avx2Fma, so this CPU has AVX2 and FMA.
            unsafe { f32_avx2(iters) }
        }
        _ => f32_mul_add(iters),
    }
}

/// int8 dot product with four independent i32 accumulators.
///
/// MEASURED LIMITATION: this does not reach the hardware's real int8 peak, and
/// cannot on stable Rust.
///
/// `vdotq_s32` (ARM SDOT) is gated behind the unstable `stdarch_neon_dotprod`
/// feature, and LLVM will not auto-lower to it even with
/// `-C target-feature=+dotprod`. Benchmarked on an M5, 4 threads:
///
///   separate-lane widening MAC (this)     363 GOPS
///   sdot-shaped (4 products -> 1 lane)    108 GOPS
///
/// The sdot *shape* is 3.4x slower here because its inner reduction forms a
/// dependency chain, so we use the shape that actually vectorises. Real
/// runtimes reach SDOT through intrinsics and go several times faster than
/// either. Treat this figure as a relative signal, never as achievable
/// quantised-prefill throughput — which is why prefill is fitted from
/// measurement rather than derived from it (see zc-model::fit).
#[inline(never)]
fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
    let mut acc = [0i32; 4];
    let (xs, _) = a.as_chunks::<4>();
    let (ys, _) = b.as_chunks::<4>();
    for (x, y) in xs.iter().zip(ys) {
        for k in 0..4 {
            acc[k] = acc[k].wrapping_add(x[k] as i32 * y[k] as i32);
        }
    }
    acc.iter().fold(0i32, |s, &v| s.wrapping_add(v))
}

/// Returns (seconds, one result kept alive so the work cannot be optimised
/// away). `None` if every worker panicked — a benchmark must never take the
/// process down with it.
fn run_threads<T, F>(threads: usize, f: F) -> (f64, Option<T>)
where
    F: Fn() -> T + Sync,
    T: Send,
{
    let t0 = Instant::now();
    let mut out = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads).map(|_| s.spawn(&f)).collect();
        hs.into_iter().filter_map(|h| h.join().ok()).collect::<Vec<_>>()
    });
    (t0.elapsed().as_secs_f64(), out.pop())
}

fn gflops(kernel: F32Kernel, threads: usize) -> f64 {
    let (dt, last) = run_threads(threads, || f32_kernel(kernel, F32_ITERS));
    if last.is_none() || dt <= 0.0 {
        return 0.0;
    }
    black_box(last);
    // Every kernel does one multiply plus one add per lane = 2 flops.
    (F32_ITERS * F32_LANES as u64 * 2 * threads as u64) as f64 / dt / 1e9
}

fn int8_gops(threads: usize) -> f64 {
    // Non-trivial, non-uniform data so nothing can be constant-folded.
    let a: Vec<i8> = (0..I8_LEN).map(|i| (i as i32 % 127 - 63) as i8).collect();
    let b: Vec<i8> = (0..I8_LEN).map(|i| (i as i32 % 91 - 45) as i8).collect();

    let (dt, last) = run_threads(threads, || {
        let mut s = 0i32;
        for _ in 0..I8_ROUNDS {
            s = s.wrapping_add(dot_i8(black_box(&a), black_box(&b)));
        }
        s
    });
    if last.is_none() || dt <= 0.0 {
        return 0.0;
    }
    black_box(last);
    // One multiply + one add per element, matching the FLOPS convention.
    (I8_ROUNDS * I8_LEN as u64 * 2 * threads as u64) as f64 / dt / 1e9
}

pub fn measure(threads: usize) -> ComputeResult {
    let kernel = F32Kernel::detect();
    black_box(f32_kernel(kernel, 100_000)); // settle clocks

    // Best of 3: interference only ever makes a sample slower.
    let gflops_1t = (0..3).map(|_| gflops(kernel, 1)).fold(0.0, f64::max);
    let gflops_nt = (0..3).map(|_| gflops(kernel, threads)).fold(0.0, f64::max);
    let int8_gops_nt = (0..3).map(|_| int8_gops(threads)).fold(0.0, f64::max);

    ComputeResult {
        gflops_1t,
        gflops_nt,
        int8_gops_nt,
        int8_ratio: if gflops_nt > 0.0 {
            int8_gops_nt / gflops_nt
        } else {
            1.0
        },
        f32_kernel: kernel.tag(),
        threads,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The regression itself: a CPU that has AVX2 and FMA must be measured
    /// with them. Asserted against the CPU's own flags, so it holds on any
    /// runner instead of only on the machine it was written on.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn an_fma_cpu_is_measured_with_fma() {
        let has = std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma");
        let want = if has { F32Kernel::Avx2Fma } else { F32Kernel::MulAdd };
        assert_eq!(F32Kernel::detect(), want);
    }

    /// Every kernel must do the same arithmetic, or two machines' GFLOPS
    /// figures would count different work.
    ///
    /// Hand-computed for b = 1 + 2^-23 (what 1.0000001 rounds to), c = 1e-7
    /// and lanes k/1000, whose sum is 2.016. One step adds lane * 2^-23 + 1e-7
    /// to each lane, so 1000 steps add about 1000 * (2.016 * 1.19e-7 + 64e-7)
    /// = 0.00664. f32 rounding is worth far less than the 0.002 allowed.
    #[test]
    fn every_kernel_does_the_same_arithmetic() {
        for k in [F32Kernel::detect(), F32Kernel::MulAdd] {
            let got = f32_kernel(k, 1000);
            assert!((got - 2.02264).abs() < 2e-3, "{}: {got}", k.tag());
        }
    }
}
