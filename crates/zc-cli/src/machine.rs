//! Probe + benchmark the host once, and hand the result to any subcommand.
//!
//! Both `check` and `verify` need identical hardware facts. Measuring twice
//! would waste a second or two and, worse, could produce two different answers if
//! thermal state shifted between them — which would make a calibration record
//! disagree with the prediction it is supposed to be calibrating.

use zc_bench::{compute, disk, ram};
use zc_model::{predict, Backend, Hardware};
use zc_probe::{cpu, env, gpu, memory, power, storage};

pub struct Machine {
    pub mem: memory::Memory,
    pub cpu: cpu::Cpu,
    pub env: env::Env,
    pub storage: storage::Storage,
    /// Every adapter found, integrated ones included. Only the largest
    /// discrete one feeds the prediction.
    pub gpus: Vec<gpu::Gpu>,
    /// Battery, low-power mode and throttling around the benchmark: the
    /// conditions the measurements were taken under.
    pub power: power::Power,
    pub ram: ram::RamResult,
    pub compute: compute::ComputeResult,
    pub disk: Option<disk::DiskResult>,
    pub hw: Hardware,
    pub backend: Backend,
    /// Budget when nothing else is running — the basis for predictions.
    pub budget_idle: u64,
    /// Budget right now, for the report.
    pub budget_now: u64,
}

impl Machine {
    /// Stable, non-identifying description used to group calibration records.
    ///
    /// The discrete card is part of the machine's identity: two laptops with
    /// the same CPU and RAM but different GPUs decode at completely different
    /// speeds, and `zc gate` medians *per machine* — so sharing a bucket would
    /// let one card's error cancel another's and hide a real miss.
    ///
    /// Appended only when a card is present, so every existing GPU-less record
    /// keeps the fingerprint it was written with.
    pub fn profile(&self) -> String {
        let base = format!(
            "{}|{}P{}E|{}|{}|{:?}",
            self.cpu.brand,
            self.cpu.p_cores,
            self.cpu.e_cores,
            self.mem.total,
            self.env.os,
            self.storage.medium
        );
        match self.gpus.iter().find(|g| !g.integrated && g.vram_bytes > 0) {
            Some(g) => format!("{base}|{}|{}", g.name, g.vram_bytes),
            None => base,
        }
    }
}

/// Which backend the runtime will actually use.
///
/// Apple Silicon runtimes default to Metal, and on unified memory the GPU
/// reaches close to the all-core peak — well above what the CPU cluster alone
/// sustains, so predicting Metal from a CPU figure understates badly.
///
/// But unified memory alone is not evidence of a GPU. `mem.unified` is
/// `cfg!(target_arch = "aarch64")` — a compile-time constant — so every
/// virtualized Apple Silicon machine claimed it, and with no macOS GPU probe
/// there was nothing to contradict them. A GitHub macOS runner was predicted at
/// 27-45 tok/s and measured 3.9: an 822% error, the worst in the calibration
/// set. Metal now requires an adapter that reports shader cores.
///
/// Erring toward `Cpu` is the safe direction. Predicting CPU speed on a machine
/// that turns out to have a GPU understates it, which calibration corrects; the
/// reverse promises speed that never arrives.
fn select_backend(has_discrete_card: bool, unified: bool, gpus: &[gpu::Gpu]) -> Backend {
    if has_discrete_card {
        return Backend::Discrete;
    }
    let apple_gpu = gpus
        .iter()
        .any(|g| g.vendor == gpu::Vendor::Apple && g.usable_for_compute());
    if unified && apple_gpu {
        Backend::Metal
    } else {
        Backend::Cpu
    }
}

/// What the benchmarks found: the slow, repeatable part of a probe.
#[derive(Debug)]
pub struct Measured {
    pub ram: ram::RamResult,
    pub compute: compute::ComputeResult,
    pub disk: Option<disk::DiskResult>,
}

/// Probe and benchmark this machine, always measuring.
pub fn probe() -> Machine {
    probe_with(None)
}

/// The same, except that a burst of commands may share one measurement. See
/// `reuse`. Never for `zc verify`: its records claim the time they were taken.
pub fn probe_reusing() -> Machine {
    probe_with(crate::reuse::path().as_deref())
}

fn probe_with(reuse: Option<&std::path::Path>) -> Machine {
    let mut mem = memory::probe();
    let cpu = cpu::probe();
    let env = env::probe(mem.total);
    let storage = storage::probe();
    let gpus = gpu::probe();
    if mem.firmware_reserved.is_none() {
        // Linux cannot read SMBIOS without root, but amdgpu reports an APU's
        // carve-out. Informational only: `total` already excludes it.
        let carve: u64 = gpus.iter().map(|g| g.carveout_bytes * g.count as u64).sum();
        mem.firmware_reserved = (carve > 0).then_some(carve);
    }
    let mut power = power::probe();
    let throttle_before = power::Throttle::sample();
    let p_threads = cpu.p_cores.max(1) as usize;

    let mut counts = vec![1usize, 2, p_threads, cpu.physical as usize];
    counts.sort_unstable();
    counts.dedup();
    let Measured { ram, compute, disk } = reuse.and_then(crate::reuse::load).unwrap_or_else(|| {
        let m = measure(&counts, p_threads, &storage);
        if let Some(p) = reuse {
            crate::reuse::save(p, &m);
        }
        m
    });

    power.throttled = throttle_before.during(power::Throttle::sample());

    // Firmware-reserved memory is not subtracted: `total` never included it.
    let budget_idle = predict::potential_budget(mem.total, env.memory_ceiling);
    let budget_now = predict::current_budget(mem.total, mem.available, env.memory_ceiling);

    // A card too small to hold anything useful is not worth switching backend
    // for: the runtime will offload a handful of layers at best, and the
    // prediction is better served by the CPU path it will mostly take.
    const MIN_DISCRETE_VRAM: u64 = 2 << 30;
    let card = gpus
        .iter()
        .filter(|g| !g.integrated && g.vram_bytes >= MIN_DISCRETE_VRAM && g.usable_for_compute())
        .max_by_key(|g| g.vram_bytes);

    let backend = select_backend(card.is_some(), mem.unified, &gpus);
    let ram_infer = ram
        .by_threads
        .iter()
        .find(|(t, _)| *t == p_threads)
        .map(|(_, g)| *g)
        .unwrap_or(ram.peak_gbs);
    let bw = match backend {
        Backend::Metal => ram.peak_gbs,
        _ => ram_infer,
    };

    let hw = Hardware {
        backend,
        ram_bw_gbs: bw,
        ram_bw_peak_gbs: ram.peak_gbs,
        disk_gbs: disk.as_ref().map(|d| d.rand_128k_qdn_gbs),
        gflops: compute.gflops_nt,
        usable_bytes: budget_idle,
        threads: cpu.recommended_threads,
        vram_bytes: card.map_or(0, |g| g.vram_bytes),
        vram_bw_gbs: card.map_or(Some(0.0), |g| g.bw_gbs),
        // ponytail: no GPU bandwidth benchmark exists yet, so this is always a
        // table lookup and `predict` caps confidence accordingly. Flip it in
        // this one place when zc-bench grows a device-side read probe.
        vram_bw_measured: false,
    };

    Machine {
        mem,
        cpu,
        env,
        storage,
        gpus,
        power,
        ram,
        compute,
        disk,
        hw,
        backend,
        budget_idle,
        budget_now,
    }
}

fn measure(counts: &[usize], p_threads: usize, storage: &storage::Storage) -> Measured {
    // The three measurements are the slow part -- seconds on a fast laptop,
    // far longer on the DRAM-less drives this tool targets -- and the terminal
    // used to sit dead for all of it. Announce each before running it.
    // Nothing is written when stderr is not a terminal.
    let mut pr = zc_report::progress::Progress::new(zc_report::charset::detect());

    pr.start("ram");
    let ram = ram::measure(counts);
    pr.done(&format!(
        "{:.0} GB/s peak @{}t",
        ram.peak_gbs, ram.peak_threads
    ));

    pr.start("compute");
    let compute = compute::measure(p_threads);
    pr.done(&format!(
        "{:.0} GFLOPS f32 @{}t",
        compute.gflops_nt, compute.threads
    ));

    pr.start("disk");
    let disk = disk::measure(storage.bench_file.as_deref(), &storage.model_dir, 16).ok();
    match &disk {
        Some(d) => pr.done(&format!(
            "{:.2} GB/s random 128K @QD{}",
            d.rand_128k_qdn_gbs, d.queue_depth
        )),
        // Unmeasurable is a real outcome here, not an error to hide: the
        // prediction drops streaming speed rather than substituting one.
        None => pr.done("not measurable"),
    }
    Measured { ram, compute, disk }
}

#[cfg(test)]
mod tests {
    use super::select_backend;
    use zc_model::Backend;
    use zc_probe::gpu::Gpu;

    fn apple(cores: Option<u32>) -> Gpu {
        let mut g = Gpu::new("Apple M5".into(), 0, "test");
        g.cores = cores;
        g
    }

    /// Real silicon: unified memory plus an adapter reporting shader cores.
    #[test]
    fn a_real_apple_gpu_selects_metal() {
        assert_eq!(
            select_backend(false, true, &[apple(Some(10))]),
            Backend::Metal
        );
    }

    /// Regression for calibration record `cf62d6b5590582da`.
    ///
    /// A virtualized Mac reports unified memory — `mem.unified` is
    /// `cfg!(target_arch = "aarch64")`, so it cannot report anything else — and
    /// presents a paravirtual adapter with no shader cores. Predicting Metal
    /// there gave 27-45 tok/s against 3.9 measured, an 822% error.
    #[test]
    fn unified_memory_without_a_usable_gpu_is_a_cpu_machine() {
        assert_eq!(select_backend(false, true, &[apple(None)]), Backend::Cpu);
    }

    /// The probe failing entirely must not be read as "GPU present".
    #[test]
    fn no_adapters_at_all_is_a_cpu_machine() {
        assert_eq!(select_backend(false, true, &[]), Backend::Cpu);
    }

    /// A discrete card outranks everything: it was found through a driver that
    /// would not have answered if the card were not real.
    #[test]
    fn a_discrete_card_wins_regardless() {
        assert_eq!(select_backend(true, true, &[apple(None)]), Backend::Discrete);
        assert_eq!(select_backend(true, false, &[]), Backend::Discrete);
    }
}
