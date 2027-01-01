//! One benchmark shared by a burst of `zc` commands. Off unless asked for.
//!
//! `scripts/contract_smoke.py` runs a dozen commands to check what each one
//! *prints*, and every one of them benchmarked the machine again first. That
//! was nearly all of the script's time, and on a machine with no model file it
//! was also a fresh 512 MiB scratch file per command.
//!
//! `ZC_REUSE_MEASUREMENT=<directory>` makes the first command leave what it
//! measured there and the next ones read it back. Three limits keep it from
//! becoming a way to publish a stale number:
//!
//!   * `zc verify` never turns it on, so a calibration record is always
//!     measured at the time it claims.
//!   * A result expires after ten minutes, in case the variable is left
//!     exported.
//!   * Every reuse says so on stderr.
//!
//! Anything wrong with a file means measuring again, never a partial result.
//!
//! The modules below stand in for the ones in `zc_bench`, name for name, so
//! `machine` only has to import them from here.

use std::path::PathBuf;
use std::sync::OnceLock;
use std::time::Duration;

const MAX_AGE: Duration = Duration::from_secs(600);

static DIR: OnceLock<PathBuf> = OnceLock::new();

/// Called for every command but `zc verify`.
pub fn enable() {
    if let Some(d) = std::env::var_os("ZC_REUSE_MEASUREMENT").filter(|d| !d.is_empty()) {
        let _ = DIR.set(d.into());
    }
}

fn load(name: &str) -> Option<String> {
    let path = DIR.get()?.join(name);
    // A modification time in the future makes `elapsed` an error: not trusted.
    let age = std::fs::metadata(&path).ok()?.modified().ok()?.elapsed().ok()?;
    let text = std::fs::read_to_string(&path).ok()?;
    let fields = text.strip_suffix('\n')?.strip_prefix(crate::VERSION)?.strip_prefix(' ')?;
    (age <= MAX_AGE).then(|| {
        eprintln!("reusing the {name} benchmark from {}s ago (ZC_REUSE_MEASUREMENT)", age.as_secs());
        fields.to_string()
    })
}

/// Written beside the target and renamed, so a reader never sees half of it.
/// A failure costs the next command a benchmark, which is what it did before.
fn save(name: &str, fields: &str) {
    let Some(dir) = DIR.get() else { return };
    let tmp = dir.join(format!("{name}.{}.tmp", std::process::id()));
    let text = format!("{} {fields}\n", crate::VERSION);
    if std::fs::write(&tmp, text).and_then(|()| std::fs::rename(&tmp, dir.join(name))).is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
}

// In every `encode`, `{:?}` prints an f64 as the shortest text that parses back
// to the same bits.

pub mod ram {
    pub use zc_bench::ram::RamResult;

    pub fn measure(thread_counts: &[usize]) -> RamResult {
        if let Some(r) = super::load("ram").and_then(|s| decode(&s)) {
            return r;
        }
        let r = zc_bench::ram::measure(thread_counts);
        super::save("ram", &encode(&r));
        r
    }

    pub(super) fn encode(r: &RamResult) -> String {
        let mut s = format!("{:?} {} {}", r.peak_gbs, r.peak_threads, r.working_set);
        for (t, g) in &r.by_threads {
            s += &format!(" {t}:{g:?}");
        }
        s
    }

    pub(super) fn decode(s: &str) -> Option<RamResult> {
        let mut f = s.split(' ');
        Some(RamResult {
            peak_gbs: f.next()?.parse().ok()?,
            peak_threads: f.next()?.parse().ok()?,
            working_set: f.next()?.parse().ok()?,
            by_threads: f
                .map(|p| p.split_once(':').and_then(|(t, g)| Some((t.parse().ok()?, g.parse().ok()?))))
                .collect::<Option<_>>()?,
        })
    }
}

pub mod compute {
    pub use zc_bench::compute::ComputeResult;
    use zc_bench::compute::F32Kernel;

    pub fn measure(threads: usize) -> ComputeResult {
        if let Some(r) = super::load("compute").and_then(|s| decode(&s)) {
            return r;
        }
        let r = zc_bench::compute::measure(threads);
        super::save("compute", &encode(&r));
        r
    }

    pub(super) fn encode(r: &ComputeResult) -> String {
        format!(
            "{:?} {:?} {:?} {:?} {} {}",
            r.gflops_1t, r.gflops_nt, r.int8_gops_nt, r.int8_ratio, r.f32_kernel, r.threads
        )
    }

    pub(super) fn decode(s: &str) -> Option<ComputeResult> {
        let [f1, fnt, i8nt, ratio, kernel, threads] = s.split(' ').collect::<Vec<_>>()[..] else {
            return None;
        };
        Some(ComputeResult {
            gflops_1t: f1.parse().ok()?,
            gflops_nt: fnt.parse().ok()?,
            int8_gops_nt: i8nt.parse().ok()?,
            int8_ratio: ratio.parse().ok()?,
            f32_kernel: [F32Kernel::NeonFma, F32Kernel::Avx2Fma, F32Kernel::MulAdd]
                .into_iter()
                .map(F32Kernel::tag)
                .find(|t| *t == kernel)?,
            threads: threads.parse().ok()?,
        })
    }
}

pub mod disk {
    pub use zc_bench::disk::DiskResult;
    use std::path::Path;

    pub fn measure(target: Option<&Path>, scratch_dir: &Path, threads: usize) -> std::io::Result<DiskResult> {
        if let Some(r) = super::load("disk").and_then(|s| decode(&s)) {
            return Ok(r);
        }
        let r = zc_bench::disk::measure(target, scratch_dir, threads)?;
        super::save("disk", &encode(&r));
        Ok(r)
    }

    pub(super) fn encode(r: &DiskResult) -> String {
        format!(
            "{:?} {:?} {:?} {:?} {} {} {} {}",
            r.seq_qd1_gbs,
            r.rand_128k_qd1_gbs,
            r.rand_128k_qdn_gbs,
            r.rand_4k_qdn_iops,
            r.queue_depth,
            r.uncached,
            r.file_bytes,
            r.created_file
        )
    }

    pub(super) fn decode(s: &str) -> Option<DiskResult> {
        let [seq, q1, qn, iops, depth, uncached, bytes, created] = s.split(' ').collect::<Vec<_>>()[..] else {
            return None;
        };
        Some(DiskResult {
            seq_qd1_gbs: seq.parse().ok()?,
            rand_128k_qd1_gbs: q1.parse().ok()?,
            rand_128k_qdn_gbs: qn.parse().ok()?,
            rand_4k_qdn_iops: iops.parse().ok()?,
            queue_depth: depth.parse().ok()?,
            uncached: uncached.parse().ok()?,
            file_bytes: bytes.parse().ok()?,
            created_file: created.parse().ok()?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn samples() -> (ram::RamResult, compute::ComputeResult, disk::DiskResult) {
        (
            ram::RamResult {
                peak_gbs: 42.123456789012345,
                peak_threads: 4,
                by_threads: vec![(1, 11.1), (4, 42.123456789012345)],
                working_set: 256 << 20,
            },
            compute::ComputeResult {
                gflops_1t: 0.1 + 0.2, // 0.30000000000000004: lost by any rounding
                gflops_nt: 300.0,
                int8_gops_nt: 33.0,
                int8_ratio: 0.11,
                f32_kernel: "avx2-fma",
                threads: 4,
            },
            disk::DiskResult {
                seq_qd1_gbs: 1.5,
                rand_128k_qd1_gbs: 1e-7,
                rand_128k_qdn_gbs: 2.5,
                rand_4k_qdn_iops: 123456.789,
                queue_depth: 16,
                uncached: true,
                file_bytes: 512 << 20,
                created_file: false,
            },
        )
    }

    /// A reused number must be the measured one to the last bit.
    #[test]
    fn a_measurement_survives_the_file_exactly() {
        let (r, c, d) = samples();
        assert_eq!(format!("{:?}", ram::decode(&ram::encode(&r))), format!("{:?}", Some(r)));
        assert_eq!(format!("{:?}", compute::decode(&compute::encode(&c))), format!("{:?}", Some(c)));
        assert_eq!(format!("{:?}", disk::decode(&disk::encode(&d))), format!("{:?}", Some(d)));
    }

    /// Damage must mean "measure again": a partly read file would put a wrong
    /// number in a report.
    #[test]
    fn a_damaged_result_is_not_used() {
        let (r, c, d) = samples();
        let (r, c, d) = (ram::encode(&r), compute::encode(&c), disk::encode(&d));
        for cut in ["", "1.5", "1.5 x"] {
            assert!(ram::decode(cut).is_none() && compute::decode(cut).is_none() && disk::decode(cut).is_none());
        }
        assert!(ram::decode(&r.replace("4:42", "4:oops")).is_none());
        assert!(compute::decode(&c.replace("avx2-fma", "x87")).is_none());
        assert!(disk::decode(d.rsplit_once(' ').unwrap().0).is_none());
    }

    /// The three reasons `load` refuses a file that is there: it is old, it is
    /// another version's, or its last byte never arrived.
    #[test]
    fn an_old_foreign_or_cut_file_is_measured_again() {
        let dir = std::env::temp_dir().join(format!("zc-reuse-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        DIR.set(dir.clone()).expect("no other test enables reuse");

        save("t", "1 2");
        assert_eq!(load("t").as_deref(), Some("1 2"));
        let old = std::time::SystemTime::now() - MAX_AGE - Duration::from_secs(5);
        std::fs::File::options().write(true).open(dir.join("t")).unwrap().set_modified(old).unwrap();
        assert_eq!(load("t"), None);
        for text in ["0.0.0-other 1 2\n".to_string(), format!("{} 1 2", crate::VERSION)] {
            std::fs::write(dir.join("t"), text).unwrap();
            assert_eq!(load("t"), None);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
