//! One benchmark shared by a burst of `zc` commands. Off unless asked for.
//!
//! `scripts/contract_smoke.py` runs a dozen commands to check what each one
//! *prints*, and every one of them benchmarked the machine again first. That
//! was nearly all of the script's time, and on a machine with no model file it
//! was also a fresh 512 MiB scratch file per command.
//!
//! `ZC_REUSE_MEASUREMENT=<file>` makes the first command write what it measured
//! and the next ones read it back. Three limits keep it from becoming a way to
//! publish a stale number:
//!
//!   * `zc verify` never reads it, so a calibration record is always measured
//!     at the time it claims.
//!   * It expires after ten minutes, in case the variable is left exported.
//!   * Every reuse says so on stderr.
//!
//! Anything wrong with the file means measuring again, never a partial result.

use crate::machine::Measured;
use std::path::{Path, PathBuf};
use std::time::Duration;
use zc_bench::compute::{ComputeResult, F32Kernel};
use zc_bench::disk::DiskResult;
use zc_bench::ram::RamResult;

const MAX_AGE: Duration = Duration::from_secs(600);

pub fn path() -> Option<PathBuf> {
    std::env::var_os("ZC_REUSE_MEASUREMENT")
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
}

pub fn load(path: &Path) -> Option<Measured> {
    // A modification time in the future makes `elapsed` an error: not trusted.
    let age = std::fs::metadata(path).ok()?.modified().ok()?.elapsed().ok()?;
    if age > MAX_AGE {
        return None;
    }
    let m = decode(&std::fs::read_to_string(path).ok()?)?;
    eprintln!("reusing the measurement taken {}s ago (ZC_REUSE_MEASUREMENT)", age.as_secs());
    Some(m)
}

/// Written beside the target and renamed, so a reader never sees half of it.
/// A failure costs the next command a benchmark, which is what it did before.
pub fn save(path: &Path, m: &Measured) {
    let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
    if std::fs::write(&tmp, encode(m)).and_then(|()| std::fs::rename(&tmp, path)).is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
}

// `{:?}` prints an f64 as the shortest text that parses back to the same bits.
fn encode(m: &Measured) -> String {
    let (r, c) = (&m.ram, &m.compute);
    let mut s = format!("zc {}\nram {:?} {} {}", crate::VERSION, r.peak_gbs, r.peak_threads, r.working_set);
    for (t, g) in &r.by_threads {
        s += &format!(" {t} {g:?}");
    }
    s += &format!(
        "\ncompute {:?} {:?} {:?} {:?} {} {}\n",
        c.gflops_1t, c.gflops_nt, c.int8_gops_nt, c.int8_ratio, c.f32_kernel, c.threads
    );
    s += &match &m.disk {
        None => "disk unmeasurable\n".to_string(),
        Some(d) => format!(
            "disk {:?} {:?} {:?} {:?} {} {} {} {}\n",
            d.seq_qd1_gbs,
            d.rand_128k_qd1_gbs,
            d.rand_128k_qdn_gbs,
            d.rand_4k_qdn_iops,
            d.queue_depth,
            d.uncached,
            d.file_bytes,
            d.created_file
        ),
    };
    s
}

fn decode(text: &str) -> Option<Measured> {
    let mut lines = text.lines();
    if lines.next()? != format!("zc {}", crate::VERSION) {
        return None;
    }
    let mut fields = |tag: &str| -> Option<Vec<&str>> {
        let mut w = lines.next()?.split(' ');
        (w.next()? == tag).then(|| w.collect())
    };

    let r = fields("ram")?;
    let (head, pairs) = r.split_at_checked(3)?;
    let ram = RamResult {
        peak_gbs: head[0].parse().ok()?,
        peak_threads: head[1].parse().ok()?,
        working_set: head[2].parse().ok()?,
        by_threads: pairs
            .chunks(2)
            .map(|p| Some((p[0].parse().ok()?, p.get(1)?.parse().ok()?)))
            .collect::<Option<_>>()?,
    };

    let [f1, fnt, i8nt, ratio, kernel, threads] = fields("compute")?[..] else {
        return None;
    };
    let compute = ComputeResult {
        gflops_1t: f1.parse().ok()?,
        gflops_nt: fnt.parse().ok()?,
        int8_gops_nt: i8nt.parse().ok()?,
        int8_ratio: ratio.parse().ok()?,
        f32_kernel: [F32Kernel::NeonFma, F32Kernel::Avx2Fma, F32Kernel::MulAdd]
            .into_iter()
            .map(F32Kernel::tag)
            .find(|t| *t == kernel)?,
        threads: threads.parse().ok()?,
    };

    let disk = match fields("disk")?[..] {
        ["unmeasurable"] => None,
        [seq, q1, qn, iops, depth, uncached, bytes, created] => Some(DiskResult {
            seq_qd1_gbs: seq.parse().ok()?,
            rand_128k_qd1_gbs: q1.parse().ok()?,
            rand_128k_qdn_gbs: qn.parse().ok()?,
            rand_4k_qdn_iops: iops.parse().ok()?,
            queue_depth: depth.parse().ok()?,
            uncached: uncached.parse().ok()?,
            file_bytes: bytes.parse().ok()?,
            created_file: created.parse().ok()?,
        }),
        _ => return None,
    };
    Some(Measured { ram, compute, disk })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(disk: bool) -> Measured {
        Measured {
            ram: RamResult {
                peak_gbs: 42.123456789012345,
                peak_threads: 4,
                by_threads: vec![(1, 11.1), (4, 42.123456789012345)],
                working_set: 256 << 20,
            },
            compute: ComputeResult {
                gflops_1t: 0.1 + 0.2, // not exactly representable: 0.30000000000000004
                gflops_nt: 300.0,
                int8_gops_nt: 33.0,
                int8_ratio: 0.11,
                f32_kernel: F32Kernel::Avx2Fma.tag(),
                threads: 4,
            },
            disk: disk.then_some(DiskResult {
                seq_qd1_gbs: 1.5,
                rand_128k_qd1_gbs: 1e-7,
                rand_128k_qdn_gbs: 2.5,
                rand_4k_qdn_iops: 123456.789,
                queue_depth: 16,
                uncached: true,
                file_bytes: 512 << 20,
                created_file: false,
            }),
        }
    }

    /// A reused number must be the measured one to the last bit, and an
    /// unmeasurable disk must come back unmeasurable rather than as zero.
    #[test]
    fn a_measurement_survives_the_file_exactly() {
        for disk in [true, false] {
            let m = sample(disk);
            let back = decode(&encode(&m)).expect("reads its own output");
            assert_eq!(format!("{m:?}"), format!("{back:?}"));
        }
    }

    /// Every truncation, and a file from another version, must mean "measure
    /// again". A partly read file would put a wrong number in a report.
    #[test]
    fn a_damaged_or_foreign_file_is_not_used() {
        let good = encode(&sample(true));
        let lines: Vec<&str> = good.lines().collect();
        for n in 0..lines.len() {
            assert!(decode(&lines[..n].join("\n")).is_none(), "{n} lines");
        }
        assert!(decode(&good.replacen(crate::VERSION, "0.0.0-other", 1)).is_none());
        assert!(decode(&good.replace("avx2-fma", "x87")).is_none());
        assert!(decode(&good.replace(" 4 42.", " 4 oops")).is_none());
    }

    /// Left exported, the variable must not pin yesterday's numbers.
    #[test]
    fn an_old_file_is_measured_again() {
        let p = std::env::temp_dir().join(format!("zc-reuse-test-{}", std::process::id()));
        save(&p, &sample(true));
        assert!(load(&p).is_some());
        let old = std::time::SystemTime::now() - MAX_AGE - Duration::from_secs(5);
        std::fs::File::options().write(true).open(&p).unwrap().set_modified(old).unwrap();
        assert!(load(&p).is_none());
        let _ = std::fs::remove_file(&p);
    }
}
