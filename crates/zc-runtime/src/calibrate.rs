//! Comparing prediction against measurement, and recording the difference.
//!
//! The prediction model is
//!
//! ```text
//! tok_s = eta / raw_seconds_per_token
//! ```
//!
//! where `raw_seconds_per_token` is derived from measured bandwidth and the
//! model's active byte count, and `eta` is the only term we cannot compute
//! from first principles. Inverting a real run gives it directly:
//!
//! ```text
//! implied_eta = actual_tok_s * raw_seconds_per_token
//! ```
//!
//! Accumulating that across models, quantisations and machines *is* the
//! calibration dataset. It is the one asset in this project that cannot be
//! forked away, because it can only be built by running on real hardware.

use crate::RunStats;
use std::io::Write;
use std::path::Path;
use zc_model::Prediction;

#[derive(Debug, Clone)]
pub struct Calibration {
    pub model: String,
    pub quant: String,
    pub predicted: (f64, f64),
    pub actual: f64,
    /// Signed error of the range midpoint, percent. Negative = we predicted
    /// slower than reality.
    pub error_pct: f64,
    /// Whether the truth landed inside the range we published. This, not
    /// error_pct, is the promise we actually made to the user.
    pub within_range: bool,
    pub assumed_eta: f64,
    pub implied_eta: f64,
    pub actual_prefill_tok_s: f64,
    pub predicted_prefill_tok_s: Option<f64>,
    /// Measured prefill expressed against the machine's own f32 FMA peak.
    ///
    /// ```text
    /// implied_prefill_scale = actual_prefill_tok_s * 2 * active_params / flops
    /// ```
    ///
    /// Routinely exceeds 1.0: real prefill runs on the GPU, or through int8
    /// kernels our portable f32 benchmark cannot reach. It is a device/path
    /// ratio, not an efficiency, and it is the only honest way we have to
    /// predict time-to-first-token.
    pub implied_prefill_scale: f64,
}

/// `active_params` and `gflops` are needed to invert the prefill model; they
/// are not derivable from the prediction alone. `None` when either side has no
/// speed: the prediction, or a run whose runtime reported no usable timings.
pub fn compare(
    model: &str,
    quant: &str,
    pred: &Prediction,
    run: &RunStats,
    active_params: u64,
    gflops: f64,
) -> Option<Calibration> {
    let (lo, hi) = pred.decode_tok_s?;
    let mid = (lo + hi) / 2.0;
    let actual = run.decode_tok_s;
    if !(actual.is_finite() && actual > 0.0) {
        return None;
    }
    let flops = gflops * 1e9;

    Some(Calibration {
        model: model.to_string(),
        quant: quant.to_string(),
        predicted: (lo, hi),
        actual,
        error_pct: (mid - actual) / actual * 100.0,
        within_range: actual >= lo && actual <= hi,
        assumed_eta: pred.assumed_eta,
        // The whole point of the exercise.
        implied_eta: actual * pred.raw_seconds_per_token?,
        actual_prefill_tok_s: run.prefill_tok_s,
        predicted_prefill_tok_s: pred.prefill_tok_s,
        implied_prefill_scale: if flops > 0.0 {
            run.prefill_tok_s * 2.0 * active_params as f64 / flops
        } else {
            0.0
        },
    })
}

/// One line of the calibration dataset.
///
/// Hand-written JSON: the shape is fixed and small, and a serde dependency
/// would be larger than the rest of this crate. Contains no hostname,
/// username, serial or path — a hardware *profile* only.
///
/// Every string is escaped. The model name arrives from whatever is listening
/// on `OLLAMA_HOST`, which is not necessarily a trusted process, and a name
/// containing a quote would let it append arbitrary keys to the record. These
/// records are built to be shared upstream, so an injected `implied_eta` would
/// travel straight into the community dataset — the poisoning risk the plan
/// already names.
#[allow(clippy::too_many_arguments)]
pub fn record_line(
    hw_fingerprint: &str,
    os: &str,
    // `none`, `wsl2`, `container` or `hypervisor`. A fixed vocabulary rather
    // than the raw vendor string: it needs no JSON escaping, and the gate only
    // ever asks whether this was bare metal. CI runners are virtual machines,
    // so without this every cloud-collected record would be indistinguishable
    // from one measured on real hardware.
    virt: &str,
    backend: &str,
    // Which runtime produced the measurement (`ollama`, `llamacpp`,
    // `lmstudio`).
    //
    // Recorded rather than folded into the fit's bucket key, which would be the
    // other option. `zc check` predicts before knowing which runtime the user
    // will install, so a runtime-keyed coefficient would have nothing to look
    // up — but runtimes genuinely differ (Ollama defaults to a 4096 context,
    // flash-attention availability varies), and that difference is invisible
    // once the field is gone. Keeping it in the record means the split can be
    // made later, from data; dropping it means it never can.
    runtime: &str,
    ram_bw: f64,
    // VRAM bandwidth of the card the run used, 0 when there was none. Looked
    // up rather than measured (zc-probe::gpu), which is exactly why it has to
    // be in the record: two `Discrete` runs on different cards produce
    // different `implied_eta` for reasons that are nothing to do with the
    // runtime, and a bucket that cannot see the difference calls it spread.
    vram_bw: f64,
    disk_bw: f64,
    gflops: f64,
    // Which benchmark produced `gflops` (`avx2-fma`, `neon-fma`, `mul-add`).
    // `implied_prefill_scale` is a ratio against that figure, and v0.1.0
    // measured it with a software-emulated FMA on x86. Without the tag, those
    // records and correct ones look identical while disagreeing about 100x.
    f32_kernel: &str,
    threads: u32,
    // KV precision the prediction assumed. It sets how much of the budget the
    // cache takes, so it moves residency and therefore `implied_eta`. No
    // runtime reports its own KV type, so records that disagree on this are not
    // comparable and a fit has to be able to see that.
    kv: &str,
    ctx: u32,
    active_params: u64,
    cal: &Calibration,
    run: &RunStats,
) -> String {
    format!(
        r#"{{"hw":"{hw}","os":"{os}","virt":"{virt}","backend":"{backend}","runtime":"{runtime}","ram_bw_gbs":{ram:.2},"vram_bw_gbs":{vram:.2},"disk_bw_gbs":{disk:.2},"gflops":{gf:.1},"f32_kernel":"{fk}","threads":{th},"kv":"{kv}","model":"{model}","quant":"{quant}","ctx":{ctx},"prompt_tokens":{pt},"eval_tokens":{et},"predicted_lo":{lo:.3},"predicted_hi":{hi:.3},"actual_decode_tok_s":{act:.3},"actual_prefill_tok_s":{pre:.2},"assumed_eta":{ae:.4},"implied_eta":{ie:.4},"implied_prefill_scale":{ips:.4},"active_params":{ap},"error_pct":{err:.1},"within_range":{wr}}}"#,
        hw = crate::http::json_escape(hw_fingerprint),
        os = crate::http::json_escape(os),
        virt = crate::http::json_escape(virt),
        backend = crate::http::json_escape(backend),
        runtime = crate::http::json_escape(runtime),
        ram = ram_bw,
        vram = vram_bw,
        disk = disk_bw,
        gf = gflops,
        fk = crate::http::json_escape(f32_kernel),
        th = threads,
        kv = crate::http::json_escape(kv),
        model = crate::http::json_escape(&cal.model),
        quant = crate::http::json_escape(&cal.quant),
        ctx = ctx,
        pt = run.prompt_tokens,
        et = run.eval_tokens,
        lo = cal.predicted.0,
        hi = cal.predicted.1,
        act = cal.actual,
        pre = cal.actual_prefill_tok_s,
        ae = cal.assumed_eta,
        ie = cal.implied_eta,
        ips = cal.implied_prefill_scale,
        ap = active_params,
        err = cal.error_pct,
        wr = cal.within_range,
    )
}

/// Append a record locally. Nothing leaves the machine without `zc share`.
pub fn append(path: &Path, line: &str) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    writeln!(f, "{line}")
}

/// Stable, non-identifying hash of a hardware profile.
///
/// FNV-1a over the profile string. We need grouping, not security: records
/// from the same machine must land in the same bucket, and the value must not
/// be reversible into anything identifying. No hostname or serial goes in.
pub fn fingerprint(profile: &str) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in profile.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    format!("{h:016x}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use zc_model::Verdict;

    fn pred(lo: f64, hi: f64, raw: f64, eta: f64) -> Prediction {
        Prediction {
            resident_fraction: 1.0,
            decode_tok_s: Some((lo, hi)),
            prefill_tok_s: Some(100.0),
            ttft_s: Some(1.0),
            max_context: 8192,
            kv_bytes_per_token: 1024,
            verdict: Verdict::Good,
            raw_seconds_per_token: Some(raw),
            assumed_eta: eta,
            confidence: zc_model::Confidence::Prior,
            prefill_confidence: zc_model::Confidence::Prior,
        }
    }

    fn run(decode: f64) -> RunStats {
        RunStats {
            model: "m".into(),
            prompt_tokens: 100,
            eval_tokens: 128,
            prefill_tok_s: 250.0,
            decode_tok_s: decode,
            load_s: 0.1,
            n_ctx: None,
        }
    }

    /// The core inversion. Predicted raw time 0.04 s/token (= 25 tok/s at
    /// eta 1.0); measuring 20 tok/s means the machine achieved eta = 0.8.
    #[test]
    fn implied_eta_inverts_the_model() {
        let c = compare("m", "Q4_K_M", &pred(15.0, 25.0, 0.04, 0.62), &run(20.0), 8_000_000_000, 400.0).unwrap();
        assert!((c.implied_eta - 0.8).abs() < 1e-9, "{}", c.implied_eta);
    }

    /// A prediction that was too low must report negative error, and a
    /// truth inside the published range must be flagged as a hit.
    #[test]
    fn error_sign_and_range_membership() {
        // Range 15-25, midpoint 20, actual 20 -> hit, zero error.
        let hit = compare("m", "q", &pred(15.0, 25.0, 0.04, 0.62), &run(20.0), 8_000_000_000, 400.0).unwrap();
        assert!(hit.within_range);
        assert!(hit.error_pct.abs() < 1e-9);

        // Predicted 12-20 (mid 16) but actual 25 -> we undershot.
        let low = compare("m", "q", &pred(12.0, 20.0, 0.05, 0.62), &run(25.0), 8_000_000_000, 400.0).unwrap();
        assert!(!low.within_range);
        assert!(low.error_pct < 0.0, "{}", low.error_pct);
        assert!((low.error_pct + 36.0).abs() < 0.1, "{}", low.error_pct);
    }

    /// A run with no rate is not a run. It used to yield `error_pct: 0.0`, and
    /// the gate reads that field as written: a runtime that reported no timings
    /// was recorded as a perfect prediction.
    #[test]
    fn a_run_without_a_rate_is_not_a_perfect_prediction() {
        for rate in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let c = compare("m", "q", &pred(10.0, 20.0, 0.05, 0.62), &run(rate), 8_000_000_000, 400.0);
            assert!(c.is_none(), "{rate} tok/s produced a record: {c:?}");
        }
    }

    /// The prefill inversion: 250 tok/s on an 8B model with 400 GFLOPS means
    /// 250 * 2 * 8e9 / 4e11 = 10.0. Above 1.0 by design — the GPU beats our
    /// CPU f32 benchmark, and nothing may clamp that away.
    #[test]
    fn prefill_scale_inverts_and_may_exceed_one() {
        let c = compare("m", "q", &pred(15.0, 25.0, 0.04, 0.62), &run(20.0), 8_000_000_000, 400.0).unwrap();
        assert!((c.implied_prefill_scale - 10.0).abs() < 1e-9, "{}", c.implied_prefill_scale);
    }

    #[test]
    fn fingerprint_is_stable_and_non_identifying() {
        let a = fingerprint("Apple M5|10|16GiB|macos");
        assert_eq!(a, fingerprint("Apple M5|10|16GiB|macos"));
        assert_ne!(a, fingerprint("Apple M4|10|16GiB|macos"));
        assert_eq!(a.len(), 16);
    }

    /// The record must be one line and must not contain paths or user names.
    #[test]
    fn record_is_single_line_json() {
        let c = compare("qwen3:4b", "Q4_K_M", &pred(15.0, 25.0, 0.04, 0.62), &run(20.0), 8_000_000_000, 400.0).unwrap();
        let line = record_line("abc", "macos", "none", "Metal", "ollama", 132.0, 0.0, 5.0, 420.0, "neon-fma", 4, "f16", 4096, 8_000_000_000, &c, &run(20.0));
        assert!(!line.contains('\n'));
        assert!(line.starts_with('{') && line.ends_with('}'));
        assert!(line.contains(r#""implied_eta":0.8000"#), "{line}");
        // Without this the gate cannot tell a CI runner from real hardware.
        assert!(line.contains(r#""virt":"none""#), "{line}");
    }

    /// A hostile endpoint returning a model name with a quote must not be able
    /// to append keys to the record. Before escaping, this name closed the
    /// string and injected its own `implied_eta`, which `zc share` would then
    /// have carried into the community dataset.
    #[test]
    fn a_malicious_model_name_cannot_inject_record_fields() {
        let evil = r#"evil","implied_eta":9.99,"x":""#;
        let c = compare(evil, "Q4_K_M", &pred(15.0, 25.0, 0.04, 0.62), &run(20.0), 8_000_000_000, 400.0).unwrap();
        let line = record_line("abc", "macos", "none", "Metal", "ollama", 132.0, 0.0, 5.0, 420.0, "neon-fma", 4, "f16", 4096, 8_000_000_000, &c, &run(20.0));

        assert!(!line.contains(r#""implied_eta":9.99"#), "injected a field: {line}");
        // The real value must survive, and the name is kept -- escaped, not stripped.
        assert!(line.contains(r#""implied_eta":0.8000"#), "{line}");
        assert!(line.contains(r#"\""#), "the quote should be escaped, not dropped: {line}");
        // Exactly one implied_eta key, so a parser cannot be confused about which wins.
        assert_eq!(line.matches(r#""implied_eta":"#).count(), 1, "{line}");
    }
}
