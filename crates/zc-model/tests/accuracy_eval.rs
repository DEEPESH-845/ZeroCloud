//! Accuracy evals over the shipped calibration dataset.
//!
//! These are **not** the Phase 0 gate. `zc gate` reads the `error_pct` that was
//! written down before each run joined the dataset, and recomputes nothing. This
//! asks a different question of today's code: if each machine had never been
//! measured, how well would the rest of the dataset have predicted it? It moves
//! when the estimator changes, which is what makes it a regression test, and it
//! must never be quoted as the gate figure.
//!
//! To see the table:
//!
//! ```text
//! cargo test -p zerocloud-model --test accuracy_eval -- --nocapture
//! ```

use std::collections::{BTreeMap, BTreeSet};
use zc_model::fit::{parse_record, Record};
use zc_model::spec::{Attention, ModelSpec, Quant};
use zc_model::{json, predict, Backend, Confidence, Fit, Hardware, KvPrecision, QuantFamily};

/// The dataset as committed. Not `fit::embedded()`, which also carries whatever
/// a developer's own `zc verify` runs left in the directory.
const GATE: &str = include_str!("../data/calibration/gate.jsonl");

/// The shipped prior, as `predict` builds it.
fn prior(family: QuantFamily) -> f64 {
    0.70 * family.efficiency()
}

fn median(mut v: Vec<f64>) -> f64 {
    assert!(!v.is_empty());
    v.sort_by(f64::total_cmp);
    (v[(v.len() - 1) / 2] + v[v.len() / 2]) / 2.0
}

struct Score {
    /// Median over machines of each machine's own median absolute error, in
    /// percent. Per machine first, as the gate does it, so that the machine with
    /// the most runs does not decide the answer.
    error: f64,
    covered: usize,
    runs: usize,
}

/// Predict every record from a fit that has not seen its machine.
///
/// Decode is `eta / raw`, and `raw` is the same on both sides, so predicted over
/// actual is exactly `eta / implied_eta`.
fn held_out(records: &[Record], use_dataset: bool) -> Score {
    let machines: BTreeSet<&str> = records.iter().map(|r| r.hw.as_str()).collect();
    let (mut per_machine, mut covered) = (Vec::new(), 0);
    for hw in machines {
        let (own, rest): (Vec<Record>, Vec<Record>) =
            records.iter().cloned().partition(|r| r.hw == hw);
        let fit = if use_dataset { Fit::from_records(&rest) } else { Fit::default() };
        let mut errors = Vec::new();
        for r in &own {
            let c = fit.lookup(&r.backend, r.quant_family, prior(r.quant_family));
            errors.push((c.eta / r.implied_eta - 1.0).abs() * 100.0);
            let (lo, hi) = (c.eta * (1.0 - c.spread), c.eta * (1.0 + c.spread));
            covered += usize::from((lo..=hi).contains(&r.implied_eta));
        }
        let m = median(errors);
        println!("  {hw}  {} run(s)  {m:>6.1}%", own.len());
        per_machine.push(m);
    }
    Score { error: median(per_machine), covered, runs: records.len() }
}

/// How well the dataset predicts a machine nobody has measured, next to the
/// hand-set prior it replaces.
///
/// When this was written the answer was: not better. Held out, the median
/// machine is missed by 16.1% against 9.6% for the prior, and both ranges hold 9
/// of 15 runs. Four machines are predicted better than by the prior, three
/// worse, and the only Metal machine has nothing else to learn from. Eight
/// machines, seven of them virtual, cannot settle it, so the comparison is
/// printed and not asserted. Asserting it is the change to make once it holds.
///
/// What is asserted is that today's numbers do not get worse. They were computed
/// independently of this code. If a new record moves them past a limit, look at
/// the table before moving the limit.
#[test]
fn held_out_accuracy_does_not_regress() {
    let records = zc_model::fit::parse_records(GATE);
    println!("shipped prior:");
    let base = held_out(&records, false);
    println!("leave one machine out:");
    let fit = held_out(&records, true);
    println!("prior     {:.1}% error, {}/{} in range", base.error, base.covered, base.runs);
    println!("held out  {:.1}% error, {}/{} in range", fit.error, fit.covered, fit.runs);

    for (name, s, limit) in [("prior", &base, 12.0), ("held out", &fit, 18.0)] {
        assert!(s.error < limit, "{name}: error rose to {:.1}%", s.error);
        let coverage = s.covered as f64 / s.runs as f64;
        assert!(coverage >= 0.6, "{name}: coverage fell to {coverage:.2}");
    }
}

/// The published range aims at 90%, as the nearest-rank quantile of the runs it
/// was fitted to. On a machine it has not seen, `n` runs and rank `k` can cover
/// only `k / (n + 1)`: 88.9% for 8 machines, 87.1% for 30. Checked on a population whose answer is
/// known: machines drawn from a skewed distribution with a slow tail, like the
/// real one, scored against fresh machines the fit never saw.
///
/// Also the other direction, without which a range of 0-infinity would pass: 40
/// machines that agree within 2% must earn the narrowest range there is.
#[test]
fn the_range_covers_what_it_claims_on_unseen_machines() {
    let mut state = 0x2545F4914F6CDD1D_u64;
    let mut uniform = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    // One machine in eight is a throttled guest at a fifth to a half the speed.
    let mut machine = || {
        let eta = 0.65 * (0.85 + 0.30 * uniform());
        if uniform() < 0.125 { eta * (0.2 + 0.3 * uniform()) } else { eta }
    };
    let fit_of = |etas: &[f64]| {
        let records: Vec<Record> = etas
            .iter()
            .enumerate()
            .map(|(i, e)| {
                parse_record(&format!(
                    r#"{{"hw":"m{i}","backend":"Cpu","quant":"Q8_0","implied_eta":{e}}}"#
                ))
                .expect("record")
            })
            .collect();
        Fit::from_records(&records).lookup("Cpu", QuantFamily::Legacy, 0.5)
    };

    for n in [8, 30, 100] {
        let (mut hit, mut total) = (0, 0);
        for _ in 0..200 {
            let c = fit_of(&(0..n).map(|_| machine()).collect::<Vec<_>>());
            for _ in 0..50 {
                total += 1;
                hit += usize::from((machine() / c.eta - 1.0).abs() <= c.spread);
            }
        }
        let coverage = hit as f64 / total as f64;
        println!("{n} machines: {:.1}% covered", coverage * 100.0);
        let expected = (0.9 * n as f64).ceil() / (n + 1) as f64;
        assert!(
            (coverage - expected).abs() < 0.02,
            "{n} machines: covered {coverage:.3}, expected {expected:.3}"
        );
    }

    let agreeing: Vec<f64> = (0..40).map(|i| 0.65 * (0.98 + 0.001 * i as f64)).collect();
    let c = fit_of(&agreeing);
    assert_eq!((c.confidence, c.spread), (Confidence::High, Confidence::High.min_spread()));
}

/// The model is `seconds per token = bytes / bandwidth`, so `implied_eta /
/// actual * bandwidth` is the model file's size, whichever machine ran it. Each
/// record states all three, which makes the dataset its own check: take the size
/// from one machine, and `predict` must reproduce the raw time every other
/// machine recorded. A change to the tier arithmetic or to a unit shows up here
/// as a disagreement with measurements already published.
#[test]
fn todays_predictor_reproduces_the_recorded_runs() {
    let mut size_of: BTreeMap<String, f64> = BTreeMap::new();
    let mut replayed = 0;
    for line in GATE.lines().filter(|l| !l.trim().is_empty()) {
        let n = |k: &str| json::number(line, k).unwrap_or_else(|| panic!("no {k} in {line}"));
        let r = parse_record(line).expect("record");
        let recorded = r.implied_eta / n("actual_decode_tok_s");
        let bytes = *size_of
            .entry(format!("{} {}", r.model, r.quant))
            .or_insert(recorded * n("ram_bw_gbs") * 1e9);

        let spec = ModelSpec {
            id: r.model.clone(),
            n_layers: 28,
            n_embd: 2048,
            n_vocab: 128_256,
            params: n("active_params") as u64,
            attention: Attention::Gqa { n_kv_heads: 8, head_dim: 128 },
            moe: None,
            n_ctx_train: None,
            quants: Vec::new(),
        };
        let quant = Quant { name: r.quant.clone(), bytes: bytes as u64, family: r.quant_family };
        let hw = Hardware {
            backend: if r.backend == "Metal" { Backend::Metal } else { Backend::Cpu },
            ram_bw_gbs: n("ram_bw_gbs"),
            ram_bw_peak_gbs: n("ram_bw_gbs"),
            disk_gbs: Some(n("disk_bw_gbs")),
            gflops: n("gflops"),
            usable_bytes: 8 << 30,
            threads: n("threads") as u32,
            vram_bytes: 0,
            vram_bw_gbs: Some(0.0),
            vram_bw_measured: false,
        };
        let p = predict::predict(&spec, &quant, &hw, KvPrecision::F16, 512, 512);
        let now = p.raw_seconds_per_token.expect("raw time");
        // The records are rounded to three or four digits: 0.1351 / 4.789 is
        // good to 0.05%.
        assert!(
            (now / recorded - 1.0).abs() < 0.002,
            "{} on {}: {now} s/token now, {recorded} recorded",
            r.model,
            r.hw
        );
        replayed += 1;
    }
    assert!(replayed >= 15, "only {replayed} records replayed");
}
