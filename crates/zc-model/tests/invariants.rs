//! Properties every prediction must have, over the whole catalog and a grid of
//! machines, and the KV and MoE arithmetic worked by hand.
//!
//! The unit tests pin chosen cases. These cover what lies between them: a tier
//! boundary or a rounding step that misbehaves for one model on one size of
//! machine.

use zc_model::spec::{Attention, ModelSpec, Moe, Quant};
use zc_model::{
    catalog, predict, Backend, Confidence, Fit, Hardware, KvPrecision, QuantFamily, Verdict,
};

const KV: [KvPrecision; 3] = [KvPrecision::F16, KvPrecision::Q8, KvPrecision::Q4];

fn machine(ram_gib: u64, vram_gib: u64) -> Hardware {
    Hardware {
        backend: if vram_gib > 0 { Backend::Discrete } else { Backend::Cpu },
        ram_bw_gbs: 50.0,
        ram_bw_peak_gbs: 60.0,
        disk_gbs: Some(2.0),
        gflops: 400.0,
        usable_bytes: ram_gib << 30,
        threads: 8,
        vram_bytes: vram_gib << 30,
        vram_bw_gbs: Some(if vram_gib > 0 { 400.0 } else { 0.0 }),
        vram_bw_measured: false,
    }
}

fn run(s: &ModelSpec, q: &Quant, hw: &Hardware, kv: KvPrecision) -> predict::Prediction {
    predict::predict(s, q, hw, kv, 512, 512)
}

fn spec(attention: Attention, n_layers: u32) -> ModelSpec {
    ModelSpec {
        id: "m".into(),
        n_layers,
        n_embd: 1024,
        n_vocab: 1000,
        params: 1_000_000_000,
        attention,
        moe: None,
        n_ctx_train: None,
        quants: vec![Quant { name: "Q8_0".into(), bytes: 1_000_000_000, family: QuantFamily::Legacy }],
    }
}

/// Every model, every quantisation, every KV precision, on machines from too
/// small to far too large.
#[test]
fn every_prediction_is_well_formed() {
    for s in catalog::builtin() {
        for q in &s.quants {
            for (ram, vram) in [(0, 0), (1, 0), (6, 0), (13, 0), (100, 0), (1000, 0), (6, 8), (26, 24)] {
                for kv in KV {
                    let p = run(&s, q, &machine(ram, vram), kv);
                    let at = format!("{} {} on {ram}+{vram} GiB, KV {}", s.id, q.name, kv.tag());

                    let (lo, hi) = p.decode_tok_s.expect("every bandwidth is known");
                    assert!(lo >= 0.0 && lo <= hi && hi.is_finite(), "{at}: {lo}-{hi}");
                    assert!((0.0..=1.0 + 1e-9).contains(&p.resident_fraction), "{at}: {}", p.resident_fraction);
                    assert!(p.max_context <= s.n_ctx_train.unwrap_or(1 << 20), "{at}: {}", p.max_context);
                    assert_eq!(p.verdict == Verdict::WontFit, p.max_context < 512, "{at}");
                    assert_eq!((p.prefill_tok_s, p.ttft_s), (None, None), "{at}: prefill from nothing");

                    // The context advertised has to fit beside the buffers.
                    let used = s.kv_bytes(p.max_context, kv) + s.compute_buffer_bytes(512);
                    let pool = (ram + vram) << 30;
                    assert!(p.max_context == 0 || used <= pool, "{at}: {used} of {pool}");

                    // `zc verify` inverts the prediction with this identity.
                    let mid = (lo + hi) / 2.0;
                    let raw = p.raw_seconds_per_token.expect("raw");
                    assert!((mid * raw / p.assumed_eta - 1.0).abs() < 1e-9, "{at}");
                }
            }
        }
    }
}

/// Buying a better machine never makes the answer worse: not more RAM, not more
/// VRAM, not a faster bus or disk.
///
/// Speed is only compared at the same operating context. Memory that lifts a
/// machine from a 1K to a 4K conversation puts the longer cache in VRAM and
/// pushes weights out, so a few percent slower there is the right answer.
#[test]
fn a_better_machine_is_never_predicted_slower() {
    type Improve = fn(&mut Hardware);
    let better: [(&str, Improve); 5] = [
        ("RAM", |h| h.usable_bytes += 2 << 30),
        ("VRAM", |h| h.vram_bytes += if h.vram_bytes > 0 { 2 << 30 } else { 0 }),
        ("RAM bandwidth", |h| h.ram_bw_gbs *= 1.5),
        ("VRAM bandwidth", |h| h.vram_bw_gbs = h.vram_bw_gbs.map(|b| b * 1.5)),
        ("disk", |h| h.disk_gbs = h.disk_gbs.map(|b| b * 1.5)),
    ];
    for s in catalog::builtin() {
        for q in &s.quants {
            for vram in [0, 8] {
                for ram in [2, 4, 6, 8, 12, 16, 24, 32, 64] {
                    let base = machine(ram, vram);
                    let was = run(&s, q, &base, KvPrecision::F16);
                    for (what, improve) in better {
                        let mut hw = base.clone();
                        improve(&mut hw);
                        let now = run(&s, q, &hw, KvPrecision::F16);
                        let at = format!("{} {}, {ram}+{vram} GiB, more {what}", s.id, q.name);
                        assert!(now.max_context >= was.max_context, "{at}: context fell");
                        let (a, b) = (was.decode_tok_s.unwrap().1, now.decode_tok_s.unwrap().1);
                        let ctx = |p: &predict::Prediction| p.max_context.clamp(512, 4096);
                        assert!(ctx(&now) > ctx(&was) || b >= a * (1.0 - 1e-9), "{at}: {a} -> {b} tok/s");
                    }
                }
            }
        }
    }
}

/// A smaller cache element never costs context, and the largest context that
/// fits is exactly that: it fits, and one more token does not.
#[test]
fn max_context_is_the_exact_boundary() {
    for s in catalog::builtin() {
        for budget in [0, 1 << 20, 1 << 28, 1 << 30, 6 << 30] {
            let mut last = 0;
            for kv in KV {
                let n = s.max_context_in(budget, kv);
                assert!(s.kv_bytes(n, kv) <= budget, "{}: {n} does not fit {budget}", s.id);
                assert!(
                    n == 1 << 20 || s.kv_bytes(n + 1, kv) > budget,
                    "{}: {n} is not the most that fits {budget}",
                    s.id
                );
                assert!(n >= last, "{}: {} holds less than a wider type", s.id, kv.tag());
                last = n;

                // With weights resident, the same search over what they leave.
                let fixed = 1_000_000 + s.compute_buffer_bytes(512);
                assert_eq!(s.max_context(budget + fixed, 1_000_000, kv, 512), n);
                assert_eq!(s.max_context(fixed, 1_000_000, kv, 512), 0);
            }
        }
    }
}

/// Worked by hand, one per cache shape, at 1000 tokens of f16.
#[test]
fn kv_bytes_by_hand() {
    let kv = |a, layers, ctx| spec(a, layers).kv_bytes(ctx, KvPrecision::F16);

    // 2 (K and V) * 10 layers * 4 heads * 64 * 1000 * 2 bytes
    assert_eq!(kv(Attention::Gqa { n_kv_heads: 4, head_dim: 64 }, 10, 1000), 10_240_000);
    // One latent, no K and V: 10 * (512 + 64) * 1000 * 2
    assert_eq!(kv(Attention::Mla { kv_lora_rank: 512, rope_head_dim: 64 }, 10, 1000), 11_520_000);

    // 12 layers, one in 6 global: 2 global hold 1000 tokens, 10 local hold 100.
    // 2 * 4 * 64 * 2 = 1024 bytes per layer and token; 1024 * (2000 + 1000).
    let swa = |every| Attention::Swa { n_kv_heads: 4, head_dim: 64, window: 100, global_every: every };
    assert_eq!(kv(swa(6), 12, 1000), 3_072_000);
    // `global_every` past the layer count is how the catalog writes "no global
    // layers": all 12 stop at the window.
    assert_eq!(kv(swa(13), 12, 1000), 1_228_800);

    // 3 attention layers grow, 9 state-space layers hold 5000 bytes each however
    // long the context: 3 * 1024 * 1000 + 45,000.
    let hybrid = Attention::Hybrid { attn_layers: 3, n_kv_heads: 4, head_dim: 64, ssm_state_bytes: 5000 };
    assert_eq!(kv(hybrid.clone(), 12, 1000), 3_117_000);
    assert_eq!(kv(hybrid, 12, 0), 45_000);

    // Per token the constant drops out, and past the window so do local layers.
    let s = spec(swa(6), 12);
    assert_eq!(s.kv_bytes_per_token(0, KvPrecision::F16), (2 * 256 + 10 * 100) * 1024 / 256);
    assert_eq!(s.kv_bytes_per_token(100, KvPrecision::F16), 2 * 1024);
}

/// 512 * 1024 * 4 bytes * 20 live tensors + 1000 logits * 4 + 64 MiB.
#[test]
fn compute_buffer_by_hand() {
    let s = spec(Attention::Gqa { n_kv_heads: 1, head_dim: 1 }, 1);
    assert_eq!(s.compute_buffer_bytes(512), 41_943_040 + 4_000 + 67_108_864);
}

/// A 1000M model: 200M shared, and 10 layers of 8 experts of 10M. Top-2 reads
/// 200M + 2 * 10 * 10M = 400M, so 40% of a file is active and 20% is hot core.
#[test]
fn moe_bytes_by_hand() {
    let mut s = spec(Attention::Gqa { n_kv_heads: 1, head_dim: 64 }, 10);
    s.moe = Some(Moe { n_expert: 8, n_active: 2, expert_params: 10_000_000, shared_params: 200_000_000 });
    let q = Quant { name: "Q4_K_M".into(), bytes: 500_000_000, family: QuantFamily::KQuant };
    assert_eq!(s.active_params(), 400_000_000);
    assert_eq!(s.active_bytes(&q), 200_000_000);
    assert_eq!(s.hot_core_bytes(&q), 100_000_000);

    // All resident at 50 GB/s: 200 MB is 4 ms, so 250 tok/s before eta, which
    // is the k-quant prior 0.70 * 0.88. The prior's range is 40% either way.
    let p = run(&s, &q, &machine(8, 0), KvPrecision::F16);
    let (lo, hi) = p.decode_tok_s.unwrap();
    assert!((lo - 250.0 * 0.616 * 0.6).abs() < 1e-6 && (hi - 250.0 * 0.616 * 1.4).abs() < 1e-6, "{lo}-{hi}");
    assert_eq!(p.confidence, Confidence::Prior);
}

/// A family with no runs of its own borrows the backend's ratio to the prior,
/// not its raw eta. Legacy measured at 0.57 is 0.60 of its 0.95, so an i-quant
/// (0.72) gets 0.432.
#[test]
fn an_unmeasured_family_transfers_the_ratio() {
    let r = r#"{"hw":"a","backend":"Cpu","quant":"Q8_0","implied_eta":0.57}"#;
    let fit = Fit::from_records(&zc_model::fit::parse_records(r));
    let c = fit.lookup("Cpu", QuantFamily::IQuant, 0.5);
    assert!((c.eta - 0.432).abs() < 1e-9, "{}", c.eta);
    assert_eq!((c.confidence, c.samples, c.machines), (Confidence::Low, 1, 1));
    // Nothing crosses backends.
    assert_eq!(fit.lookup("Metal", QuantFamily::IQuant, 0.5).confidence, Confidence::Prior);
}

/// One token of a mixture model spread over a card, host RAM and disk, by hand.
///
/// 1000 MB of weights: 200 MB read every token, 800 MB of experts of which
/// 200 MB are. Buffers and 2048 tokens of KV at 2560 bytes take 114,298,784
/// bytes, all on the card. That leaves 300 MB there, 300 MB in RAM, and 400 MB
/// on disk:
///
/// - card: 200 + 200 * 100/800 = 225 MB at 400 GB/s = 0.5625 ms
/// - RAM:  200 * 300/800 = 75 MB at 50 GB/s = 1.5 ms
/// - disk: 200 * 400/800 = 100 MB at 2 GB/s = 50 ms
#[test]
fn a_token_read_from_three_tiers_by_hand() {
    let mut s = spec(Attention::Gqa { n_kv_heads: 1, head_dim: 64 }, 10);
    s.moe = Some(Moe { n_expert: 8, n_active: 2, expert_params: 10_000_000, shared_params: 200_000_000 });
    let mut hw = machine(0, 1);
    hw.vram_bytes = 300_000_000 + 114_298_784;
    hw.usable_bytes = 300_000_000;
    let p = run(&s, &s.quants[0], &hw, KvPrecision::F16);
    assert_eq!((p.max_context, p.kv_bytes_per_token), (2048, 2560));
    let raw = p.raw_seconds_per_token.unwrap();
    assert!((raw - 0.0520625).abs() < 1e-9, "{raw}");
    assert!((p.resident_fraction - 0.75).abs() < 1e-9, "{}", p.resident_fraction);
}

/// 10 tok/s reads as chat and 3 as a wait you notice. 400 MB active at the
/// k-quant prior of 0.616 needs 0.4 / 0.616 GB/s for each token per second.
#[test]
fn the_verdict_changes_at_ten_and_three() {
    let mut s = spec(Attention::Gqa { n_kv_heads: 1, head_dim: 64 }, 10);
    s.params = 800_000_000;
    let q = Quant { name: "Q4_K_M".into(), bytes: 400_000_000, family: QuantFamily::KQuant };
    for (tok_s, want) in [
        (10.01, Verdict::Good),
        (9.99, Verdict::Usable),
        (3.01, Verdict::Usable),
        (2.99, Verdict::Slow),
    ] {
        let mut hw = machine(8, 0);
        hw.ram_bw_gbs = tok_s * 0.4 / 0.616;
        assert_eq!(run(&s, &q, &hw, KvPrecision::F16).verdict, want, "{tok_s} tok/s");
    }
}

/// The reserve is 10% and never under 1 GiB, and a container's ceiling counts
/// instead of the host's memory.
#[test]
fn the_budget_right_now_keeps_a_reserve() {
    const G: u64 = 1 << 30;
    assert_eq!(predict::current_budget(20 * G, 12 * G, None), 10 * G);
    assert_eq!(predict::current_budget(8 * G, 5 * G, None), 4 * G);
    assert_eq!(predict::current_budget(8 * G, 5 * G, Some(3 * G)), 2 * G);
    assert_eq!(predict::current_budget(8 * G, G / 2, None), 0);
}

/// An idle machine keeps a share for the system, with a floor on small ones.
#[test]
fn the_idle_budget_keeps_the_system_its_share() {
    const G: u64 = 1 << 30;
    // 30 GiB loses a fifth (a sixth on Linux); 6 GiB loses the floor.
    let (large, small) = if cfg!(target_os = "macos") {
        (24 * G, 3 * G)
    } else if cfg!(target_os = "windows") {
        (24 * G, 7 * G / 2)
    } else {
        (25 * G, 9 * G / 2)
    };
    assert_eq!(predict::potential_budget(30 * G, None), large);
    assert_eq!(predict::potential_budget(6 * G, None), small);
    assert_eq!(predict::potential_budget(64 * G, Some(6 * G)), small, "ceiling");
    assert_eq!(predict::potential_budget(G, None), 0);
}

/// Records are keyed by the tag, so each one has to read back as itself.
#[test]
fn kv_tags_read_back() {
    for kv in KV {
        assert_eq!(KvPrecision::parse(kv.tag()), Some(kv));
    }
    assert_eq!(KvPrecision::parse("q8_0"), Some(KvPrecision::Q8));
    assert_eq!(KvPrecision::parse("q5"), None);
}

/// What is written has to read back, and no control character may be written
/// raw: one such byte makes a record invalid JSON.
#[test]
fn every_string_survives_being_written_and_read() {
    use zc_model::json::{escape, string};
    let mut all: String = (0u8..0x80).map(char::from).collect();
    all.push_str("\u{e9}\u{20ac}\u{1f600} \\u0041 \"key\": \\");
    let written = escape(&all);
    assert!(written.chars().all(|c| c as u32 >= 0x20), "raw control character");
    assert_eq!(escape("\u{1} x"), "\\u0001 x");
    let doc = format!(r#"{{"first":"{written}","key":"{written}"}}"#);
    assert_eq!(string(&doc, "first").as_deref(), Some(all.as_str()));
    assert_eq!(string(&doc, "key").as_deref(), Some(all.as_str()));
    // A pair away from the start of its plane, where a dropped term shows.
    assert_eq!(string(r#"{"k":"\ud83d\ude42!"}"#, "k").as_deref(), Some("\u{1f642}!"));
}

/// With no local file the coefficients are the shipped dataset's, not empty:
/// an installed `zc` has only these.
#[test]
fn a_missing_dataset_still_leaves_the_shipped_one() {
    let fit = Fit::load(std::path::Path::new("/no/such/calibration.jsonl"));
    assert!(!fit.is_empty());
    assert_eq!(fit.summary().len(), Fit::from_records(&zc_model::fit::all_records("")).summary().len());
    assert!(Fit::default().is_empty());
}

/// Prefill is arithmetic: 400 GFLOPS at a measured scale of 0.5 over 2 flops for
/// each of 1000M parameters is 100 tok/s, and 512 tokens take 5.12 s.
#[test]
fn prefill_by_hand() {
    let r = r#"{"hw":"a","backend":"Cpu","quant":"Q8_0","implied_eta":0.6,"implied_prefill_scale":0.5,"f32_kernel":"avx2"}"#;
    let fit = Fit::from_records(&zc_model::fit::parse_records(r));
    let s = spec(Attention::Gqa { n_kv_heads: 1, head_dim: 64 }, 10);
    let p = predict::predict_with(&s, &s.quants[0], &machine(8, 0), KvPrecision::F16, 512, 512, &fit);
    assert!((p.prefill_tok_s.unwrap() - 100.0).abs() < 1e-9, "{:?}", p.prefill_tok_s);
    assert!((p.ttft_s.unwrap() - 5.12).abs() < 1e-9, "{:?}", p.ttft_s);

    // A plan states the coefficient the prediction used.
    let eta = |fit: &Fit| predict::plan_eta(fit, Backend::Cpu, &s.quants[0]).eta;
    assert_eq!(eta(&fit), p.assumed_eta);
    assert!((eta(&Fit::default()) - 0.70 * 0.95).abs() < 1e-12);
}

/// The family picks the dequantisation cost and the calibration bucket, whether
/// it comes from a catalog tag or a runtime's label.
#[test]
fn quant_labels_name_their_family() {
    use QuantFamily::*;
    for (label, want) in [
        ("IQ4_NL", IQuant), ("iq3_xxs", IQuant), ("MXFP4", BlockFloat), ("NF4", BlockFloat),
        ("F16", Float), ("BF16", Float), ("F32", Float), ("Q4_K_M", KQuant), ("Q6_K", KQuant),
        ("Q4_0", Legacy), ("Q8_0", Legacy),
    ] {
        assert_eq!(QuantFamily::from_gguf_label(label), want, "{label}");
    }
    for family in [Legacy, KQuant, IQuant, BlockFloat, Float] {
        assert_eq!(QuantFamily::from_data_tag(family.tag()), family);
    }
}

/// Each limit on its own: one bad number is enough to refuse a model.
#[test]
fn one_impossible_number_refuses_a_model() {
    let gqa = Attention::Gqa { n_kv_heads: 4, head_dim: 64 };
    let swa = |h, d, w, g| Attention::Swa { n_kv_heads: h, head_dim: d, window: w, global_every: g };
    let hybrid = |l, h, d, b| Attention::Hybrid { attn_layers: l, n_kv_heads: h, head_dim: d, ssm_state_bytes: b };
    for (good, a) in [
        (true, gqa.clone()),
        (false, Attention::Gqa { n_kv_heads: 0, head_dim: 64 }),
        (false, Attention::Gqa { n_kv_heads: 4, head_dim: 0 }),
        (true, Attention::Mla { kv_lora_rank: 512, rope_head_dim: 64 }),
        (false, Attention::Mla { kv_lora_rank: 0, rope_head_dim: 64 }),
        (false, Attention::Mla { kv_lora_rank: 512, rope_head_dim: 0 }),
        (true, swa(4, 64, 100, 6)),
        (false, swa(0, 64, 100, 6)),
        (false, swa(4, 0, 100, 6)),
        (false, swa(4, 64, 0, 6)),
        (false, swa(4, 64, 100, 0)),
        (true, hybrid(10, 4, 64, 0)),
        (false, hybrid(11, 4, 64, 0)),
        (false, hybrid(3, 0, 64, 0)),
        (false, hybrid(3, 4, 0, 0)),
        (false, hybrid(3, 4, 64, u64::MAX)),
    ] {
        assert_eq!(spec(a.clone(), 10).is_plausible(), good, "{a:?}");
    }

    let moe = |n_expert, n_active, expert_params, shared_params| {
        let mut s = spec(gqa.clone(), 10);
        s.moe = Some(Moe { n_expert, n_active, expert_params, shared_params });
        s.is_plausible()
    };
    assert!(moe(8, 2, 10_000_000, 200_000_000));
    assert!(!moe(8, 0, 10_000_000, 200_000_000), "no expert runs");
    assert!(!moe(8, 9, 10_000_000, 100_000_000), "more run than exist");
    assert!(!moe(8, 2, 0, 200_000_000), "experts of no size");
    assert!(!moe(8, 2, 10_000_000, 800_000_001), "more read than there is");
    assert!(!moe(8, 2, u64::MAX, 0), "overflow");
}
