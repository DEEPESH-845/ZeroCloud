//! `zc plan` — what would it take to run this?
//!
//! The inverse of `zc check`. `check` starts from the machine and asks what
//! fits; this starts from the model and asks what running it would need.
//!
//! The differentiated line is the bandwidth. llmfit answers "what hardware do
//! I need" with a GPU model name; a name is a lookup, and a lookup is what this
//! project refuses to put underneath a number. Bandwidth is the unit that
//! actually governs decode — it falls out of inverting `decode = eta ·
//! bandwidth / active_bytes`, and anyone can check it against a spec sheet.
//!
//! Because this machine has been measured, the plan can also say how far short
//! it falls, which is something no tool that never measured can express.

use crate::machine::Machine;
use zc_model::{catalog, predict, Fit, KvPrecision};

/// Ollama's default, and the number most people are actually running at.
/// Stated in the header so the plan is never read as context-free.
const DEFAULT_CTX: u32 = 4096;
/// `predict.rs` calls 10 tok/s the boundary of comfortable for interactive
/// chat. Borrowed rather than invented so the default target means something.
const DEFAULT_TPS: f64 = 10.0;
const UBATCH: u32 = 512;

/// Parse `32768`, `32k` or `32K`.
pub fn parse_ctx(s: &str) -> Option<u32> {
    let t = s.trim();
    let (num, mult) = match t.strip_suffix(['k', 'K']) {
        Some(n) => (n, 1024u64),
        None => (t, 1),
    };
    let n: u64 = num.parse().ok()?;
    let v = n.checked_mul(mult)?;
    if v == 0 || v > u32::MAX as u64 {
        return None;
    }
    Some(v as u32)
}

fn gib(b: u64) -> f64 {
    b as f64 / (1u64 << 30) as f64
}

/// Find one catalog entry by exact id, else by unique prefix.
///
/// Refuses an ambiguous prefix rather than picking one: planning for the wrong
/// model silently is worse than asking again.
fn resolve<'a>(specs: &'a [zc_model::ModelSpec], want: &str) -> Result<&'a zc_model::ModelSpec, String> {
    let want_l = want.to_ascii_lowercase();
    if let Some(s) = specs.iter().find(|s| s.id.eq_ignore_ascii_case(want)) {
        return Ok(s);
    }
    let hits: Vec<&zc_model::ModelSpec> = specs
        .iter()
        .filter(|s| s.id.to_ascii_lowercase().contains(&want_l))
        .collect();
    match hits.len() {
        1 => Ok(hits[0]),
        0 => Err(format!(
            "no catalog model matches '{want}'. `zc check --all` lists every one,\n\
             and `zc check <hf-repo-id>` answers for a model that is not in it."
        )),
        _ => {
            let names: Vec<&str> = hits.iter().map(|s| s.id.as_str()).take(8).collect();
            Err(format!(
                "'{want}' matches {} models: {}{}",
                hits.len(),
                names.join(", "),
                if hits.len() > 8 { ", ..." } else { "" }
            ))
        }
    }
}

/// One quantisation's requirement, and what this machine makes of it.
pub struct PlanRow {
    pub quant: String,
    pub weights: u64,
    pub kv: u64,
    pub total: u64,
    /// GB/s needed for the target rate, by inverting the decode model.
    pub needs_gbs: f64,
    /// Judged against the requested context, which is the question asked.
    pub fits: bool,
    pub decode_tok_s: Option<(f64, f64)>,
}

pub struct Plan {
    pub model_id: String,
    pub ctx: u32,
    pub kv: KvPrecision,
    pub target_tps: f64,
    pub eta: f64,
    pub confidence: &'static str,
    pub rows: Vec<PlanRow>,
}

/// What a plan is about, or the exit code and message `zc plan` fails with:
/// 1 for no such model or quantisation, 2 for a context past training.
fn select<'a>(
    specs: &'a [zc_model::ModelSpec],
    model: &str,
    ctx: u32,
    quant_filter: Option<&str>,
) -> Result<(&'a zc_model::ModelSpec, Vec<&'a zc_model::Quant>), (i32, String)> {
    let spec = resolve(specs, model).map_err(|e| (1, e))?;

    // A context past what the model was trained for is not a plan, it is a
    // number. Say so rather than sizing memory for it.
    if let Some(trained) = spec.n_ctx_train.filter(|t| ctx > *t) {
        return Err((
            2,
            format!("{} was trained for {trained} tokens of context; {ctx} is past that.", spec.id),
        ));
    }

    let quants: Vec<&zc_model::Quant> = spec
        .quants
        .iter()
        .filter(|q| quant_filter.is_none_or(|f| q.name.eq_ignore_ascii_case(f)))
        .collect();
    if quants.is_empty() {
        return Err((
            1,
            format!(
                "{} has no quantisation named '{}'. It has: {}",
                spec.id,
                quant_filter.unwrap_or(""),
                spec.quants.iter().map(|q| q.name.as_str()).collect::<Vec<_>>().join(", ")
            ),
        ));
    }
    Ok((spec, quants))
}

/// Whether [`build`] would refuse, asked before the benchmark runs: a typo
/// should cost the user nothing but the message.
pub fn precheck(model: &str, ctx: Option<u32>, quant_filter: Option<&str>) -> Result<(), (i32, String)> {
    select(&catalog::load(), model, ctx.unwrap_or(DEFAULT_CTX), quant_filter).map(|_| ())
}

/// Compute a plan, or refuse as [`select`] does.
pub fn build(
    m: &Machine,
    fit: &Fit,
    kv: KvPrecision,
    model: &str,
    ctx: Option<u32>,
    quant_filter: Option<&str>,
    target_tps: Option<f64>,
) -> Result<Plan, (i32, String)> {
    let specs = catalog::load();
    let ctx = ctx.unwrap_or(DEFAULT_CTX);
    let tps = target_tps.unwrap_or(DEFAULT_TPS);
    let (spec, quants) = select(&specs, model, ctx, quant_filter)?;

    let rows = quants
        .iter()
        .map(|&q| {
            let req = predict::requirement(spec, q, ctx, kv, UBATCH);
            let coef = predict::plan_eta(fit, m.backend, q);
            let p = predict::predict_with(spec, q, &m.hw, kv, ctx.min(2048), UBATCH, fit);
            PlanRow {
                quant: q.name.clone(),
                weights: req.weights,
                kv: req.kv,
                total: req.total,
                needs_gbs: predict::required_bandwidth_gbs(spec, q, tps, coef.eta),
                fits: req.total <= m.hw.pool_bytes(),
                decode_tok_s: p.decode_tok_s,
            }
        })
        .collect();

    // One coefficient for the footer, from a quantisation the model actually
    // has -- the family is what selects the bucket, and the footer is about
    // where the number came from.
    let shown = predict::plan_eta(fit, m.backend, quants[0]);
    Ok(Plan {
        model_id: spec.id.clone(),
        ctx,
        kv,
        target_tps: tps,
        eta: shown.eta,
        confidence: shown.confidence.label(),
        rows,
    })
}

pub fn text(m: &Machine, plan: &Plan) -> String {
    let mut o = String::new();
    o.push_str(&format!(
        "== plan ==  {} at {} context, KV {}, target {:.0} tok/s\n\n",
        plan.model_id,
        if plan.ctx >= 1024 {
            format!("{}K", plan.ctx / 1024)
        } else {
            plan.ctx.to_string()
        },
        plan.kv.tag().to_uppercase(),
        plan.target_tps,
    ));
    o.push_str(&format!(
        "  this machine   {:.2} GiB budget, {:.0} GB/s measured, {}\n\n",
        gib(m.hw.pool_bytes()),
        m.hw.ram_bw_gbs,
        zc_report::text::backend_label(m.backend),
    ));
    o.push_str(&format!(
        "  {:<8} {:>8} {:>7} {:>8}  {:>12}   {}\n",
        "quant", "weights", "KV", "total", "needs", "on this machine"
    ));
    for r in &plan.rows {
        let verdict = match r.decode_tok_s {
            _ if !r.fits => format!("over by {:.2} GiB", gib(r.total - m.hw.pool_bytes())),
            Some((lo, hi)) => format!("fits, {lo:.0}-{hi:.0} t/s"),
            None => "fits, speed unknown".into(),
        };
        o.push_str(&format!(
            "  {:<8} {:>8.2} {:>7.2} {:>8.2}  {:>7.0} GB/s   {}\n",
            r.quant,
            gib(r.weights),
            gib(r.kv),
            gib(r.total),
            r.needs_gbs,
            verdict,
        ));
    }
    o.push_str("\n  GiB is memory, however it is provided -- RAM, VRAM or unified.\n");
    o.push_str(&format!(
        "  'needs' is the bandwidth for {:.0} tok/s at eta {:.3}, {} confidence.\n",
        plan.target_tps, plan.eta, plan.confidence
    ));
    o.push_str("  It is a figure to check a spec sheet against, not a GPU to buy.\n");
    zc_report::text::block(&o)
}

/// The same plan for a script or an agent. Bytes, not GiB; `decode_tok_s` is
/// `null` for a quantisation that does not fit, because a speed for a model
/// that cannot load is not a claim anyone can check, and for one whose speed
/// depends on a bandwidth we do not have.
pub fn json(m: &Machine, plan: &Plan) -> String {
    use zc_model::json::escape;
    let rows: Vec<String> = plan
        .rows
        .iter()
        .map(|r| {
            format!(
                "{{\"quant\":\"{}\",\"weights_bytes\":{},\"kv_bytes\":{},\"total_bytes\":{},\
                 \"needs_gbs\":{},\"fits\":{},\"decode_tok_s\":{}}}",
                escape(&r.quant),
                r.weights,
                r.kv,
                r.total,
                num(r.needs_gbs),
                r.fits,
                match r.decode_tok_s {
                    Some((lo, hi)) if r.fits => {
                        format!("{{\"low\":{},\"high\":{}}}", num(lo), num(hi))
                    }
                    _ => "null".into(),
                },
            )
        })
        .collect();
    format!(
        "{{\"model\":\"{}\",\"context\":{},\"kv_precision\":\"{}\",\"target_tok_s\":{},\
         \"eta\":{},\"confidence\":\"{}\",\"machine\":{{\"budget_bytes\":{},\"ram_bw_gbs\":{},\
         \"backend\":\"{}\"}},\"quants\":[{}]}}",
        escape(&plan.model_id),
        plan.ctx,
        plan.kv.tag(),
        num(plan.target_tps),
        num(plan.eta),
        plan.confidence,
        m.hw.pool_bytes(),
        num(m.hw.ram_bw_gbs),
        zc_report::backend_tag(m.backend),
        rows.join(","),
    )
}

/// JSON has no NaN or Infinity; a non-finite number is `null`.
fn num(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.3}")
    } else {
        "null".into()
    }
}

/// Whether a speed in this plan is missing for want of the disk's.
///
/// A speed is only shown for a model that fits, and at 2048 tokens or more one
/// that fits is read wholly from memory. Under that, `predict` still reserves
/// KV for 2048, so a model that only just fits can spill.
fn needs_disk(m: &Machine, plan: &Plan) -> bool {
    m.hw.disk_gbs.is_none()
        && m.hw.vram_bw_gbs.is_some()
        && plan.rows.iter().any(|r| r.fits && r.decode_tok_s.is_none())
}

/// `m` may come from `machine::probe_without_disk`; the disk is measured here
/// if the answer turns out to depend on it.
#[allow(clippy::too_many_arguments)]
pub fn run(
    m: &mut Machine,
    fit: &Fit,
    kv: KvPrecision,
    model: &str,
    ctx: Option<u32>,
    quant_filter: Option<&str>,
    target_tps: Option<f64>,
    as_json: bool,
) -> i32 {
    let mut plan = build(m, fit, kv, model, ctx, quant_filter, target_tps);
    if plan.as_ref().is_ok_and(|p| needs_disk(m, p)) {
        m.measure_disk();
        plan = build(m, fit, kv, model, ctx, quant_filter, target_tps);
    }
    match plan {
        Ok(plan) if as_json => {
            println!("{}", json(m, &plan));
            0
        }
        Ok(plan) => {
            print!("{}", text(m, &plan));
            0
        }
        Err((code, msg)) => {
            eprintln!("{msg}");
            code
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_accepts_plain_and_k_suffixed_numbers() {
        assert_eq!(parse_ctx("4096"), Some(4096));
        assert_eq!(parse_ctx("32k"), Some(32768));
        assert_eq!(parse_ctx("32K"), Some(32768));
        assert_eq!(parse_ctx(" 8K "), Some(8192));
        assert_eq!(parse_ctx("0"), None);
        assert_eq!(parse_ctx("K"), None);
        assert_eq!(parse_ctx("-1"), None);
        assert_eq!(parse_ctx("abc"), None);
        // Would overflow u32 once multiplied.
        assert_eq!(parse_ctx("999999999K"), None);
    }

    fn spec(id: &str) -> zc_model::ModelSpec {
        zc_model::ModelSpec {
            id: id.into(),
            n_layers: 1,
            n_embd: 1,
            n_vocab: 1,
            params: 1,
            attention: zc_model::spec::Attention::Gqa {
                n_kv_heads: 1,
                head_dim: 1,
            },
            moe: None,
            n_ctx_train: None,
            quants: vec![],
        }
    }

    /// An ambiguous prefix is refused. Planning for the wrong model in silence
    /// is worse than asking again.
    #[test]
    fn an_ambiguous_prefix_is_refused_not_guessed() {
        let specs = vec![spec("qwen3-8b"), spec("qwen3-4b"), spec("llama-3.1-8b")];
        assert_eq!(resolve(&specs, "qwen3-8b").unwrap().id, "qwen3-8b");
        assert_eq!(resolve(&specs, "llama").unwrap().id, "llama-3.1-8b");
        let err = resolve(&specs, "qwen3").unwrap_err();
        assert!(err.contains("matches 2"), "{err}");
        assert!(resolve(&specs, "nothing-like-this").is_err());
    }

    /// An exact id wins over a prefix that would otherwise be ambiguous.
    #[test]
    fn an_exact_id_beats_an_ambiguous_prefix() {
        let specs = vec![spec("qwen3-8b"), spec("qwen3-8b-instruct")];
        assert_eq!(resolve(&specs, "qwen3-8b").unwrap().id, "qwen3-8b");
    }

    fn machine(ram_gib: u64, vram_gib: u64) -> Machine {
        use zc_probe::{cpu, env, memory, power, storage};
        let backend = if vram_gib > 0 { zc_model::Backend::Discrete } else { zc_model::Backend::Cpu };
        let budget = ram_gib << 30;
        Machine {
            mem: memory::Memory {
                total: budget,
                available: budget,
                page_size: 4096,
                firmware_reserved: None,
                gpu_wired_limit: None,
                unified: false,
            },
            cpu: cpu::Cpu {
                brand: "test".into(),
                physical: 8,
                logical: 8,
                p_cores: 8,
                e_cores: 0,
                smt: false,
                llc_bytes: 0,
                cache_line: 64,
                features: cpu::IsaFeatures::default(),
                recommended_threads: 8,
                raw: Vec::new(),
            },
            env: env::Env { os: "linux", arch: "x86_64", virt: None, memory_ceiling: None, warning: None },
            storage: storage::Storage {
                model_dir: "/".into(),
                mount: "/".into(),
                fstype: "ext4".into(),
                medium: storage::Medium::Nvme,
                total: 0,
                free: 0,
                hazards: Vec::new(),
                bench_file: None,
                bench_is_weight: false,
                source: "test",
            },
            gpus: Vec::new(),
            power: power::Power::default(),
            ram: zc_bench::ram::RamResult {
                peak_gbs: 50.0,
                peak_threads: 8,
                by_threads: Vec::new(),
                working_set: 0,
            },
            compute: zc_bench::compute::ComputeResult {
                gflops_1t: 50.0,
                gflops_nt: 400.0,
                int8_gops_nt: 400.0,
                int8_ratio: 1.0,
                f32_kernel: "test",
                threads: 8,
            },
            disk: None,
            hw: zc_model::Hardware {
                backend,
                ram_bw_gbs: 50.0,
                ram_bw_peak_gbs: 50.0,
                disk_gbs: Some(2.0),
                gflops: 400.0,
                usable_bytes: budget,
                threads: 8,
                vram_bytes: vram_gib << 30,
                vram_bw_gbs: Some(if vram_gib > 0 { 900.0 } else { 0.0 }),
                vram_bw_measured: false,
            },
            backend,
            budget_idle: budget,
            budget_now: budget,
        }
    }

    /// Qwen3-32B at Q4_K_M is 18.4 GiB of weights. A 24 GB card holds all of it,
    /// and `zc check` said so, while `zc plan` compared it with the 13 GiB of
    /// host RAM alone and answered "over by".
    #[test]
    fn a_plan_counts_the_memory_on_the_card() {
        let plan = |m: &Machine| {
            build(m, &Fit::default(), KvPrecision::F16, "qwen3-32b", None, Some("Q4_K_M"), None)
                .unwrap_or_else(|(_, e)| panic!("{e}"))
        };
        let gpu = machine(13, 24);
        let p = plan(&gpu);
        assert!(p.rows[0].fits);
        assert!(text(&gpu, &p).contains("37.00 GiB budget"), "{}", text(&gpu, &p));
        let j = json(&gpu, &p);
        // Scripts compare `total_bytes` with this themselves.
        assert_eq!(zc_model::json::number(&j, "budget_bytes"), Some((37u64 << 30) as f64));
        assert!(zc_model::json::object_at(&j, "decode_tok_s").is_some(), "{j}");

        // Without the card it is still over, by weights + KV + buffers - 13 GiB:
        // 18.405 + 2 * 64 * 8 * 128 * 4096 * 2 bytes (1 GiB) + 0.258 - 13.
        let host = machine(13, 0);
        let p = plan(&host);
        assert!(!p.rows[0].fits);
        assert!(text(&host, &p).contains("over by 6.66 GiB"), "{}", text(&host, &p));
        assert!(json(&host, &p).contains("\"decode_tok_s\":null"));
    }

    /// `zc plan` skips the disk benchmark, so nothing it prints may depend on
    /// one it did not run. Every catalog model, on budgets from too small to
    /// ample: the same answer with and without a disk speed, or a request to
    /// measure it.
    #[test]
    fn a_plan_without_a_disk_speed_is_the_same_plan() {
        let ids: Vec<String> = catalog::load().into_iter().map(|s| s.id).collect();
        let (mut shown, mut measured) = (0, 0);
        for (ram, vram) in [(4, 0), (8, 0), (13, 0), (48, 0), (13, 8), (13, 24)] {
            let with = machine(ram, vram);
            let mut without = machine(ram, vram);
            without.hw.disk_gbs = None;
            for id in &ids {
                for ctx in [1, 512, 2048, 4096] {
                    let plan = |m: &Machine| {
                        build(m, &Fit::default(), KvPrecision::F16, id, Some(ctx), None, None)
                            .unwrap_or_else(|(_, e)| panic!("{e}"))
                    };
                    let p = plan(&without);
                    if needs_disk(&without, &p) {
                        assert!(ctx < 2048, "{id} at {ctx} on {ram}+{vram}");
                        measured += 1;
                        continue;
                    }
                    shown += p.rows.iter().filter(|r| r.fits).count();
                    let full = plan(&with);
                    assert_eq!(text(&without, &p), text(&with, &full), "{id} at {ctx}");
                    assert_eq!(json(&without, &p), json(&with, &full), "{id} at {ctx}");
                }
            }
        }
        assert!(shown > 100, "only {shown} speeds compared");
        // The narrow case is real, not a branch nothing reaches.
        assert!(measured > 0);
    }

    /// Measuring cannot supply a GPU bandwidth, so do not spend the time.
    #[test]
    fn an_unknown_gpu_speed_does_not_ask_for_the_disk() {
        let mut m = machine(13, 24);
        m.hw.disk_gbs = None;
        m.hw.vram_bw_gbs = None;
        let p = build(&m, &Fit::default(), KvPrecision::F16, "qwen3-8b", None, None, None)
            .unwrap_or_else(|(_, e)| panic!("{e}"));
        assert!(p.rows.iter().any(|r| r.fits && r.decode_tok_s.is_none()));
        assert!(!needs_disk(&m, &p));
    }

    /// Each refusal and its exit code: 1 for a name that is not there, 2 for a
    /// question with no answer.
    #[test]
    fn a_plan_that_cannot_be_made_says_which_kind() {
        let m = machine(13, 0);
        let code = |model, ctx, quant| {
            let refused = build(&m, &Fit::default(), KvPrecision::F16, model, ctx, quant, None).err();
            // The check made before benchmarking gives the same answer.
            assert_eq!(precheck(model, ctx, quant).err(), refused);
            refused.map(|e| e.0)
        };
        assert_eq!(code("qwen3-8b", Some(40_960), None), None);
        assert_eq!(code("qwen3-8b", Some(40_961), None), Some(2));
        assert_eq!(code("qwen3-8b", None, Some("Q9_X")), Some(1));
        assert_eq!(code("no-such-model", None, None), Some(1));
    }
}
