//! A user's own catalog directory, as `zc` reads it.
//!
//! In a file of its own: `ZC_DATA_DIR` belongs to the whole process, and only
//! the first test here reads the environment.

use zc_model::spec::Attention;
use zc_model::catalog;

const HYBRID: &str = r#"{"id":"my-hybrid","n_layers":12,"n_embd":1024,"n_vocab":1000,
    "params":1000000000,"n_ctx_train":0,
    "attention":{"kind":"hybrid","attn_layers":3,"n_kv_heads":4,"head_dim":64,"ssm_state_bytes":5000},
    "quants":[{"name":"Q8_0","bytes":1000000000,"family":"legacy"}]}"#;

/// A file adds a model or replaces the one with its id. One that cannot be read,
/// or is not JSON, costs only itself.
#[test]
fn files_on_disk_add_to_and_replace_the_catalog() {
    let builtin = catalog::builtin();
    let dir = std::env::temp_dir().join(format!("zc-overrides-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let put = |name: &str, text: &str| std::fs::write(dir.join(name), text).unwrap();
    put("new.json", HYBRID);
    put("replacement.json", &HYBRID.replace("my-hybrid", "qwen3-8b"));
    put("broken.json", "{");
    put("notes.txt", &HYBRID.replace("my-hybrid", "not-a-catalog-file"));
    // SAFETY: no other test in this process reads the environment.
    unsafe { std::env::set_var("ZC_DATA_DIR", &dir) };
    let loaded = catalog::load();
    std::fs::remove_dir_all(&dir).unwrap();

    assert_eq!(loaded.len(), builtin.len() + 1);
    let get = |id: &str| loaded.iter().find(|m| m.id == id).unwrap_or_else(|| panic!("no {id}"));
    assert_eq!(get("qwen3-8b").n_layers, 12);
    let new = get("my-hybrid");
    assert!(matches!(
        new.attention,
        Attention::Hybrid { attn_layers: 3, n_kv_heads: 4, head_dim: 64, ssm_state_bytes: 5000 }
    ));
    // 0 means "not stated", not "no context at all".
    assert_eq!(new.n_ctx_train, None);
    assert_eq!(get("qwen3-4b").n_ctx_train, Some(40_960));
}

/// A `moe` block with a misspelt field was read as no block at all, so the
/// model was predicted as dense, every expert read on every token.
#[test]
fn an_unreadable_moe_block_refuses_the_file() {
    let with = |moe: &str| HYBRID.replace(r#""quants""#, &format!(r#""moe":{moe},"quants""#));
    let good = r#"{"n_expert":8,"n_active":2,"expert_params":1000000,"shared_params":904000000}"#;
    assert!(catalog::parse_model(&with(good)).is_some_and(|m| m.moe.is_some()));
    assert!(catalog::parse_model(&with("null")).is_some_and(|m| m.moe.is_none()));
    assert!(catalog::parse_model(&with(&good.replace("n_active", "active"))).is_none());
}
