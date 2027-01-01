//! `zc check <hf-repo-id>` must find out that the repository cannot be read
//! before it measures the machine, not after.
//!
//! Unix only: the stand-in `curl` is a shell script.
#![cfg(unix)]

use std::os::unix::fs::PermissionsExt;
use std::process::Command;
use std::time::{Duration, Instant};

/// The disk benchmark alone is four 400 ms windows, so a run that measured the
/// machine cannot finish sooner than this, however fast the hardware.
const LEAST_A_BENCHMARK_TAKES: Duration = Duration::from_millis(1600);

#[test]
fn a_repo_that_cannot_be_read_is_refused_before_the_benchmark() {
    let dir = std::env::temp_dir().join(format!("zc-hf-first-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let curl = dir.join("curl");
    std::fs::write(&curl, "#!/bin/sh\necho 'curl: (6) Could not resolve host' >&2\nexit 6\n").expect("write");
    std::fs::set_permissions(&curl, std::fs::Permissions::from_mode(0o755)).expect("chmod");

    let path = format!("{}:{}", dir.display(), std::env::var("PATH").unwrap_or_default());
    let t = Instant::now();
    let out = Command::new(env!("CARGO_BIN_EXE_zc"))
        .args(["check", "nobody/no-such-model"])
        .env("PATH", path)
        .env("HOME", &dir)
        .output()
        .expect("run zc");
    let took = t.elapsed();
    let _ = std::fs::remove_dir_all(&dir);

    assert_eq!(out.status.code(), Some(1));
    assert!(out.stdout.is_empty(), "nothing to report about a repo nobody could read");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("fetching https://huggingface.co/"), "{err}");
    assert!(err.contains("Could not resolve host"), "{err}");
    assert!(took < LEAST_A_BENCHMARK_TAKES, "took {took:?}, so it benchmarked first");
}
