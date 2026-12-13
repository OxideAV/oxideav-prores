//! SHA-256 of the reference decoder output, for comparison in diagnostics.

use std::path::Path;

pub fn reference_sha(directory: &Path) -> String {
    let path = directory.join("expected.yuv.sha256");
    let manifest =
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let digest = manifest.split_whitespace().next().unwrap_or_default();
    assert!(
        digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_hexdigit()),
        "{}: invalid SHA-256",
        path.display()
    );
    digest.to_ascii_lowercase()
}
