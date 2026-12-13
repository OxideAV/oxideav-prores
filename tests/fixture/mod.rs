//! First ProRes frame from one of the staged, single-track MOV files.

use std::path::Path;

pub fn first_frame(name: &str) -> Vec<u8> {
    let path = Path::new("../../docs/video/prores/fixtures")
        .join(name)
        .join("input.mov");
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));

    // The 'icpf' magic follows the big-endian frame size (RDD 36 §5.1).
    for (offset, header) in bytes.windows(8).enumerate() {
        if &header[4..] == b"icpf" {
            let size = u32::from_be_bytes(header[..4].try_into().unwrap()) as usize;
            if size >= 8 && size <= bytes.len() - offset {
                return bytes[offset..offset + size].to_vec();
            }
        }
    }
    panic!("{}: no ProRes frame", path.display());
}
