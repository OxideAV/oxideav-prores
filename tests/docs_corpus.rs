//! Run with `cargo test --test docs_corpus -- --ignored` after staging
//! the separate `docs/video/prores/fixtures` corpus. Missing inputs fail the run.
//!
//! Integration tests against the docs/video/prores/ fixture corpus.
//!
//! Each fixture under `../../docs/video/prores/fixtures/<name>/` ships an
//! `input.mov` (or `input.mxf`) carrying one or more ProRes elementary
//! frames, plus an `expected.yuv.sha256` (and sometimes the actual
//! `expected.yuv` bytes) that pin the FFmpeg/prores_ks reference
//! reconstruction. A `notes.md` describes the bitstream feature focus and
//! a `trace.txt` captures PRORES_TRACE events from an instrumented
//! ffmpeg decode pass.
//!
//! This driver:
//! 1. Reads `input.mov` (or `input.mxf`) bytes via `std::fs::read`.
//! 2. Locates every ProRes elementary frame in the container payload by
//!    searching for the `icpf` magic and consuming the preceding
//!    big-endian `frame_size` field (RDD 36 §5.1). This is sufficient
//!    for both QuickTime/MOV `mdat` atoms and MXF KAG-aligned
//!    GenericContainer essence — neither container interleaves data
//!    inside a ProRes frame, so a linear scan finds them all.
//! 3. Decodes each frame through [`oxideav_prores::decoder::decode_packet_with_depth`],
//!    requesting the bit-depth + chroma-format combination the fixture's
//!    notes pin (yuv422p10le for the 422 profiles; yuv444p12le for 4444
//!    / 4444 XQ; alpha lands as a 4th plane).
//! 4. Compares every frame to staged YUV or a fresh black-box decode
//!    from the ffmpeg executable on PATH for the large clips that keep
//!    only checksums. The latter checks measure agreement with the
//!    installed decoder. Different FFmpeg builds can round differently.
//!    The PSNR thresholds allow for float vs fixed-point IDCT rounding.
//!
//! The generated ProRes RAW rejection test runs without either dependency.

use std::fs;
use std::path::PathBuf;

use oxideav_prores::decoder::{BitDepth, decode_packet_with_depth};
use oxideav_prores::frame::ChromaFormat;

/// Locate `docs/video/prores/fixtures/<name>/`. Tests run with CWD set
/// to the crate root; we walk two levels up to reach the workspace
/// root and then into `docs/`.
fn fixture_dir(name: &str) -> PathBuf {
    PathBuf::from("../../docs/video/prores/fixtures").join(name)
}

/// Linear scan over a container payload (MOV mdat or MXF essence
/// element) emitting one elementary ProRes frame per `icpf` magic
/// found. The frame payload is the slice
/// `[size_offset .. size_offset + frame_size]`, where `frame_size` is
/// the big-endian u32 that precedes the magic per RDD 36 §5.1.
fn extract_prores_frames(container: &[u8]) -> Vec<Vec<u8>> {
    let needle = b"icpf";
    let mut out = Vec::new();
    if container.len() < 4 {
        return out;
    }
    let mut i = 4usize;
    while i + 4 <= container.len() {
        if &container[i..i + 4] == needle {
            let size_off = i - 4;
            let frame_size =
                u32::from_be_bytes(container[size_off..size_off + 4].try_into().unwrap()) as usize;
            let end = size_off + frame_size;
            if end <= container.len() && frame_size >= 8 {
                out.push(container[size_off..end].to_vec());
                i = end;
                continue;
            }
        }
        i += 1;
    }
    out
}

/// Per-frame, per-plane comparison summary. All counters are in
/// SAMPLES (not bytes) so 8-bit and HBD outputs share the same
/// reporting axis.
#[derive(Default)]
struct FrameDiff {
    y_total: usize,
    y_exact: usize,
    y_max: i32,
    /// Sum of squared differences across luma — used for PSNR.
    y_sse: f64,
    uv_total: usize,
    uv_exact: usize,
    uv_max: i32,
    uv_sse: f64,
    a_total: usize,
    a_exact: usize,
    a_max: i32,
}

impl FrameDiff {
    fn pct(&self) -> f64 {
        let exact = self.y_exact + self.uv_exact + self.a_exact;
        let total = self.y_total + self.uv_total + self.a_total;
        if total == 0 {
            0.0
        } else {
            exact as f64 / total as f64 * 100.0
        }
    }

    fn merge(&mut self, other: &FrameDiff) {
        self.y_total += other.y_total;
        self.y_exact += other.y_exact;
        self.y_max = self.y_max.max(other.y_max);
        self.y_sse += other.y_sse;
        self.uv_total += other.uv_total;
        self.uv_exact += other.uv_exact;
        self.uv_max = self.uv_max.max(other.uv_max);
        self.uv_sse += other.uv_sse;
        self.a_total += other.a_total;
        self.a_exact += other.a_exact;
        self.a_max = self.a_max.max(other.a_max);
    }
}

/// Compare a decoded plane (in our own decoder's emit format — u8 byte
/// stream that holds either single-byte 8-bit samples or LE-packed
/// 10/12-bit samples) against the same-format reference plane. Returns
/// (n_samples, n_exact, max_abs_diff, sum_sq_diff).
fn diff_plane(our: &[u8], refp: &[u8], bit_depth: BitDepth) -> (usize, usize, i32, f64) {
    assert_eq!(our.len(), refp.len(), "plane size mismatch");
    let mut ex = 0usize;
    let mut max = 0i32;
    let mut sse = 0.0f64;
    match bit_depth {
        BitDepth::Eight => {
            let n = our.len();
            for i in 0..n {
                let d = (our[i] as i32 - refp[i] as i32).abs();
                if d == 0 {
                    ex += 1;
                }
                if d > max {
                    max = d;
                }
                sse += (d as f64) * (d as f64);
            }
            (n, ex, max, sse)
        }
        BitDepth::Ten | BitDepth::Twelve | BitDepth::Sixteen => {
            let n_samples = our.len() / 2;
            for i in 0..n_samples {
                let lo_o = our[i * 2];
                let hi_o = our[i * 2 + 1];
                let v_o = u16::from_le_bytes([lo_o, hi_o]) as i32;
                let lo_r = refp[i * 2];
                let hi_r = refp[i * 2 + 1];
                let v_r = u16::from_le_bytes([lo_r, hi_r]) as i32;
                let d = (v_o - v_r).abs();
                if d == 0 {
                    ex += 1;
                }
                if d > max {
                    max = d;
                }
                sse += (d as f64) * (d as f64);
            }
            (n_samples, ex, max, sse)
        }
        _ => unreachable!("variant not exercised by this test"),
    }
}

#[derive(Clone, Copy, Debug)]
enum Reference {
    Staged,
    Ffmpeg,
}

fn ffmpeg_reference(path: &std::path::Path, format: &str) -> Vec<u8> {
    let output = std::process::Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-xerror",
            "-threads",
            "1",
            "-i",
        ])
        .arg(path)
        .args([
            "-pix_fmt", format, "-threads", "1", "-f", "rawvideo", "pipe:1",
        ])
        .output()
        .expect("install ffmpeg on PATH for large ProRes corpus tests");
    assert!(
        output.status.success(),
        "ffmpeg failed to decode {}: {}",
        path.display(),
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}

#[derive(Clone, Copy, Debug)]
enum Container {
    /// QuickTime / MOV. Container is searched linearly for `icpf`.
    Mov,
    /// MXF OP1a. Same linear `icpf` scan applies — the inner ProRes
    /// elementary stream is byte-identical to the MOV variant.
    Mxf,
}

impl Container {
    fn input_filename(self) -> &'static str {
        match self {
            Container::Mov => "input.mov",
            Container::Mxf => "input.mxf",
        }
    }
}

struct CorpusCase {
    name: &'static str,
    container: Container,
    width: usize,
    height: usize,
    bit_depth: BitDepth,
    chroma: ChromaFormat,
    /// Number of expected output planes (3 for plain YUV, 4 when alpha
    /// is present per RDD 36 §5.3.3).
    planes: usize,
    reference: Reference,
}

fn evaluate(case: &CorpusCase) {
    let dir = fixture_dir(case.name);
    let in_path = dir.join(case.container.input_filename());
    let container_bytes =
        fs::read(&in_path).unwrap_or_else(|e| panic!("{}: {e}", in_path.display()));
    let frames = extract_prores_frames(&container_bytes);
    assert!(!frames.is_empty(), "{}: no icpf frames", case.name);
    let yuv = match case.reference {
        Reference::Staged => {
            let path = dir.join("expected.yuv");
            fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        }
        Reference::Ffmpeg => {
            let format = match (case.bit_depth, case.chroma, case.planes) {
                (BitDepth::Ten, ChromaFormat::Y422, 3) => "yuv422p10le",
                (BitDepth::Twelve, ChromaFormat::Y444, 3) => "yuv444p12le",
                (BitDepth::Twelve, ChromaFormat::Y444, 4) => "yuva444p12le",
                _ => panic!("{}: unsupported fixture format", case.name),
            };
            ffmpeg_reference(&in_path, format)
        }
    };

    // Compute per-frame size in BYTES of the reference (post-cropping
    // to the visible picture dims, since ffmpeg's `-f rawvideo` emits
    // the cropped output).
    let bps = match case.bit_depth {
        BitDepth::Eight => 1,
        BitDepth::Ten | BitDepth::Twelve | BitDepth::Sixteen => 2,
        _ => unreachable!("variant not exercised by this test"),
    };
    let cw = match case.chroma {
        ChromaFormat::Y422 => case.width.div_ceil(2),
        ChromaFormat::Y444 => case.width,
    };
    let frame_bytes = (case.width * case.height + 2 * cw * case.height) * bps
        + if case.planes == 4 {
            case.width * case.height * bps
        } else {
            0
        };

    assert_eq!(
        yuv.len(),
        frames.len() * frame_bytes,
        "{}: reference byte count",
        case.name
    );
    let mut agg = FrameDiff::default();
    for (i, frame_bytes_pkt) in frames.iter().enumerate() {
        let requested = Some((case.bit_depth, case.chroma));
        let decoded = decode_packet_with_depth(frame_bytes_pkt, Some(i as i64), requested)
            .unwrap_or_else(|e| panic!("{}: frame {i}: {e}", case.name));

        let ref_off = i * frame_bytes;
        let ref_slice = &yuv[ref_off..ref_off + frame_bytes];
        // Slice the reference into planes in Y/Cb/Cr/[A] order.
        let y_ref_bytes = case.width * case.height * bps;
        let c_ref_bytes = cw * case.height * bps;
        let mut off = 0usize;
        let ref_y = &ref_slice[off..off + y_ref_bytes];
        off += y_ref_bytes;
        let ref_u = &ref_slice[off..off + c_ref_bytes];
        off += c_ref_bytes;
        let ref_v = &ref_slice[off..off + c_ref_bytes];
        off += c_ref_bytes;
        let ref_a = if case.planes == 4 {
            let a_bytes = case.width * case.height * bps;
            Some(&ref_slice[off..off + a_bytes])
        } else {
            None
        };

        // Compare planes one-by-one. The decoder's emit format is
        // already in the same byte layout as the reference for the
        // 8-/10-/12-bit cases (LE-packed for HBD), so the comparison
        // is straight `diff_plane`.
        assert_eq!(decoded.planes.len(), case.planes, "frame {i}: plane count");
        let mut diff = FrameDiff::default();
        let our_y = decoded.planes[0].data.as_slice();
        let our_u = decoded.planes[1].data.as_slice();
        let our_v = decoded.planes[2].data.as_slice();
        let (yt, ye, ym, yse) = diff_plane(our_y, ref_y, case.bit_depth);
        diff.y_total += yt;
        diff.y_exact += ye;
        diff.y_max = diff.y_max.max(ym);
        diff.y_sse += yse;
        let (ut, ue, um, use_) = diff_plane(our_u, ref_u, case.bit_depth);
        diff.uv_total += ut;
        diff.uv_exact += ue;
        diff.uv_max = diff.uv_max.max(um);
        diff.uv_sse += use_;
        let (vt, ve, vm, vse) = diff_plane(our_v, ref_v, case.bit_depth);
        diff.uv_total += vt;
        diff.uv_exact += ve;
        diff.uv_max = diff.uv_max.max(vm);
        diff.uv_sse += vse;
        if let Some(ra) = ref_a {
            let our_a = decoded.planes[3].data.as_slice();
            let (at, ae, am, _) = diff_plane(our_a, ra, case.bit_depth);
            diff.a_total += at;
            diff.a_exact += ae;
            diff.a_max = diff.a_max.max(am);
            assert_eq!(at, ae, "{}: frame {i}: alpha must be lossless", case.name);
        }
        agg.merge(&diff);
    }
    let pct = agg.pct();
    eprintln!(
        "[{:?}] {}: aggregate {}/{} exact ({pct:.2}%), \
         Y max diff {} (PSNR {:.2} dB), \
         UV max diff {} (PSNR {:.2} dB), \
         A max diff {}",
        case.reference,
        case.name,
        agg.y_exact + agg.uv_exact + agg.a_exact,
        agg.y_total + agg.uv_total + agg.a_total,
        agg.y_max,
        psnr(agg.y_sse, agg.y_total, case.bit_depth),
        agg.uv_max,
        psnr(agg.uv_sse, agg.uv_total, case.bit_depth),
        agg.a_max,
    );

    // The 10-bit 4:2:2 small clips score ~82 dB. Use the same
    // conservative floor for the larger, independently decoded fixtures.
    let min_y_psnr_db = 60.0;
    let min_uv_psnr_db = 60.0;
    let y_psnr = psnr(agg.y_sse, agg.y_total, case.bit_depth);
    let uv_psnr = psnr(agg.uv_sse, agg.uv_total, case.bit_depth);
    assert!(
        y_psnr >= min_y_psnr_db,
        "{}: luma PSNR {:.2} dB below floor {:.2} dB",
        case.name,
        y_psnr,
        min_y_psnr_db
    );
    assert!(
        uv_psnr >= min_uv_psnr_db,
        "{}: chroma PSNR {:.2} dB below floor {:.2} dB",
        case.name,
        uv_psnr,
        min_uv_psnr_db
    );
}

/// PSNR in dB over a non-empty plane.
fn psnr(sse: f64, n: usize, bit_depth: BitDepth) -> f64 {
    assert_ne!(n, 0, "empty comparison");
    let peak = bit_depth.max_value() as f64;
    10.0 * (peak * peak / (sse / n as f64)).log10()
}

/// Smallest practical SQ fixture: 320x240 apcn at yuv422p10le.
/// expected.yuv is kept (~300 KB / frame) so a byte-level comparison
/// runs cheaply.
#[test]
#[ignore = "requires the separate docs/video/prores/fixtures checkout"]
fn corpus_tiny_320x240_sq() {
    evaluate(&CorpusCase {
        name: "tiny-320x240-sq",
        container: Container::Mov,
        width: 320,
        height: 240,
        bit_depth: BitDepth::Ten,
        chroma: ChromaFormat::Y422,
        planes: 3,
        // Measured 82.65 / 81.62 dB; floor at 60 dB leaves headroom
        // for any future float→fixed-point IDCT switch but locks in
        // the current near-bit-exact decode.
        reference: Reference::Staged,
    });
}

/// Same SQ bitstream as tiny-320x240-sq but wrapped in MXF OP1a.
/// Verifies the demuxer (here: linear `icpf` scan) is the only moving
/// piece — the ProRes payload should decode to byte-identical output.
#[test]
#[ignore = "requires the separate docs/video/prores/fixtures checkout"]
fn corpus_mxf_container() {
    evaluate(&CorpusCase {
        name: "mxf-container",
        container: Container::Mxf,
        width: 320,
        height: 240,
        bit_depth: BitDepth::Ten,
        chroma: ChromaFormat::Y422,
        planes: 3,
        // Same payload as tiny-320x240-sq — decode quality must match.
        reference: Reference::Staged,
    });
}

/// 422 Proxy (apco): lowest data-rate ProRes profile at 1280x720 10-bit.
#[test]
#[ignore = "requires the separate docs/video/prores/fixtures checkout"]
fn corpus_proxy_1280x720() {
    evaluate(&CorpusCase {
        name: "proxy-1280x720",
        container: Container::Mov,
        width: 1280,
        height: 720,
        bit_depth: BitDepth::Ten,
        chroma: ChromaFormat::Y422,
        planes: 3,
        reference: Reference::Ffmpeg,
    });
}

/// 422 LT (apcs): standard 'light' tier at 1280x720 10-bit.
#[test]
#[ignore = "requires the separate docs/video/prores/fixtures checkout"]
fn corpus_lt_1280x720() {
    evaluate(&CorpusCase {
        name: "lt-1280x720",
        container: Container::Mov,
        width: 1280,
        height: 720,
        bit_depth: BitDepth::Ten,
        chroma: ChromaFormat::Y422,
        planes: 3,
        reference: Reference::Ffmpeg,
    });
}

/// 422 SQ Standard (apcn) 1920x1080 10-bit — the canonical broadcast
/// progressive layout (1020 slices per frame at slice_mb_width=8).
#[test]
#[ignore = "requires the separate docs/video/prores/fixtures checkout"]
fn corpus_sq_1920x1080() {
    evaluate(&CorpusCase {
        name: "sq-1920x1080",
        container: Container::Mov,
        width: 1920,
        height: 1080,
        bit_depth: BitDepth::Ten,
        chroma: ChromaFormat::Y422,
        planes: 3,
        reference: Reference::Ffmpeg,
    });
}

/// 422 HQ (apch) 1920x1080 10-bit. Same layout as SQ but higher
/// bitrate budget — exercises entropy decoding throughput.
#[test]
#[ignore = "requires the separate docs/video/prores/fixtures checkout"]
fn corpus_hq_1920x1080() {
    evaluate(&CorpusCase {
        name: "hq-1920x1080",
        container: Container::Mov,
        width: 1920,
        height: 1080,
        bit_depth: BitDepth::Ten,
        chroma: ChromaFormat::Y422,
        planes: 3,
        reference: Reference::Ffmpeg,
    });
}

/// 4444 (ap4h) 1920x1080 12-bit, no alpha. Confirms the 4:4:4
/// chroma-block-per-MB doubling (log2_chroma_blocks_per_mb=2,
/// mb_x_shift=5).
#[test]
#[ignore = "requires the separate docs/video/prores/fixtures checkout"]
fn corpus_4444_1920x1080() {
    evaluate(&CorpusCase {
        name: "4444-1920x1080",
        container: Container::Mov,
        width: 1920,
        height: 1080,
        bit_depth: BitDepth::Twelve,
        chroma: ChromaFormat::Y444,
        planes: 3,
        // 4:4:4 12-bit decode path (chroma blocks doubled — RDD 36
        // §7.4.2 macroblock layout); guard against silent regressions.
        reference: Reference::Ffmpeg,
    });
}

/// 4444 (ap4h) 1920x1080 12-bit WITH active alpha plane
/// (alpha_info=2, 16-bit packed alpha). Trips the per-slice
/// `a_data_size` + `unpack_alpha` decode path (RDD 36 §7.1.2 +
/// §7.5.2). Reference output is `yuva444p12le` → 4 planes.
#[test]
#[ignore = "requires the separate docs/video/prores/fixtures checkout"]
fn corpus_4444_with_alpha() {
    evaluate(&CorpusCase {
        name: "4444-with-alpha",
        container: Container::Mov,
        width: 1920,
        height: 1080,
        bit_depth: BitDepth::Twelve,
        chroma: ChromaFormat::Y444,
        planes: 4,
        reference: Reference::Ffmpeg,
    });
}

/// 4444 XQ (ap4x) 1920x1080 12-bit. Highest-bitrate cinema tier — same
/// 4444 geometry but with a permissive quant range so qscale_idx tends
/// to bottom out at 1.
#[test]
#[ignore = "requires the separate docs/video/prores/fixtures checkout"]
fn corpus_4444xq_1920x1080() {
    evaluate(&CorpusCase {
        name: "4444xq-1920x1080",
        container: Container::Mov,
        width: 1920,
        height: 1080,
        bit_depth: BitDepth::Twelve,
        chroma: ChromaFormat::Y444,
        planes: 3,
        reference: Reference::Ffmpeg,
    });
}

/// Interlaced TFF apcn 1920x1080 10-bit. interlace_mode=1 — each coded
/// frame contains TWO picture headers (first_field then second_field).
#[test]
#[ignore = "requires the separate docs/video/prores/fixtures checkout"]
fn corpus_interlaced_tff() {
    evaluate(&CorpusCase {
        name: "interlaced-tff",
        container: Container::Mov,
        width: 1920,
        height: 1080,
        bit_depth: BitDepth::Ten,
        chroma: ChromaFormat::Y422,
        planes: 3,
        // Two field pictures per coded frame (RDD 36 §5.1, §7.5.3) —
        // both must decode without error.
        reference: Reference::Ffmpeg,
    });
}

/// PAL-style 1080i50 broadcast — same bitstream layout as
/// interlaced-tff but kept as a separate fixture for exact
/// broadcast-workflow byte sizes.
#[test]
#[ignore = "requires the separate docs/video/prores/fixtures checkout"]
fn corpus_pal_1080i50() {
    evaluate(&CorpusCase {
        name: "pal-1080i50",
        container: Container::Mov,
        width: 1920,
        height: 1080,
        bit_depth: BitDepth::Ten,
        chroma: ChromaFormat::Y422,
        planes: 3,
        reference: Reference::Ffmpeg,
    });
}

// --- Out-of-scope: explicit negative documentation ---

/// ProRes RAW is a separate Apple format (Bayer sensor data wrapped in
/// the ProRes wavelet/entropy front-end) that the in-tree decoder does
/// NOT cover — see `notes.md` in the fixture dir for the full
/// rationale (different sample structure, separate Apple white paper,
/// not SMPTE-registered, no fully-working open encoder). The fixture
/// dir intentionally ships only `notes.md`.
///
/// `notes.md` § "What a downstream decoder should do" pins the
/// contract: *detect ProRes RAW by MOV codec_tag `aprn` / `aprh` (and
/// the in-stream marker `aprh`) and surface a clear `Unsupported`
/// error rather than attempting to dispatch to the standard ProRes
/// decoder, whose bitstream layout is incompatible.* This test asserts
/// every clause of that contract directly, so it is a live test rather
/// than an `#[ignore]` stub.
#[test]
fn corpus_proresraw_not_supported() {
    use oxideav_prores::{
        PRORES_RAW_FOURCCS, codec_id_for_fourcc, is_prores_raw_fourcc, profile_for_fourcc,
    };

    // Clause 1: detect ProRes RAW by codec_tag aprn / aprh.
    for fc in PRORES_RAW_FOURCCS {
        assert!(is_prores_raw_fourcc(fc), "{fc:?} should be ProRes RAW");
        // Clause 1b: must NOT dispatch to the standard ProRes decoder —
        // these FourCCs resolve to neither a CodecId nor a Profile.
        assert_eq!(codec_id_for_fourcc(fc), None, "{fc:?} must not resolve");
        assert_eq!(profile_for_fourcc(fc), None, "{fc:?} must not map");
    }

    // Clause 2: an in-stream sample carrying the `aprh` marker (at the
    // `icpf` offset) yields a clear Unsupported error naming ProRes RAW.
    let mut sample = Vec::new();
    sample.extend_from_slice(&16u32.to_be_bytes()); // frame_size
    sample.extend_from_slice(b"aprh"); // ProRes RAW in-stream marker
    sample.extend_from_slice(&[0u8; 8]); // padding to frame_size
    let err = decode_packet_with_depth(&sample, None, Some((BitDepth::Eight, ChromaFormat::Y422)))
        .expect_err("ProRes RAW sample must be refused, not decoded");
    assert!(
        err.to_string().contains("ProRes RAW"),
        "error must name ProRes RAW, got: {err}"
    );
}

// ---------------------------------------------------------------------------
// Per-field PSNR — interlaced TFF (RDD 36 §5.1, §6.2, §7.5.3)
// ---------------------------------------------------------------------------
//
// The other corpus_* tests score the full luma plane in aggregate; this
// test reverses RDD 36 §7.5.3's two-field deinterleave on the OUTPUT
// side (split decoded luma rows {0, 2, 4, …} and {1, 3, 5, …} into a
// "top" and "bottom" group) and scores PSNR for EACH field
// independently. The two failure modes this catches that whole-frame
// PSNR cannot are:
//
// 1. Picture-order swap (interlace_mode=1 but the decoder treats the
//    first picture as the bottom field). Whole-frame PSNR drops only
//    by ~the field-to-field difference; per-field PSNR collapses to
//    near-zero for both fields because they each compare against the
//    wrong reference rows.
// 2. Second-picture skip (decoder reads only the first picture header
//    and leaves the other field zero-filled). Whole-frame PSNR drops
//    by ~3 dB; the un-decoded field's per-field PSNR collapses
//    completely while the other field stays near reference.
//
// The fixture ships its OWN `expected.yuv` so this test runs without
// ffmpeg on the CI host — distinct from `tests/ffmpeg_interop.rs` which
// regenerates a synthetic fixture on every run and skips when ffmpeg
// is missing.

/// PSNR of a single luma field (every other row at `field_offset` in
/// `{0, 1}`) computed against the matching rows of the reference YUV.
/// All inputs are 10-bit `yuv422p10le` planes — two LE bytes per sample.
fn field_psnr_10bit_y(
    decoded_y: &[u8],
    ref_y: &[u8],
    width: usize,
    height: usize,
    field_offset: usize,
) -> f64 {
    let stride = width * 2; // bytes per row, 10-bit LE-packed
    assert_eq!(decoded_y.len(), stride * height);
    assert_eq!(ref_y.len(), stride * height);
    let mut sse = 0.0f64;
    let mut n = 0usize;
    let mut row = field_offset;
    while row < height {
        let row_off = row * stride;
        for x in 0..width {
            let i = row_off + x * 2;
            let v_dec = u16::from_le_bytes([decoded_y[i], decoded_y[i + 1]]) as i32;
            let v_ref = u16::from_le_bytes([ref_y[i], ref_y[i + 1]]) as i32;
            let d = (v_dec - v_ref) as f64;
            sse += d * d;
            n += 1;
        }
        row += 2;
    }
    if n == 0 || sse == 0.0 {
        return 120.0;
    }
    let mse = sse / n as f64;
    10.0 * (1023f64 * 1023f64 / mse).log10()
}

/// Interlaced TFF 128x128 apcn (10-bit). Both top and bottom fields
/// must reconstruct to at least 40 dB PSNR against the ffmpeg
/// `prores_ks` reference YUV bundled in-tree alongside the .mov.
#[test]
#[ignore = "requires the separate docs/video/prores/fixtures checkout"]
fn corpus_interlaced_tff_128x128_apcn_per_field_psnr() {
    let dir = fixture_dir("interlaced-tff-128x128-apcn");
    let mov_path = dir.join("input.mov");
    let yuv_path = dir.join("expected.yuv");
    let container = fs::read(&mov_path).unwrap_or_else(|e| panic!("{}: {e}", mov_path.display()));
    let ref_yuv = fs::read(&yuv_path).unwrap_or_else(|e| panic!("{}: {e}", yuv_path.display()));

    let frames = extract_prores_frames(&container);
    assert!(
        !frames.is_empty(),
        "no `icpf` frames in {} ({} bytes)",
        mov_path.display(),
        container.len()
    );

    let width = 128usize;
    let height = 128usize;
    // yuv422p10le frame size: Y (width*height*2) + 2 * Cb/Cr (width/2*height*2).
    let y_bytes = width * height * 2;
    let c_bytes = (width / 2) * height * 2;
    let frame_bytes = y_bytes + 2 * c_bytes;
    assert_eq!(
        ref_yuv.len(),
        frames.len() * frame_bytes,
        "reference byte count"
    );

    let min_field_psnr_db = 40.0f64;
    for (i, frame_pkt) in frames.iter().enumerate() {
        let decoded = decode_packet_with_depth(
            frame_pkt,
            Some(i as i64),
            Some((BitDepth::Ten, ChromaFormat::Y422)),
        )
        .unwrap_or_else(|e| panic!("frame {i}: decode_packet_with_depth: {e:?}"));
        assert_eq!(decoded.planes.len(), 3, "frame {i}: must produce 3 planes");
        let our_y = &decoded.planes[0].data;
        assert_eq!(our_y.len(), y_bytes, "frame {i}: luma plane byte length");
        let ref_off = i * frame_bytes;
        let ref_y = &ref_yuv[ref_off..ref_off + y_bytes];

        let psnr_top = field_psnr_10bit_y(our_y, ref_y, width, height, 0);
        let psnr_bot = field_psnr_10bit_y(our_y, ref_y, width, height, 1);
        eprintln!(
            "interlaced-tff-128x128-apcn frame {i}: top-field PSNR {:.2} dB, \
             bottom-field PSNR {:.2} dB",
            psnr_top, psnr_bot
        );
        assert!(
            psnr_top >= min_field_psnr_db,
            "frame {i} top-field PSNR {:.2} dB under {} dB acceptance",
            psnr_top,
            min_field_psnr_db
        );
        assert!(
            psnr_bot >= min_field_psnr_db,
            "frame {i} bottom-field PSNR {:.2} dB under {} dB acceptance",
            psnr_bot,
            min_field_psnr_db
        );
    }
}

// ---------------------------------------------------------------------------
// 4:4:4 chroma block order against an independent decode of the 1080p
// 4444 fixtures (RDD 36 §7.5 Figure 8: Cb / Cr blocks within a
// macroblock are indexed top-left, bottom-left, top-right, bottom-right,
// unlike the luma order of Figure 6). The 1080p fixtures ship SHA-only
// references, so the reference planes are regenerated with `ffmpeg`
// (black box) at run time. A swapped block pair collapses chroma PSNR
// to ~18 dB on this material; IDCT rounding differences alone leave it
// above 60 dB.
// ---------------------------------------------------------------------------

/// PSNR between two LE-packed 12-bit planes.
fn plane_psnr_12bit(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len(), "plane length");
    let mut sse = 0.0f64;
    let n = a.len() / 2;
    for i in 0..n {
        let av = u16::from_le_bytes([a[i * 2], a[i * 2 + 1]]) as f64;
        let bv = u16::from_le_bytes([b[i * 2], b[i * 2 + 1]]) as f64;
        sse += (av - bv) * (av - bv);
    }
    psnr(sse, n, BitDepth::Twelve)
}

fn corpus_4444_planes_vs_ffmpeg(name: &str, with_alpha: bool) {
    let dir = fixture_dir(name);
    let mov_path = dir.join("input.mov");
    let container = fs::read(&mov_path).unwrap_or_else(|e| panic!("{}: {e}", mov_path.display()));
    let pix_fmt = if with_alpha {
        "yuva444p12le"
    } else {
        "yuv444p12le"
    };
    let reference = ffmpeg_reference(&mov_path, pix_fmt);

    let frames = extract_prores_frames(&container);
    assert_eq!(frames.len(), 1, "{name}: expected one frame");
    let decoded = decode_packet_with_depth(
        &frames[0],
        Some(0),
        Some((BitDepth::Twelve, ChromaFormat::Y444)),
    )
    .unwrap_or_else(|e| panic!("{name}: frame 0 decode failed: {e:?}"));
    let plane_bytes = 1920 * 1080 * 2;
    let planes = if with_alpha { 4 } else { 3 };
    assert_eq!(decoded.planes.len(), planes, "{name}: plane count");
    assert!(
        reference.len() == plane_bytes * planes,
        "{name}: ffmpeg wrote {} bytes, expected {}",
        reference.len(),
        plane_bytes * planes
    );
    for (p, label) in ["Y", "Cb", "Cr", "A"].iter().enumerate().take(planes) {
        let ours = &decoded.planes[p].data;
        assert_eq!(ours.len(), plane_bytes, "{name}: {label} plane byte length");
        let db = plane_psnr_12bit(ours, &reference[p * plane_bytes..(p + 1) * plane_bytes]);
        eprintln!("{name} frame 0: {label} PSNR vs ffmpeg decode = {db:.2} dB");
        assert!(
            db >= 50.0,
            "{name}: {label} plane {db:.2} dB from the independent decode \
             (4:4:4 chroma block order within the macroblock?)"
        );
    }
}

#[test]
#[ignore = "requires the separate docs/video/prores/fixtures checkout"]
fn corpus_4444_1920x1080_planes_vs_ffmpeg() {
    corpus_4444_planes_vs_ffmpeg("4444-1920x1080", false);
}

#[test]
#[ignore = "requires the separate docs/video/prores/fixtures checkout"]
fn corpus_4444xq_1920x1080_planes_vs_ffmpeg() {
    corpus_4444_planes_vs_ffmpeg("4444xq-1920x1080", false);
}

#[test]
#[ignore = "requires the separate docs/video/prores/fixtures checkout"]
fn corpus_4444_with_alpha_planes_vs_ffmpeg() {
    corpus_4444_planes_vs_ffmpeg("4444-with-alpha", true);
}
