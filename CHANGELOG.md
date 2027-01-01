# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.7](https://github.com/OxideAV/oxideav-prores/compare/v0.1.6...v0.1.7) - 2027-01-01

### Other

- exercise the full ProRes quantization ramp without overflow

## [0.1.6](https://github.com/OxideAV/oxideav-prores/compare/v0.1.5...v0.1.6) - 2026-12-27

### Other

- Require oxideav-core 0.3

## [0.1.5](https://github.com/OxideAV/oxideav-prores/compare/v0.1.4...v0.1.5) - 2026-12-26

### Other

- pass the band runner by value (clippy needless_borrows_for_generic_args)

## [0.1.4](https://github.com/OxideAV/oxideav-prores/compare/v0.1.3...v0.1.4) - 2026-12-13

### Other

- Run staged SHA, alpha and quantization checks explicitly and require all fixtures
- Compare every ProRes fixture to staged pixels or a fresh reference decode
- Repair rustdoc links and mark literal notation as code
- README / CHANGELOG: refer to the validator as the black-box tool
- state the open question on the video-range clamp above 8 bits
- profile target frame sizes and a mode that holds frames to them
- 2-2.8x faster on one thread, optional slice threads, same output
- write unknown colour as code 2 so platform decode paths accept default streams
- live black-box interoperability matrix in both directions

### Added

- `tests/blackbox_matrix.rs`: a live interoperability matrix against the
  black-box tools, generated at run time and skipped when the tool is
  absent. Foreign streams from every ProRes encoder the tool exposes
  are decoded by this crate and compared with the software and platform
  black-box decoders; this crate's encoder sweeps its own options and
  the black-box decoders must accept every stream without a diagnostic
  and reproduce this crate's reconstruction. The tolerance is the one
  RDD 36 Annex A criterion (1) implies (±1 code at 10 bits, ±3 at 12
  bits; alpha exact).
- `FrameMeta::unspecified()`: no descriptive metadata, with the colour
  fields written as code 2.
- `decoder::dequantized_coefficient_range` (hidden): the range of a
  frame's dequantised coefficients, to tell whether it stays inside the
  Annex A qualification domain.
- Multi-threaded decoding: `decoder::decode_packet_with_threads`,
  `ProResDecoder::set_threads`, and `Decoder::set_execution_context`
  on the registry path decode the macroblock rows of each picture on up
  to the granted number of threads. The default stays the calling
  thread; the frame is identical for every thread count
  (`tests/decoder_threads.rs`).
- `Encoder::set_execution_context`: the granted thread budget is used
  when `EncoderConfig::threads` is left at 0.
- `Profile::target_frame_bytes(width, height)`: the profile's target
  frame size from the "Target Data Rates" table of the ProRes white
  paper (bits per frame for each profile and frame size; other sizes
  take the bits per pixel of the nearest listed one).
- `EncoderConfig::with_target_data_rate()`: holds every frame to that
  target. A frame above it is re-coded at a coarser quantisation index
  until it fits within +5 %, the index being estimated from the
  measured size curve (two or three trials); frames under the target
  are untouched and lossless alpha is not counted. On 1920×1080 fractal
  + grain content the default constant-quantiser output runs at
  2.3–2.8× the white-paper targets (HQ 600 Mb/s against 220); with the
  cap it lands at 46.5 / 103.4 / 144.1 / 216.0 / 330.7 / 509.8 Mb/s
  against 45 / 102 / 147 / 220 / 330 / 495.
- `BitReader::peek32` / `skip` / `at` / `remaining_bits`,
  `entropy::decode_component_blocks`, `dct::idct8x8_rows`,
  `alpha::decode_scanned_alpha_into` (all in hidden modules).

### Changed

- Decoder speed, output unchanged bit for bit: 2.0–2.8× on one thread
  (422 HQ 1920×1080 71.5 → 35.7 ms per frame, Proxy 16.8 → 5.9 ms,
  HQ 3840×2160 311 → 144 ms, 4444 + alpha 203 → 99 ms; medians on a
  shared machine) and near-linear with granted threads (HQ 1920×1080
  3.9 ms on 8). Coefficients are decoded from a 64-bit bit register
  with table-driven codebooks straight into dequantised blocks, the
  inverse transform visits only coefficient rows that hold a nonzero
  value, alpha conversion divides by constants, and slices write into
  the output planes directly instead of a padded copy that was then
  cropped.
- README: the validation section states what the live matrix measured
  (replacing the unmeasured "58–68 dB" summary), and the output-range
  section says plainly that the `Video` bounds above 8 bits are not
  established by RDD 36.
- `BitReader` reads through a 32-bit window instead of bit by bit;
  `read_combo` / `read_exp_golomb` resolve a codeword that fits the
  window with one leading-zero count.

### Fixed

- Encoder: streams written without an explicit `FrameMeta` carried
  colour codes 0/0/0. RDD 36 Tables 5 and 6 give 0 and 2 the same
  meaning, but black-box readers report 0 as a reserved value and take
  matrix code 0 for an RGB identity matrix, so the platform decode path
  refused every default stream of this encoder at the colour-conversion
  step. The default is now 2/2/2 ("unspecified"), which is what every
  black-box encoder writes; an explicit `FrameMeta` is written verbatim
  as before. Coded picture data is unchanged; the three header bytes
  change, and with them the encoder output pins.
- `tests/frame_meta.rs` asserted on the colour-primaries byte while
  meaning the aspect-ratio / frame-rate byte (offset 22 instead of 21).

## [0.1.3](https://github.com/OxideAV/oxideav-prores/compare/v0.1.2...v0.1.3) - 2026-11-07

### Fixed

- fixup for #16: saturating run split + AAN quantiser ±1 bound test
- fixup for #16: revert "Cargo.toml: MSRV 1.89"

### Other

- Merge origin/master into #16
- API hygiene: non_exhaustive config/header records + option enums
- MSRV 1.89
- copy coded slices into the frame once
- optional multithreaded slice coding within a picture
- code slices into one buffer with reusable scratch
- branch-free quantiser rounding
- AAN factored forward DCT with scaling folded into the quantiser
- table-driven codebooks, one write per run/level/sign
- bitstream, entropy: write whole codewords through a 64-bit accumulator
- read each 8x8 source block row by row

### Added

- `EncoderConfig::threads` (`with_threads`, `with_all_threads`): code
  the slices of each picture on several scoped threads. The output is
  byte-identical for every thread count (`tests/encoder_threads.rs`);
  the default codes on the calling thread as before.
- Full-field `FrameHeader::new`; `Default` on `PictureGeometry`, `FrameMeta`, `PictureHeader` and `SliceHeader`; `with_<field>` setters on the newly `#[non_exhaustive]` records (existing `EncoderConfig` builders kept as they are).

### Changed

- API hygiene: `frame::AlphaChannelType` and `OutputRange` enums and the `EncoderConfig`, `FrameHeader`, `PictureGeometry`, `FrameMeta`, `PictureHeader` and `SliceHeader` records are now `#[non_exhaustive]`. `ChromaFormat` and `QuantizationMatrixSource` stay exhaustive (fully determined by the RDD 36 fields). Internal modules were already `#[doc(hidden)]`.
- Encoder frames are assembled with a single copy of the coded slice
  data: pictures are sized from their coded slice runs and written once
  into an exactly sized frame buffer. The output is unchanged.
- Encoder slices are coded straight into one per-picture payload buffer
  using one reusable set of scratch buffers, instead of allocating block,
  scan, component and slice vectors for every slice. New appending
  variants `entropy::encode_scanned_coefficients_into`,
  `alpha::encode_scanned_alpha_into`,
  `slice::encode_slice_components_into` and `BitWriter::from_vec`; the
  existing functions are now thin wrappers over them. The output is
  unchanged.
- Encoder quantiser rounding (half away from zero) is computed without
  a branch on the sign, so the per-block loop vectorises; the output is
  unchanged.
- Encoder forward DCT: the separable Arai-Agui-Nakajima factorisation
  (`dct::fdct8x8_aan`, 29 adds + 5 multiplies per 8 points) replaces the
  64-multiply-add matrix form, with its per-frequency output scale
  (`dct::fdct8x8_aan_scale`) folded into per-picture reciprocal
  quantiser multipliers. f32 rounding differs at .5 quantisation ties,
  so three 10/12-bit encoder output pins change; quality is unchanged.
- Coefficient encoder: the Table 9/10/11 codebooks are precomputed into
  const lookup tables (built from `dc_diff_codebook`, `run_codebook` and
  `level_codebook`, which are now `const fn`), and each run/level/sign
  triple is written as one codeword where it fits 32 bits. The output is
  unchanged.
- `BitWriter` collects bits in a 64-bit accumulator and flushes four
  bytes at a time; Rice and exp-Golomb codewords are written with one
  `write_bits` call instead of one call per prefix bit. New
  `BitWriter::with_capacity` and `BitWriter::write_zeros`. The output is
  unchanged.
- Encoder: source samples are read a block row at a time, with the bit
  depth resolved once per block and edge clamping only on right-edge
  blocks; the output is unchanged.

## [0.1.2](https://github.com/OxideAV/oxideav-prores/compare/v0.1.1...v0.1.2) - 2026-10-23

### Fixed

- fixup for #15: document the opt-in against §7.5, README + CHANGELOG, consistency test, rustfmt
- fixup for #14: rustfmt + CHANGELOG
- fixup for #13: ground the two alpha-array forms in RDD 36 §5.3, CHANGELOG, rustfmt
- fixup for #12: chroma-plane cross-checks with ffmpeg, 1080p 4444 decode pins, CHANGELOG

### Other

- opt-in entry points keeping samples beyond the visible width
- convert a constant 8x8 block's sample once
- compact alpha on a partial bottom macroblock row
- 4:4 chroma blocks in column order (decoder and encoder)
- edition 2024, MSRV 1.95
- README examples use the current registry API
- hide internal pub surface from rustdoc/semver (fleet rule 2026-09-01)

### Added

- Opt-in decoder entry points that keep reconstructed samples beyond
  the visible width: `decoder::decode_packet_with_chroma_border` (one
  more 4:2:2 chroma column when an even visible width ends inside a
  macroblock, for co-sited chroma upsampling) and
  `decoder::decode_packet_with_coded_width` (the whole right
  macroblock). The existing entry points and the registry path still
  crop to the picture per RDD 36 §7.5 (#15).

### Fixed

- Alpha on a partial bottom macroblock row: a slice whose alpha array
  holds only the visible rows (the RDD 36 §5.3 `sliceVerticalSize` form,
  written by Apple's encoder) now decodes; the 16-row form written by
  ffmpeg's prores_ks and by this crate is still read first. To tell the
  two apart `decode_scanned_alpha` now requires the payload to end with
  the declared values (at most 7 zero alignment bits may follow) (#13).
- 4:4:4 chroma blocks within a macroblock are coded in the RDD 36 §7.5
  Figure 8 column order (top-left, bottom-left, top-right, bottom-right)
  in both the decoder and the encoder; streams from other encoders no
  longer decode with the top-right and bottom-left chroma blocks swapped,
  and our 4444 output decodes correctly elsewhere (#12). The 4444 encoder
  output pins and the 1080p 4444 decode pins change accordingly; new
  ffmpeg cross-checks score the chroma planes in both directions.

### Changed

- Decoder: a block whose inverse transform is constant (DC-only, as in
  flat areas) converts its sample once and stores it 64 times; the
  output is unchanged (#14).
- edition 2024, MSRV 1.95

## [0.1.1](https://github.com/OxideAV/oxideav-prores/compare/v0.1.0...v0.1.1) - 2026-07-19

### Other

- wire-stability SHA pins + §7.5.1/§7.5.2 deep interplay pins
- prores README: fold the 16-bit and deep alpha-typed surfaces into the format story
- prores benches: fix unused-mut clippy in the deep bench helpers
- prores benches: deep alpha-typed decode/encode scenarios
- prores fuzz: deep alpha-typed + 16-bit surfaces in the with_depth harness
- black-box encode validation of the deep typed surfaces
- black-box decode validation of the deep typed surfaces
- prores tests: deep typed-surface suite (18 pins, both directions)
- advertise the 16-bit and deep alpha-typed formats in registry caps
- prores encoder: deep alpha-typed input (Yuva*P10/12/16Le)
- 16-bit surfaces + deep alpha-typed decode (Yuva*P10/12/16Le)

### Changed

- `BitDepth`, `Profile`, `InterlaceMode`, `ColorPrimaries`,
  `MatrixCoefficients`, `TransferCharacteristic`, and
  `AlphaChannelType` are now `#[non_exhaustive]`: their spec code
  spaces are open (ITU colour code points grow across editions,
  `interlace_mode` 3 is reserved, the profile set has grown
  historically, §7.5.1 admits arbitrary depths), so future variant
  additions become semver-additive. External matches need a wildcard
  arm. `OutputRange` and `QuantizationMatrixSource` stay exhaustive —
  their sets are closed by construction.

### Added

- 16-bit surfaces: `BitDepth::Sixteen` (§7.5.1 with `b = 16`) and the
  `PixelFormat::Yuv422P16Le` / `Yuv444P16Le` requests on both codec
  directions. On the as-coded decode surface a 16-bit coded alpha
  channel now reaches the caller exactly (the §7.5.2 conversion at
  `b = 16` is the identity).
- Deep alpha-typed decode surfaces: `PixelFormat::Yuva422P10Le` /
  `Yuva422P12Le` / `Yuva422P16Le` / `Yuva444P10Le` / `Yuva444P12Le` /
  `Yuva444P16Le` (oxideav-core ≥ 0.1.31) guarantee a 4-plane frame
  with §7.5.2-converted alpha at the surface depth on plane 3 and a
  synthesised fully-opaque plane on streams that code no alpha.
- Deep alpha-typed encode surfaces: the same six formats on
  `make_encoder` / `make_encoder_with_config` accept 4-plane input
  with 16-bit-word alpha samples at the format's depth. 10-/12-bit
  alpha promotes to 16-bit coded alpha (`alpha_channel_type = 2`) via
  the §7.5.2-mirror conversion — exactly invertible by the decode-side
  §7.5.2 demotion — and 16-bit alpha input codes verbatim, so
  `AlphaChannelType::Sixteen` fidelity is now expressible in the type
  system on both directions. Matched-width paths stay byte-exact with
  the historical free-function/untyped wire output.

### Documentation

- Recorded the decision on oxideav-core 0.1.31's per-plane
  significant-bits side-channel: decoded frames never attach it,
  because the 4th plane is always converted to the same §7.5.2 depth
  as the colour planes — the record would only restate what the
  requested `PixelFormat` already declares.

## [0.1.0](https://github.com/OxideAV/oxideav-prores/compare/v0.0.10...v0.1.0) - 2026-07-18

### Other

- rewrite usage-first — framework path and direct codec API up front
- retire the status framing — the codec is complete
- typed-surface parity pins
- prores benches: alpha-path decode/encode scenarios
- Video-clamp interplay pin + external validation of v1 4:2:2+alpha (Yuva422P)
- prores README: document the alpha-typed Yuva422P/Yuva444P surface
- interlaced + reference-bitstream pins for the Yuva444P typed surface
- prores fuzz: alpha-typed surface + Video-range clamp coverage in the with_depth harness
- black-box validation of the Yuva444P typed surface, both directions
- alpha-typed Yuva422P/Yuva444P surface on both codec directions
- alpha + loaded-matrix combination pin; 4444 colour-metadata interop note
- prores README: config-path alpha, rate-control adjacency note, measured rate/quality table
- SHA corpus extension — 16-bit alpha, interlaced+alpha, config-path byte equivalence
- per-profile rate/quality acceptance vs black-box reference encodes
- rate-control binary search reaches the seed-adjacent qi
- black-box reference-decoder validation of the config-path alpha encoder
- alpha-channel encoding through EncoderConfig / registry path
- interlaced-scan order pins + alpha-coder README accuracy; bounded fuzz sweep clean
- explicit both-tables qmat carriage option + ProRes RAW no-spec doc alignment
- order-pinned quant-matrix regression suite (corpus Errata E1: natural raster order)
- skip quant-matrix corpus tests when docs/ fixtures absent
- transcode-forwarding coverage for quantisation matrices
- prores README: document per-profile signature quantisation presets
- per-profile signature quantisation matrices (RDD 36 §6.1.1/§7.3)
- add CI / crates.io / docs.rs / MIT-license badges
- document the encoder minimal RDD 36 §6.1.1 quant-matrix carriage
- prove wire_flags <-> §6.1.1 fallback are exact inverses over a broad matrix space
- carriage flags across interlaced two-picture + 4:4:4 chroma-doubling paths
- prove RDD 36 §6.1.1 quant-matrix fallback is pixel-exact vs explicit tables
- pin all four RDD 36 §6.1.1 quant-matrix carriage combinations end-to-end
- emit minimal RDD 36 §6.1.1 quant-matrix carriage (flags 0/1/2/3)
- reject out-of-range frame dimensions instead of truncating to u16
- pin RDD 36 §6.4 declared-size advance at the frame- and slice-header levels
- extract RDD 36 §7.5.1 color_to_sample as a pure, unit-tested helper
- pin RDD 36 §7.3/Table 15 qScale map + §7.1.1/§7.1.2 coder robustness in nightly-free CI
- record the reference-bitstream alpha-plane byte-exact pin (§7.5.2/§7.5.3)
- extend reference alpha-plane pin to the §7.5.2 demote depths (10/8-bit)
- pin the full decoder alpha plane byte-exact to an independent RDD 36 §7.5.2/§7.5.3 reconstruction
- skip the §7.5.3 reference-byte alpha tests when the docs/ corpus is absent
- extend interlaced 4444 alpha coverage — 16-bit Table 14 + non-MB-aligned width
- lock RDD 36 §7.5.3 right-edge column + both-axes-partial alpha edges
- prove RDD 36 §7.5.3 bottom-MB-row alpha array length against the reference bitstream
- record RDD 36 §7.5.3 reference-bitstream alpha-array finding + new partial-row coverage
- interlaced 4444 + alpha at a non-MB-aligned field height (RDD 36 §6.2 / §7.5.3)
- lock RDD 36 §7.5.3 partial-bottom-MB-row alpha array length against the reference bitstream
- lock RDD 36 §7.5.2 alpha bit-depth conversion with validator-independent tests
- RDD 36 §6.4 version-variant trailing bytes after picture()
- typed RDD 36 §6.2 picture-geometry accessor on FrameHeader
- surface RDD 36 §6.1.1 quantization-matrix provenance on FrameHeader
- RDD 36 §7.5.1 output-range clamp (Full vs Video)
- refresh to current status, drop per-round changelog cruft

### Fixed

- **Rate control could return the seed packet when the closest
  candidate was the adjacent quantisation index.** The binary-search
  window kept the already-encoded seed qi inside itself
  (`(lo, hi) = (seed_qi, 224)`), so the collapsing search burned its
  final pass re-encoding the seed and broke one step short: with a
  seed of qi = 1 (4444 XQ's default) too large and a target equal to
  the qi = 2 packet size, the walk tried mids 112, 56, 28, 14, 7, 3,
  then 1 again — never qi = 2 — and returned a packet ~20 % over a
  reachable target. The window is now inclusive over the *untried*
  candidates only (`seed_qi + 1 ..= 224` / `1 ..= seed_qi − 1`), which
  both reaches the adjacent index and never wastes a pass.
  `tests/rate_control.rs::rate_ctrl_reaches_qi_adjacent_to_seed` pins
  the exact scenario (with premise guards that qi = 2 is the only
  in-tolerance candidate).

### Added

- **Alpha-typed pixel-format surface** (`PixelFormat::Yuva422P` /
  `Yuva444P`, added in oxideav-core 0.1.30) on both codec directions.
  Requesting a `Yuva*` format makes the 4-plane 8-bit layout part of
  the format contract instead of a probe-the-plane-count convention:
  - **Decoder** — `decoder::decode_packet_with_format` (new free
    function) and the registry path (`CodecParameters::pixel_format =
    Yuva422P | Yuva444P`) always emit 4 planes: decoded alpha rides
    plane 3 (16-bit coded alpha demoted per RDD 36 §7.5.2, consistent
    with the §7.5.1 Y/Cb/Cr demotion at 8-bit output), and a stream
    with no coded alpha gets a synthesised fully-opaque plane. The
    historical `Yuv4(2|4)4P*` requests are byte-unchanged and remain
    the only route to 10-/12-bit alpha output (the core enum has no
    deep `Yuva` variants yet).
  - **Encoder** — `make_encoder` / `make_encoder_with_config` accept
    `Yuva422P` / `Yuva444P` input surfaces: every frame must carry 4
    planes with 1-byte alpha samples and is coded with 8-bit alpha
    (§5.3.3 + §7.1.2, bitstream version 1 per §6.4); the emitted bytes
    are identical to the established free-function / auto-detect
    paths (pinned by test). A 3-plane frame, a 2-bytes-per-sample
    alpha plane, or an explicit `AlphaChannelType::Sixteen` config
    under a `Yuva*` format each return a clean, self-explaining
    `Error::invalid`.
  - **Registry capabilities** now advertise `Yuva422P` and `Yuva444P`.
  - `tests/yuva_pixel_format.rs` pins the surface end-to-end: typed
    decode vs. untyped byte-equivalence, opaque-plane synthesis,
    4:2:2+alpha version-1 streams, §7.5.2 16→8-bit demotion, chroma
    mismatch and contract-violation errors, rate-control alpha
    carriage, and a registry-built encode→decode round trip.
  - **Interlaced + real-bitstream coverage of the typed surface**:
    TFF 4:4:4+alpha decodes through `Yuva444P` with byte-exact alpha,
    the opaque-plane synthesis holds on the interlaced (BFF) no-alpha
    path, and the in-tree `4444-with-alpha` 1920×1080 reference
    fixture (real third-party encoder bytes, 16-bit coded alpha) pins
    the typed decode byte-identical to the untyped 8-bit decode.
  - **§7.5.1 Video clamp × typed surface**: `OutputRange::Video`
    confines Y/Cb/Cr to `1..=254` on the `Yuva444P` surface while the
    alpha plane stays byte-exact across the full opacity range
    (extreme codes 0 and 255 included) — §7.5.2 is clamp-independent.
  - **4:2:2 + alpha externally validated**: the reference decoder
    honours our bitstream-version-1 4:2:2+alpha frame header (a
    combination its own encoder cannot produce), reporting the stream
    as 4:2:2 + alpha and recovering the §7.1.2 lossless plane
    byte-exactly from a `Yuva422P`-typed encode
    (`cross_decode_encoder_alpha_yuva422_typed_progressive`; colour
    metadata must be tagged — the README's 4444 GBR-guess interop
    wrinkle applies to alpha-bearing 4:2:2 too, so the test tags
    BT.709 via `FrameMeta`).
  - **Alpha-path benchmarks**: `benches/decode.rs` gains
    `ap4h_444a_8bit_yuva` (the typed `Yuva444P` decode surface) and
    `benches/encode.rs` gains `ap4h_444a_8bit_alpha` — each pairs with
    the existing alpha-free ap4h case on identical colour content, so
    the delta isolates the §7.1.2 alpha coder cost (measured locally
    at 128×96: decode 96 → 133 µs, encode 112 → 170 µs on a
    full-range diagonal alpha gradient).
  - **Fuzz coverage**: the `decode_packet_with_depth` harness now
    derives two more request bits from the input — one routes through
    `decode_packet_with_format` with the alpha-typed `Yuva4(2|4)4P`
    surface (guaranteed-4-plane contract incl. the synthesised opaque
    plane), the other selects the §7.5.1 `OutputRange::Video` clamp —
    so the typed path and both clamp modes get adversarial coverage.
  - **Black-box validation both directions**: the encoder-alpha
    cross-decode driver now also runs with `pixel_format = Yuva444P`
    and no alpha config at all (progressive, interlaced TFF,
    rate-controlled, larger grid — reference decoder recovers the
    lossless alpha exactly), and a new interop test decodes an
    externally encoded ap4h + 16-bit-alpha gradient through the typed
    surface and compares every plane against the reference decoder's
    own 8-bit YUVA output (luma measured bit-identical; alpha within
    ±1 code — this crate demotes 16→8 in one §7.5.2 rounding where
    the reference pipeline rounds twice via its 12-bit surface).
- **Encoder-output SHA corpus extension** — pinned SHAs for the
  Table 14 16-bit alpha codeword family (ap4x progressive) and the
  interlaced field-pair + alpha combination (ap4h TFF), plus four
  byte-equivalence pins proving the `EncoderConfig` / registry path
  emits identical wire bytes to the free functions (explicit alpha,
  8-/16-bit auto-detection, interlaced + alpha).
- **Per-profile rate/quality acceptance against black-box reference
  encodes** (`tests/rate_quality_reference.rs`). All six RDD 36
  profiles: a deterministic pseudo-natural 10-bit source is fed
  byte-identically (raw planar file) to the reference encoder and to
  this crate's encoder (signature quantisation matrices, default qi,
  plus an equal-rate point rate-controlled to the reference packet
  size); all streams are decoded by the black-box reference decoder
  and scored as luma PSNR against the source. Measured at 256×128:
  equal-rate PSNR is *above* the reference encoder on every profile
  (Proxy +0.2 dB, LT +3.9, Standard +5.5, HQ +7.6, 4444 +5.7,
  4444 XQ +6.2), with the equal-rate packet within ±6 % of the
  reference rate. Acceptance bars: equal-rate within ±20 % of the
  reference rate and within 6 dB of its PSNR; default-qi ≥ 40 dB;
  plus a self-roundtrip leg on the equal-rate packet.
- **Alpha-channel encoding through the high-level `Encoder` path**
  (`EncoderConfig::alpha_channel_type` / `with_alpha_channel_type`).
  Previously alpha (RDD 36 §5.3.3 + §7.1.2) was reachable only via the
  free function `encoder::encode_frame_with_alpha`; a registry-built
  encoder refused 4-plane frames, and the two-pass rate-control path
  could not carry alpha at all. Now: an explicit
  `Some(Eight | Sixteen)` codes the 4th input plane as 8-/16-bit alpha;
  the default `None` **auto-detects** a 4-plane input frame, inferring
  the alpha depth from the plane's bytes-per-sample (so plain
  `make_encoder` accepts the 4-plane frames this crate's own decoder
  emits, with no config plumbing). Rate control threads alpha through
  every trial encode. A 4:2:2 + alpha stream is emitted as bitstream
  version 1 per §6.4. Undetectable alpha strides and a missing
  promised plane are clean errors. `tests/encoder_alpha_config.rs`
  pins the explicit paths, both auto-detections, alpha + rate control
  (byte target still met), alpha + interlaced field pairs, the §6.4
  version rule, byte-exact lossless alpha roundtrips, and the error
  paths.

- **Order-pinned quantisation-matrix regression tests**
  (`tests/quant_matrix_order.rs`). The in-tree corpus documentation
  originally described the frame-header quantisation tables as "zigzag
  order, permute before use"; that wording was corrected in the corpus
  (Errata E1) to **natural (raster) coefficient order**, which is what
  this crate has always implemented — the audit against the corrected
  doc found no read/write/dequant mismatch. The new suite pins the
  order at every layer so a scan permutation cannot regress in
  silently: the encoder's raw wire bytes at the fixed §6.1.1 offsets
  (no parser in the loop), the natural-order raster fingerprints (2-D
  monotone gradient; Proxy's closed 63-clamp triangle) shown to *fail*
  under a scan-order reinterpretation, the reference fixtures' raw
  header bytes, and an independent §7.3/§7.4/§7.5.1 reconstruction
  proving the decoder scales the coefficient at natural position `k` by
  `qmat[k]` — byte-identical to the production decoder with natural
  indexing and provably different with scan-permuted weights.
- **Explicit both-tables quantisation-matrix carriage**
  (`EncoderConfig::explicit_qmat_carriage` /
  `with_explicit_qmat_carriage`). The reference streams in the corpus
  always ship both tables (`load_luma_quantization_matrix =
  load_chroma_quantization_matrix = 1`, a 148-byte frame header), even
  when the chroma table is a byte-for-byte copy of the luma table or
  both are the §7.2 all-4s default; the encoder's default remains the
  minimal §6.1.1 carriage. The new opt-in reproduces the reference
  header form for byte-level parity scenarios (golden-stream
  comparison, container re-wrap diffing). Semantically a no-op — the
  decoder reconstructs the identical matrix pair from either carriage.
  `tests/quant_matrix_explicit_carriage.rs` pins the wire form for all
  six profiles (both tables verbatim in natural raster order, including
  the chroma-copy and flat-default cases), the pixel-identity with the
  minimal-carriage twin, the byte-stability of default-config output,
  and the flags/header-size/table parity with the reference fixture's
  raw bytes.
- **Per-profile signature quantisation matrices** (RDD 36 §6.1.1 / §7.3).
  Each ProRes profile carries a characteristic quantisation weight matrix
  in the frame header; the encoder previously only offered the flat
  all-4s default or a JPEG-derived perceptual preset. The new
  `quant::SIGNATURE_{PROXY_LUMA,PROXY_CHROMA,LT,STANDARD,HQ}_QMAT`
  constants, `QuantMatrices::signature_for_profile`, and
  `EncoderConfig::signature_for_profile` reproduce each profile's native
  quantisation signature (Proxy's aggressive high-frequency 63-clamp, the
  Standard/LT low-frequency-preserving shapes, the near-flat HQ / 4444 /
  4444 XQ table), so an encoder can emit streams whose carried matrices
  match the reference corpus byte-for-byte. Proxy is the only profile
  whose chroma matrix differs from its luma matrix, so it carries both
  tables (`load_luma = load_chroma = 1`); the other five reuse the luma
  matrix for chroma via the §6.1.1 fallback (`(1, 0)`, an 84-byte header).
  `QuantMatrices::from_header` recovers the pair a parsed frame header
  carries (fallback applied) for transcode forwarding.
  `tests/quant_matrix_signature.rs` pins every signature constant
  byte-for-byte against the corresponding corpus fixture's carried matrix
  (decoded with this crate's own parser — no external decoder consulted),
  and `tests/quant_matrix_signature_encode.rs` confirms the encoder emits
  the signature pair with the minimal §6.1.1 carriage and self-round-trips
  at a healthy PSNR for all six profiles. Unit tests pin the natural
  (row-major) low-to-high-frequency monotonicity that lets the decoder
  apply `qmat[k]` to the natural-order block directly. Validator-independent.
- Transcode-forwarding coverage for quantisation matrices
  (`tests/quant_matrix_transcode.rs`): for every corpus profile, decode a
  reference `input.mov` frame header, recover its carried matrix pair via
  `QuantMatrices::from_header`, feed it into the encoder, and confirm the
  re-encoded stream carries the identical matrices and decodes. Unlike the
  signature-preset coverage this proves the encoder faithfully re-emits an
  *arbitrary* matrix pair it did not itself generate — including Proxy's
  distinct chroma table. Validator-independent.
- Inverse-property coverage tying `QuantMatrices::wire_flags` to the
  decoder's §6.1.1 fallback (`tests/quant_matrix_roundtrip_property.rs`):
  for a broad pseudo-random spread of valid `(luma, chroma)` matrix pairs
  plus the structural edge relationships (equal, one-default, both-default,
  single-weight perturbations), encoding then parsing the frame header
  reconstructs the pair exactly and the frame-header size equals
  `20 + 64·load_luma + 64·load_chroma`. Generalises the hand-picked cases
  into a proven encoder↔decoder round-trip guarantee. Validator-independent.
- RDD 36 §6.1.1 quantization-matrix carriage coverage extended through the
  **interlaced two-picture path** and the **4:4:4 chroma-doubling path**
  (`tests/quant_matrix_interlaced_444.rs`). The carriage flags are written
  once per frame_header() and shared by both field pictures, so this pins
  that interlaced (TFF/BFF) and 4:4:4 frames carry the same minimal flags
  and decode cleanly for the flat `(0,0)`, default-luma+custom-chroma
  `(0,1)`, and both-custom `(1,1)` forms — including an interlaced-4:4:4
  case that exercises the field split and full-resolution custom-chroma
  dequant at once. Registry `EncoderConfig` path; validator-independent.
- Pixel-exact **RDD 36 §6.1.1 fallback equivalence** coverage
  (`tests/quant_matrix_fallback.rs`). For each compact carriage form the
  corpus never carries, the test encodes the compact stream, then
  byte-splices in the omitted quantization table(s) — flipping the load bit
  and bumping `frame_size` + `frame_header_size` — to build the equivalent
  explicit `(1, 1)` stream, and asserts the decoder produces byte-identical
  planes for both. Three arms: chroma-copies-custom-luma `(1,0)` vs.
  explicit duplicate table; both-default `(0,0)` vs. explicit two all-4s
  tables (proving the §7.2 default is all-4s for both components); and
  default-luma + custom-chroma `(0,1)` vs. explicit all-4s luma before the
  custom chroma. The picture() payload is unchanged and its offsets are
  self-relative, so the splice is well-formed. Validator-independent.
- End-to-end coverage of all four RDD 36 §6.1.1 quantization-matrix
  carriage combinations (`tests/quant_matrix_carriage.rs`). The corpus
  fixtures are uniformly flags `(1, 1)`; this suite drives our own encoder
  across `(0,0)` / `(1,0)` / `(0,1)` / `(1,1)` and pins, for each, the wire
  flags, the derived [`frame::QuantizationMatrixSource`], the frame-header
  size (20 / 84 / 84 / 148), the reconstructed luma/chroma matrices
  (including the §6.1.1 chroma-copies-luma fallback), and a clean registry
  decode. Also pins that a custom-luma + default-chroma pair must carry
  both tables (chroma differs from luma → `(1,1)`, not `(1,0)`) and the
  header-size ordering across forms. Validator-independent.

### Changed

- ProRes RAW documentation aligned with the corpus source-provenance
  note: ProRes RAW has **no public bitstream specification** (no
  SMPTE-registered document; Apple's only published ProRes RAW document
  is a marketing white paper with no frame/slice syntax, entropy
  coding, transform, or quantisation description), so the crate's clean
  typed refusal (`is_prores_raw_fourcc` at the FourCC level, a specific
  `Unsupported` error for the in-stream `aprh` marker) is the correct
  and final behaviour until an actual specification exists. Behaviour
  unchanged; docs only.
- The encoder now emits the **minimal RDD 36 §6.1.1 quantization-matrix
  carriage** for any custom matrix pair, via the new
  [`quant::QuantMatrices::wire_flags`] helper. `load_luma_quantization_matrix`
  is set iff the luma matrix differs from the §7.2 all-4s default and
  `load_chroma_quantization_matrix` iff the chroma matrix differs from the
  effective luma matrix — so a frame carries 0, 1, or 2 tables (a 20-, 84-,
  or 148-byte frame header) instead of always writing both whenever *either*
  matrix was custom. This unlocks the legal
  `(load_luma = 0, load_chroma = 1)` "default luma, custom chroma" form the
  previous derivation could not emit (it wasted a redundant 64-byte flat luma
  table). All four (luma-vs-default × chroma-vs-luma) combinations reconstruct
  exactly `(luma, chroma)` at the decoder per the §6.1.1 fallback. Byte-exact
  no-op for the flat/default (flags `0,0`) and both-custom perceptual
  (flags `1,1`) paths, so every existing encoder-output SHA is unchanged;
  only the previously-unreachable default-luma+custom-chroma case shrinks
  (148 → 84 bytes). `perceptual_quant.rs`'s chroma-only test now pins the
  84-byte single-table header and a clean round-trip; `quant.rs` unit tests
  pin `wire_flags` across all four combinations plus the flat/perceptual
  presets.

### Fixed

- The encoder now refuses a frame whose `width`/`height` is zero or exceeds
  65535 with a clean `Err`, instead of silently truncating it into the
  RDD 36 §6.1.1 u16 `horizontal_size` / `vertical_size` fields. A
  >65535-wide request previously emitted a stream whose declared
  `horizontal_size` (the low 16 bits of the request) disagreed with the
  macroblock grid the slices were coded against, and sized the internal
  output-capacity cap against the truncated dimension. The guard fires at
  the top of the shared encode core before any plane sample is read, so an
  over-range request is rejected cheaply. `tests/encoder_dimension_bounds.rs`
  covers zero width/height, over-u16 width/height (direct shim + registry +
  config encoder paths), and confirms an in-range frame still encodes.

### Added

- RDD 36 §6.4 version-variant forward-compatibility coverage extended from
  the `picture()` level to **all three** "decoders shall use the specified
  size — rather than inference from the syntax itself" size fields.
  `tests/version_variant_picture.rs` gains a **frame-header** case (§6.1.1
  `frame_header_size`: inject informative filler after the frame header's
  defined syntax and confirm the decoder locates the first picture from the
  declared size, byte-identically — progressive and interlaced) and a
  **slice-header** case (§6.3.1 `slice_header_size`: inject filler after a
  slice header's defined syntax and confirm the decoder locates that
  slice's compressed luma data from the declared size, bumping the matching
  `coded_size_of_slice` / `picture_size` / `frame_size` in lock-step). With
  the existing picture-level test this exercises every declared-size advance
  a forward-compatible decoder must honour. Validator-independent; no
  behavioural change (the decoder already advanced by all three declared
  sizes — this pins the contract end-to-end).
- The **full decoder's** alpha-plane output is now pinned byte-for-byte
  against an independent RDD 36 §7.5.2/§7.5.3 reconstruction built from
  the reference `4444-with-alpha` bitstream
  (`tests/alpha_plane_reference.rs`). The test decodes every slice's
  `scanned_alpha()` blob, applies the §7.5.2 conversion, and places the
  result with the §7.5.3 row/column discard — sharing no placement code
  with the decoder — then asserts the decoder's emitted plane 3 matches
  across all 1020 slices (including the partial bottom MB row). It runs at
  the native 12-bit **and** at the 10-/8-bit §7.5.2 demote depths the
  corpus never otherwise exercises, so the demote rounding
  `round((2^b−1)·alpha/65535)` for b in {8,10} is locked against real
  reference bytes for the first time. Validator-independent; no
  behavioural change.
- RDD 36 alpha geometry coverage extended to the remaining §7.5.3 edges.
  `tests/roundtrip.rs` gains a non-MB-aligned **width** alpha roundtrip
  (right-edge column exclusion, per-pixel ramp) and a both-axes-partial
  corner-MB case (50×26, 12-bit YUV + 16-bit alpha decoded at 12-bit,
  exact §7.5.2 16→12-bit demotion at every visible sample). The
  interlaced suite `tests/interlaced_alpha_partial_field.rs` grows from 4
  to 9 cases: a 16-bit-coded-alpha (Table 14) path over the field split +
  partial bottom MB row at 8/10/12-bit output and TFF/BFF, plus a
  non-MB-aligned-width interlaced variant exercising the per-field corner
  MB (right-edge column + partial bottom row of each field). All
  validator-independent; no behavioural change.
- RDD 36 §7.5.3 scanned-alpha array length is now proven **directly
  against the reference bitstream** by `tests/alpha_array_length_reference.rs`.
  The test extracts the raw `scanned_alpha()` blob of a real bottom-MB-row
  slice (slice 1005, MB row 67) straight out of the `4444-with-alpha`
  `input.mov` and decodes it twice: the §7.5.3-literal visible-row length
  (`128 cols × 8 rows = 1024` values) overruns the coded run/level stream
  and fails, while the full MB-row height (`128 × 16 = 2048` values)
  decodes exactly (a single escape diff to 0xFFFF followed by one run of
  2048). The same full-height decode holds for all 15 slices of the bottom
  MB row and for an interior row. This closes the recorded §7.5.3
  reference-bitstream finding: the bottom-row alpha array is always the
  full MB-row height, and the §7.5.3 row exclusion is a *write* constraint
  (which rows reach the frame buffer), parallel to the column wording —
  not a coded-length reduction. DOCS-GAP candidate stands: recommend a
  §7.5.3 erratum stating the array is uniformly
  `16 * slice_size_in_mb[j] * 16` values.
- RDD 36 §7.5.3 partial-bottom-MB-row scanned-alpha array length is now
  pinned by validator-independent regression tests. A literal reading of
  §7.5.3 suggests sizing the bottom macroblock row's alpha array to the
  visible row count, but real ProRes 4444 bitstreams (the in-tree
  `4444-with-alpha` 1920×1080 reference fixture, whose bottom MB row has
  only 8 visible rows) carry the full 16-row array and the decoder
  discards the excess rows on paste. The encoder and decoder alpha paths
  now document this reference-bitstream behaviour inline (DOCS-GAP
  candidate: §7.5.3 wording vs. reference bitstream). `tests/alpha_bit_depth.rs`
  gains four cases at a non-MB-aligned progressive height (32×24, bottom
  MB row = 8 visible rows): 8-bit alpha roundtrips losslessly at 8/10/12-bit
  output, and a 16-bit-alpha case locks the §7.5.2 16→12-bit demotion arm.
  `tests/interlaced_alpha_partial_field.rs` adds the interlaced
  counterpart at a non-MB-aligned field height (32×36, each field 18 rows →
  2-row partial bottom MB row), combining the §6.2 field split, the §7.5.3
  top/bottom deinterleave, and the partial-row alpha array across TFF/BFF
  and 8/10/12-bit output — previously interlaced-alpha coverage existed
  only in the `ffmpeg_cross_decode` suite at MB-aligned field heights. No
  behavioural change — coverage and documentation only.
- RDD 36 §7.5.2 decoded-alpha → pixel-alpha bit-depth conversion is now
  locked by in-tree, validator-independent tests. The conversion
  `alphaSample = round((2^b − 1) * alpha ÷ mask)` (promotion/demotion
  between the coded `alpha_channel_type` depth and the requested output
  bit depth) previously had coverage only in the `ffmpeg_interop`
  integration tests, which skip when the external validator binary is
  absent (the usual CI case). New white-box unit tests in `decoder.rs`
  exercise `alpha_to_sample` directly — the §7.5.2 identity arm (8-bit
  alpha → 8-bit sample), full-opacity endpoint mapping (`0 → 0`,
  `mask → 2^b − 1`) for both `alpha_channel_type` values across all three
  output depths, the 8→10/8→12 promotion formula, monotone 16→8/10/12
  demotion, and the §3 `floor(x + 1/2)` round-half-up convention. New
  `tests/alpha_bit_depth.rs` drives the same §7.5.2 path end to end:
  an 8-bit-alpha 4444 frame encoded by this crate is decoded at 8-, 10-,
  and 12-bit output and every alpha sample is checked against the §7.5.2
  formula evaluated independently (the alpha plane is coded losslessly
  per §7.1.2, so the mapping is exact with no PSNR slack). No
  behavioural change — coverage only.
- RDD 36 §6.4 version-variant forward compatibility on the decode path:
  the picture loop now advances to the **declared** `picture_size`
  (§6.2.1) when locating the next `picture()` — the second field of an
  interlaced frame — rather than to the sum of the picture header, slice
  table, and slice payloads it parsed. §6.4 permits a future version
  variant to append informative bytes after a picture's defined syntax;
  such a stream (where `picture_size > header + slice_table + Σslice`)
  now decodes identically to its base-bitstream twin instead of being
  rejected by the prior strict-equality check. A stream whose parsed
  payload *exceeds* its declared `picture_size` is still refused as
  corrupt. Base bitstreams (the two totals equal) are byte-unaffected;
  the SHA-locked decode fixtures are unchanged. New
  `tests/version_variant_picture.rs` covers progressive trailing-variant
  bytes, interlaced first-field trailing-variant bytes (second field
  still located correctly), and the payload-exceeds-declared rejection.
- RDD 36 §6.2 picture geometry: `FrameHeader::picture_geometry()` returns
  a new `frame::PictureGeometry` folding the §6.2 derivation of the
  *encoded* picture geometry from the header's source dimensions —
  `width_in_mb = ceil(horizontal_size/16)`, the interlaced
  `picture_vertical_size` field split (`top = (h+1)/2`, `bottom = h/2`,
  with TFF/BFF leading-field ordering), per-picture
  `height_in_mb = ceil(picture_vertical_size/16)`, the trailing field
  height, and the §6.2 / §7.5.3 right/bottom crop amounts. Bridging
  helpers `PictureGeometry::slice_count(log2)` /
  `slices_per_mb_row(log2)` connect to the picture-header slice
  partitioning. Surfaces the geometry the decode path computes
  internally for stream-inspection / muxer / transcode callers; purely
  additive, no wire or decode-output change.
- RDD 36 §6.1.1 quantization-matrix provenance: the parsed `FrameHeader`
  now surfaces the two wire flags `load_luma_quantization_matrix` /
  `load_chroma_quantization_matrix`, and a typed accessor
  `FrameHeader::quantization_matrix_source()` returns the new
  `frame::QuantizationMatrixSource` enum (`CustomChroma` / `LumaCustom` /
  `Default`) describing whether the effective chroma matrix came from a
  header-carried chroma matrix, the §6.1.1 copy-from-custom-luma
  fallback, or the §7.2 default (all weights = 4). Purely additive; no
  wire or decode-output change.
- RDD 36 §7.5.1 output-range clamp: `decoder::OutputRange` (`Full` =
  `0..=2^b-1`, `Video` = `1..=2^b-2`, avoiding the BT.601/BT.709
  synchronization/timing reference codes) selectable via
  `decoder::decode_packet_with_options` or
  `ProResDecoder::set_output_range`. `Full` is the default and is
  byte-identical to the prior `decode_packet_with_depth` path.

## [0.0.10](https://github.com/OxideAV/oxideav-prores/compare/v0.0.9...v0.0.10) - 2026-06-15

### Other

- crate-root fourcc_for_profile() — inverse of profile_for_fourcc (RDD 36 carriage)
- typed accessor SliceHeader::qscale() for RDD 36 §7.3 Table 15
- surface RDD 36 §6.1.1 encoder_identifier on the parsed FrameHeader
- RDD 36 §5.1.2 / §6.1.2 stuffing() emission for constant-frame-size carriage
- state slice-count / matrix / alpha-padding provenance positively
- direct §7.1.1/§7.1.2 entropy-coder targets + 5 decode-hardening fixes
- RDD 36 Annex A IDCT accuracy qualification harness
- public slice_count helper + PictureHeader::deprecated_slice_count accessor
- typed accessor FrameHeader::meta() for the RDD 36 §5.1.1 / §6.2 metadata fold
- typed accessor PictureHeader::mbs_per_slice() for RDD 36 §5.3
- typed accessor FrameHeader::aspect_ratio() for RDD 36 §6.2 Table 3
- typed accessor FrameHeader::frame_rate() for RDD 36 §6.2 Table 4
- typed accessor transfer_characteristic_kind() for §6.1.1 OETF
- drop release-plz.toml — use release-plz defaults across the workspace
- typed FrameHeader::matrix_coefficients_kind() accessor (RDD 36 §6.1.1 Table 6)
- typed FrameHeader::color_primaries_kind() accessor (RDD 36 §6.1.1 Table 5)
- typed FrameHeader::interlace_kind() accessor (RDD 36 §6.1.1 Table 2)
- typed FrameHeader::alpha_kind() accessor (RDD 36 §6.1.1 Table 7)
- reverse helpers for RDD 36 §6.1.1 Tables 5, 6, 7 (color metadata)
- reverse helpers for RDD 36 §6.2 Tables 3 + 4 (decoder side)
- SHA-256 pin on the 10-bit + 12-bit forward level-shift paths (RDD 36 §7.5.1)
- document the new encoder-output SHA-256 lockstep pin
- SHA-256 lockstep pin across every public encoder entry point (RDD 36 §5 + §7)
- SHA-256 lockstep pin on both frames of the 128x128 interlaced apcn fixture (RDD 36 §5.1 + §6.2 Table 2 + §7.5.3)
- SHA-256 lockstep pin on the 7 progressive corpus fixtures (RDD 36 §5.1 + §5.3 + §7.2 + §7.5.1)
- SHA-256 lockstep pin on the two 1920x1080 interlaced fixtures (RDD 36 §5.1 + §6.2 + §7.5.3)
- ffmpeg cross-decode acceptance for the mbs_per_slice knob (RDD 36 §5.3)

### Added

- **Crate-root `fourcc_for_profile()` — the inverse of `profile_for_fourcc()`.**
  The FourCC routing surface at the crate root previously went only one way:
  `profile_for_fourcc(&[u8; 4]) -> Option<Profile>` (the demuxer/dispatcher
  direction, mapping an on-wire MP4/MOV `VisualSampleEntry` FourCC to a
  profile). The muxer direction — mapping an encoder-selected profile back to
  the canonical FourCC a QuickTime `stsd` / MXF Picture Essence Descriptor
  must carry — had no crate-root entry point (callers had to reach for the
  `frame::Profile::fourcc()` method on a different module level). The new
  `fourcc_for_profile(Profile) -> &'static [u8; 4]` completes the pair: a
  muxer picks a profile via `encoder::pick_profile(pixel_format, bit_rate)`
  (or an explicit `EncoderConfig::with_profile` override) and writes
  `fourcc_for_profile(profile)` into the sample entry. The returned bytes are
  the canonical lowercase form (identical to `Profile::fourcc()` and the
  entries of `PRORES_FOURCCS`), and round-trip back through the
  case-insensitive `profile_for_fourcc` for every one of the six profiles.
  Two unit tests pin the inverse property (`fourcc_for_profile` →
  `profile_for_fourcc` round-trips for all six profiles, and every returned
  FourCC is one of the six carriage codes) and the exact lowercase bytes per
  profile (apco / apcs / apcn / apch / ap4h / ap4x). 126 → 128 lib tests. No
  external library consulted (clean-room; the six FourCCs are the carriage
  codes documented in `docs/video/prores/prores-fixtures-and-traces.md` and
  RDD 36).

- **`encoder_identifier` (RDD 36 §6.1.1) is now surfaced on the parsed
  `FrameHeader`.** The f(32) four-character vendor / product code at
  frame-header bytes 4..8 was previously read and discarded by
  `parse_frame_header`; it is now retained on the `FrameHeader` struct
  and exposed through two typed accessors:
  - `FrameHeader::encoder_identifier()` returns the raw `[u8; 4]`.
  - `FrameHeader::encoder_identifier_str()` returns `Some(&str)` when all
    four bytes are printable ASCII (`0x20..=0x7E`), else `None` —
    matching the `None`-for-out-of-range shape of the other §6.1.1
    typed accessors.
  The spec marks the element "Decoders should ignore", so it carries no
  decode semantics and is not validated; it is a pure pass-through for
  stream-inspection and transcode-provenance callers. Every byte of the
  fixed-size frame header is now both parsed and exposed. Two new lib
  tests (`encoder_identifier_round_trips_through_parse`,
  `encoder_identifier_str_rejects_non_printable_bytes`) pin the
  round-trip from the writer's `ENCODER_IDENTIFIER` (`oxav`) and the
  printable-ASCII gating. 122 → 124 lib tests.

- **`stuffing()` emission (RDD 36 §5.1.2 + §6.1.2) for constant-frame-size
  carriage.** The encoder can now pad a coded frame up to a caller-specified
  minimum on-wire `frame_size` by appending a run of `zero_byte` (`0x00`)
  values after the last `picture()` and rewriting the leading `frame_size`
  u32 to the padded total (§6.1.1: `frame_size` "includes the frame_size
  element itself and, if present, stuffing"). Two entry points:
  - `encoder::pad_frame_to_size(frame_bytes, min_frame_size)` — a
    post-process pad over any assembled `frame()`. A frame already at or
    above the target is returned unchanged (§6.1.2 `stuffing_size =
    frame_size − frameDataSize` is non-negative by construction), so
    stuffing only ever grows a short frame.
  - `EncoderConfig::with_min_frame_size(n)` / `EncoderConfig::min_frame_size`
    — threaded through `make_encoder_with_config` → `send_frame` so a
    registry-built encoder pads every emitted packet (after rate control,
    if enabled) up to `n`.
  The decoder already consumes only the coded picture(s) per §5.1 and
  discards the trailing bytes, so a padded frame decodes bit-identically
  to its unpadded twin (`tests/frame_stuffing.rs`, 6 cases).

### Fixed

- **Five panic / debug-overflow / silent-truncation hardening fixes in the
  RDD 36 §7.1.1 coefficient entropy coder, all found by a new direct
  `cargo-fuzz` ASan campaign against
  `entropy::decode_scanned_coefficients` (≈72 M executions to clean).**
  Every fix preserves bit-exact behaviour for spec-legal streams (the
  full round-trip + decode test suite is unchanged) and only changes how
  a malformed bitstream is rejected — from a process-killing panic to a
  clean `Err`:
  - **`num_blocks == 0` indexed an empty scan array.** A slice declaring
    zero blocks carries no DC/AC syntax (§7.1.1), but the first-DC read
    ran unconditionally and `coeffs[0] = first_dc` indexed the empty
    `Vec`. Now returns the empty array without consuming any bits;
    `encode_scanned_coefficients` gets the symmetric zero-block early-out
    so the round-trip stays consistent.
  - **`read_combo` / `read_exp_golomb` drove `BitReader::read_bits`
    outside its `1..=32` contract.** A corrupt unary prefix made the
    computed exp-Golomb suffix width exceed 32 bits, tripping a
    `debug_assert!` (panic in the debug/fuzz build) and risking a
    `1u64 << q` shift off the end of a `u64`. Both readers now reject a
    suffix wider than 32 bits before reading.
  - **Symbol composition overflowed `u32` / silently truncated.** The
    final `(last_rice_q + 1) << k_rice + exp_val` (and the Rice-branch
    `(q << k_rice) + tail`, and `read_exp_golomb`'s `val as u32`) could
    exceed the 32-bit symbol range; the addition panicked in debug and
    the cast silently truncated in release. All three now compose in
    `u64` and reject (via `try_into`) any value beyond `u32::MAX`.
  - **DC/AC reconstruction overflowed `i32`.** The running DC
    accumulator (`previous_dc_coeff + diff`), the `-diff` sign carry, the
    `abs_minus_1 as i32 + 1` level, the `abs_level * sign` product, and
    `inv_signed_mapping`'s `(s + 1)` for `s == u32::MAX` could all
    overflow on a corrupt symbol. Switched to `wrapping_*` arithmetic —
    behaviourally identical for the tiny values a legal stream produces.
  - Two regression unit tests in `src/entropy.rs` pin the zero-block
    decode/encode behaviour. 120 → 122 lib tests.

  The companion `alpha::decode_scanned_alpha` (§7.1.2 / Table 12-14)
  coder was fuzzed to ≈113 M executions with no findings — its run /
  difference readers use fixed-width `read_bits` and mask-bounded
  accumulation, so it was robust by construction.

### Added

- **Two direct-entropy-coder `cargo-fuzz` targets
  (`fuzz/fuzz_targets/decode_entropy.rs`, `decode_alpha.rs`).** Where the
  existing `decode_packet` / `parse_headers` harnesses reach the entropy
  coders only behind the §5.1 framing + §6.1.1 header gating, these feed
  adversarial bytes *straight* into `entropy::decode_scanned_coefficients`
  (§7.1.1 run/level/sign DC + AC coder) and `alpha::decode_scanned_alpha`
  (§7.1.2 / Table 12-14 alpha run-length VLC), with the per-call
  `num_blocks` / `num_values` and the 8-/16-bit `AlphaChannelType` derived
  from the input's own bytes (capped to a slice-sized envelope so a worker
  never commits a multi-gigabyte allocation). This widens the §7.1.1.1
  Rice / exp-Golomb combo-reader and DC-difference / AC-run codebook
  coverage far past what the header-gated harnesses reach per second. Both
  are seeded from valid encoder output (`encode_scanned_coefficients` /
  `encode_scanned_alpha`) across a spread of block / value counts. The
  daily `fuzz.yml` workflow auto-discovers them (now 5 targets, budget
  split evenly).

- **RDD 36 Annex A IDCT accuracy qualification harness
  (`tests/idct_annex_a.rs`).** §7.4 permits any IDCT implementation —
  fixed- or floating-point — but requires it to "comply with Annex A,
  'IDCT Implementation Accuracy Qualification'"; the crate's f32
  `dct::idct8x8` had never been qualified. The new harness implements
  the full seven-step Annex A procedure: three data sets of 10,000
  random 8×8 blocks at the spec's `(L, H)` amplitude ranges
  (`(2048, 2047)` full 12-bit signed range, `(40, 40)` low-amplitude,
  `(2400, 2400)` overdriving the ±256 output clip), reference-precision
  (f64) forward DCT built as the transpose of the §7.4 IDCT kernel the
  spec prints in full, step-3 quarter-integer rounding (×4, round,
  ÷4) with the `-2048.0..=+2047.75` clip, f64 reference IDCT vs. the
  f32 production IDCT (both outputs clipped to `-256.0..=+256.0`),
  per-pixel-position error accumulation, and the step-7 sign-flipped
  rerun over the same integer sequence. All five acceptance criteria
  pass with 2-5 orders of magnitude of headroom — worst measured
  across all six runs: ppe 7.1e-4 (limit 0.15), pmse 2.8e-8 (0.002),
  omse 7.1e-9 (0.001), pme 2.9e-6 (0.0015), |ome| 5.4e-8 (0.00015) —
  and the per-run figures are printed for inspection. A companion test
  pins the harness's f64 → f32 demotion claim (every step-3
  quarter-integer needs ≤ 13 significand bits, so both transforms see
  bit-identical inputs). Docs note: Annex A's step-1 random source
  defers to "the random number generator in the appendix of IEEE Std
  1180-1990", which is not staged under `docs/video/prores/` — a
  seeded crate-local LCG with power-of-two rejection sampling
  (unbiased uniform over `-L..=+H`) substitutes, affecting only
  run-to-run reproducibility, not the statistical validity of the
  measured error terms; every range, block count, rounding rule, clip
  bound, and threshold is verbatim from Annex A. The stale
  `src/dct.rs` module comment (claiming the spec mandates an integer
  DCT) is corrected to cite §7.4's fixed-or-floating-point allowance +
  the Annex A qualification. 324 → 328 tests.

- **Public `frame::slice_count` helper + `PictureHeader::deprecated_slice_count`
  accessor (RDD 36 §6.3 / §7 slice partitioning).** `slice_count(width_in_mb,
  log2_desired_slice_size_in_mb, height_in_mb)` returns the total number of
  slices a single picture is partitioned into — `compute_slice_sizes(width,
  log2).len() * height_in_mb` — the value the §6.3 picture_header's
  `deprecated_number_of_slices` field nominally carries but which RDD 36
  directs decoders to recompute from geometry (Apple's and other decoders
  ignore the wire field). The decode path already derived this count inline;
  the helper makes it a public single source of truth, verified against the
  worked RDD 36 corpus geometries (1920×1080 progressive → 1020; 1280×720 →
  450; 320×240 → 45 via the `8+8+4` per-row tail; each field of an interlaced
  1920×1080 picture → 510). The companion `PictureHeader::deprecated_slice_count()`
  typed accessor surfaces the parsed wire field so a caller can cross-check a
  declared count against the geometry-derived one (e.g. flag an encoder whose
  declaration disagrees) without reading the raw struct field — a stream that
  violates the agreement is still decoded correctly because the decoder uses
  the geometry, not this field. Two unit tests in `src/frame.rs` cover the
  corpus geometries and the round-trip-through-writer accessor (including a
  deliberately-bogus declared count that the accessor faithfully reports while
  the geometry-derived `slice_count` diverges).

- **Typed accessor `FrameHeader::meta()` folding the five descriptive
  RDD 36 §5.1.1 / §6.2 frame-header metadata bytes back into
  `FrameMeta`.** The per-field typed accessors added over the previous
  rounds (`aspect_ratio()` / `frame_rate()` / `color_primaries_kind()`
  / `transfer_characteristic_kind()` / `matrix_coefficients_kind()`)
  serve the *read* direction — lifting each raw byte to a named value.
  This accessor serves the **re-encode** direction: a transcode
  pipeline that parses an incoming packet via `parse_frame` forwards
  `EncoderConfig::default().with_meta(fh.meta())` so the outgoing
  stream carries the source's `aspect_ratio_information` (§6.2
  Table 3), `frame_rate_code` (§6.2 Table 4), `color_primaries`
  (§6.1.1 Table 5), `transfer_characteristic` (§6.1.1), and
  `matrix_coefficients` (§6.1.1 Table 6) without copying the five
  fields by hand at every call site — the same parsed-header →
  encoder-config forwarding shape as the previous round's
  `ph.mbs_per_slice()` → `EncoderConfig::with_mbs_per_slice`. The fold
  is verbatim (no named-value filtering): §5.1.1 documents these
  fields as descriptive hints a decoder passes through rather than
  validates, so reserved / unknown codes — which the per-field typed
  accessors surface as outer-Option `None` — survive the transcode
  bit-exactly, and an all-zero header folds to `FrameMeta::unknown()`
  (the encoder's no-op default, `is_unknown() == true`). `FrameMeta`
  additionally derives `PartialEq` / `Eq` (additive) so the fold is
  directly assertable. Two unit tests in `src/frame.rs` (a
  fully-named BT.2020 / ST 2084 PQ profile round-trips through
  writer + parser with the folded struct cross-checked field-by-field
  against the raw header and the per-field typed accessors; reserved
  codes on every field fold through verbatim while every per-field
  accessor returns `None`) + one integration test in
  `tests/frame_meta.rs` driving the full transcode chain through the
  high-level `Encoder` trait — stream A pins the HDR profile, stream
  B re-encodes from `fh_a.meta()` with conflicting
  `CodecParameters::frame_rate` (25 fps would derive Table 4 code 3)
  proving the forwarded meta overrides the derivation, and an
  unforwarded anti-coverage encode confirms the preservation is the
  forwarding's doing. 319 → 322 tests.

- **Typed accessor `PictureHeader::mbs_per_slice()` for the RDD 36 §5.3 /
  §6.3 `log2_desired_slice_size_in_mb` field.** The raw u2 code stays
  on the struct (wire-level fidelity); the new accessor returns
  `Option<u8>` carrying the actual macroblocks-per-slice value
  (`0` → 1, `1` → 2, `2` → 4, `3` → 8) for the four defined codes,
  and `None` for any out-of-range value a hand-assembled
  `PictureHeader` could carry (`4..=255`). The return mirrors the
  `Option<u8>` shape the encoder side already uses on
  `EncoderConfig::mbs_per_slice` and the slice width is the same
  `1 / 2 / 4 / 8` surface `compute_slice_sizes` seeds with via its
  `1 << log2_desired_slice_size_in_mb` derivation — so a transcode
  pipeline can forward `ph.mbs_per_slice()` straight into an
  `EncoderConfig::with_mbs_per_slice` chain without an intermediate
  shift. Two unit tests in `src/frame.rs`: all four named codes
  round-trip via `parse_picture_header` over a
  `write_picture_header`-emitted header (with the accessor and the
  `1 << ph.log2_desired_slice_size_in_mb` derivation cross-checked);
  out-of-range hand-built codes (`4, 5, 7, 8, 15, 16, 100, 255`)
  surface as outer-Option `None`, and the round-trip path pins the
  invariant that every parsed header has `Some(_)` (the parser masks
  the field to two bits).
- **Typed accessor `FrameHeader::aspect_ratio()` for the RDD 36 §6.2 /
  Table 3 `aspect_ratio_information` field.** The raw
  `aspect_ratio_information` u4 stays on the struct (wire-level
  fidelity); the new accessor returns `Option<oxideav_core::Rational>`
  carrying the spec's exact ratio — `Rational::new(1, 1)` for code 1
  (square pixels), `Rational::new(4, 3)` for code 2, `Rational::new(16, 9)`
  for code 3, and `None` for the "unknown / unspecified" code 0 plus
  every reserved code in 4..=15. Mirrors the proven
  `FrameHeader::frame_rate()` accessor shape (same outer-Option
  discriminant, same `oxideav_core::Rational` return type) — Table 3
  is a list of exact rational ratios with no closer-grained naming,
  and `1/1`, `4/3`, `16/9` are wire-distinct codes so the natural
  typed surface is the ratio itself. A downstream pipeline stage can
  read `fh.aspect_ratio()` and `fh.frame_rate()` alongside the §6.1.1
  colour-metadata accessors without breaking up the call chain — the
  two §6.2-packed nibbles surface through symmetric APIs. Two unit
  tests in `src/frame.rs`: all three named codes round-trip via
  `parse_frame` over a `write_frame_with_meta`-emitted header (with
  the typed accessor and `aspect_ratio_from_code` cross-checked); the
  unknown code 0 + reserved codes 4..=15 surface as outer-Option
  `None` via `parse_frame`, with the hand-built `FrameHeader` path
  additionally covering above-u4 values (16, 100, 255) that a
  constructed-by-hand struct could carry even though
  `parse_frame_header` masks them out. Completes the typed-accessor
  surface for every named §6.2 field.

- **Typed accessor `FrameHeader::frame_rate()` for the RDD 36 §6.2 /
  Table 4 `frame_rate_code` field.** The raw `frame_rate_code` u4
  stays on the struct (wire-level fidelity); the new accessor returns
  `Option<oxideav_core::Rational>` carrying the spec's exact symbolic
  fraction (e.g. `Rational::new(30_000, 1001)` for code 4, distinct
  from `Rational::new(30, 1)` for code 5) for each of the eleven
  named codes (1..=11), and `None` for the "unknown / unspecified"
  code 0 plus every reserved code in 12..=15. Unlike the
  colour-metadata accessors (`color_primaries_kind` /
  `matrix_coefficients_kind` / `transfer_characteristic_kind`) the
  returned type is the rate fraction itself rather than a named enum
  — Table 4 is a list of exact rates with no closer-grained naming,
  and `30000/1001` vs `30/1` are wire-distinct codes, so the natural
  typed surface is the rational. A downstream pipeline stage reading
  a parsed packet can forward `CodecParameters::frame_rate` along an
  `oxideav_core` graph straight off `fh.frame_rate()` without
  precision loss; the encoder side already does the inverse via
  `frame_rate_code_from_rational` when filling
  `FrameMeta::frame_rate_code` from a caller-supplied rate. Two unit
  tests in `src/frame.rs`: all eleven named codes round-trip via
  `parse_frame` over a `write_frame_with_meta`-emitted header, with
  the returned rational round-tripping back through
  `frame_rate_code_from_rational` to the on-wire u4; the unknown code
  0 + reserved codes 12..=15 surface as outer-Option `None` via
  `parse_frame`, with the hand-built `FrameHeader` path additionally
  covering above-u4 values that a constructed-by-hand struct could
  carry. Mirrors the proven `transfer_characteristic_kind()` /
  `matrix_coefficients_kind()` / `color_primaries_kind()` /
  `alpha_kind()` / `interlace_kind()` accessor shape — same
  outer-Option discriminant.

- **Typed accessor `FrameHeader::transfer_characteristic_kind()` for
  the RDD 36 §6.1.1 `transfer_characteristic` field.** New fieldless
  enum `TransferCharacteristic` names the three defined nonreserved
  codes (`Bt1886` = 1 — the BT.601 / BT.709 / BT.2020 OETF; `St2084`
  = 16 — the SMPTE ST 2084:2014 Inverse-EOTF, a.k.a. PQ; `Hlg` = 18 —
  the BT.2100-2 HLG Reference OETF) with `code()` for the on-the-wire
  byte. Unlike `color_primaries` and `matrix_coefficients`, the spec
  does not enumerate these in a Table — §6.1.1 spells out each OETF
  formula in prose and ends with the note that the nonreserved code
  numbers agree with Table 3 of ITU-T H.273. The raw
  `transfer_characteristic` u8 stays on the struct (wire-level
  fidelity); the new accessor returns
  `Option<TransferCharacteristic>` so downstream colour-management
  code can switch on the named variant without re-deriving §6.1.1 at
  every call site. Outer-Option `None` for the
  "unknown / unspecified" codes (0 and 2) plus every reserved code
  (`3..=15`, `17`, `19..=255`) preserves the wire-level distinction
  between "the stream pins ST 2084"
  (`Some(TransferCharacteristic::St2084)`) and "the stream did not
  pin a known transfer function" (`None`). Two unit tests in
  `src/frame.rs`: all three named codes round-trip via `parse_frame`
  over a `write_frame_with_meta`-emitted header, with the variant's
  `code()` round-tripping back to the on-wire byte; every other byte
  value `0..=255` surfaces as outer-Option `None`, exercised both via
  `parse_frame` and on a hand-built `FrameHeader`. Mirrors the proven
  `matrix_coefficients_kind()` / `color_primaries_kind()` /
  `alpha_kind()` accessor shape — same outer-Option discriminant,
  same `code()` round-trip property — so a consumer reading a parsed
  packet can call `fh.transfer_characteristic_kind()`,
  `fh.color_primaries_kind()`, and `fh.matrix_coefficients_kind()`
  in a single read.

- **Typed accessor `FrameHeader::matrix_coefficients_kind()` for the
  RDD 36 §6.1.1 Table 6 `matrix_coefficients` field.** The raw
  `matrix_coefficients` u8 stays on the struct (wire-level fidelity);
  the new accessor returns `Option<MatrixCoefficients>` so downstream
  code can switch on the named variant (`Bt709` / `Bt601` /
  `Bt2020Ncl`) without re-deriving Table 6 at every call site. The
  returned variant carries the `(K_R, K_G, K_B)` luma-coefficient
  triple via `MatrixCoefficients::luma_coefficients` so a Y'CbCr →
  R'G'B' conversion stage can evaluate the §6.1.1 derivation formulas
  straight off the accessor result. Outer-Option `None` for the
  "unknown / unspecified" codes (0 and 2) plus every reserved code
  (`[3, 4, 5, 7, 8, 10..=255]`) preserves the wire-level distinction
  between "the stream pins BT.709" (`Some(MatrixCoefficients::Bt709)`)
  and "the stream did not pin a known matrix" (`None`). Two unit
  tests in `src/frame.rs`: all three named codes round-trip via
  `parse_frame` over a `write_frame_with_meta`-emitted header, with
  the variant's `code()` round-tripping back to the on-wire byte and
  `luma_coefficients()` matching the direct enum-side call; every
  other byte value `0..=255` surfaces as outer-Option `None`,
  exercised both via `parse_frame` and on a hand-built `FrameHeader`.
  Mirrors the proven `color_primaries_kind()` / `interlace_kind()` /
  `alpha_kind()` accessor shape — same outer-Option discriminant,
  same `code()` round-trip property — so a consumer reading a parsed
  packet can call `fh.matrix_coefficients_kind()`,
  `fh.color_primaries_kind()`, and `fh.alpha_kind()` in a single
  read.

- **Typed accessor `FrameHeader::color_primaries_kind()` for the RDD 36
  §6.1.1 Table 5 `color_primaries` field.** The raw `color_primaries`
  u8 stays on the struct (wire-level fidelity); the new accessor
  returns `Option<ColorPrimaries>` so downstream code can switch on
  the named variant (`Bt709` / `Bt601_625` / `Bt601_525` / `Bt2020` /
  `DciP3` / `P3D65`) without re-deriving Table 5 at every call site.
  Outer-Option `None` for the "unknown / unspecified" codes (0 and 2)
  plus every reserved code (`[3, 4, 7, 8, 10, 13..=255]`) preserves
  the wire-level distinction between "the stream says BT.709"
  (`Some(ColorPrimaries::Bt709)`) and "the stream did not pin a known
  primary set" (`None`). Two unit tests in `src/frame.rs`: all six
  named codes round-trip via `parse_frame` over a `write_frame_with_meta`-
  emitted header, with the variant's `code()` round-tripping back to
  the on-wire byte; every other byte value `0..=255` surfaces as
  outer-Option `None`, exercised both via `parse_frame` and on a
  hand-built `FrameHeader`. Mirrors the proven `interlace_kind()` /
  `alpha_kind()` accessor shape — same outer-Option discriminant, same
  `code()` round-trip property — so a consumer reading a parsed packet
  can call `fh.color_primaries_kind()` and `fh.alpha_kind()` together
  without breaking up the read.

- **Typed accessor `FrameHeader::interlace_kind()` for the RDD 36
  §6.1.1 Table 2 `interlace_mode` field.** New fieldless enum
  `InterlaceMode` names the three defined u2 codes (`Progressive` = 0,
  `TopFieldFirst` = 1, `BottomFieldFirst` = 2) with `code()` for the
  on-the-wire byte and `is_interlaced()` for the `picture_count == 2`
  predicate. The accessor returns `Option<InterlaceMode>` mirroring
  the existing `alpha_kind` / color-metadata reverse-helper shape: a
  successfully-parsed header always lands on `Some(_)` (the parser
  rejects the reserved code `3` at read time per Table 2), and the
  `None` arm covers hand-built `FrameHeader` values that bypassed the
  parser. The standalone helper `interlace_mode_from_code(u8) ->
  Option<InterlaceMode>` is also exposed for callers consuming a raw
  u8 outside a parsed header. Three unit tests in `src/frame.rs`: all
  three named codes round-trip via `parse_frame` over a writer-emitted
  header (`picture_count()` agreement verified inline); the reverse
  helper surfaces `None` for code `3` and every byte above the u2
  width; and the byte-12 reserved encoding round-trips through
  `parse_frame_header`'s rejection path with the expected
  `interlace_mode 3` citation.

- **Typed accessor `FrameHeader::alpha_kind()` for the RDD 36 §6.1.1
  Table 7 `alpha_channel_type` field.** The raw `alpha_channel_type`
  u8 stays on the struct (wire-level fidelity); the new accessor
  returns `Option<AlphaChannelType>` so downstream code can switch on
  the named variant (`None` / `Bits8` / `Bits16`) without re-deriving
  Table 7 at every call site. Outer-Option `None` for reserved codes
  `3..=15` preserves the wire-level distinction between "no alpha"
  (which is `Some(AlphaChannelType::None)`) and "reserved code". Two
  unit tests in `src/frame.rs`: all three named codes round-trip via
  `parse_frame` over a writer-emitted header (chroma + bitstream
  version constraints from §6.4 verified inline); reserved codes
  `3..=15` surface as outer-Option `None`.

- **Decoder-side reverse helpers for RDD 36 §6.1.1 Tables 5, 6, and 7
  (`color_primaries_from_code`, `matrix_coefficients_from_code`,
  `alpha_channel_type_from_code`).** Companion to the round-227
  reverse helpers for Tables 3 + 4 — the encoder writes the raw u8
  color-metadata bytes through `write_frame_with_meta`, the decoder's
  `parse_frame_header` returns them verbatim, but the named-variant
  reverse mapping was previously left to the caller. Three new
  fieldless enums make the mapping cheap at the call site:
  `ColorPrimaries` (named variants `Bt709` / `Bt601_625` /
  `Bt601_525` / `Bt2020` / `DciP3` / `P3D65` for nonreserved codes
  1, 5, 6, 9, 11, 12 of Table 5), `MatrixCoefficients` (`Bt709` /
  `Bt601` / `Bt2020Ncl` for nonreserved codes 1, 6, 9 of Table 6,
  plus `luma_coefficients()` returning the K_R / K_G / K_B triple
  the §6.1.1 derivation `E'_Y = K_R · E'_R + K_G · E'_G + K_B · E'_B`
  expects, in the spec's exact decimals), and `AlphaChannelType`
  (`None` / `Bits8` / `Bits16` for codes 0, 1, 2 of Table 7, plus a
  `has_alpha()` predicate mirroring the §5.3 slice parser's
  `alpha_channel_type != 0` guard). Reserved + "unknown" codes
  surface as outer-Option `None` (Tables 5, 6 codes 0 and 2 = unknown;
  Tables 5, 6, 7 each have their own reserved range) — the
  discriminant is the wire-level distinction between "the stream said
  unknown" and "the stream pinned BT.2020". Forward + reverse halves
  are symmetric for every named code via `code()` round-trip tests
  (guards a typo that swaps two table arms). 12 unit tests + 2
  integration tests in `tests/frame_meta.rs` (BT.709 SDR profile +
  BT.2020 / SMPTE ST 2084 PQ HDR profile, each driving a real packet
  through the high-level `Encoder` trait, parsing back through
  `parse_frame`, and recovering named variants via the helpers).
  `transfer_characteristic` doesn't get an enum because §6.1.1 names
  the formulae only for codes 1 / 16 / 18 inline (no Table), so the
  byte stays exposed verbatim on `FrameMeta`. No external library
  consulted (clean-room, RDD 36 §6.1.1 / Tables 5, 6, 7 only).

- **Decoder-side reverse helpers for RDD 36 §6.2 Tables 3 and 4
  (`rational_from_frame_rate_code`, `aspect_ratio_from_code`).** The
  forward `frame_rate_code_from_rational` (encoder side) has shipped
  since the FrameMeta round; the reverse direction was previously
  left to the caller. Downstream pipeline code reading a decoded
  ProRes packet — or any consumer parsing a frame header via
  `frame::parse_frame` — now resolves the parsed u4 `frame_rate_code`
  and `aspect_ratio_information` to an `oxideav_core::Rational` in
  the spec's exact symbolic form (e.g. code 4 → `30000/1001`, not
  reduced or float-rounded), with `None` for the "unknown" code 0
  and the reserved code ranges (12..=15 for Table 4, 4..=15 for
  Table 3). The Option discriminant is the wire-level distinction
  between "the stream says rate unknown" and "the stream pins 24
  fps". The forward + reverse halves are symmetric: every named
  Table 4 code round-trips structurally through both helpers (an
  `assert_eq!` in
  `frame::tests::rational_from_frame_rate_code_table_4_round_trip`
  defends against a typo that splits the two tables). Three new
  integration tests in `tests/frame_meta.rs` drive a real encoded
  packet through the high-level `Encoder` trait, parse it back
  through `parse_frame`, and recover the source `Rational` via the
  new helpers — covering the derived-rate path (`Rational::new(30_000,
  1001)` → code 4 → `30000/1001`), the explicit-meta path (16:9 + 60
  fps), and the default-meta anti-coverage (every meta field 0 must
  surface as `None`, not `Some(rate)`). 6 unit tests + 3 integration
  tests; no external library consulted (clean-room, RDD 36 §6.2 /
  Tables 3 + 4 only).

- **Encoder-output SHA-256 lockstep pin extended onto the 10-bit and
  12-bit forward level-shift paths (RDD 36 §7.5.1, encoder side).** The
  existing encoder SHA pins all hashed the `BitDepth::Eight`
  `read_sample` arm (`v = s * 2 - 256`). The two deeper-bit arms run
  distinct arithmetic — `v = s / 2 - 256` for 10-bit and
  `v = s / 8 - 256` for 12-bit — and feed the same DCT / quant /
  entropy pipeline, but were only validated by cross-decode PSNR / self
  round-trip, not by a byte-level wire pin. This round adds four pins
  via `encode_frame_with_depth` against deterministic synthetic 10-bit
  and 12-bit inputs (pure function of `(i, j)`, packed little-endian
  u16 inside the legal sample range so the high-bit mask in
  `read_sample` is exercised): `apcn` at 10-bit + 12-bit (4:2:2 grid,
  the broadcast canonical interop target — yuv422p10le / yuv422p12le),
  and `ap4h` at 10-bit + 12-bit (the §7.4 doubled 4:4:4 chroma grid;
  12-bit is ffmpeg's native ap4h sample depth). Each pin is followed
  by a `decode_packet_with_depth()` round-trip with bit-depth-aware
  Y-plane stride check (1 byte/sample at 8-bit vs 2 bytes/sample at
  10/12-bit per the `LE u16` packing), and an `assert_ne!` against the
  matching 8-bit / 10-bit pin guards against silent depth-flip
  regressions (e.g. the 10-bit divisor being applied to a 12-bit input,
  or `read_sample` accidentally reading only the low byte of a 16-bit
  sample). Synthetic patterns are deliberately *not* a `s_10 = 4 s_8` /
  `s_12 = 16 s_8` scaling of the 8-bit pattern, because the §7.5.1
  level-shift exactly cancels that scaling and would collide the wire
  bytes across depths; the 10-bit and 12-bit inputs instead use
  distinct gradient slopes + offsets so every pin pegs a unique byte
  stream. 4 new tests; no external encoder consulted (clean-room,
  RDD 36 §7.5.1 only).
- **Encoder-output SHA-256 lockstep pin across every public encoder
  free-function entry point (RDD 36 §5.1 + §5.2 + §5.3 + §6.2 +
  §7.1.1 + §7.1.2 + §7.3 + §7.4 + §7.5.3).** Companion to the existing
  decoder-output SHA pins (`tests/progressive_decode_sha.rs` +
  `tests/interlaced_decode_sha{,_128x128}.rs`): those hash bytes the
  decoder *produces*, this hashes bytes the **encoder** produces. A
  fixed 128×64 deterministic synthetic input — pure function of `(i, j)`
  and chroma subsampling, no fixture file — is driven through
  `encode_frame` (apco / apcs / apcn / apch / ap4h / ap4x at default
  `quantization_index`), `encode_frame_with_alpha` (ap4h + 8-bit alpha
  exercises §5.3.3 + §7.1.2 `scanned_alpha()` tail-of-slice emission),
  `encode_frame_interlaced` (apcn TFF + BFF exercises §5.1 two-picture
  walker + §6.1.1 Table 2 `interlace_mode` byte + §7.5.3 field
  splitting), and `encode_frame_with_qmats` (ap4h with
  `QuantMatrices::perceptual_for_profile` exercises the 148-byte
  frame_header path with `load_luma_qmat = load_chroma_qmat = 1`). Each
  pinned constant is the hex SHA-256 of the bytes returned from this
  crate's own encoder run; companion `decode_packet_with_depth()` call
  catches a SHA-only flipper (encoder change that mints different bytes
  but is internally consistent with a matched decoder change), and
  TFF≠BFF + flat≠perceptual `assert_ne!` lines catch silent regressions
  where the encoder ignores an interlace or matrix flag. Local
  FIPS 180-4 §B.1 / §B.2 SHA-256 self-check (empty / `abc` /
  56-character chunk-spanning vector) guards against typos in the K
  constants or round equations that would mask a real encoder
  regression. 10 pins + 1 self-check = 11 new tests; no external
  encoder consulted (clean-room).
- **Decoder-output SHA-256 pin on BOTH frames of the small in-tree
  interlaced 128×128 apcn fixture (RDD 36 §5.1 + §6.2 Table 2 +
  §7.5.3).** Companion to the existing 1920×1080 interlaced pin in
  `tests/interlaced_decode_sha.rs` (frame 0 only of `interlaced-tff` /
  `pal-1080i50`) and to the per-field PSNR test in
  `tests/docs_corpus.rs::corpus_interlaced_tff_128x128_apcn_per_field_psnr`.
  The new `tests/interlaced_decode_sha_128x128.rs` decodes both frames
  of `docs/video/prores/fixtures/interlaced-tff-128x128-apcn/input.mov`
  as `yuv422p10le` (`65 536` bytes per frame) and pins three separate
  SHAs: frame 0, frame 1, and the concatenated `frame0 ‖ frame1` byte
  stream (`131 072` bytes — matches the scope of the fixture's
  `expected.yuv.sha256` manifest so the reference fixed-point IDCT SHA
  is read from the manifest and reported alongside ours, keeping the
  ~1-LSB float vs fixed-point IDCT divergence permitted by §7.4
  visible). The two per-frame pins MUST differ — the synthetic
  `testsrc` source's second second differs from the first, so a
  regression where the §5.1 multi-picture walker silently re-decodes
  frame 0 twice surfaces here as a SHA collision (asserted by
  `assert_ne!`). 259 → 263 tests (+4: 3 fixture pins + 1 SHA self-check
  against FIPS 180-4 §B.1 / §B.2). Promotes the prior PSNR-only
  coverage of the 128×128 fixture from "the decoded fields' MSE stayed
  under threshold" into "the decoder emitted exactly these bytes" on
  both frames, catching a same-PSNR byte shift the field-PSNR check
  cannot.

- **Decoder-output SHA-256 pin on the seven progressive 1080p / 720p
  corpus fixtures (RDD 36 §5.1 + §5.3 + §7.2 Figure 4 + §7.5.1).**
  Companion to the existing interlaced SHA pin in
  `tests/interlaced_decode_sha.rs`: a new `tests/progressive_decode_sha.rs`
  decodes frame 0 of each progressive corpus fixture that ships an
  `expected.yuv.sha256` sidecar — `proxy-1280x720` (apco, yuv422p10le),
  `lt-1280x720` (apcs, yuv422p10le), `sq-1920x1080` (apcn,
  yuv422p10le, canonical 1020-slice layout), `hq-1920x1080` (apch,
  yuv422p10le, high-rate quant tier), `4444-1920x1080` (ap4h,
  yuv444p10le, exercises §7.4 4:4:4 chroma-block doubling),
  `4444xq-1920x1080` (ap4x, yuv444p10le, version=1 XQ quant range),
  and `4444-with-alpha` (ap4h with `alpha_channel_type = 2`, 4 output
  planes via §5.3.3 + §7.1.2). Each test hashes the concatenated
  Y/Cb/Cr (+A) byte stream and asserts the SHA matches a per-fixture
  float-IDCT constant — locking down the §5.1 single-picture frame
  container, §5.3 default 8-MBs-per-slice slice walker, §7.2 Figure
  4 progressive scan, §7.4 IDCT scaling, and §7.5.1 component →
  pixel-sample mapping in one test per profile. The reference
  (fixed-point) SHA is read from each fixture's manifest and reported
  in the test log alongside ours so the permitted ~1-LSB float vs
  fixed-point IDCT divergence (RDD 36 §7.4) stays visible without
  flipping the test red. A FIPS 180-4 §B.1/§B.2 SHA-256 self-check
  is duplicated inside the binary for the same anti-typo guard the
  interlaced test uses. 251 → 259 tests (+8: 7 fixture pins + 1
  SHA self-check). Promotes the prior `DecodesCleanly`-only coverage
  for these fixtures in `tests/docs_corpus.rs` from "the decoder
  didn't error" into "the decoder emitted exactly these bytes".

- **Decoder-output SHA-256 pin on the two 1920×1080 interlaced
  fixtures (RDD 36 §5.1 + §6.2 Table 2 + §7.5.3).** Replaces the prior
  `DecodesCleanly`-only coverage of `pal-1080i50` and `interlaced-tff`
  with a byte-level pin of the in-tree decoder's Y/Cb/Cr output for
  frame 0 (`8 294 400` bytes of `yuv422p10le`), so any future
  regression to the multi-picture frame walker, the field-row
  deinterleave, the slice walker, or the IDCT path flips the test red
  instead of silently shifting decode output. Both fixtures must hash
  to the same value (they share the apcn elementary bitstream wrapped
  in differing MOV `moov` metadata) — a cross-fixture identity check
  catches container state leaking into the elementary decoder. The
  pin is the float-IDCT SHA; each fixture's `expected.yuv.sha256`
  fixed-point reference SHA is read from the manifest and reported in
  the test log alongside ours, so the ~1-LSB IDCT divergence
  permitted by RDD 36 §7.4 stays visible. New test file
  `tests/interlaced_decode_sha.rs` (4 tests including a FIPS 180-4
  §B.1/§B.2 self-check of the test-side SHA-256). 247 → 251 tests.

## [0.0.9](https://github.com/OxideAV/oxideav-prores/compare/v0.0.8...v0.0.9) - 2026-05-29

### Other

- constant-block forward DCT fast path on the encode hot loop (RDD 36 §7.4)
- 3rd target parse_headers — direct RDD 36 header-parser harness
- refuse frame_size < 8 to fix fuzz-discovered panic (RDD 36 §5.1)
- DC-only IDCT fast path on the decode hot loop (RDD 36 §7.4)
- standalone driver + round-161 baseline (encode/decode/roundtrip/interlaced)
- cargo-fuzz decode harness (panic-free, 2 targets, daily 30-min)
- ffmpeg cross-decode acceptance for the profile-aware perceptual quant matrices
- Profile-aware perceptual quant-matrix preset (RDD 36 §7.3 + JPEG K.1/K.2)
- Criterion encode hot-path benchmark (6 profiles + 10-bit + interlaced)
- Criterion decode hot-path benchmark (apcn / ap4h / 10-bit)
- configurable mbs_per_slice knob (RDD 36 §5.3)
- ffmpeg cross-decode acceptance for the progressive 4:4:4 (no-alpha) path
- ffmpeg cross-decode tests for the progressive 4:2:2 encoder
- per-field PSNR test on a small in-tree interlaced TFF fixture
- skip notes.md presence check when docs corpus is absent
- detect ProRes RAW (aprn/aprh) and refuse it cleanly
- EncoderConfig::with_interlace_mode — interlaced encode via the Encoder trait
- ffmpeg cross-decode acceptance for the progressive 4444+alpha path
- interlaced 4444+alpha ffmpeg cross-decode acceptance
- 10-bit interlaced ffmpeg cross-decode acceptance
- ffmpeg cross-decode acceptance for the interlaced path
- enforce RDD 36 §6.4 + §6.1.1 'shall refuse' clauses
- EncoderConfig::with_profile() — explicit profile override + multi-frame rate-control test

### Added

- **ffmpeg cross-decode acceptance for the configurable
  macroblocks-per-slice knob (RDD 36 §5.3).** Six new tests in
  `tests/ffmpeg_cross_decode.rs` validate that bitstreams emitted by
  `make_encoder_with_config(... with_mbs_per_slice(m))` +
  `send_frame` / `receive_packet` decode cleanly through ffmpeg's stock
  `prores_ks` decoder at every legal `mbs_per_slice` value from the set
  `{1, 2, 4, 8}` — the full range representable by the picture header's
  2-bit `log2_desired_slice_size_in_mb` field. The new driver
  `cross_decode_progressive_422_mbs_per_slice` mirrors the existing
  default-layout drivers but drives the high-level `Encoder` trait
  through `make_encoder_with_config` (registry-equivalent construction
  path), patches the resulting packet into an ffmpeg-generated
  progressive 4:2:2 template MOV, decodes it via ffmpeg to raw
  `yuv422p10le`, and scores luma PSNR. Each case also asserts
  `interlace_mode == 0`, `picture_count == 1`, `alpha_channel_type == 0`,
  and `picture_header.log2_desired_slice_size_in_mb == log2(m)` —
  the last check proves the `with_mbs_per_slice` builder threaded
  through `make_encoder_with_config` → `ProResEncoder` →
  `picture_header` instead of silently defaulting to the 8-MB layout.
  Coverage: Standard (apcn) at every legal value (`{1, 2, 4, 8}`,
  4 cases) + HQ (apch) at the `{1, 8}` extremes (lowest profile-default
  qi in the 4:2:2 tier; stresses the entropy coder more than apcn).
  Fixed at 128×48 (8 MBs / row at the 16-px macroblock side of §5.3)
  so every legal value subdivides the row into a different slice count:
  `8 → 1 slice/row, 4 → 2, 2 → 4, 1 → 8`. Measured **58.85-63.93 dB**
  luma PSNR across all 6 cases, well above the 40 dB acceptance bar.
  Packet sizes grow monotonically as `mbs_per_slice` shrinks (apcn:
  6708 → 6777 → 6902 → 7106 bytes from 8 → 4 → 2 → 1 MBs/slice; ~6%
  total range), matching the per-slice-header amortisation cost. A
  left-half vs right-half luma-sum check on the decoded plane catches
  slice-misordering regressions that per-slice PSNR would mask. Closes
  the r170 follow-up tail: previously the existing `tests/mbs_per_slice.rs`
  covered self-roundtrip + picture-header field round-trip + packet-size
  monotonicity, and `tests/ffmpeg_cross_decode.rs` covered cross-decode
  acceptance only at the default 8-MB layout (every other test in that
  file uses the default).

- **Constant-block forward DCT fast path on the encode hot loop (RDD 36
  §7.4).** Two new entry points in [`dct`]: `is_constant_block(&[f32;
  64]) -> bool` and `fdct8x8_constant(&mut [f32; 64])`. When every
  sample of an 8x8 input block is bit-identical — common on
  boundary-clamp pad blocks (RDD 36 §7.5.1 padding fills a partial MB
  row by replicating the last sample), large flat areas at high quant
  indices, and the smooth regions of synthetic gradients — the general
  forward DCT's 64 × 16 multiply-adds collapse to one multiply + 63
  stores: with the cosine basis used by [`dct::fdct8x8`] (`t[0][n] =
  1/(2·√2)`, and `sum_n cos((2n+1) k π / 16) = 0` for `k > 0`), a
  constant-block input produces a single DC coefficient of `8 * v` with
  all 63 AC coefficients exactly zero. The encoder's only IDCT call
  site ([`encoder::encode_block`]) probes `is_constant_block` on the
  freshly read-and-level-shifted f32 block and dispatches to the fast
  path when it returns `true`; otherwise the textbook
  [`dct::fdct8x8`] runs unchanged. Symmetric with the round-185
  [`dct::idct8x8_dc_only`] decoder fast path: `fdct8x8_constant ->
  quantise -> dequantise -> idct8x8_dc_only` round-trips bit-exact for
  every byte value tested (`encoder::tests::encode_block_constant_input_matches_general_path`,
  `dct::tests::fdct_constant_matches_general_fdct`,
  `dct::tests::fdct_constant_idct_dc_only_round_trip_is_identity`).
  Additional integration regression
  `encoder::tests::constant_flat_frame_decodes_pixel_exact_at_hq`
  drives a 64x48 flat-value-`v` frame at HQ (qi=2) through the full
  encode → decode round-trip and asserts every Y-plane byte equals `v`
  for `v ∈ {16, 64, 128, 200, 235}`, end-to-end coverage of the fast
  path on a realistic frame shape. The 240+ existing tests continue
  to pass unchanged; the path is purely additive — non-constant blocks
  still go through the textbook DCT, so PSNR and bit-streams are
  byte-identical on all measured fixtures.

- **Third `cargo-fuzz` target: `parse_headers`.** Drives independent
  input slices into all four public RDD-36 header parsers in
  [`frame`] — [`frame::parse_frame`] (§5.1 outer framing),
  [`frame::parse_frame_header`] (§6.1.1 frame_header + optional
  64-byte luma + chroma quant matrices), [`frame::parse_picture_header`]
  (§6.3 picture_header), and [`frame::parse_slice_header`] (§5.3
  slice_header, both with-alpha and no-alpha shapes). These entry
  points are reachable from any caller that bypasses the top-level
  decode path (e.g. a sample-bytes inspector) and are far cheaper to
  drive than the full decode chain, so libFuzzer can explore the
  header arithmetic and quant-matrix loading branches at a higher
  rate per second than the existing `decode_packet` /
  `decode_packet_with_depth` harnesses. A 30-second local run
  reached 186 cov / 240 ft over 11.8 M executions with no panics;
  the scheduled `.github/workflows/fuzz.yml` 30-minute budget is now
  split across all three targets. The first byte of the input picks
  a rotation seed for the slice split, and bit 0 of the second byte
  picks the `has_alpha` flag for `parse_slice_header`, so libFuzzer
  can steer mutations into all four parsers in a single iteration.

### Fixed

- **Decoder no longer panics on `frame_size < 8`.** RDD 36 §5.1's
  `frame_size` field is the total size of the frame() unit
  **including** the 4-byte size field and the 4-byte 'icpf' magic, so
  a conforming value is always at least 8. `parse_frame` already
  refused `frame_size > data.len()` but failed to refuse `frame_size <
  8`, causing the subsequent `&frame_data[8..]` slice to panic. The
  2026-05-28 scheduled `cargo-fuzz` run caught this on the
  `decode_packet` and `decode_packet_with_depth` harnesses. Fixed by
  adding an explicit `frame_size >= 8` check that returns
  `Error::invalid("prores: frame_size below the 8-byte size+magic
  prefix")`. Regression test `rejects_frame_size_below_eight_bytes`
  in `tests/spec_validation.rs` covers every value `0..=7` for the
  size field while keeping the buffer large enough to avoid the
  unrelated truncation early-out.

### Added

- **DC-only IDCT fast path on the decode hot loop (RDD 36 §7.4).** Two
  new entry points in [`dct`]: `is_dc_only(&[f32; 64]) -> bool` and
  `idct8x8_dc_only(&mut [f32; 64])`. When every AC coefficient of a
  dequantised block is exactly zero — common on smooth areas, especially
  at higher quantisation indices — the general IDCT's 64 × 16
  multiply-adds collapse to one multiply + 64 stores: with the cosine
  basis used by [`dct::idct8x8`] (`t[0][n] = 1/(2·√2)`), a DC-only block
  reconstructs to a constant plane of `block[0] / 8`. The decoder's
  three IDCT call sites (luma + Cb + Cr) probe `is_dc_only` on the
  dequantised f32 block and dispatch to the fast path when it returns
  true; the slow path is unchanged when any AC coefficient survives
  quantisation. Bit-equivalence with the general loop is asserted at
  the unit-test level (`idct_dc_only_matches_general_idct` across eight
  DC values spanning the level-shifted ±2048 range) and at the
  fixture-corpus level (every PSNR / mean-abs-error assertion in
  `tests/docs_corpus.rs` continues to pass on the real Apple- and
  ffmpeg-encoded streams). No spec deviation: §7.4 specifies the IDCT
  output, not the algorithm.

- **Daily `cargo-fuzz` decode harness (panic-free).** A new `fuzz/`
  sub-package (its own `[workspace]`, sibling to the umbrella) ships
  two libFuzzer targets that feed arbitrary attacker-controlled bytes
  through ProRes's public single-shot decode entry points:
  * `decode_packet` — drives [`decoder::decode_packet`] over the full
    RDD 36 §5.1 frame() outer framing, §6.1.1 frame_header() (with
    `shall refuse` checks for `bitstream_version > 1`, reserved
    interlace_mode 3, v0 stream constraints on chroma_format /
    alpha_channel_type, qmat entries outside `2..=63`), §6.3
    picture_header() + slice_table(), §5.3 + §7.1.1 run/level/sign
    coefficient coder, §7.1.2 + Table 12-14 alpha run-length VLC for
    ap4h / ap4x, and the §5.1 ProRes RAW (`aprn` / `aprh`) refusal
    path.
  * `decode_packet_with_depth` — exercises
    [`decoder::decode_packet_with_depth`]'s caller-supplied
    `(BitDepth, ChromaFormat)` output formatter (RDD 36 §7.5.1 level
    shifts for `b = 8 / 10 / 12`). The output tags are derived from the
    input's own first byte so libFuzzer steers across all six (depth ×
    chroma) combinations.
  Both harnesses peek at the wire-stream width / height (bytes 16..18
  and 18..20, BE u16) and bail out if `width × height` exceeds 65 536
  pixels so libFuzzer doesn't waste cycles on inputs the upstream OOM
  cap (`MAX_DECODED_PIXELS = 32_768²`) would reject anyway. The harness
  contract is purely "return a `Result` rather than panic / integer-
  overflow / index out of bounds / allocate an attacker-controlled
  buffer". The 30-minute daily budget is scheduled under
  `.github/workflows/fuzz.yml` (cron `17 6 * * *` UTC), splitting the
  budget across the two targets via the org reusable workflow.

- **ffmpeg cross-decode acceptance for the profile-aware perceptual
  quant matrices (RDD 36 §7.3).** Eight new tests in
  `tests/ffmpeg_cross_decode.rs` validate that bitstreams emitted by
  `encode_frame_with_qmats(..., QuantMatrices::perceptual_for_profile(p))`
  decode cleanly through ffmpeg's stock `prores` / `prores_ks` decoder
  for every profile. Two new driver helpers
  (`cross_decode_progressive_422_perceptual` /
  `cross_decode_progressive_444_perceptual`) mirror the existing flat-
  matrix drivers but route through the explicit-qmats encode path,
  patch the resulting packet into an ffmpeg-generated template MOV,
  decode it via ffmpeg to raw YUV, and score luma PSNR at the decoder's
  native depth (10-bit for 4:2:2, 12-bit for 4:4:4). The drivers add a
  `frame_header_size == 148` sanity assertion + per-plane
  `luma_qmat` / `chroma_qmat` field round-trip check on every packet
  to guard the `perceptual_for_profile_not_default_for_any_profile`
  invariant — the 4444 XQ blend (1/8 perceptual + 7/8 flat) sits
  closest to flat yet must still trigger the loaded-qmats header path.
  Coverage: Proxy / LT / Standard / HQ all at 8-bit 64×48 (4 cases);
  HQ also at 10-bit (genuine §7.5.1 b=10 level shift through the
  loaded-qmat path); 4444 / 4444 XQ at 8-bit; 4444 also at 12-bit
  (ffmpeg's ap4h/ap4x native depth, exercising the b=12 level shift on
  the 4:4:4 grid). Measured 58.01–63.84 dB luma PSNR across the eight
  cases — comfortably above the 35 dB bar the perceptual matrices give
  up vs. the flat default's PSNR-optimality. Closes the r144 follow-up
  tail: the previous `tests/perceptual_quant.rs::ffmpeg_cross_decodes_perceptual_matrices`
  case covered only the single non-blended `QuantMatrices::perceptual()`
  matrix on the Standard profile; this round adds per-profile blended-
  matrix cross-decode coverage for every supported profile.

- **Profile-aware perceptual quantisation matrix preset (RDD 36 §7.3
  + ISO/IEC 10918-1 Annex K Tables K.1 / K.2).** New constructor
  `QuantMatrices::perceptual_for_profile(Profile)` blends the
  JPEG-derived perceptual matrix with the spec's flat all-4s default
  in proportion to each profile's `default_quant_index` (blend =
  `default_quant_index / 8`): Proxy → full JPEG perceptual matrix
  (matches `QuantMatrices::perceptual()`); 4444 XQ → 1/8 perceptual +
  7/8 flat (HF nearly preserved). Per-weight formula is
  `clamp(round((8 - qi) * 4 + qi * W_jpeg[k]) / 8, 2, 63)` with the
  RDD 36 §7.3 weight-range clamp at the corners. Companion factory
  `EncoderConfig::perceptual_for_profile(Profile)` packages the
  blended matrix with an explicit profile pin so the requested
  quality tier is honoured regardless of the `bit_rate` heuristic in
  `pick_profile`. Five new unit tests in `quant::tests` cover the
  Proxy-equals-perceptual fixed point, all-profile weight-range
  validity, monotonic HF-weight ordering across the six profiles, the
  4444 XQ matrix's distance bias toward flat, and the no-profile-
  collapses-to-default invariant (otherwise the encoder would emit
  `load_*_qmat = 0` and the preset would be a silent no-op). Seven
  new integration tests in `tests/perceptual_profile.rs` cover
  end-to-end decodability + Y-PSNR floor for every profile, full
  frame-header roundtrip of the blended matrices via `parse_frame`,
  profile pinning that beats the bit_rate heuristic (4444 XQ at
  100 Mbit/s), chroma-mismatch rejection (HQ ↔ Yuv444P), matched-qi
  quality-tier ordering (HQ-blend Y-PSNR ≥ Proxy-blend; Proxy-blend
  packet ≤ HQ-blend packet), and byte-identical fallback when the
  caller asks for the flat preset explicitly. Closes the workspace-
  README "lacks profile-aware quant-matrix selection" tail. Follow-up:
  ffmpeg cross-decode acceptance for the blended matrices across all
  six profiles (the existing perceptual_quant.rs ffmpeg case covers
  only the single non-blended `QuantMatrices::perceptual()` matrix).

- **Criterion decode benchmark (`benches/decode.rs`).** Benches the
  decode hot path on three representative single-frame inputs — a 4:2:2
  8-bit Standard (`apcn`) frame, a 4:4:4 8-bit ProRes 4444 (`ap4h`)
  frame, and a 4:2:2 10-bit frame decoded to packed-LE `Yuv422P10Le`.
  Inputs are synthesized in-process via this crate's own encoder (no
  external fixtures); the encode cost is paid once at setup and excluded
  from the measured region. `criterion` is a `[dev-dependencies]` entry
  only — no runtime dependency added. Baseline numbers (128×96 frame,
  single machine) are recorded in the README "Performance" section.
  Run with `cargo bench --bench decode`.

- **Criterion encode benchmark (`benches/encode.rs`).** Benches the
  encode hot path across all six RDD 36 profiles (`apco`/`apcs`/`apcn`/
  `apch` on 8-bit 4:2:2 input, `ap4h`/`ap4x` on 8-bit 4:4:4), each at
  its default `quantization_index`, plus a 10-bit 4:2:2 Standard case
  and an interlaced (top-field-first) Standard case (two field pictures
  per §7.5.3). Drives the public `encode_frame_with_depth` /
  `encode_frame_interlaced` standalone API on an in-process synthetic
  128×96 gradient (no external fixtures). `criterion` is already a
  `[dev-dependencies]` entry — no runtime dependency added. Baseline
  numbers are recorded in the README "Performance" section. Run with
  `cargo bench --bench encode`.

- **Configurable macroblocks-per-slice encoder knob (RDD 36 §5.3).**
  A new `EncoderConfig::mbs_per_slice: Option<u8>` field (with
  `EncoderConfig::with_mbs_per_slice(u8)` builder, `DEFAULT_MBS_PER_SLICE`
  constant, and `mbs_per_slice_to_log2(u8) -> Result<u8>` helper)
  lets the caller pick `{1, 2, 4, 8}` MBs per slice — the full set
  representable by the picture header's two-bit
  `log2_desired_slice_size_in_mb` field. The default (`None`) keeps
  the historical 8-MB layout that matches every fixture committed
  under `docs/video/prores/fixtures/` and is byte-identical to an
  explicit `with_mbs_per_slice(DEFAULT_MBS_PER_SLICE)` call (no
  change to existing encoded bytes). Non-power-of-two or out-of-range
  values (`0`, `3`, `5`, `6`, `7`, `9`, `16`, …) are rejected at
  `make_encoder_with_config` time, not silently clamped. The choice
  flows into `picture_header.log2_desired_slice_size_in_mb` so any
  RDD 36 decoder (including this crate's own) rebuilds the per-row
  template via `frame::compute_slice_sizes`. Lowering the value
  subdivides each macroblock row into more, smaller slices for
  finer error resilience at modest cost: a 128x64 4:2:2 synthetic
  source grows from 5948 B (8 MBs/slice) to 6040 B (4) -> 6176 B (2)
  -> 6247 B (1), a 5.0 % packet-size delta across the full range
  (`tests/mbs_per_slice.rs::packet_size_monotonic_in_slice_count`).
  ffmpeg's `prores_ks` exposes the same knob through
  `-mbs_per_slice {1,2,4,8}`. Nine new tests in
  `tests/mbs_per_slice.rs` cover the default value
  (`DEFAULT_MBS_PER_SLICE == 8`), the log2-conversion helper,
  picture-header field round-trip across all four legal values,
  rejection of the eight illegal values, end-to-end self-roundtrip
  with a 38 dB luma PSNR floor at every legal width, packet-size
  monotonicity across the full `{1, 2, 4, 8}` range, byte-identity
  of the default path vs. explicit-8, builder field round-trip, and
  the smallest-slice configuration (`mbs_per_slice == 1` on an 8x4
  MB picture emits 32 slices and still decodes cleanly). Follow-up:
  cross-decode acceptance through ffmpeg's `prores_ks` decoder for
  every value — the existing `tests/ffmpeg_cross_decode.rs` covers
  only the default 8-MB layout.

- **Black-box ffmpeg cross-decode acceptance tests for the progressive
  4:4:4 encoder without alpha (ap4h / ap4x).** The plain 4:4:4 forward
  path — a single progressive 4:4:4 picture (`ChromaFormat::Y444`,
  `interlace_mode == 0`, `alpha_channel_type == 0`, §7.2 Figure 4 block
  scan) emitted by `encode_frame_with_depth` and decoded by ffmpeg's
  `prores_ks` decoder — previously had no cross-decode test: the
  existing 4:4:4 coverage drove the 4444 + alpha entry point
  (`encode_frame_with_alpha(... Some(AlphaChannelType::Sixteen))`),
  leaving the mainstream no-alpha 4:4:4 path validated only by
  self-roundtrip. Nine new cases in `tests/ffmpeg_cross_decode.rs`
  close that gap across both 4444 profiles (ap4h + ap4x) and all
  three spec bit depths (8 / 10 / 12-bit). The 10- and 12-bit cases
  feed a genuine high-bit-depth source (LE u16 samples bounded by the
  depth) so `read_sample`'s `BitDepth::Ten` / `BitDepth::Twelve`
  branches (RDD 36 §7.5.1 level shift `v = s / 2^(b-9) − 256`) are
  exercised through the 4:4:4 path against the reference decoder. The
  4:4:4 chroma planes are emitted at full luma resolution
  (`ChromaFormat::Y444` — twice the chroma macroblock grid of the
  4:2:2 cases) which exercises the §7.2 progressive block scan with
  the deeper chroma slice payload that 4:2:2 cannot reach. ffmpeg's
  ap4h/ap4x no-alpha 4:4:4 decode path is 12-bit internally, so all
  cases compare at 12-bit (8-bit source upshifted `<< 4`, 10-bit
  upshifted `<< 2`, 12-bit as-is); a left-dark → right-bright luma
  ramp + left/right-sum assertion guards against a transposed /
  mis-scanned 4:4:4 picture. Measured **64.74-64.97 dB** luma PSNR
  across all 9 cases (64×48 + 128×96 grids) — comfortably above the
  40 dB acceptance bar. Each case re-checks `interlace_mode == 0`,
  `picture_count == 1`, `alpha_channel_type == 0`, and
  `chroma_format == ChromaFormat::Y444`. Skips gracefully when ffmpeg
  is absent.

- **Black-box ffmpeg cross-decode acceptance tests for the progressive
  4:2:2 encoder (apco / apcs / apcn / apch).** The mainstream ProRes
  forward path — a single progressive 4:2:2 picture
  (`interlace_mode == 0`, §7.2 Figure 4 block scan) emitted by
  `encode_frame_with_depth` and decoded by ffmpeg's `prores` decoder —
  previously had no cross-decode test: it was only ever validated by
  self-roundtrip and by the opposite direction (ffmpeg-encoded → our
  decoder). Eleven new cases in `tests/ffmpeg_cross_decode.rs` close
  that gap across all four base profiles and all three spec bit depths
  (8 / 10 / 12-bit). The 10- and 12-bit cases feed a genuine
  high-bit-depth source (LE u16 samples bounded by the depth) so
  `read_sample`'s `BitDepth::Ten` / `BitDepth::Twelve` branches
  (RDD 36 §7.5.1 level shift `v = s / 2^(b-9) - 256`) are exercised
  against the reference decoder, not an 8-bit value zero-padded into
  16-bit storage. ffmpeg's 4:2:2 decode path is 10-bit internally, so
  all cases compare at 10-bit (8-bit source upshifted `<< 2`, 12-bit
  source downshifted `>> 2`); a left-dark → right-bright luma ramp +
  left/right-sum assertion guards against a transposed / mis-scanned
  picture. Measured **62.4–64.2 dB** luma PSNR, far above the 40 dB
  acceptance bar. Skips gracefully when ffmpeg is absent.

- **In-tree interlaced 4:2:2 10-bit decode regression fixture with
  per-field PSNR scoring.** A small synthetic interlaced apcn fixture
  (128×128, 2 frames, TFF, 10-bit `yuv422p10le`, `interlace_mode = 1`)
  is staged under `docs/video/prores/fixtures/interlaced-tff-128x128-apcn/`
  alongside its `prores_ks` reference `expected.yuv` (≈128 KB). A new
  test in `tests/docs_corpus.rs` —
  `corpus_interlaced_tff_128x128_apcn_per_field_psnr` — extracts both
  field rows from the decoded luma plane (top = rows 0, 2, 4, …;
  bottom = rows 1, 3, 5, … per RDD 36 §7.5.3) and scores PSNR for
  EACH field independently against the matching rows of `expected.yuv`,
  asserting a 40 dB floor per field. Measured 78.19 / 79.42 dB (frame 0
  top / bottom) and 77.84 / 78.69 dB (frame 1), well above the floor.
  This catches two failure modes that the existing whole-frame PSNR
  tests in `tests/ffmpeg_interop.rs` cannot — picture-order swap and
  silent second-picture skip — and, because both the .mov and the
  reference YUV are committed, runs even when ffmpeg is not installed
  on the CI host.

- **ProRes RAW (`aprn` / `aprh`) is now detected and refused cleanly**
  instead of being mis-routed through the RDD 36 frame parser. ProRes
  RAW is a separate Apple format that wraps single-plane Bayer/CFA
  sensor data — it is outside the scope of SMPTE RDD 36 and uses an
  incompatible sample structure. Two new public items make the
  out-of-scope status explicit at the dispatch layer:
  `PRORES_RAW_FOURCCS` (the `aprn` / `aprh` `VisualSampleEntry`
  FourCCs) and `is_prores_raw_fourcc(&[u8; 4]) -> bool`
  (case-insensitive). These FourCCs deliberately resolve to neither a
  `CodecId` nor a `frame::Profile`, so a demuxer/dispatcher can
  distinguish "ProRes RAW, which we don't decode" from "not ProRes at
  all" and surface a precise error. At the bitstream layer
  `frame::parse_frame` (and therefore `decoder::decode_packet`) now
  recognises the in-stream ProRes RAW marker `aprh`
  (`frame::PRORES_RAW_FRAME_IDENTIFIER`) at the `icpf` offset and
  returns a specific `Unsupported` error naming ProRes RAW, rather than
  the generic "magic mismatch" `Invalid` error used for arbitrary
  non-ProRes bytes. Six new unit tests cover the FourCC predicate
  (case-insensitivity, the `apr`-prefix near-miss `aprx`, and that the
  six standard FourCCs are *not* classified as RAW), the
  no-resolution-to-standard-prores guarantee, and the two-layer reject
  (`decode_packet` + `parse_frame`) with the negative case asserting
  non-ProRes bytes are not mislabelled as ProRes RAW. Behaviour matches
  the corpus guidance in
  `docs/video/prores/fixtures/proresraw-not-supported/notes.md`
  ("detect ProRes RAW by MOV codec_tag `aprn`, `aprh` … and surface a
  clear `Unsupported` error rather than attempting to dispatch to the
  standard ProRes decoder").
- **Interlaced encode through the high-level `Encoder` trait.**
  `EncoderConfig` gains an `interlace_mode` field + builder
  `with_interlace_mode(m)` (RDD 36 §6.1.1: 0 = progressive,
  1 = top-field-first, 2 = bottom-field-first; value 3 is reserved by
  Table 2 and rejected at `make_encoder_with_config` construction). The
  mode threads through `make_encoder_with_config` → `ProResEncoder` →
  `send_frame`, so a registry-built encoder now emits interlaced ProRes
  (two `picture()`s per frame, fields split per §6.2 /§7.5.3 and emitted
  in temporal order) instead of always progressive. The two-pass
  rate-control path honours `interlace_mode` too (each trial encode
  splits into the requested field pair). Previously interlaced output
  was only reachable via the free function `encode_frame_interlaced`;
  callers that only touch the `Encoder` trait could not produce
  interlaced streams. `tests/ffmpeg_cross_decode.rs` gains 4 cases
  (apch TFF/BFF and apcn TFF at 64×48, apch TFF at 128×96) that build
  the encoder via `make_encoder_with_config(... with_interlace_mode(m))`,
  drive `send_frame`/`receive_packet`, wrap the `icpf` packet in the
  template-MOV scaffold, and confirm ffmpeg's `prores_ks` decodes the
  field pair at ≥ 58 dB luma PSNR (58.94-64.18 dB) with the even/odd
  field-bias check verifying TFF/BFF field order round-trips through the
  public path. Six new `encoder.rs` unit tests cover the config default
  (progressive), the reserved-`3` rejection, a progressive `send_frame`
  single-picture check, self-roundtrip field-order preservation for both
  TFF and BFF, and interlaced + rate-control interaction. A latent
  `tempdir()` collision (two `tempdir()` calls in the same nanosecond
  sharing a directory and clobbering each other's ffmpeg decode output
  under parallel test threads) is fixed with a per-process atomic
  sequence suffix plus per-case decode-output filenames.
- ffmpeg cross-decode acceptance for the **progressive 4444 + alpha**
  encode path (ap4h / ap4x single picture). `tests/ffmpeg_cross_decode.rs`
  gains 3 cases (ap4h at 64×48 and 128×96, ap4x at 64×48) that encode a
  genuine **12-bit 4:4:4** source carrying a **16-bit alpha** gradient via
  `encode_frame_with_alpha(... ChromaFormat::Y444, BitDepth::Twelve,
  Some(AlphaChannelType::Sixteen))`, substitute the resulting `icpf` packet
  into a progressive (no `+ildct` / `-top`) alpha-aware template MOV
  (generated with `format=yuva444p12le`), and ask ffmpeg's `prores_ks`
  decoder to reconstruct it to raw `yuva444p12le`. This is the symmetric
  *progressive* counterpart of the interlaced 4444 + alpha cases: it
  drives the same four hard paths the encoder owns — 4:4:4 full-resolution
  chroma, the `read_sample` `BitDepth::Twelve` branch (RDD 36 §7.5.1 level
  shift `v = s / 2^(b-9) − 256` for `b = 12`, ffmpeg's native ap4h/ap4x
  depth), the §5.3.3 / §7.1.2 / Table 14 16-bit-alpha entropy coder
  (per-slice scanned-alpha blob at the padded MB-row height per §7.5.2) —
  but exercises the §7.2 Figure 4 **progressive** block scan (single
  picture, `interlace_mode == 0`, `picture_count() == 1`) instead of the
  §7.5.3 two-field deinterleave. Measured luma PSNR: 64.77 dB on the 64×48
  fixtures and 64.81 dB at 128×96 — comfortably above the 30 dB acceptance
  bar. Each case re-checks `interlace_mode == 0`, `picture_count == 1`, and
  `alpha_channel_type == 2`; verifies the decoded alpha gradient comes
  through with a non-trivial range and sub-LSB mean-abs-error (≈0.17, the
  residual of ffmpeg's 16→12-bit alpha resample — the bitstream alpha is
  lossless per §7.1.2); and checks a left-dark / right-bright luma-ramp
  bias (defends against a transposed / mis-scanned progressive picture in
  the 4:4:4 + alpha path specifically). Tests skip gracefully when
  `ffmpeg` is missing.
- ffmpeg cross-decode acceptance for the **interlaced 4444 + alpha**
  encode path (ap4h / ap4x field-pair packing with a per-pixel alpha
  plane). `tests/ffmpeg_cross_decode.rs` gains 4 cases (ap4h TFF/BFF at
  64×48, ap4h TFF at 128×96, ap4x TFF at 64×48) that encode a genuine
  **12-bit 4:4:4** field-distinct source carrying a **16-bit alpha**
  gradient via `encode_frame_interlaced(... ChromaFormat::Y444,
  BitDepth::Twelve, Some(AlphaChannelType::Sixteen), interlace_mode)`,
  substitute the `icpf` packet into the same template-MOV scaffold the
  4:2:2 cases use (here generated with `format=yuva444p12le` so the
  container is alpha-aware), and ask ffmpeg's `prores_ks` decoder to
  reconstruct the field-pair to raw `yuva444p12le`. This is the first
  cross-decode case combining all four of the hardest paths the encoder
  owns at once: 4:4:4 full-resolution chroma, the `read_sample`
  `BitDepth::Twelve` branch (RDD 36 §7.5.1 level shift `v = s / 2^(b-9)
  − 256` for `b = 12` — ffmpeg's ap4h/ap4x is internally 12-bit so this
  matches the decoder's native depth), the §5.3.3 / §7.1.2 / Table 14
  16-bit-alpha entropy coder (per-slice scanned-alpha blob emitted for
  the full padded MB-row height per §7.5.2), and the §7.5.3 two-field
  deinterleave. Measured luma PSNR: 65.26 dB on the 64×48 fixtures and
  65.24 dB at 128×96 — comfortably above the 30 dB acceptance bar. Each
  case re-checks the requested `interlace_mode`, `picture_count == 2`,
  and `alpha_channel_type == 2`; verifies the decoded alpha gradient
  comes through with a non-trivial range and sub-LSB mean-abs-error
  (≈0.17, the residual of ffmpeg's 16→12-bit alpha resample — the
  bitstream alpha is lossless per §7.1.2); and checks the bright-even /
  dim-odd field bias (defends against a swapped TFF/BFF tag or a
  dropped alpha blob in the 4:4:4 + alpha + field path specifically).
  Tests skip gracefully when `ffmpeg` is missing.
- ffmpeg cross-decode acceptance for the **10-bit interlaced** encode
  path (HBD field-pair packing). `tests/ffmpeg_cross_decode.rs` gains 4
  cases (apch TFF/BFF, apcn TFF, apch at 128×96) that encode a genuine
  10-bit (LE u16, SMPTE-legal `64..940` luma window) field-distinct
  4:2:2 source via `encode_frame_interlaced(... BitDepth::Ten ...)`,
  wrap the `icpf` packet in the same template-MOV scaffold the 8-bit
  cases use, and ask ffmpeg's `prores_ks` decoder to reconstruct the
  field-pair to raw `yuv422p10le`. This exercises `read_sample`'s
  `BitDepth::Ten` branch (RDD 36 §7.5.1 level shift `v = s / 2^(b-9) −
  256` for `b = 10`) combined with the §7.5.3 two-field deinterleave —
  the existing 8-bit cases don't cover the HBD sample-read path.
  Measured luma PSNR: 64.47 dB on the 64×48 fixtures and 64.40 dB at
  128×96 (vs. 64.17/64.18 dB for the 8-bit cases) — comfortably above
  the 30 dB acceptance bar. Each case re-checks the requested
  `interlace_mode` + `picture_count == 2` and the bright-even / dim-odd
  field bias (defends against a swapped TFF/BFF field-pair tag in the
  HBD path specifically). Tests skip gracefully when `ffmpeg` is
  missing. The shared driver `cross_decode_interlaced` is now a thin
  wrapper over a depth-parameterised `cross_decode_interlaced_depth`.
- ffmpeg cross-decode acceptance test for the interlaced encode path.
  `tests/ffmpeg_cross_decode.rs` (5 cases: apch TFF, apch BFF, apcn
  TFF, apcn BFF, apch at 128×96) encodes a synthetic field-distinct
  4:2:2 frame via `encode_frame_interlaced`, wraps the resulting
  `icpf`-prefixed packet in a minimal QuickTime MOV (substituting our
  payload into an ffmpeg-generated template MOV: `mdat` size, embedded
  `frame_size`, and `stsz` sample-size are patched; `stco` first-chunk
  offset remains correct because the patched `mdat` keeps its file
  offset), then asks ffmpeg's `prores_ks` decoder to decode the
  resulting container to raw 10-bit YUV. Measured luma PSNR: 64.17 dB
  on the 64×48 fixtures and 64.18 dB at 128×96 — well above the
  30 dB acceptance bar. Each case additionally verifies that the
  encoded frame header reports the requested `interlace_mode` and
  `picture_count == 2`, and that the decoded even-row luma sum is
  greater than the odd-row luma sum (defends against a swapped
  TFF/BFF field-pair tag). Tests skip gracefully when `ffmpeg` is
  missing.
- Decoder enforcement of RDD 36 §6.4 bitstream-version compatibility
  rules + the qmat / interlace_mode "decoder shall refuse" clauses in
  §6.1.1. `frame::parse_frame_header` now rejects:
  * `bitstream_version > 1` (was already rejected; error message
    extended with the spec reference and version-range hint),
  * a `bitstream_version == 0` stream that carries `chroma_format = 3`
    (4:4:4) — v0 is restricted to 4:2:2 per §6.4,
  * a `bitstream_version == 0` stream that carries any non-zero
    `alpha_channel_type` — v0 forbids encoded alpha per §6.4,
  * `interlace_mode == 3` (RDD 36 §6.1.1 Table 2 marks the value
    reserved),
  * any `luma_quantization_matrix` / `chroma_quantization_matrix` entry
    outside `2..=63` (RDD 36 §6.1.1: "Each entry of the matrix will be
    in the range 2, 3, …, 63"). A custom matrix that violates the
    range cannot be inverse-quantized per §7.3 (the qScale * weight
    product would be 0 or exceed 32256), so a conforming decoder must
    refuse it.
  Mirror `debug_assert!` guards in `frame::write_frame_with_meta`
  prevent the encoder from synthesising any of the same illegal
  combinations. New integration tests in `tests/spec_validation.rs`
  (15 cases) cover every accept + reject combination plus
  v0/v1-aware self-roundtrip through `write_frame` /
  `write_frame_with_alpha`.
- Explicit encoder profile override via
  `encoder::EncoderConfig::with_profile(profile)` /
  `encoder::EncoderConfig::for_profile(profile)`. When set, the supplied
  [`frame::Profile`] is honoured verbatim — the `bit_rate` →
  profile heuristic in `pick_profile` is bypassed. Lets callers pin a
  specific profile that the heuristic would not select, e.g.
  **4444 XQ at bit rates below 400 Mbit/s** (where the heuristic
  defaults to 4444) or any 4:2:2 profile without a `bit_rate` hint.
  The override's `chroma_format` must match the requested
  `PixelFormat`; mismatches return `Error::invalid` at encoder
  construction. Bitstream is unaffected — RDD 36 §5.1.1 carries only
  `chroma_format`, not a profile — so the override only changes the
  default `quantization_index` (per
  `Profile::default_quant_index`). New integration tests in
  `tests/profile_selection.rs` (6 cases): Proxy<HQ size
  monotonicity, 4444<XQ size monotonicity, XQ override at low
  bit_rate, chroma-mismatch rejection, qi-override interplay
  (byte-equal bitstream when qi is pinned), and all-six-profiles
  decode-clean sanity.
- Multi-frame rate-control sequence regression
  `tests/rate_control.rs::rate_ctrl_multi_frame_sequence_average_hits_target`
  — encodes 8 frames of evolving synthetic content through the rate
  controller and asserts the per-frame size **average** lands within
  `RATE_CTRL_TOLERANCE` (±5 %) of the per-frame target. Covers the
  downstream-container view of the rate controller (where individual
  frames may transiently miss tolerance but the long-run average is
  what matters for CBR muxing).

## [0.0.8](https://github.com/OxideAV/oxideav-prores/compare/v0.0.7...v0.0.8) - 2026-05-06

### Other

- reframe FFI claim — HW-engine crates use OS FFI by necessity
- drop dead `linkme` dep
- fix clippy unnecessary_cast (br is already u64)
- two-pass per-frame rate control to ±5 % of nominal ProRes bitrates
- registry calls: rename make_decoder/make_encoder → first_decoder/first_encoder
- auto-register via oxideav_core::register! macro (linkme distributed slice)
- unify entry point on register(&mut RuntimeContext) ([#502](https://github.com/OxideAV/oxideav-prores/pull/502))

### Added

- Two-pass per-frame rate control (`EncoderConfig::with_rate_control`):
  binary-searches `quantization_index` over up to `RATE_CTRL_MAX_PASSES`
  (10) trial encodes per frame to land within `RATE_CTRL_TOLERANCE` (±5 %)
  of the per-frame byte target derived from `CodecParameters::bit_rate /
  frame_rate`. Works across all six ProRes profiles (422 Proxy/LT/Standard/HQ
  and 4444/4444 XQ); degrades gracefully to single-pass when `bit_rate` or
  `frame_rate` is missing. Unreachable targets (target > max achievable at
  qi=1, or target < min achievable at qi=224) return the best candidate
  without panicking. Integration tests in `tests/rate_control.rs` confirm
  ±4–5 % accuracy on both 422 and 4444 at 64×48 and 128×96.
- `EncoderConfig::rate_control` field + `EncoderConfig::with_rate_control()`
  builder; `RATE_CTRL_MAX_PASSES` and `RATE_CTRL_TOLERANCE` public constants.
- `encode_frame_with_rate_control` internal function (not public API)
  implements the binary-search loop.

## [0.0.7](https://github.com/OxideAV/oxideav-prores/compare/v0.0.6...v0.0.7) - 2026-05-04

### Other

- decoder + encoder: alpha plane reads/writes full padded MB-row height
- write frame_rate_code + descriptive metadata into header
- expose quantization_index on EncoderConfig
- derive frame count from data, drop hard-coded n_frames

### Fixed

- Alpha decode against streams whose picture height is not a multiple
  of `MB_SIDE_PX` (16). The decoder now reads `mbs_this_slice * 16 * 16`
  alpha samples per slice (the padded macroblock-row size) regardless
  of visible-row clipping and pastes only the visible rows into the
  cropped output plane, matching the encoder side. The encoder
  symmetrically writes the full padded MB-row alpha (clamped edge
  pixels for partially-visible bottom rows) so self-roundtrip stays
  bit-stable. Pre-fix, the docs-corpus `4444-with-alpha` fixture (1080
  rows = 67.5 MB rows) failed with
  `InvalidData("prores alpha: run overruns alphaValues array")` on
  every slice in the last MB row — the in-tree decoder is now
  interop-clean against ffmpeg-produced ap4h+alpha. RDD 36 §7.5.2.

### Added

- Corpus test driver gains `Tier::DecodesCleanly` (every container
  frame must return Ok from `decode_packet_with_depth` — turns silent
  decode errors into CI-red failures) and `Tier::MinPsnr { min_y_psnr_db,
  min_uv_psnr_db }` (decode + reference-PSNR floor when expected.yuv
  is shipped). Promotions: `4444-with-alpha`, `interlaced-tff`,
  `pal-1080i50`, `4444-1920x1080`, `4444xq-1920x1080`,
  `proxy-1280x720`, `lt-1280x720`, `sq-1920x1080`, `hq-1920x1080` →
  `DecodesCleanly`; `tiny-320x240-sq`, `mxf-container` →
  `MinPsnr { 60.0, 60.0 }` (measured 82.65 / 81.62 dB, ample headroom
  above the floor). Promotes 9 corpus fixtures out of "decoder errors
  out silently" and 2 out of "no quality gate" status.
- `tests/roundtrip.rs::roundtrip_4444_with_alpha_16bit` — focused
  regression for the §7.1.2 16-bit alpha path (8-bit YUV body with
  16-bit alpha; round-trip max diff ≤ 1 LSB after 16-bit→8-bit
  promotion via `round((255 * v) / 65535)`).
- `tests/roundtrip.rs::roundtrip_4444_with_alpha_non_mb_aligned_height`
  — focused regression for the bug above (24-row picture, alpha must
  decode without the "run overruns" error and round-trip identically
  on the visible 24 rows).

- `frame::FrameMeta` carries the descriptive frame-header fields
  (`aspect_ratio_information`, `frame_rate_code`, `color_primaries`,
  `transfer_characteristic`, `matrix_coefficients` per RDD 36 §5.1.1
  / §6.2). New field `encoder::EncoderConfig::meta: Option<FrameMeta>`
  + builder method `EncoderConfig::with_meta(meta)` plus a new
  `frame::write_frame_with_meta` writer. When the field is `None`,
  `make_encoder_with_config` derives `frame_rate_code` from
  `CodecParameters::frame_rate` via the new helper
  `frame::frame_rate_code_from_rational` (Table 4 — 24/1.001, 24, 25,
  30/1.001, 30, 50, 60/1.001, 60, 100, 120/1.001, 120). `Some(meta)`
  overrides every field verbatim. The legacy `write_frame` /
  `write_frame_with_alpha` shims still write all metadata at 0
  ("unknown") so byte-for-byte compatibility is preserved. New tests:
  6 in `tests/frame_meta.rs` (param derivation, override, unknown
  rate, missing rate, byte-compat) + 5 unit tests in `frame::tests`
  (Table 4 mapping for every named rate, unnormalised fractions,
  unknown rates, `FrameMeta` helpers, full round-trip).
- Configurable per-slice `quantization_index` for the encoder (RDD 36
  §7.3 / Table 15). New field
  `encoder::EncoderConfig::quantization_index: Option<u8>` and
  builder method `EncoderConfig::with_quantization_index(qi)`. `None`
  preserves the per-profile default (`8 / 6 / 4 / 2 / 2 / 1` for
  Proxy / LT / Standard / HQ / 4444 / 4444 XQ); `Some(qi)` overrides
  it. Validated against the spec range `1..=224` at encoder
  construction. Lets callers override quality without remapping
  `bit_rate` to a different profile (e.g. "Proxy at qi=2 for archival
  intermediates"). New integration tests in `tests/quant_index.rs`
  (7 cases) cover packet-size monotonicity, PSNR monotonicity, range
  validation, profile-override interplay, and the equivalence
  `EncoderConfig{qi=None} == EncoderConfig{qi=Some(profile_default)}`.

### Changed

- `tests/docs_corpus`: drop hard-coded `n_frames: 2` per fixture; the
  driver now derives the comparable count from the actual container
  (`extract_prores_frames(...).len()`) and the actual reference
  (`expected.yuv.len() / frame_bytes`). Restores green CI on the two
  fixtures shipping a real `expected.yuv` (`tiny-320x240-sq` and
  `mxf-container`), each of which actually carries one frame, not the
  two the trace.txt claimed.

## [0.0.6](https://github.com/OxideAV/oxideav-prores/compare/v0.0.5...v0.0.6) - 2026-05-03

### Other

- wire docs/video/prores/ fixture corpus as docs_corpus.rs
- replace never-match regex with semver_check = false
- migrate to centralized OxideAV/.github reusable workflows
- round 5 — configurable perceptual quantisation matrices
- round 4 — interlaced field pictures + spec §7.5.1 normalization
- round 3 — alpha plane, 12-bit pixel output, ap4h interop
- round 2 — 10-bit Yuv422P10Le / Yuv444P10Le pixel output
- adopt slim VideoFrame shape
- pin release-plz to patch-only bumps

### Added

- Configurable per-component quantisation matrices for the encoder
  (RDD 36 §5.3.4 + §6.3.7 + §7.3). New public types:
  `quant::QuantMatrices` (luma + chroma `[u8; 64]` weights, both
  validated against the spec range `2..=63`) and
  `encoder::EncoderConfig` (carries the optional matrices). Reference
  perceptual matrices `quant::PERCEPTUAL_LUMA_QMAT` /
  `PERCEPTUAL_CHROMA_QMAT` are JPEG K.1/K.2 normalised so DC weight
  is 2 (twice as fine as the flat all-4s default), with HF weights
  rising to ~12 (luma) / 12 (chroma). New entry points:
  `encoder::make_encoder_with_config(params, EncoderConfig)`,
  `encoder::EncoderConfig::{flat, perceptual, with_quant_matrices}`,
  `encoder::encode_frame_with_qmats(...)`. The encoder writes the
  matrices into the frame header (setting `load_luma_qmat = 1` and,
  when `chroma != luma`, `load_chroma_qmat = 1`) so any RDD 36
  decoder picks them up; ffmpeg cross-decodes the resulting bitstream
  cleanly. On broadband content the perceptual matrices cut packet
  size by 20-25% at every `quantization_index` from 2 to 16; PSNR
  trades off because flat is provably PSNR-optimal under uniform
  quantisation, but perceptual quality (JPEG-style CSF rolloff) is
  preserved. New integration tests in `tests/perceptual_quant.rs`
  (7 cases) cover A/B sizes, header roundtrip, ffmpeg cross-decode,
  and config validation.
- Interlaced encode + decode per RDD 36 §5.1 / §6.2 / §7.5.3. The frame
  header `interlace_mode` field is honoured at decode time (mode 1 =
  top-field-first, mode 2 = bottom-field-first) and the two field
  pictures are split / reassembled per §7.5.3 (top field = even rows,
  bottom = odd rows). Each field picture uses the interlaced block
  scan from §7.2 Figure 5 (already provided as `BLOCK_SCAN_INTERLACED`).
  New encoder entry point: `encoder::encode_frame_interlaced`.
- ffmpeg interop tests for `apch` / `apcn` interlaced fixtures
  (`prores_ks` `-flags +ildct -top {0,1}`) reach ≥ 40 dB Y PSNR
  against the raw `testsrc` reference.
- Internal roundtrip tests for top-field-first, bottom-field-first,
  and odd-vertical-size interlaced frames.

### Changed

- Pixel-sample / IDCT level shift is now spec-compliant (RDD 36 §7.5.1):
  encoder maps `s → v = s / 2^(b-9) − 256` and decoder maps
  `v → s = clamp(round(2^b × (v + 256) / 512))`. The previous
  off-by-one normalization (centred on 128 instead of 256, scaled by
  `2^(b-8)` instead of `2^(b-9)`) was self-consistent but cut visual
  contrast in half on third-party-encoded streams. Internal roundtrips
  are unaffected because both ends moved together; ffmpeg-encoded
  fixtures now reproduce the source pixel range (e.g. SMPTE-legal
  64–940 for 10-bit black/white).

## [0.0.5](https://github.com/OxideAV/oxideav-prores/compare/v0.0.4...v0.0.5) - 2026-04-25

### Other

- drop oxideav-codec/oxideav-container shims, import from oxideav-core
- blocked memo for RDD 36 entropy layer (no spec in docs/)
- static FourCC -> CodecId helpers + ffmpeg black-box test

### Added

- `PRORES_FOURCCS` public constant listing the six canonical MP4/MOV
  sample-entry FourCCs (`apco`, `apcs`, `apcn`, `apch`, `ap4h`, `ap4x`).
- `codec_id_for_fourcc()` helper for static fourcc → `CodecId` mapping,
  used by demuxers that cannot consult a `CodecRegistry`.
- `profile_for_fourcc()` helper returning the matching `frame::Profile`
  for a given FourCC.
- Black-box integration test (`tests/mp4_fourcc_dispatch.rs`) that
  generates real ProRes `.mov` files with the `ffmpeg` binary (every
  profile 0..=5) and asserts the FourCC → "prores" mapping via both
  the static and dynamic dispatch paths. Test skips gracefully when
  `ffmpeg` is not on PATH.

### Known limitations

- `SPEC_BLOCKED.md` records that Round 2's planned RDD 36 entropy
  coder (DC differential + AC run/level with Rice/Golomb-Rice codes)
  is blocked: the only ProRes PDFs in `docs/video/prores/`
  (`Apple_ProRes_2022.pdf`, `Apple_ProRes_RAW_2023.pdf`) are marketing
  whitepapers with no bitstream specification, and workspace policy
  forbids consulting third-party source. Slice entropy remains the
  simplified signed exp-Golomb placeholder; real ffmpeg ProRes
  samples still will not decode at the bitstream layer.

## [0.0.4](https://github.com/OxideAV/oxideav-prores/compare/v0.0.3...v0.0.4) - 2026-04-19

### Other

- drop Cargo.lock — this crate is a library
- bump oxideav-core / oxideav-codec dep examples to "0.1"
- bump to oxideav-core 0.1.1 + codec 0.1.1
- migrate register() to CodecInfo builder
- bump oxideav-core + oxideav-codec deps to "0.1"
- claim profile FourCCs via oxideav-codec CodecTag registry
- update README + crate docs for all six profiles
- add integration round-trip tests per profile
- add HQ + 4444 XQ profiles, fix 4444 fourcc to ap4h
