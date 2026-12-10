//! Quantized matmul on Metal for the ggml storage types, as MLX custom kernels.
//!
//! The kernels are ported from llama.cpp's Metal backend (see `metal/quant.metal`; MIT License,
//! Copyright (c) 2023-2024 The ggml authors, https://github.com/ggml-org/llama.cpp):
//!
//! - 1-2 activation rows: ggml's per-type `kernel_mul_mv_<type>_f32_impl` mat-vec kernels with
//!   ggml's N_R0 / N_SG tuning, one launch covering every row;
//! - 3-8 rows (16 without the tensor API): ggml's `kernel_mul_mv_mma_gen` style few-row kernel on
//!   8x8 simdgroup matrices (each weight dequantized once for all rows);
//! - more rows: ggml's `kernel_mul_mm_tensor` (Metal 4 `matmul2d`, M5 and later; tile retuned to
//!   64 weight rows x 16..128 activation rows, K step 64) or `kernel_mul_mm` (64x32 tiles on
//!   simdgroup matrices); weights dequantized to half (bfloat for BF16) in threadgroup memory, f32
//!   accumulation; F32 weights use MLX's f32 matmul;
//! - MoE (`qmatmul_id`): `kernel_mul_mv_id` style mat-vec over (token, slot) pairs for few tokens;
//!   from `mmaid_min` tokens `kernel_mul_mm_id_map0` (group entries by expert) + a few-row
//!   simdgroup-matrix kernel over 8-entry tiles of one expert (not in ggml); from `mmid_min`
//!   tokens map0 + `kernel_mul_mm_id(_tensor)`.
//!
//! All functions return lazy arrays; nothing is evaluated here (except at load in `from_ggml`).

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::OnceLock;

use anyhow::{Context, Result, bail, ensure};
use mlx_rs::ops::indexing::IndexOp;
use mlx_rs::{Array, Dtype};

use crate::mx::{FastKernel, TArg};
use crate::quant::{GgmlType, cpu};

/// Kernel selection thresholds (see [`thresholds`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Thresholds {
    /// Dense: mat-vec kernels up to this many activation rows.
    pub mv_max: usize,
    /// Dense: few-row simdgroup-matrix kernel up to this many rows (above `mv_max`), then mat-mat.
    pub mma_max: usize,
    /// MoE: expert-grouped few-row kernel from this many tokens (below `mmid_min`), mat-vec below.
    pub mmaid_min: usize,
    /// MoE: expert-grouped mat-mat kernels from this many tokens.
    pub mmid_min: usize,
}

/// Default thresholds, measured on an M6 with and without the tensor-API kernels (8 of 256 experts).
pub fn default_thresholds() -> Thresholds {
    if use_tensor_api() {
        Thresholds { mv_max: 4, mma_max: 8, mmaid_min: 48, mmid_min: 192 }
    } else {
        Thresholds { mv_max: 4, mma_max: 16, mmaid_min: 48, mmid_min: 512 }
    }
}

thread_local! {
    static THRESHOLDS: RefCell<Option<Thresholds>> = const { RefCell::new(None) };
}

/// Overrides the kernel selection thresholds on this thread (`None` restores the defaults).
pub fn set_thresholds(t: Option<Thresholds>) {
    THRESHOLDS.with(|v| *v.borrow_mut() = t);
}

/// The kernel selection thresholds in effect on this thread.
pub fn thresholds() -> Thresholds {
    THRESHOLDS.with(|v| *v.borrow()).unwrap_or_else(default_thresholds)
}

/// A ggml weight tensor on the GPU.
///
/// `data` holds the raw ggml blocks as a `uint8` array of shape `[n, row_bytes]` (or
/// `[n_expert, n, row_bytes]`) for quantized types, and a typed `[n, k]` (`[n_expert, n, k]`) array
/// for F32 / F16 / BF16. Quantized buffers are padded past the end so the mat-vec kernels may
/// over-read the last row tile.
pub struct QTensor {
    pub ty: GgmlType,
    pub k: usize,
    pub n: usize,
    pub n_expert: usize,
    pub data: Array,
}

impl std::fmt::Debug for QTensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QTensor")
            .field("ty", &self.ty)
            .field("k", &self.k)
            .field("n", &self.n)
            .field("n_expert", &self.n_expert)
            .finish_non_exhaustive()
    }
}

/// Copies `bytes`, zero-padded by at least `pad` bytes, into a buffer from MLX's own allocator
/// and returns an evaluated `[shape]` view of the first `bytes.len()` bytes (the padding stays in
/// the buffer for the kernels' over-reads).
///
/// The copy matters: MLX wires the buffers it allocates (up to the wired limit), so the weights
/// stay resident. A no-copy Metal buffer over our own allocation is ordinary pageable memory, and
/// macOS compresses the idle experts of an idle server, stalling the GPU when it needs them.
fn padded_array(bytes: &[u8], pad: usize, dtype: Dtype, shape: &[i32]) -> Result<Array> {
    let esz = match dtype {
        Dtype::Uint8 => 1,
        Dtype::Float16 | Dtype::Bfloat16 => 2,
        Dtype::Float32 => 4,
        _ => bail!("unsupported dtype {dtype:?}"),
    };
    ensure!(bytes.len() % esz == 0, "byte length {} not a multiple of {esz}", bytes.len());
    let total = (bytes.len() + pad).div_ceil(esz) * esz;
    ensure!(total / esz < i32::MAX as usize, "tensor too large for one MLX array");
    let mut buf = vec![0u8; total];
    buf[..bytes.len()].copy_from_slice(bytes);
    let full_shape = [(total / esz) as i32];
    // SAFETY: `buf` holds `total` bytes, i.e. `full_shape` elements of `dtype`; mlx-c copies them
    // into a new MLX buffer before returning.
    let full = unsafe {
        Array::from_ptr(mlx_sys::mlx_array_new_data(
            buf.as_ptr() as *const std::ffi::c_void,
            full_shape.as_ptr(),
            1,
            dtype.into(),
        ))
    };
    let view = full.index(..((bytes.len() / esz) as i32)).reshape(shape)?;
    view.eval()?;
    Ok(view)
}

impl QTensor {
    /// Uploads a ggml tensor. `dims` are in ggml order: `[k, n]` or `[k, n, n_expert]`.
    pub fn from_ggml(bytes: &[u8], ty: GgmlType, dims: &[u64]) -> Result<Self> {
        ensure!((1..=3).contains(&dims.len()), "unsupported tensor rank {}", dims.len());
        let k = dims[0] as usize;
        let n = dims.get(1).copied().unwrap_or(1) as usize;
        let n_expert = dims.get(2).copied().unwrap_or(1) as usize;
        ensure!(k % ty.block_elems() == 0, "{}: row length {k} not a multiple of the block size", ty.name());
        let rb = ty.row_bytes(k);
        let len = rb * n * n_expert;
        ensure!(bytes.len() >= len, "{}: {} bytes given, {len} needed", ty.name(), bytes.len());
        let bytes = &bytes[..len];
        let (dtype, last) = match ty {
            GgmlType::F32 => (Dtype::Float32, k),
            GgmlType::F16 => (Dtype::Float16, k),
            GgmlType::BF16 => (Dtype::Bfloat16, k),
            _ => (Dtype::Uint8, rb),
        };
        let mut shape = vec![n as i32, last as i32];
        if dims.len() == 3 {
            shape.insert(0, n_expert as i32);
        }
        // the mat-vec kernels may read up to 15 rows past the last one
        let pad = if ty.is_float() { 0 } else { 16 * rb + 4096 };
        let data = padded_array(bytes, pad, dtype, &shape).with_context(|| format!("uploading {} tensor", ty.name()))?;
        Ok(Self { ty, k, n, n_expert, data })
    }
}

// ---------------------------------------------------------------------------------------------
// kernel source assembly

const SOURCE: &str = include_str!("metal/quant.metal");

fn sections() -> &'static HashMap<&'static str, &'static str> {
    static S: OnceLock<HashMap<&'static str, &'static str>> = OnceLock::new();
    S.get_or_init(|| {
        let mut map = HashMap::new();
        let mut rest = SOURCE;
        // skip the attribution preamble
        if let Some(p) = rest.find("//@@ ") {
            rest = &rest[p..];
        }
        while let Some(stripped) = rest.strip_prefix("//@@ ") {
            let eol = stripped.find('\n').unwrap_or(stripped.len());
            let name = stripped[..eol].trim();
            let body_start = (eol + 1).min(stripped.len());
            let body = &stripped[body_start..];
            let end = body.find("\n//@@ ").map(|p| p + 1).unwrap_or(body.len());
            map.insert(name, &body[..end]);
            rest = &body[end..];
        }
        map
    })
}

fn build_header(parts: &[&str]) -> String {
    let secs = sections();
    let mut seen: Vec<&str> = Vec::new();
    let mut h = String::new();
    for p in std::iter::once(&"common").chain(parts.iter()) {
        if seen.contains(p) {
            continue;
        }
        seen.push(p);
        h.push_str(secs.get(p).unwrap_or_else(|| panic!("missing Metal section {p}")));
        h.push('\n');
    }
    h
}

/// Per-type kernel parameters.
#[derive(Clone, Copy)]
struct TypeInfo {
    /// ggml type tag used in section and function names (`q4_K`, `iq3_s`, `bf16`, ...).
    tag: &'static str,
    /// Block type for the dequantizer (`block_q4_K`, or `bfloat4x4` for float types).
    block: &'static str,
    /// 16-weight chunks per block.
    nl: usize,
    /// Extra header sections needed by the dequantizer / mat-vec kernel.
    extra: &'static [&'static str],
    /// Mat-vec: rows per simdgroup (N_R0) and simdgroups per threadgroup (N_SG).
    nr0: usize,
    nsg: usize,
    /// Mat-vec threadgroup memory in bytes.
    smem: usize,
    /// Mat-vec flavour.
    mv: MvKind,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MvKind {
    /// Each simdgroup has its own `nr0` rows.
    PerSg,
    /// PerSg i-quant kernel with a split-K variant for short rows.
    PerSgSplit,
}

fn supports_multi_m(ty: GgmlType) -> bool {
    use GgmlType::*;
    matches!(ty, F32 | F16 | BF16 | Q8_0 | Q4K | Q5K | Q6K | IQ4XS)
}

fn type_info(ty: GgmlType) -> TypeInfo {
    use GgmlType::*;
    let t = |tag, block, nl, extra, nr0, nsg, smem, mv| TypeInfo { tag, block, nl, extra, nr0, nsg, smem, mv };
    match ty {
        F32 => t("f32", "float4x4", 1, &[], 4, 2, 0, MvKind::PerSg),
        F16 => t("f16", "half4x4", 1, &[], 4, 2, 0, MvKind::PerSg),
        BF16 => t("bf16", "bfloat4x4", 1, &[], 4, 2, 0, MvKind::PerSg),
        Q8_0 => t("q8_0", "block_q8_0", 2, &[], 4, 2, 0, MvKind::PerSg),
        Q2K => t("q2_K", "block_q2_K", 16, &[], 4, 2, 0, MvKind::PerSg),
        Q3K => t("q3_K", "block_q3_K", 16, &[], 2, 2, 0, MvKind::PerSg),
        Q4K => t("q4_K", "block_q4_K", 16, &["scale_min_k4"], 2, 2, 0, MvKind::PerSg),
        Q5K => t("q5_K", "block_q5_K", 16, &["scale_min_k4"], 1, 2, 0, MvKind::PerSg),
        Q6K => t("q6_K", "block_q6_K", 16, &[], 2, 2, 0, MvKind::PerSg),
        IQ2XXS => t("iq2_xxs", "block_iq2_xxs", 16, &["ksigns"], 4, 2, 0, MvKind::PerSgSplit),
        IQ2XS => t("iq2_xs", "block_iq2_xs", 16, &["ksigns"], 4, 2, 0, MvKind::PerSgSplit),
        IQ2S => t("iq2_s", "block_iq2_s", 16, &[], 4, 2, 0, MvKind::PerSgSplit),
        IQ3XXS => t("iq3_xxs", "block_iq3_xxs", 16, &["ksigns"], 4, 2, 0, MvKind::PerSgSplit),
        IQ3S => t("iq3_s", "block_iq3_s", 16, &[], 4, 2, 512 * 4, MvKind::PerSgSplit),
        IQ1S => t("iq1_s", "block_iq1_s", 16, &[], 4, 2, 0, MvKind::PerSgSplit),
        IQ1M => t("iq1_m", "block_iq1_m", 16, &[], 4, 2, 0, MvKind::PerSgSplit),
        IQ4NL => t("iq4_nl", "block_iq4_nl", 2, &[], 2, 2, 32 * 4, MvKind::PerSg),
        IQ4XS => t("iq4_xs", "block_iq4_xs", 16, &[], 2, 2, 0, MvKind::PerSg),
    }
}

fn deq_section(info: &TypeInfo) -> String {
    format!("deq_{}", info.tag)
}

fn deq_fn(info: &TypeInfo) -> String {
    format!("dequantize_{}", info.tag)
}

/// Metal scalar type of a float weight type.
fn float_t0(ty: GgmlType) -> &'static str {
    match ty {
        GgmlType::F32 => "float",
        GgmlType::F16 => "half",
        _ => "bfloat",
    }
}

/// Bytes per element of the `data` array (1 for the quantized byte arrays).
fn data_esize(ty: GgmlType) -> usize {
    match ty {
        GgmlType::F32 => 4,
        GgmlType::F16 | GgmlType::BF16 => 2,
        _ => 1,
    }
}

thread_local! {
    static KERNELS: RefCell<HashMap<String, Rc<FastKernel>>> = RefCell::new(HashMap::new());
    static TAB: Array = grid_table();
}

/// The i-quant lookup grids, laid out at the `TAB_*` offsets of quant.metal.
fn grid_table() -> Array {
    let mut v: Vec<u8> = Vec::with_capacity(25600);
    v.extend(cpu::IQ2XXS_GRID.iter().flat_map(|g| g.to_le_bytes()));
    v.extend(cpu::IQ2XS_GRID.iter().flat_map(|g| g.to_le_bytes()));
    v.extend(cpu::IQ2S_GRID.iter().flat_map(|g| g.to_le_bytes()));
    v.extend(cpu::IQ3XXS_GRID.iter().flat_map(|g| g.to_le_bytes()));
    v.extend(cpu::IQ3S_GRID.iter().flat_map(|g| g.to_le_bytes()));
    v.extend(cpu::IQ1S_GRID_GPU.iter().flat_map(|g| g.to_le_bytes()));
    assert_eq!(v.len(), 25600);
    Array::from_slice(&v, &[v.len() as i32])
}

fn tab() -> Array {
    TAB.with(|t| t.clone())
}

fn kernel(
    name: &str,
    inputs: &[&str],
    outputs: &[&str],
    make: impl FnOnce() -> (String, String),
) -> Result<Rc<FastKernel>> {
    if let Some(k) = KERNELS.with(|c| c.borrow().get(name).cloned()) {
        return Ok(k);
    }
    let (header, body) = make();
    let k = Rc::new(FastKernel::new(name, inputs, outputs, &body, &header, true)?);
    KERNELS.with(|c| c.borrow_mut().insert(name.to_string(), k.clone()));
    Ok(k)
}

fn dims3(v: usize) -> Result<i32> {
    i32::try_from(v).context("launch grid too large")
}

/// Activations as a supported float dtype.
fn act(x: &Array) -> Result<Array> {
    Ok(match x.dtype() {
        Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16 => x.clone(),
        _ => x.as_dtype(Dtype::Float32)?,
    })
}

// ---------------------------------------------------------------------------------------------
// mat-vec

/// (rows per threadgroup, nr0, nsg, split_or_split_k, smem_bytes) of the mat-vec kernel.
fn mv_geometry(ty: GgmlType, info: &TypeInfo, k: usize, n: usize) -> (usize, usize, usize, bool, usize) {
    match info.mv {
        MvKind::PerSg => {
            if ty == GgmlType::Q8_0 && n <= 512 && k >= 4096 {
                // small N, large K (hc_mix.down [8192x260]): split K across 4 simdgroups
                let nr0 = 2;
                let nsg = 4;
                (nr0, nr0, nsg, true, 4 * nr0 * nsg * 4)
            } else if ty.is_float() && n <= 512 && k >= 2048 {
                (2 * info.nsg, 2, info.nsg, false, info.smem)
            } else {
                (info.nr0 * info.nsg, info.nr0, info.nsg, false, info.smem)
            }
        }
        MvKind::PerSgSplit => {
            let nb32 = k / 32;
            if nb32 < 32 && 32 % nb32 == 0 {
                (8 * info.nsg, 8, info.nsg, true, info.smem)
            } else {
                (info.nr0 * info.nsg, info.nr0, info.nsg, false, info.smem)
            }
        }
    }
}

fn supports_swiglu(ty: GgmlType) -> bool {
    use GgmlType::*;
    matches!(ty, Q8_0 | IQ2XXS | IQ2XS | IQ2S | IQ3XXS | IQ3S)
}

/// The impl call of the mat-vec kernel (`args`, `src0`, `y`, `dst` named by the caller).
fn mv_call(ty: GgmlType, info: &TypeInfo, nr0: usize, nsg: usize, m_rows: usize, split: bool, swiglu: bool) -> String {
    let tail = "(args, src0, yrow, drow, (threadgroup char *) shm4, tile, (ushort) thread_index_in_simdgroup, (ushort) simdgroup_index_in_threadgroup";
    if ty.is_float() {
        format!("mul_mv_float_impl<{}, {nr0}, {nsg}, {m_rows}, {split}, T>{tail});", float_t0(ty))
    } else if ty == GgmlType::Q8_0 {
        format!("mul_mv_q8_0_impl<{nr0}, {nsg}, {m_rows}, {split}, T, {swiglu}>{tail}, tab);")
    } else if supports_multi_m(ty) {
        format!("mul_mv_{}_impl<{nr0}, {nsg}, {m_rows}, T>{tail}, tab);", info.tag)
    } else if info.mv == MvKind::PerSgSplit {
        if swiglu {
            format!("mul_mv_{}_impl<{nr0}, {nsg}, {split}, T, true>{tail}, tab);", info.tag)
        } else {
            format!("mul_mv_{}_impl<{nr0}, {nsg}, {split}, T>{tail}, tab);", info.tag)
        }
    } else {
        format!("mul_mv_{}_impl<{nr0}, {nsg}, T>{tail}, tab);", info.tag)
    }
}

fn mv_header(ty: GgmlType, info: &TypeInfo) -> String {
    if ty.is_float() {
        build_header(&["mv_float"])
    } else {
        let mv = format!("mv_{}", info.tag);
        let mut parts: Vec<&str> = info.extra.to_vec();
        parts.push(&mv);
        build_header(&parts)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum FastKey {
    Mv(GgmlType, u8, u8, u8, bool, bool),
    MvId(GgmlType, u8, u8, bool, bool),
}

thread_local! {
    static FAST_KERNELS: RefCell<HashMap<FastKey, Rc<FastKernel>>> = RefCell::new(HashMap::new());
}

fn qmatmul_mv_inner(w: &QTensor, x: &Array, m: usize, swiglu: bool) -> Result<Array> {
    let info = type_info(w.ty);
    let (rows_per_tg, nr0, nsg, split, smem) = mv_geometry(w.ty, &info, w.k, w.n);
    let m_rows = if supports_multi_m(w.ty) && m <= 4 { m } else { 1 };
    let n_tok_groups = if m_rows == m { 1 } else { m };
    let key = FastKey::Mv(w.ty, nr0 as u8, nsg as u8, m_rows as u8, split, swiglu);
    let kern = match FAST_KERNELS.with(|c| c.borrow().get(&key).cloned()) {
        Some(k) => k,
        None => {
            let smem16 = smem.div_ceil(16).max(1);
            let name = format!("qmv_{}_{nr0}_{nsg}_{m_rows}_{}_{}", info.tag, split as u8, swiglu as u8);
            let esz = data_esize(w.ty);
            let dstride = if swiglu { "(args.ne01 / 2)" } else { "args.ne01" };
            let k = kernel(&name, &["w", "x", "tab"], &["out"], || {
                let body = format!(
                    "  const uint tok  = threadgroup_position_in_grid.x;\n\
                     \x20 const uint tile = threadgroup_position_in_grid.z;\n\
                     \x20 threadgroup float4 shm4[{smem16}];\n\
                     \x20 mv_args args;\n\
                     \x20 args.ne00 = x_shape[1];\n\
                     \x20 args.ne01 = w_shape[w_ndim - 2];\n\
                     \x20 args.nb01 = (uint64_t) w_shape[w_ndim - 1] * {esz};\n\
                     \x20 device const char * src0 = (device const char *) w;\n\
                     \x20 device const T * yrow = x + (uint64_t) tok * args.ne00;\n\
                     \x20 device float * drow = out + (uint64_t) tok * {dstride};\n\
                     \x20 {}\n",
                    mv_call(w.ty, &info, nr0, nsg, m_rows, split, swiglu)
                );
                (mv_header(w.ty, &info), body)
            })?;
            FAST_KERNELS.with(|c| c.borrow_mut().insert(key, k.clone()));
            k
        }
    };
    let out_n = if swiglu { w.n / 2 } else { w.n };
    let ntg = if swiglu { out_n.div_ceil((nr0 / 2) * nsg) } else { w.n.div_ceil(rows_per_tg) };
    let osh = [m as i32, out_n as i32];
    let [r] = unsafe {
        kern.apply_into(
            &[&w.data, x, &tab()],
            &[(&osh, Dtype::Float32)],
            (dims3(32 * n_tok_groups)?, nsg as i32, dims3(ntg)?),
            (32, nsg as i32, 1),
            &[("T", TArg::dtype(x.dtype()))],
        )?
    };
    Ok(r)
}

fn qmatmul_mv(w: &QTensor, x: &Array, m: usize) -> Result<Array> {
    qmatmul_mv_inner(w, x, m, false)
}

fn qmatmul_mv_id_inner(w: &QTensor, x: &Array, ids: &Array, m: usize, e: usize, swiglu: bool) -> Result<Array> {
    let info = type_info(w.ty);
    let (rows_per_tg, nr0, nsg, split, smem) = mv_geometry(w.ty, &info, w.k, w.n);
    let key = FastKey::MvId(w.ty, nr0 as u8, nsg as u8, split, swiglu);
    let kern = match FAST_KERNELS.with(|c| c.borrow().get(&key).cloned()) {
        Some(k) => k,
        None => {
            let smem16 = smem.div_ceil(16).max(1);
            let name = format!("qmvid_{}_{nr0}_{nsg}_{}_{}", info.tag, split as u8, swiglu as u8);
            let esz = data_esize(w.ty);
            let dstride = if swiglu { "(args.ne01 / 2)" } else { "args.ne01" };
            let k = kernel(&name, &["w", "x", "ids", "tab"], &["out"], || {
                let body = format!(
                    "  const uint tile = threadgroup_position_in_grid.x;\n\
                     \x20 const uint pair = threadgroup_position_in_grid.z;\n\
                     \x20 threadgroup float4 shm4[{smem16}];\n\
                     \x20 const int ne20 = ids_shape[1];\n\
                     \x20 const int expert = ids[pair];\n\
                     \x20 mv_args args;\n\
                     \x20 args.ne00 = x_shape[x_ndim - 1];\n\
                     \x20 args.ne01 = w_shape[1];\n\
                     \x20 args.nb01 = (uint64_t) w_shape[2] * {esz};\n\
                     \x20 const uint xrow = x_ndim == 2 ? pair / ne20 : pair;\n\
                     \x20 device const char * src0 = (device const char *) w + (uint64_t) expert * args.ne01 * args.nb01;\n\
                     \x20 device const T * yrow = x + (uint64_t) xrow * args.ne00;\n\
                     \x20 device float * drow = out + (uint64_t) pair * {dstride};\n\
                     \x20 {}\n",
                    mv_call(w.ty, &info, nr0, nsg, 1, split, swiglu)
                );
                (mv_header(w.ty, &info), body)
            })?;
            FAST_KERNELS.with(|c| c.borrow_mut().insert(key, k.clone()));
            k
        }
    };
    let out_n = if swiglu { w.n / 2 } else { w.n };
    let ntg = if swiglu { out_n.div_ceil((nr0 / 2) * nsg) } else { w.n.div_ceil(rows_per_tg) };
    let osh = [m as i32, e as i32, out_n as i32];
    let [r] = unsafe {
        kern.apply_into(
            &[&w.data, x, ids, &tab()],
            &[(&osh, Dtype::Float32)],
            (dims3(32 * ntg)?, nsg as i32, dims3(m * e)?),
            (32, nsg as i32, 1),
            &[("T", TArg::dtype(x.dtype()))],
        )?
    };
    Ok(r)
}

fn qmatmul_mv_id(w: &QTensor, x: &Array, ids: &Array, m: usize, e: usize) -> Result<Array> {
    qmatmul_mv_id_inner(w, x, ids, m, e, false)
}

// ---------------------------------------------------------------------------------------------
// few-row mat-mat on simdgroup matrices (ggml kernel_mul_mv_mma_gen)

fn qmatmul_mma(w: &QTensor, x: &Array, m: usize) -> Result<Array> {
    let info = type_info(w.ty);
    let rt = if m > 8 { 2 } else { 1 };
    let (nt, nsg) = mma_geometry(w.n, w.k, rt);
    let smem16 = nsg * nt * rt * 16;
    let name = format!("qmma_{}_{nt}_{rt}_{nsg}", info.tag);
    let esz = data_esize(w.ty);
    let kern = kernel(&name, &["w", "x", "tab"], &["out"], || {
        let mut parts: Vec<String> = info.extra.iter().map(|s| s.to_string()).collect();
        parts.push(deq_section(&info));
        parts.push("mma_gen".into());
        let p: Vec<&str> = parts.iter().map(|s| s.as_str()).collect();
        let body = format!(
            "  threadgroup float4 shm4[{smem16}];\n\
             \x20 mma_args args;\n\
             \x20 args.ne00 = x_shape[1];\n\
             \x20 args.ne01 = w_shape[w_ndim - 2];\n\
             \x20 args.ne11 = x_shape[0];\n\
             \x20 args.nb01 = (uint64_t) w_shape[w_ndim - 1] * {esz};\n\
             \x20 mul_mv_mma_gen_impl<{nt}, {rt}, {nsg}, {}, {}, {}<float4x4>, T>(args, (device const char *) w, x, out, \
             (threadgroup char *) shm4, uint3(threadgroup_position_in_grid.x, threadgroup_position_in_grid.z, 0), \
             (ushort) thread_index_in_simdgroup, (ushort) simdgroup_index_in_threadgroup, tab);\n",
            info.block,
            info.nl,
            deq_fn(&info)
        );
        (build_header(&p), body)
    })?;
    let osh = [m as i32, w.n as i32];
    let [r] = unsafe {
        kern.apply_into(
            &[&w.data, x, &tab()],
            &[(&osh, Dtype::Float32)],
            (dims3(32 * w.n.div_ceil(8 * nt))?, nsg as i32, dims3(m.div_ceil(8 * rt))?),
            (32, nsg as i32, 1),
            &[("T", TArg::dtype(x.dtype()))],
        )?
    };
    Ok(r)
}

// ---------------------------------------------------------------------------------------------
// tiled mat-mat

/// Threadgroup element types of the mat-mat kernels: weights dequantize to half (exact float
/// weights stay float), activations are staged in the same type.
fn mm_types(ty: GgmlType) -> (&'static str, &'static str) {
    match ty {
        GgmlType::F32 | GgmlType::BF16 => ("float", "float4x4"),
        _ => ("half", "half4x4"),
    }
}

fn mm_header(info: &TypeInfo) -> String {
    let mut parts: Vec<String> = info.extra.iter().map(|s| s.to_string()).collect();
    parts.push(deq_section(info));
    parts.push("mm".into());
    let p: Vec<&str> = parts.iter().map(|s| s.as_str()).collect();
    build_header(&p)
}

fn mm_smem16(s0: &str) -> usize {
    let es = if s0 == "float" { 4 } else { 2 };
    (64 * 32 * es + 32 * 32 * es).max(8192) / 16
}

fn qmatmul_mm(w: &QTensor, x: &Array, m: usize) -> Result<Array> {
    let info = type_info(w.ty);
    let (s0, s04) = mm_types(w.ty);
    let bc = w.n % 64 != 0 || m % 32 != 0;
    let name = format!("qmm_{}_{}", info.tag, bc as u8);
    let esz = data_esize(w.ty);
    let kern = kernel(&name, &["w", "x", "tab"], &["out"], || {
        let body = format!(
            "  threadgroup float4 shm4[{}];\n\
             \x20 mm_args args;\n\
             \x20 args.ne00 = x_shape[1];\n\
             \x20 args.ne0  = w_shape[w_ndim - 2];\n\
             \x20 args.ne1  = x_shape[0];\n\
             \x20 args.nb01 = (uint64_t) w_shape[w_ndim - 1] * {esz};\n\
             \x20 mul_mm_impl<{s0}, {s0}, {}, {}, {}<{s04}>, T, {bc}>(args, (device const char *) w, x, out, \
             (threadgroup char *) shm4, threadgroup_position_in_grid, (ushort) thread_index_in_threadgroup, \
             (ushort) simdgroup_index_in_threadgroup, tab);\n",
            mm_smem16(s0),
            info.block,
            info.nl,
            deq_fn(&info)
        );
        (mm_header(&info), body)
    })?;
    let osh = [m as i32, w.n as i32];
    let [r] = unsafe {
        kern.apply_into(
            &[&w.data, x, &tab()],
            &[(&osh, Dtype::Float32)],
            (dims3(128 * m.div_ceil(32))?, dims3(w.n.div_ceil(64))?, 1),
            (128, 1, 1),
            &[("T", TArg::dtype(x.dtype()))],
        )?
    };
    Ok(r)
}

/// Whether the Metal 4 tensor API (`matmul2d` on the GPU neural accelerators) is used for the
/// mat-mat kernels: on Apple GPU family 10 (M5) and later, like ggml. `QWEN4_QUANT_TENSOR=0|1`
/// overrides the detection.
pub fn use_tensor_api() -> bool {
    static T: OnceLock<bool> = OnceLock::new();
    *T.get_or_init(|| {
        if let Ok(v) = std::env::var("QWEN4_QUANT_TENSOR") {
            return v != "0";
        }
        gpu_arch_gen().is_some_and(|g| g >= 17)
    })
}

/// Generation number of the GPU architecture string MLX reports (`applegpu_g17s` -> 17).
fn gpu_arch_gen() -> Option<u32> {
    // SAFETY: plain mlx-c queries on objects created and freed here.
    let arch = unsafe {
        let mut info = mlx_sys::mlx_device_info_new();
        let dev = mlx_sys::mlx_device_new_type(mlx_sys::mlx_device_type__MLX_GPU, 0);
        let mut ptr: *const std::ffi::c_char = std::ptr::null();
        let ok = mlx_sys::mlx_device_info_get(&mut info, dev) == 0
            && mlx_sys::mlx_device_info_get_string(&mut ptr, info, c"architecture".as_ptr()) == 0
            && !ptr.is_null();
        let s = if ok { Some(std::ffi::CStr::from_ptr(ptr).to_string_lossy().into_owned()) } else { None };
        mlx_sys::mlx_device_info_free(info);
        mlx_sys::mlx_device_free(dev);
        s
    }?;
    let g = arch.split("_g").nth(1)?;
    g.chars().take_while(|c| c.is_ascii_digit()).collect::<String>().parse().ok()
}

fn mm_tensor_header(info: &TypeInfo) -> String {
    let mut parts: Vec<String> = info.extra.iter().map(|s| s.to_string()).collect();
    parts.push(deq_section(info));
    parts.push("mm".into());
    parts.push("mm_tensor".into());
    let p: Vec<&str> = parts.iter().map(|s| s.as_str()).collect();
    build_header(&p)
}

/// Dense mat-mat on the tensor API: 64 weight rows x 128 activation rows per threadgroup.
fn qmatmul_mm_tensor(w: &QTensor, x: &Array, m: usize) -> Result<Array> {
    let info = type_info(w.ty);
    let esz = data_esize(w.ty);
    // float weights are staged like quantized ones (faster than ggml's direct variant here)
    let direct = MMT_DIRECT.with(|v| *v.borrow()) && matches!(w.ty, GgmlType::F16 | GgmlType::BF16);
    let sa = match w.ty {
        GgmlType::BF16 => "bfloat",
        _ => "half",
    };
    let tt = tensor_tile(m, w.ty.is_float());
    let TensorTile { nrb, nra, nkt, nsg } = if direct { TensorTile { nra: 64, nsg: 4, ..tt } } else { tt };
    let name = format!("qmmt_{}_{nrb}_{nra}_{nkt}_{nsg}_{}", info.tag, direct as u8);
    let kern = kernel(&name, &["w", "x", "tab"], &["out"], || {
        let call = if direct {
            format!(
                "mul_mm_tensor_direct_impl<{nrb}, {}, T>(args, (device const char *) w, x, out, threadgroup_position_in_grid);",
                float_t0(w.ty)
            )
        } else {
            format!(
                "threadgroup float4 shm4[{}];\n  mul_mm_tensor_impl<{nrb}, {nra}, {nkt}, {nsg}, {sa}, {}, {}, {}<{sa}4x4>, T>(args, \
                 (device const char *) w, x, out, (threadgroup char *) shm4, threadgroup_position_in_grid, \
                 (ushort) thread_index_in_threadgroup, tab);",
                2 * nra * nkt * 2 / 16,
                info.block,
                info.nl,
                deq_fn(&info)
            )
        };
        let body = format!(
            "  mm_args args;\n\
             \x20 args.ne00 = x_shape[1];\n\
             \x20 args.ne0  = w_shape[w_ndim - 2];\n\
             \x20 args.ne1  = x_shape[0];\n\
             \x20 args.nb01 = (uint64_t) w_shape[w_ndim - 1] * {esz};\n\
             \x20 {call}\n"
        );
        (mm_tensor_header(&info), body)
    })?;
    let osh = [m as i32, w.n as i32];
    let [r] = unsafe {
        kern.apply_into(
            &[&w.data, x, &tab()],
            &[(&osh, Dtype::Float32)],
            (dims3(32 * nsg * m.div_ceil(nrb))?, dims3(w.n.div_ceil(nra))?, 1),
            (32 * nsg as i32, 1, 1),
            &[("T", TArg::dtype(x.dtype()))],
        )?
    };
    Ok(r)
}

/// Tile of the tensor-API dense kernel: `nrb` activation rows x `nra` weight rows per threadgroup
/// of `nsg` simdgroups, K step `nkt`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TensorTile {
    pub nrb: usize,
    pub nra: usize,
    pub nkt: usize,
    pub nsg: usize,
}

thread_local! {
    /// Forced tile of the tensor-API dense kernel (benchmarking).
    static MMT_TILE: RefCell<Option<TensorTile>> = const { RefCell::new(None) };
    /// Use ggml's direct (unstaged) tensor kernel for f16/bf16 weights (benchmarking).
    static MMT_DIRECT: RefCell<bool> = const { RefCell::new(false) };
}

/// Selects ggml's direct tensor kernel for f16/bf16 weights (benchmarking).
pub fn set_tensor_direct(on: bool) {
    MMT_DIRECT.with(|v| *v.borrow_mut() = on);
}

/// Forces the tile of the tensor-API dense kernel (`None` = automatic, by m).
pub fn set_tensor_tile(t: Option<TensorTile>) {
    MMT_TILE.with(|v| *v.borrow_mut() = t);
}

/// Measured on an M6: 64 weight rows, K step 64 and 4 simdgroups throughout; the activation tile
/// follows m up to 64 rows (128 for float weights, which dequantize for free).
fn tensor_tile(m: usize, float_weights: bool) -> TensorTile {
    if let Some(t) = MMT_TILE.with(|v| *v.borrow()) {
        return t;
    }
    let nrb = if m <= 16 {
        16
    } else if m <= 32 {
        32
    } else if m <= 64 || !float_weights {
        64
    } else {
        128
    };
    TensorTile { nrb, nra: 64, nkt: 64, nsg: 4 }
}

/// Groups the `m * e` (token, slot) entries of `ids` by expert (ggml `kernel_mul_mm_id_map0`):
/// returns the tile descriptors `[n_tiles, (expert, first entry, rows <= ntile) * ...]`, the entry
/// list (`token * e + slot`, grouped by expert) and the static upper bound of the tile count.
fn group_by_expert(ids: &Array, ne02: usize, m: usize, e: usize, ntile: usize) -> Result<(Array, Array, usize)> {
    ensure!(ne02 <= 1024, "too many experts ({ne02}) for the grouping kernel");
    let n_rows = m * e;
    let max_tiles = n_rows.min(n_rows.div_ceil(ntile) + ne02.min(n_rows) - 1);
    let map_name = format!("qmap0_{ne02}_{e}_{ntile}");
    let map = kernel(&map_name, &["ids"], &["tpe", "hids"], || {
        let shm_u32 = 2 * ne02 + (ne02 * e).div_ceil(2);
        let body = format!(
            "  threadgroup uint32_t shm[{shm_u32}];\n\
             \x20 mul_mm_id_map0_impl<{ne02}, {e}, {ntile}>(ids_shape[0], ids, tpe, hids, (threadgroup char *) shm, \
             (ushort) thread_position_in_threadgroup.x, (ushort) threads_per_threadgroup.x);\n"
        );
        (build_header(&["mm_id_map0"]), body)
    })?;
    let tsh = [(1 + 3 * max_tiles) as i32];
    let hsh = [(n_rows + ne02) as i32];
    let [tpe, hids] = unsafe {
        map.apply_into(
            &[ids],
            &[(&tsh, Dtype::Uint32), (&hsh, Dtype::Int32)],
            (ne02 as i32, 1, 1),
            (ne02 as i32, 1, 1),
            &[],
        )?
    };
    Ok((tpe, hids, max_tiles))
}

/// (nt, nsg) of the few-row simdgroup-matrix kernels for `n` rows of `k` weights (ggml's
/// `kernel_mul_mv_mma_gen` heuristics, simdgroups capped at 8).
fn mma_geometry(n: usize, k: usize, rt: usize) -> (usize, usize) {
    let mut nsg: usize = if n <= 64 { 32 } else if n <= 6144 { 16 } else { 8 };
    nsg = nsg.min(8);
    while nsg > 1 && nsg > k / 64 {
        nsg /= 2;
    }
    let mut nt = 4usize;
    let cap = (16384 / (nsg * rt * 256)).min(n / (128 * 8)).max(1);
    while nt > 1 && nt > cap {
        nt /= 2;
    }
    (nt, nsg)
}

/// MoE few-row kernel: map0 grouping into tiles of 8 entries of one expert, then
/// `mul_mv_mma_id_impl` (each active expert matrix read once per tile).
fn qmatmul_mma_id(w: &QTensor, x: &Array, ids: &Array, m: usize, e: usize) -> Result<Array> {
    let info = type_info(w.ty);
    let rt = 1;
    let (tpe, hids, max_tiles) = group_by_expert(ids, w.n_expert, m, e, 8 * rt)?;
    // 4 simdgroups x 4 row tiles (32 weight rows per threadgroup) measured best on an M6 for both
    // MoE shapes of the model (2048x512 and 512x2048)
    let mut nsg = 4usize;
    while nsg > 1 && nsg > w.k / 64 {
        nsg /= 2;
    }
    let mut nt = 4usize;
    while nt > 1 && 8 * nt > w.n {
        nt /= 2;
    }
    let smem16 = nsg * nt * rt * 16;
    let esz = data_esize(w.ty);
    let name = format!("qmmaid_{}_{nt}_{rt}_{nsg}_{e}", info.tag);
    let kern = kernel(&name, &["w", "x", "tpe", "hids", "tab"], &["out"], || {
        let mut parts: Vec<String> = info.extra.iter().map(|s| s.to_string()).collect();
        parts.push(deq_section(&info));
        parts.push("mma_gen".into());
        parts.push("mma_id".into());
        let p: Vec<&str> = parts.iter().map(|s| s.as_str()).collect();
        let body = format!(
            "  threadgroup float4 shm4[{smem16}];\n\
             \x20 mma_id_args args;\n\
             \x20 args.ne00 = x_shape[x_ndim - 1];\n\
             \x20 args.ne01 = w_shape[1];\n\
             \x20 args.ne20 = {e};\n\
             \x20 args.ne11 = x_ndim == 3 ? x_shape[1] : 1;\n\
             \x20 args.nb01 = (uint64_t) w_shape[2] * {esz};\n\
             \x20 args.nb02 = (uint64_t) args.ne01 * args.nb01;\n\
             \x20 mul_mv_mma_id_impl<{nt}, {rt}, {nsg}, {}, {}, {}<float4x4>, T>(args, (device const char *) w, x, tpe, hids, out, \
             (threadgroup char *) shm4, threadgroup_position_in_grid, (ushort) thread_index_in_simdgroup, \
             (ushort) simdgroup_index_in_threadgroup, tab);\n",
            info.block,
            info.nl,
            deq_fn(&info)
        );
        (build_header(&p), body)
    })?;
    let osh = [m as i32, e as i32, w.n as i32];
    let [r] = unsafe {
        kern.apply_into(
            &[&w.data, x, &tpe, &hids, &tab()],
            &[(&osh, Dtype::Float32)],
            (dims3(32 * max_tiles)?, dims3(nsg * w.n.div_ceil(8 * nt))?, 1),
            (32, nsg as i32, 1),
            &[("T", TArg::dtype(x.dtype()))],
        )?
    };
    Ok(r)
}

fn qmatmul_mm_id(w: &QTensor, x: &Array, ids: &Array, m: usize, e: usize) -> Result<Array> {
    let info = type_info(w.ty);
    let ne02 = w.n_expert;

    // 1. group the (token, slot) entries by expert
    let (tpe, hids, max_tiles) = group_by_expert(ids, ne02, m, e, 32)?;

    // 2. one 64x32 tile per (row block, entry tile)
    let tensor = use_tensor_api();
    let (s0, s04) = if tensor {
        match w.ty {
            GgmlType::BF16 => ("bfloat", "bfloat4x4"),
            _ => ("half", "half4x4"),
        }
    } else {
        mm_types(w.ty)
    };
    let imp = if tensor { "mul_mm_id_tensor_impl" } else { "mul_mm_id_impl" };
    let smem16 = mm_smem16(s0);
    let name = format!("qmmid{}_{}_{e}", if tensor { "t" } else { "" }, info.tag);
    let esz = data_esize(w.ty);
    let kern = kernel(&name, &["w", "x", "tpe", "hids", "tab"], &["out"], || {
        let body = format!(
            "  threadgroup float4 shm4[{smem16}];\n\
             \x20 mm_id_args args;\n\
             \x20 args.ne00 = x_shape[x_ndim - 1];\n\
             \x20 args.ne0  = w_shape[1];\n\
             \x20 args.ne20 = {e};\n\
             \x20 args.ne11 = x_ndim == 3 ? x_shape[1] : 1;\n\
             \x20 args.nb01 = (uint64_t) w_shape[2] * {esz};\n\
             \x20 args.nb02 = (uint64_t) args.ne0 * args.nb01;\n\
             \x20 {imp}<{s0}, {s0}, {}, {}, {}<{s04}>, T>(args, (device const char *) w, x, tpe, hids, out, \
             (threadgroup char *) shm4, threadgroup_position_in_grid, (ushort) thread_index_in_threadgroup, \
             (ushort) thread_index_in_simdgroup, (ushort) simdgroup_index_in_threadgroup, tab);\n",
            info.block,
            info.nl,
            deq_fn(&info)
        );
        (if tensor { mm_tensor_header(&info) } else { mm_header(&info) }, body)
    })?;
    let osh = [m as i32, e as i32, w.n as i32];
    let [r] = unsafe {
        kern.apply_into(
            &[&w.data, x, &tpe, &hids, &tab()],
            &[(&osh, Dtype::Float32)],
            (dims3(128 * max_tiles)?, dims3(w.n.div_ceil(64))?, 1),
            (128, 1, 1),
            &[("T", TArg::dtype(x.dtype()))],
        )?
    };
    Ok(r)
}

// ---------------------------------------------------------------------------------------------
// public API

/// `x @ W^T` for a dense weight: `x [.., k]` (f32 / bf16 / f16) -> `[.., n]` f32.
pub fn qmatmul(w: &QTensor, x: &Array) -> Result<Array> {
    ensure!(w.n_expert == 1 && w.data.ndim() == 2, "qmatmul on an expert tensor; use qmatmul_id");
    let shape = x.shape().to_vec();
    ensure!(!shape.is_empty() && *shape.last().unwrap() as usize == w.k, "qmatmul: x {shape:?} vs k={}", w.k);
    let m: usize = shape[..shape.len() - 1].iter().map(|&d| d as usize).product();
    let x2 = act(x)?;
    let x2 = if shape.len() == 2 { x2 } else { x2.reshape(&[m as i32, w.k as i32])? };
    let t = thresholds();
    let y = if m == 0 {
        Array::zeros::<f32>(&[0, w.n as i32])?
    } else if w.ty.is_float() && (w.k % 4 != 0 || m * w.k < 8) {
        // tiny float weights (e.g. conv taps): plain MLX matmul in f32
        x2.as_dtype(Dtype::Float32)?.matmul(w.data.as_dtype(Dtype::Float32)?.t())?
    } else if m <= t.mv_max || w.k % 32 != 0 || (m <= t.mma_max && w.k % 64 != 0) {
        qmatmul_mv(w, &x2, m)?
    } else if m <= t.mma_max {
        qmatmul_mma(w, &x2, m)?
    } else if w.ty == GgmlType::F32 {
        x2.as_dtype(Dtype::Float32)?.matmul(w.data.t())?
    } else if use_tensor_api() {
        qmatmul_mm_tensor(w, &x2, m)?
    } else {
        qmatmul_mm(w, &x2, m)?
    };
    if shape.len() == 2 {
        Ok(y)
    } else {
        let mut os = shape.clone();
        *os.last_mut().unwrap() = w.n as i32;
        Ok(y.reshape(&os)?)
    }
}

/// MoE matmul: `ids [m, e]` (i32 expert indices, all valid), `x [m, k]` (shared by the `e`
/// slots) or `[m, e, k]` -> `[m, e, n]` f32 with `out[t, s] = x[t(, s)] @ W[ids[t, s]]^T`.
pub fn qmatmul_id(w: &QTensor, x: &Array, ids: &Array) -> Result<Array> {
    ensure!(w.data.ndim() == 3, "qmatmul_id needs an expert tensor");
    ensure!(ids.ndim() == 2, "ids must be [m, e]");
    let m = ids.shape()[0] as usize;
    let e = ids.shape()[1] as usize;
    let xs = x.shape();
    match xs.len() {
        2 => ensure!(xs[0] as usize == m && xs[1] as usize == w.k, "qmatmul_id: x {xs:?}, ids {:?}, k={}", ids.shape(), w.k),
        3 => ensure!(
            xs[0] as usize == m && xs[1] as usize == e && xs[2] as usize == w.k,
            "qmatmul_id: x {xs:?}, ids {:?}, k={}",
            ids.shape(),
            w.k
        ),
        _ => bail!("qmatmul_id: x must be [m, k] or [m, e, k], got {xs:?}"),
    }
    if m == 0 || e == 0 {
        return Ok(Array::zeros::<f32>(&[m as i32, e as i32, w.n as i32])?);
    }
    ensure!(!w.ty.is_float() || (w.k % 4 == 0 && w.k >= 8), "qmatmul_id: float experts need k % 4 == 0, k >= 8");
    let x = act(x)?;
    let ids = if ids.dtype() == Dtype::Int32 { ids.clone() } else { ids.as_dtype(Dtype::Int32)? };
    let t = thresholds();
    if m >= t.mmid_min && w.k % 32 == 0 && w.n_expert <= 1024 {
        qmatmul_mm_id(w, &x, &ids, m, e)
    } else if m >= t.mmaid_min && w.k % 64 == 0 && w.n_expert <= 1024 {
        qmatmul_mma_id(w, &x, &ids, m, e)
    } else {
        qmatmul_mv_id(w, &x, &ids, m, e)
    }
}

/// Fused `swiglu_split(qmatmul(w, x))` for merged `[gate; up]` dense weights (e.g. `gate_up_sh`).
/// Uses fused GEMV epilogue on the mat-vec path (`m <= mv_max`) to eliminate the intermediate buffer and launch.
pub fn qmatmul_swiglu(w: &QTensor, x: &Array) -> Result<Array> {
    let shape = x.shape();
    let m: usize = shape[..shape.len() - 1].iter().map(|&d| d as usize).product();
    let t = thresholds();
    if m > 0 && m <= t.mv_max && w.n % 2 == 0 && supports_swiglu(w.ty) {
        let info = type_info(w.ty);
        let (_, nr0, _, split, _) = mv_geometry(w.ty, &info, w.k, w.n);
        if !split && nr0 % 2 == 0 {
            let x2 = act(x)?;
            let x2 = if shape.len() == 2 { x2 } else { x2.reshape(&[m as i32, w.k as i32])? };
            let y = qmatmul_mv_inner(w, &x2, m, true)?;
            return if shape.len() == 2 {
                Ok(y)
            } else {
                let mut os = shape.to_vec();
                *os.last_mut().unwrap() = (w.n / 2) as i32;
                Ok(y.reshape(&os)?)
            };
        }
    }
    crate::kernels::fused::swiglu_split(&qmatmul(w, x)?)
}

/// Fused `swiglu_split(qmatmul_id(w, x, ids))` for merged `[gate; up]` MoE weights (`gate_up_exps`).
/// Uses fused GEMV epilogue on the mat-vec path to eliminate 40 launches/token and intermediate buffers.
pub fn qmatmul_id_swiglu(w: &QTensor, x: &Array, ids: &Array) -> Result<Array> {
    let m = ids.shape()[0] as usize;
    let e = ids.shape()[1] as usize;
    let t = thresholds();
    let use_mv = m > 0 && m < t.mmaid_min && m < t.mmid_min;
    if use_mv && e > 0 && w.n % 2 == 0 && supports_swiglu(w.ty) {
        let info = type_info(w.ty);
        let (_, nr0, _, split, _) = mv_geometry(w.ty, &info, w.k, w.n);
        if !split && nr0 % 2 == 0 {
            let x = act(x)?;
            let ids = if ids.dtype() == Dtype::Int32 { ids.clone() } else { ids.as_dtype(Dtype::Int32)? };
            return qmatmul_mv_id_inner(w, &x, &ids, m, e, true);
        }
    }
    crate::kernels::fused::swiglu_split(&qmatmul_id(w, x, ids)?)
}

/// Dequantizes the whole tensor to `[n, k]` (or `[n_expert, n, k]`) of `dtype` (f32/f16/bf16).
pub fn dequantize(w: &QTensor, dtype: Dtype) -> Result<Array> {
    ensure!(
        matches!(dtype, Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16),
        "dequantize: unsupported dtype {dtype:?}"
    );
    if w.ty.is_float() {
        return Ok(if w.data.dtype() == dtype { w.data.clone() } else { w.data.as_dtype(dtype)? });
    }
    let info = type_info(w.ty);
    let rows = w.n * w.n_expert;
    let rb = w.ty.row_bytes(w.k);
    let w2 = if w.data.ndim() == 2 { w.data.clone() } else { w.data.reshape(&[rows as i32, rb as i32])? };
    let name = format!("qdeq_{}", info.tag);
    let bb = w.ty.block_bytes();
    let kern = kernel(&name, &["w", "tab"], &["out"], || {
        let mut parts: Vec<String> = info.extra.iter().map(|s| s.to_string()).collect();
        parts.push(deq_section(&info));
        let p: Vec<&str> = parts.iter().map(|s| s.as_str()).collect();
        let body = format!(
            "  const uint64_t gid = thread_position_in_grid.x;\n\
             \x20 const int rb = w_shape[1];\n\
             \x20 const int nchunk = rb / {bb} * {nl};\n\
             \x20 if (gid >= (uint64_t) w_shape[0] * nchunk) return;\n\
             \x20 const uint64_t row = gid / nchunk;\n\
             \x20 const int c = gid % nchunk;\n\
             \x20 device const {block} * xb = (device const {block} *)((device const char *) w + row * rb) + c / {nl};\n\
             \x20 float4x4 r;\n\
             \x20 {deq}<float4x4>(xb, c % {nl}, r, tab);\n\
             \x20 device vec<D, 4> * o = (device vec<D, 4> *)(out + row * nchunk * 16 + 16 * c);\n\
             \x20 for (int i = 0; i < 4; ++i) o[i] = vec<D, 4>(r[i]);\n",
            nl = info.nl,
            block = info.block,
            deq = deq_fn(&info)
        );
        (build_header(&p), body)
    })?;
    let total = rows * (w.k / 16);
    let osh = [rows as i32, w.k as i32];
    let [y] = unsafe {
        kern.apply_into(
            &[&w2, &tab()],
            &[(&osh, dtype)],
            (dims3(total.div_ceil(256) * 256)?, 1, 1),
            (256, 1, 1),
            &[("D", TArg::dtype(dtype))],
        )?
    };
    if w.data.ndim() == 2 {
        Ok(y)
    } else {
        Ok(y.reshape(&[w.n_expert as i32, w.n as i32, w.k as i32])?)
    }
}

/// Number of distinct kernels created so far (diagnostics).
pub fn cached_kernels() -> usize {
    KERNELS.with(|c| c.borrow().len())
}
