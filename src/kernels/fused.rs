//! Fused Metal kernels for the element-wise chains between the matmuls. Decoding a token runs
//! ~40 layers × dozens of small ops; each fused kernel here replaces 3–15 MLX ops (and their
//! intermediate buffers), which is what keeps the per-token dispatch overhead below the time the
//! GPU spends streaming the weights.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use anyhow::Result;
use mlx_rs::{Array, Dtype};

use crate::mx::{FastKernel, TArg};

thread_local! {
    static KERNELS: RefCell<HashMap<&'static str, Rc<FastKernel>>> = RefCell::new(HashMap::new());
    static SCALAR_F32: RefCell<HashMap<u32, Array>> = RefCell::new(HashMap::new());
    static ROPE_PARAMS: RefCell<HashMap<(u32, u32), Array>> = RefCell::new(HashMap::new());
}

struct Spec {
    name: &'static str,
    inputs: &'static [&'static str],
    outputs: &'static [&'static str],
    header: &'static str,
    source: &'static str,
}

fn get_kernel(spec: &Spec) -> Result<Rc<FastKernel>> {
    if let Some(k) = KERNELS.with(|c| c.borrow().get(spec.name).cloned()) {
        return Ok(k);
    }
    let k = Rc::new(FastKernel::new(spec.name, spec.inputs, spec.outputs, spec.source, spec.header, true)?);
    KERNELS.with(|c| c.borrow_mut().insert(spec.name, k.clone()));
    Ok(k)
}

fn launch<const NOUT: usize>(
    spec: &Spec,
    inputs: &[&Array],
    outputs: &[(&[i32], Dtype); NOUT],
    grid: (i32, i32, i32),
    tg: (i32, i32, i32),
    tmpl: &[(&'static str, i32)],
) -> Result<[Array; NOUT]> {
    let kernel = get_kernel(spec)?;
    let mut targs = [("", TArg::Int(0)); 6];
    for (i, &(n, v)) in tmpl.iter().enumerate() {
        targs[i] = (n, TArg::Int(v));
    }
    // SAFETY: every kernel below indexes its inputs within the shapes the wrappers check and
    // writes each output element from exactly one thread.
    unsafe { kernel.apply_into(inputs, outputs, grid, tg, &targs[..tmpl.len()]) }
}

fn scalar_arr(v: f32) -> Array {
    let bits = v.to_bits();
    SCALAR_F32.with(|c| {
        let mut map = c.borrow_mut();
        map.entry(bits).or_insert_with(|| Array::from_slice(&[v], &[1])).clone()
    })
}

fn rope_params_arr(eps: f32, rope_base: f32) -> Array {
    let key = (eps.to_bits(), rope_base.to_bits());
    ROPE_PARAMS.with(|c| {
        let mut map = c.borrow_mut();
        map.entry(key).or_insert_with(|| Array::from_slice(&[eps, rope_base], &[2])).clone()
    })
}

// ---------------------------------------------------------------------------------------------
// hyper-connections

const HC_NORM: Spec = Spec {
    name: "qwen4_hc_norm_v2",
    inputs: &["x", "w", "eps"],
    outputs: &["out"],
    header: "",
    source: r#"
    // grid (256, rows, 1), tg (256, 1, 1): single-pass float4 register-cached RMSNorm
    threadgroup float part[8];
    const uint tid = thread_position_in_threadgroup.x;
    const uint row = threadgroup_position_in_grid.y;
    constexpr int VEC = D / 4;
    constexpr int NITER = (VEC + 255) / 256;
    device const float4 * xr4 = (device const float4 *)(x + (size_t) row * D);
    float4 reg[NITER];
    float acc = 0.0f;
    #pragma clang loop unroll(full)
    for (int it = 0; it < NITER; ++it) {
        const uint idx = tid + it * 256;
        if (idx < (uint) VEC) {
            const float4 v = xr4[idx];
            reg[it] = v;
            acc += dot(v, v);
        }
    }
    acc = simd_sum(acc);
    if (thread_index_in_simdgroup == 0) part[simdgroup_index_in_threadgroup] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = part[0] + part[1] + part[2] + part[3] + part[4] + part[5] + part[6] + part[7];
    const float r = metal::rsqrt(tot / D + eps[0]);
    device const float4 * wr4 = (device const float4 *)(w + (row % HC) * D);
    device float4 * o4 = (device float4 *)(out + (size_t) row * D);
    #pragma clang loop unroll(full)
    for (int it = 0; it < NITER; ++it) {
        const uint idx = tid + it * 256;
        if (idx < (uint) VEC) {
            o4[idx] = reg[it] * r * wr4[idx];
        }
    }
"#,
};

/// Grouped RMSNorm of x [T, hc, D] (any layout) scaled by gamma [hc, D].
pub fn hc_norm(x: &Array, w: &Array, eps: f32) -> Result<Array> {
    let sh = x.shape();
    let (hc, d) = (w.shape()[0], w.shape()[1]);
    anyhow::ensure!(d % 4 == 0, "hc_norm: D={d} must be a multiple of 4");
    let rows = x.size() as i32 / d;
    let eps_a = scalar_arr(eps);
    let [o] = launch(&HC_NORM, &[x, w, &eps_a], &[(sh, Dtype::Float32)], (256, rows, 1), (256, 1, 1), &[("D", d), ("HC", hc)])?;
    Ok(o)
}

const HC_COMBINE_NORM: Spec = Spec {
    name: "qwen4_hc_combine_norm_v2",
    inputs: &["res", "blk", "li", "w", "eps"],
    outputs: &["new_res", "xn"],
    header: "",
    source: r#"
    // grid (256, T, 1), tg (256, 1, 1): 1 threadgroup per token, reads blk ONCE for all HC streams,
    // fuses hc_combine + hc_norm across all HC streams with a single barrier.
    threadgroup float part[8][HC];
    const uint tid = thread_position_in_threadgroup.x;
    const uint t   = threadgroup_position_in_grid.y;
    const uint sg  = simdgroup_index_in_threadgroup;
    const uint ln  = thread_index_in_simdgroup;
    const int  L   = li_shape[1];
    constexpr int VEC   = D / 4;
    constexpr int NITER = (VEC + 255) / 256;

    device const float4 * b4 = (device const float4 *)(blk + (size_t) t * D);
    float4 bv[NITER];
    #pragma clang loop unroll(full)
    for (int it = 0; it < NITER; ++it) {
        const uint idx = tid + it * 256;
        if (idx < (uint) VEC) bv[it] = b4[idx];
    }

    float4 reg[HC][NITER];
    #pragma clang loop unroll(full)
    for (int c = 0; c < HC; ++c) {
        const float inj = li[(size_t) t * L + OFF + c] * (1.0f / HC);
        const float sc  = 2.0f / (1.0f + metal::exp(-inj));
        const size_t row = (size_t) t * HC + c;
        device const float4 * r4 = (device const float4 *)(res + row * D);
        device float4 * nr4 = (device float4 *)(new_res + row * D);
        float acc = 0.0f;
        #pragma clang loop unroll(full)
        for (int it = 0; it < NITER; ++it) {
            const uint idx = tid + it * 256;
            if (idx < (uint) VEC) {
                const float4 v = r4[idx] + bv[it] * sc;
                reg[c][it] = v;
                nr4[idx] = v;
                acc += dot(v, v);
            }
        }
        acc = simd_sum(acc);
        if (ln == 0) part[sg][c] = acc;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (int c = 0; c < HC; ++c) {
        float tot = part[0][c] + part[1][c] + part[2][c] + part[3][c]
                  + part[4][c] + part[5][c] + part[6][c] + part[7][c];
        const float inv = metal::rsqrt(tot / D + eps[0]);
        device const float4 * w4  = (device const float4 *)(w + c * D);
        device float4 * xn4 = (device float4 *)(xn + ((size_t) t * HC + c) * D);
        #pragma clang loop unroll(full)
        for (int it = 0; it < NITER; ++it) {
            const uint idx = tid + it * 256;
            if (idx < (uint) VEC) {
                xn4[idx] = reg[c][it] * inv * w4[idx];
            }
        }
    }
"#,
};

/// Fused hc_combine(res, blk, li, off) + hc_norm(new_res, w, eps) -> (new_res, xn).
pub fn hc_combine_norm(res: &Array, blk: &Array, li: &Array, off: i32, w: &Array, eps: f32) -> Result<(Array, Array)> {
    let (t, hc, d) = (res.shape()[0], res.shape()[1], res.shape()[2]);
    anyhow::ensure!(d % 4 == 0, "hc_combine_norm: D={d} must be a multiple of 4");
    let eps_a = scalar_arr(eps);
    let sh = [t, hc, d];
    let [new_res, xn] = launch(
        &HC_COMBINE_NORM,
        &[res, blk, li, w, &eps_a],
        &[(&sh, Dtype::Float32), (&sh, Dtype::Float32)],
        (256, t, 1),
        (256, 1, 1),
        &[("D", d), ("HC", hc), ("OFF", off)],
    )?;
    Ok((new_res, xn))
}

const HC_COMBINE_MOE_NORM: Spec = Spec {
    name: "qwen4_hc_combine_moe_norm",
    inputs: &["res", "down", "mw", "sh", "shg", "li", "w", "eps"],
    outputs: &["new_res", "xn"],
    header: "",
    source: r#"
    // grid (256, T, 1), tg (256, 1, 1): fuses moe_sum + hc_combine + hc_norm in one pass!
    threadgroup float part[8][HC];
    const uint tid = thread_position_in_threadgroup.x;
    const uint t   = threadgroup_position_in_grid.y;
    const uint sg  = simdgroup_index_in_threadgroup;
    const uint ln  = thread_index_in_simdgroup;
    const int  L   = li_shape[1];
    const int  LG  = shg_shape[1];
    constexpr int VEC   = D / 4;
    constexpr int NITER = (VEC + 255) / 256;

    const float g = shg[(size_t) t * LG + GOFF];
    const float sh_sc = 1.0f / (1.0f + metal::exp(-g));
    device const float4 * down4 = (device const float4 *) down;
    device const float4 * sh4   = (device const float4 *)(sh + (size_t) t * D);

    float4 bv[NITER];
    #pragma clang loop unroll(full)
    for (int it = 0; it < NITER; ++it) {
        const uint idx = tid + it * 256;
        if (idx < (uint) VEC) {
            float4 acc = sh4[idx] * sh_sc;
            #pragma clang loop unroll(full)
            for (int k = 0; k < K; ++k) {
                acc += mw[t * K + k] * down4[((size_t) t * K + k) * VEC + idx];
            }
            bv[it] = acc;
        }
    }

    float4 reg[HC][NITER];
    #pragma clang loop unroll(full)
    for (int c = 0; c < HC; ++c) {
        const float inj = li[(size_t) t * L + OFF + c] * (1.0f / HC);
        const float sc  = 2.0f / (1.0f + metal::exp(-inj));
        const size_t row = (size_t) t * HC + c;
        device const float4 * r4 = (device const float4 *)(res + row * D);
        device float4 * nr4 = (device float4 *)(new_res + row * D);
        float acc = 0.0f;
        #pragma clang loop unroll(full)
        for (int it = 0; it < NITER; ++it) {
            const uint idx = tid + it * 256;
            if (idx < (uint) VEC) {
                const float4 v = r4[idx] + bv[it] * sc;
                reg[c][it] = v;
                nr4[idx] = v;
                acc += dot(v, v);
            }
        }
        acc = simd_sum(acc);
        if (ln == 0) part[sg][c] = acc;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (int c = 0; c < HC; ++c) {
        float tot = part[0][c] + part[1][c] + part[2][c] + part[3][c]
                  + part[4][c] + part[5][c] + part[6][c] + part[7][c];
        const float inv = metal::rsqrt(tot / D + eps[0]);
        device const float4 * w4  = (device const float4 *)(w + c * D);
        device float4 * xn4 = (device float4 *)(xn + ((size_t) t * HC + c) * D);
        #pragma clang loop unroll(full)
        for (int it = 0; it < NITER; ++it) {
            const uint idx = tid + it * 256;
            if (idx < (uint) VEC) {
                xn4[idx] = reg[c][it] * inv * w4[idx];
            }
        }
    }
"#,
};

/// Fused moe_sum(down, mw, sh, shg, goff) + hc_combine(res, blk, li, off) + hc_norm(new_res, w, eps).
pub fn hc_combine_moe_norm(
    res: &Array,
    down: &Array,
    mw: &Array,
    sh: &Array,
    shg: &Array,
    goff: i32,
    li: &Array,
    off: i32,
    w: &Array,
    eps: f32,
) -> Result<(Array, Array)> {
    let (t, hc, d) = (res.shape()[0], res.shape()[1], res.shape()[2]);
    let k = down.shape()[1];
    anyhow::ensure!(d % 4 == 0, "hc_combine_moe_norm: D={d} must be a multiple of 4");
    let eps_a = scalar_arr(eps);
    let osh = [t, hc, d];
    let [new_res, xn] = launch(
        &HC_COMBINE_MOE_NORM,
        &[res, down, mw, sh, shg, li, w, &eps_a],
        &[(&osh, Dtype::Float32), (&osh, Dtype::Float32)],
        (256, t, 1),
        (256, 1, 1),
        &[("D", d), ("HC", hc), ("OFF", off), ("K", k), ("GOFF", goff)],
    )?;
    Ok((new_res, xn))
}

const HC_COMBINE_MOE: Spec = Spec {
    name: "qwen4_hc_combine_moe",
    inputs: &["res", "down", "mw", "sh", "shg", "li"],
    outputs: &["new_res"],
    header: "",
    source: r#"
    // grid (D/4, T, 1), tg (min(D/4, 256), 1, 1): fuses moe_sum + hc_combine across all HC streams
    const uint d4 = thread_position_in_grid.x;
    const uint t  = thread_position_in_grid.y;
    const int  L  = li_shape[1];
    const int  LG = shg_shape[1];
    constexpr int D4 = D / 4;
    const float g = shg[(size_t) t * LG + GOFF];
    const float sh_sc = 1.0f / (1.0f + metal::exp(-g));
    device const float4 * down4 = (device const float4 *) down;
    float4 blk = ((device const float4 *) sh)[(size_t) t * D4 + d4] * sh_sc;
    #pragma clang loop unroll(full)
    for (int k = 0; k < K; ++k) {
        blk += mw[t * K + k] * down4[((size_t) t * K + k) * D4 + d4];
    }
    device const float4 * r4 = (device const float4 *) res;
    device float4 * o4 = (device float4 *) new_res;
    #pragma clang loop unroll(full)
    for (int c = 0; c < HC; ++c) {
        const float inj = li[(size_t) t * L + OFF + c] * (1.0f / HC);
        const float sc  = 2.0f / (1.0f + metal::exp(-inj));
        const size_t o  = ((size_t) t * HC + c) * D4 + d4;
        o4[o] = r4[o] + blk * sc;
    }
"#,
};

/// Fused moe_sum(down, mw, sh, shg, goff) + hc_combine(res, blk, li, off).
pub fn hc_combine_moe(
    res: &Array,
    down: &Array,
    mw: &Array,
    sh: &Array,
    shg: &Array,
    goff: i32,
    li: &Array,
    off: i32,
) -> Result<Array> {
    let (t, hc, d) = (res.shape()[0], res.shape()[1], res.shape()[2]);
    let k = down.shape()[1];
    let d4 = d / 4;
    let osh = [t, hc, d];
    let [o] = launch(
        &HC_COMBINE_MOE,
        &[res, down, mw, sh, shg, li],
        &[(&osh, Dtype::Float32)],
        (d4, t, 1),
        (d4.min(256), 1, 1),
        &[("D", d), ("HC", hc), ("OFF", off), ("K", k), ("GOFF", goff)],
    )?;
    Ok(o)
}

const HC_UP_GATE_MEAN_Q8_0: Spec = Spec {
    name: "qwen4_hc_up_gate_mean_q8_0",
    inputs: &["w", "li", "xn"],
    outputs: &["out"],
    header: r#"
typedef struct { half d; int8_t qs[32]; } q8_0_blk;
"#,
    source: r#"
    // Fuses hc_lo(li) + qmatmul(Q8_0 [256 -> HC*D]) + hc_gate_mean(xn, gate) -> [M_ROWS, D]
    // grid (32, NSG, ceil(D / (NRD * NSG))), tg (32, NSG, 1)
    constexpr int NRD = 4;
    constexpr int NSG = 2;
    const uint tiisg = thread_index_in_simdgroup;
    const uint sgitg = simdgroup_index_in_threadgroup;
    const uint tile  = threadgroup_position_in_grid.z;
    const int d0 = (int)(tile * NSG + sgitg) * NRD;
    if (d0 >= D) return;

    const short ix = tiisg / 4; // 0..7 (block in 256/32 = 8 blocks)
    const short il = tiisg % 4; // 0..3 (8 elements = 2 float4s)
    const int k_off = ix * 32 + il * 8;

    float4 lo0[M_ROWS];
    float4 lo1[M_ROWS];
    #pragma clang loop unroll(full)
    for (short m = 0; m < M_ROWS; ++m) {
        device const float4 * l4 = (device const float4 *)(li + (size_t) m * L + k_off);
        const float4 v0 = l4[0] * (1.0f / HC);
        const float4 v1 = l4[1] * (1.0f / HC);
        lo0[m] = v0 / (1.0f + metal::exp(-v0));
        lo1[m] = v1 / (1.0f + metal::exp(-v1));
    }

    float acc[M_ROWS][NRD];
    #pragma clang loop unroll(full)
    for (short m = 0; m < M_ROWS; ++m) {
        #pragma clang loop unroll(full)
        for (short r = 0; r < NRD; ++r) acc[m][r] = 0.0f;
    }

    const size_t rb = (size_t) w_shape[1];
    device const char * wbase = (device const char *) w;

    #pragma clang loop unroll(full)
    for (short c = 0; c < HC; ++c) {
        #pragma clang loop unroll(full)
        for (short r = 0; r < NRD; ++r) {
            const int d = d0 + r;
            const int row = c * D + min(d, D - 1);
            device const q8_0_blk & xb = ((device const q8_0_blk *)(wbase + (size_t) row * rb))[ix];
            device const packed_char4 * qs4 = (device const packed_char4 *)(xb.qs + il * 8);
            const float4 q0 = float4(qs4[0]);
            const float4 q1 = float4(qs4[1]);
            const float sc = float(xb.d);
            #pragma clang loop unroll(full)
            for (short m = 0; m < M_ROWS; ++m) {
                const float g = simd_sum((dot(q0, lo0[m]) + dot(q1, lo1[m])) * sc);
                if (tiisg == 0) {
                    const float xv = xn[((size_t) m * HC + c) * D + min(d, D - 1)];
                    acc[m][r] += xv / (1.0f + metal::exp(-g));
                }
            }
        }
    }

    if (tiisg == 0) {
        #pragma clang loop unroll(full)
        for (short m = 0; m < M_ROWS; ++m) {
            device float * orow = out + (size_t) m * D;
            #pragma clang loop unroll(full)
            for (short r = 0; r < NRD; ++r) {
                if (d0 + r < D) {
                    orow[d0 + r] = acc[m][r] * (1.0f / HC);
                }
            }
        }
    }
"#,
};

/// Fused hc_lo + Q8_0 hc_up (rank=256) + hc_gate_mean for m in 1..=4.
pub fn hc_up_gate_mean_q8_0(w_data: &Array, li: &Array, xn: &Array, hc: i32, d: i32) -> Result<Array> {
    let m = li.shape()[0];
    let l = li.shape()[1];
    anyhow::ensure!((1..=4).contains(&m), "hc_up_gate_mean_q8_0 expects 1 <= m <= 4, got {m}");
    let ntg = (d as usize).div_ceil(8) as i32; // NRD=4 * NSG=2 = 8
    let osh = [m, d];
    let [o] = launch(
        &HC_UP_GATE_MEAN_Q8_0,
        &[w_data, li, xn],
        &[(&osh, Dtype::Float32)],
        (32, 2, ntg),
        (32, 2, 1),
        &[("D", d), ("HC", hc), ("L", l), ("M_ROWS", m)],
    )?;
    Ok(o)
}

const HC_UP_GATE_MEAN_MM_Q8_0: Spec = Spec {
    name: "qwen4_hc_up_gate_mean_mm_q8_0_v2",
    inputs: &["w", "lo", "xn"],
    outputs: &["out"],
    header: r#"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
typedef struct { half d; int8_t qs[32]; } q8_0_blk;
"#,
    source: r#"
    // Metal 4 matmul2d fused Q8_0 hc_up (K=256) + hc_gate_mean for prefill (T > 4).
    // Tile: NRB=64 tokens x NRD=32 cols of D, NKT=64, NSG=4 (128 threads).
    // Total shmem = ONLY 8 KB: sa0[32,64] half (4 KB) + sa1[32,64] half (4 KB) aliased with sc[64,32] float (8 KB)!
    // Double-buffered sa (1 barrier per K=64 step); reads lo[T, 256] (512 KB, 100% L2-resident) directly.
    // Grid: (128 * ceil(T / 64), ceil(D / 32), 1), tg (128, 1, 1).
    constexpr int NRB = 64;
    constexpr int NRD = 32;
    constexpr int NKT = 64;

    threadgroup float sc[NRB * NRD];     // 8 KB: aliased with sa0 (4 KB) + sa1 (4 KB)
    threadgroup half * sa0 = (threadgroup half *) sc;
    threadgroup half * sa1 = sa0 + NRD * NKT;

    const int T = lo_shape[0];
    const uint tiitg = thread_position_in_threadgroup.x;
    const int m0 = (int) threadgroup_position_in_grid.x * NRB;
    const int d0 = (int) threadgroup_position_in_grid.y * NRD;
    const int tileM = min(NRB, T - m0);

    // Each thread owns 16 output elements (4 float4s): r_m in 0..63, r_d in {0, 16}.
    const int r_m = (int)(tiitg / 2);
    const int r_d = (int)(tiitg % 2) * 16;
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    float4 acc2 = float4(0.0f);
    float4 acc3 = float4(0.0f);

    // 32 rows x 4 chunks of 16 weights = 128 threads -> 1 chunk (16 weights) per thread!
    const int a_row  = (int)(tiitg / 4);         // 0..31
    const int a_chk  = (int)(tiitg % 4);         // 0..3 (blk_off = a_chk / 2, half_blk = a_chk % 2)
    const int a_blk  = a_chk / 2;
    const int a_qoff = (a_chk % 2) * 16;
    const size_t rb  = (size_t) w_shape[1];
    device const char * wbase = (device const char *) w;
    device float * ptrB = (device float *) lo;

    auto tA0 = tensor(sa0, dextents<int32_t, 2>(NKT, NRD), array<int, 2>({1, NKT}));
    auto tB0 = tensor(ptrB + (size_t) m0 * 256, dextents<int32_t, 2>(NKT, tileM), array<int, 2>({1, 256}));
    auto tC  = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc, dextents<int32_t, 2>(NRD, NRB));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(NRB, NRD, static_cast<int>(dynamic_extent), false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    #pragma clang loop unroll(full)
    for (int c = 0; c < HC; ++c) {
        auto cT = mm.template get_destination_cooperative_tensor<decltype(tB0), decltype(tA0), float>();
        device const q8_0_blk * w_row = (device const q8_0_blk *)(wbase + (size_t)(c * D + d0 + a_row) * rb);

        // Preload k0 = 0 into sa0
        if (c > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            device const q8_0_blk & xb = w_row[a_blk];
            const half hd = xb.d;
            device const packed_char4 * qs4 = (device const packed_char4 *)(xb.qs + a_qoff);
            threadgroup half4 * dst4 = (threadgroup half4 *)(sa0 + a_row * NKT + a_chk * 16);
            dst4[0] = half4(qs4[0]) * hd;
            dst4[1] = half4(qs4[1]) * hd;
            dst4[2] = half4(qs4[2]) * hd;
            dst4[3] = half4(qs4[3]) * hd;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int buf = 0;
        #pragma clang loop unroll(full)
        for (int k0 = 0; k0 < 256; k0 += NKT) {
            threadgroup half * cur_sa = (buf == 0) ? sa0 : sa1;
            threadgroup half * nxt_sa = (buf == 0) ? sa1 : sa0;

            auto tAv = tensor(cur_sa, dextents<int32_t, 2>(NKT, NRD), array<int, 2>({1, NKT}));
            auto tBv = tensor(ptrB + k0 + (size_t) m0 * 256, dextents<int32_t, 2>(NKT, tileM), array<int, 2>({1, 256}));
            mm.run(tBv, tAv, cT);

            if (k0 + NKT < 256) {
                device const q8_0_blk & xb = w_row[((k0 + NKT) / 32) + a_blk];
                const half hd = xb.d;
                device const packed_char4 * qs4 = (device const packed_char4 *)(xb.qs + a_qoff);
                threadgroup half4 * dst4 = (threadgroup half4 *)(nxt_sa + a_row * NKT + a_chk * 16);
                dst4[0] = half4(qs4[0]) * hd;
                dst4[1] = half4(qs4[1]) * hd;
                dst4[2] = half4(qs4[2]) * hd;
                dst4[3] = half4(qs4[3]) * hd;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                buf ^= 1;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        cT.store(tC);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (m0 + r_m < T) {
            threadgroup const float4 * g4 = (threadgroup const float4 *)(sc + r_m * NRD + r_d);
            device const float4 * x4 = (device const float4 *)(xn + ((size_t)(m0 + r_m) * HC + c) * D + d0 + r_d);
            acc0 += x4[0] / (1.0f + metal::exp(-g4[0]));
            acc1 += x4[1] / (1.0f + metal::exp(-g4[1]));
            acc2 += x4[2] / (1.0f + metal::exp(-g4[2]));
            acc3 += x4[3] / (1.0f + metal::exp(-g4[3]));
        }
    }

    if (m0 + r_m < T) {
        device float4 * o4 = (device float4 *)(out + (size_t)(m0 + r_m) * D + d0 + r_d);
        o4[0] = acc0 * (1.0f / HC);
        o4[1] = acc1 * (1.0f / HC);
        o4[2] = acc2 * (1.0f / HC);
        o4[3] = acc3 * (1.0f / HC);
    }
"#,
};

/// Metal 4 matmul2d fused Q8_0 hc_up (rank=256) + hc_gate_mean for prefill (T > 4, D % 32 == 0).
pub fn hc_up_gate_mean_mm_q8_0(w_data: &Array, lo: &Array, xn: &Array, hc: i32, d: i32) -> Result<Array> {
    let t = lo.shape()[0];
    anyhow::ensure!(d % 32 == 0, "hc_up_gate_mean_mm_q8_0: D={d} must be a multiple of 32");
    let gx = 128 * (t as usize).div_ceil(64) as i32;
    let gy = d / 32;
    let osh = [t, d];
    let [o] = launch(
        &HC_UP_GATE_MEAN_MM_Q8_0,
        &[w_data, lo, xn],
        &[(&osh, Dtype::Float32)],
        (gx, gy, 1),
        (128, 1, 1),
        &[("D", d), ("HC", hc)],
    )?;
    Ok(o)
}

const HC_LO: Spec = Spec {
    name: "qwen4_hc_lo",
    inputs: &["li"],
    outputs: &["out"],
    header: "",
    source: r#"
    const uint i = thread_position_in_grid.x;
    const uint t = thread_position_in_grid.y;
    const float v = li[(size_t) t * L + i] * (1.0f / HC);
    out[(size_t) t * RANK + i] = v / (1.0f + metal::exp(-v));
"#,
};

/// silu(li[:, :rank] / hc): the low-rank gate input of a hyper-connection mixer.
pub fn hc_lo(li: &Array, rank: i32, hc: i32) -> Result<Array> {
    let t = li.shape()[0];
    let l = li.shape()[1];
    let osh = [t, rank];
    let [o] = launch(&HC_LO, &[li], &[(&osh, Dtype::Float32)], (rank, t, 1), (rank.min(256), 1, 1), &[("L", l), ("RANK", rank), ("HC", hc)])?;
    Ok(o)
}

const HC_GATE_MEAN: Spec = Spec {
    name: "qwen4_hc_gate_mean_v2",
    inputs: &["xn", "gate"],
    outputs: &["out"],
    header: "",
    source: r#"
    const uint d4 = thread_position_in_grid.x;
    const uint t = thread_position_in_grid.y;
    constexpr int D4 = D / 4;
    device const float4 * xn4 = (device const float4 *) xn;
    device const float4 * g4  = (device const float4 *) gate;
    float4 acc = float4(0.0f);
    #pragma clang loop unroll(full)
    for (int c = 0; c < HC; ++c) {
        const size_t o = ((size_t) t * HC + c) * D4 + d4;
        acc += xn4[o] / (1.0f + metal::exp(-g4[o]));
    }
    ((device float4 *) out)[(size_t) t * D4 + d4] = acc * (1.0f / HC);
"#,
};

/// mean over streams of xn * sigmoid(gate); xn [T, hc, D], gate [T, hc*D] -> [T, D].
pub fn hc_gate_mean(xn: &Array, gate: &Array) -> Result<Array> {
    let (t, hc, d) = (xn.shape()[0], xn.shape()[1], xn.shape()[2]);
    let d4 = d / 4;
    let osh = [t, d];
    let [o] = launch(&HC_GATE_MEAN, &[xn, gate], &[(&osh, Dtype::Float32)], (d4, t, 1), (d4.min(256), 1, 1), &[("D", d), ("HC", hc)])?;
    Ok(o)
}

const HC_COMBINE: Spec = Spec {
    name: "qwen4_hc_combine_v2",
    inputs: &["res", "blk", "li"],
    outputs: &["out"],
    header: "",
    source: r#"
    const uint d4 = thread_position_in_grid.x;
    const uint c = thread_position_in_grid.y;
    const uint t = thread_position_in_grid.z;
    constexpr int D4 = D / 4;
    const float inj = li[(size_t) t * L + OFF + c] * (1.0f / HC);
    const float w = 2.0f / (1.0f + metal::exp(-inj));
    const size_t o = ((size_t) t * HC + c) * D4 + d4;
    ((device float4 *) out)[o] = ((device const float4 *) res)[o] + ((device const float4 *) blk)[(size_t) t * D4 + d4] * w;
"#,
};

/// res [T, hc, D] + blk [T, D] scattered with weights 2*sigmoid(li[:, off + c] / hc).
pub fn hc_combine(res: &Array, blk: &Array, li: &Array, off: i32) -> Result<Array> {
    let (t, hc, d) = (res.shape()[0], res.shape()[1], res.shape()[2]);
    let l = li.shape()[1];
    let d4 = d / 4;
    let osh = [t, hc, d];
    let [o] = launch(
        &HC_COMBINE,
        &[res, blk, li],
        &[(&osh, Dtype::Float32)],
        (d4, hc, t),
        (d4.min(256), 1, 1),
        &[("D", d), ("HC", hc), ("L", l), ("OFF", off)],
    )?;
    Ok(o)
}

// ---------------------------------------------------------------------------------------------
// QSA Attention fused pre/post ops

const ATTN_PREP_QKV: Spec = Spec {
    name: "qwen4_attn_prep_qkv",
    inputs: &["qg", "kvi", "q_norm", "k_norm", "pos0", "params"],
    outputs: &["qh", "kh", "vh"],
    header: "",
    source: r#"
    // grid (128, NH + 2 * NKV, T), tg (128, 1, 1)
    // HD = 256 (each thread owns i and i + 128), N_ROT <= 128.
    // OUT_F32 = 0 -> half outputs; OUT_F32 = 1 -> float outputs.
    threadgroup float part[4];
    threadgroup float rbuf[N_ROT];
    const uint tid = thread_position_in_threadgroup.x;
    const uint grp = threadgroup_position_in_grid.y;
    const uint t   = threadgroup_position_in_grid.z;
    const uint T   = (uint) qg_shape[0];
    constexpr int HALF_HD = HD / 2;
    constexpr int HALF_ROT = N_ROT / 2;

    if (grp < (uint) NH) {
        // Q head `h = grp`: lives at qg[t, (2*h)*HD .. +HD]
        const uint h = grp;
        device const float * src = qg + ((size_t) t * NH * 2 + 2 * h) * HD;
        const float x0 = src[tid];
        const float x1 = src[tid + HALF_HD];
        float s = simd_sum(x0 * x0 + x1 * x1);
        if (thread_index_in_simdgroup == 0) part[simdgroup_index_in_threadgroup] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot = part[0] + part[1] + part[2] + part[3];
        const float r = metal::rsqrt(tot / HD + params[0]);
        const float y0 = x0 * r * q_norm[tid];
        const float y1 = x1 * r * q_norm[tid + HALF_HD];
        if (tid < (uint) N_ROT) rbuf[tid] = y0;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float o0 = y0;
        if (tid < (uint) N_ROT) {
            const uint i = tid < (uint) HALF_ROT ? tid : tid - HALF_ROT;
            const float inv = metal::pow(params[1], -2.0f * (float) i / (float) N_ROT);
            const float ang = (float)(pos0[0] + (int) t) * inv;
            const float cs = metal::cos(ang);
            const float sn = metal::sin(ang);
            const float a = rbuf[i];
            const float b = rbuf[i + HALF_ROT];
            o0 = tid < (uint) HALF_ROT ? (a * cs - b * sn) : (b * cs + a * sn);
        }
        const size_t obase = ((size_t) h * T + t) * HD;
        if (OUT_F32) {
            ((device float *) qh)[obase + tid]           = o0;
            ((device float *) qh)[obase + tid + HALF_HD] = y1;
        } else {
            ((device half *) qh)[obase + tid]           = (half) o0;
            ((device half *) qh)[obase + tid + HALF_HD] = (half) y1;
        }
    } else if (grp < (uint)(NH + NKV)) {
        // K head `h = grp - NH`: lives at kvi[t, h*HD .. +HD]
        const uint h = grp - NH;
        device const float * src = kvi + (size_t) t * KVI_LD + h * HD;
        const float x0 = src[tid];
        const float x1 = src[tid + HALF_HD];
        float s = simd_sum(x0 * x0 + x1 * x1);
        if (thread_index_in_simdgroup == 0) part[simdgroup_index_in_threadgroup] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot = part[0] + part[1] + part[2] + part[3];
        const float r = metal::rsqrt(tot / HD + params[0]);
        const float y0 = x0 * r * k_norm[tid];
        const float y1 = x1 * r * k_norm[tid + HALF_HD];
        if (tid < (uint) N_ROT) rbuf[tid] = y0;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float o0 = y0;
        if (tid < (uint) N_ROT) {
            const uint i = tid < (uint) HALF_ROT ? tid : tid - HALF_ROT;
            const float inv = metal::pow(params[1], -2.0f * (float) i / (float) N_ROT);
            const float ang = (float)(pos0[0] + (int) t) * inv;
            const float cs = metal::cos(ang);
            const float sn = metal::sin(ang);
            const float a = rbuf[i];
            const float b = rbuf[i + HALF_ROT];
            o0 = tid < (uint) HALF_ROT ? (a * cs - b * sn) : (b * cs + a * sn);
        }
        const size_t obase = ((size_t) h * T + t) * HD;
        if (OUT_F32) {
            ((device float *) kh)[obase + tid]           = o0;
            ((device float *) kh)[obase + tid + HALF_HD] = y1;
        } else {
            ((device half *) kh)[obase + tid]           = (half) o0;
            ((device half *) kh)[obase + tid + HALF_HD] = (half) y1;
        }
    } else {
        // V head `h = grp - NH - NKV`: lives at kvi[t, (NKV + h)*HD .. +HD]
        const uint h = grp - NH - NKV;
        device const float * src = kvi + (size_t) t * KVI_LD + (NKV + h) * HD;
        const size_t obase = ((size_t) h * T + t) * HD;
        if (OUT_F32) {
            ((device float *) vh)[obase + tid]           = src[tid];
            ((device float *) vh)[obase + tid + HALF_HD] = src[tid + HALF_HD];
        } else {
            ((device half *) vh)[obase + tid]           = (half) src[tid];
            ((device half *) vh)[obase + tid + HALF_HD] = (half) src[tid + HALF_HD];
        }
    }
"#,
};

/// Fused Q/K RMSNorm + NEOX RoPE + transpose `[1, H, T, HD]` + cast to f16 (or f32).
/// `qg` is `[T, NH*2*HD]`, `kvi` is `[T, KVI_LD]` starting with `[K (NKV*HD) | V (NKV*HD) | ...]`.
pub fn attn_prep_qkv(
    qg: &Array,
    kvi: &Array,
    q_norm: &Array,
    k_norm: &Array,
    nh: i32,
    nkv: i32,
    hd: i32,
    n_rot: i32,
    pos0: i32,
    eps: f32,
    rope_base: f32,
    out_f32: bool,
) -> Result<(Array, Array, Array)> {
    let t = qg.shape()[0];
    let kvi_ld = kvi.shape()[1];
    anyhow::ensure!(hd == 256 && n_rot <= 128 && n_rot % 2 == 0, "attn_prep_qkv expects hd=256, n_rot<=128");
    let dt = if out_f32 { Dtype::Float32 } else { Dtype::Float16 };
    let pos_a = Array::from_slice(&[pos0], &[1]);
    let par_a = rope_params_arr(eps, rope_base);
    let qsh = [1, nh, t, hd];
    let kvsh = [1, nkv, t, hd];
    let [qh, kh, vh] = launch(
        &ATTN_PREP_QKV,
        &[qg, kvi, q_norm, k_norm, &pos_a, &par_a],
        &[(&qsh, dt), (&kvsh, dt), (&kvsh, dt)],
        (128, nh + 2 * nkv, t),
        (128, 1, 1),
        &[
            ("NH", nh),
            ("NKV", nkv),
            ("HD", hd),
            ("N_ROT", n_rot),
            ("KVI_LD", kvi_ld),
            ("OUT_F32", out_f32 as i32),
        ],
    )?;
    Ok((qh, kh, vh))
}

const ATTN_GATE_OUT: Spec = Spec {
    name: "qwen4_attn_gate_out",
    inputs: &["sdpa", "qg"],
    outputs: &["out"],
    header: "",
    source: r#"
    // grid (HD/4, NH, T), tg (min(HD/4, 256), 1, 1)
    // sdpa [1, NH, T, HD] (f16 or f32) -> transpose [T, NH*HD] f32 * sigmoid(gate from qg [T, NH*2*HD])
    const uint d4 = thread_position_in_grid.x;
    const uint h  = thread_position_in_grid.y;
    const uint t  = thread_position_in_grid.z;
    const uint T  = (uint) qg_shape[0];
    constexpr int HD4 = HD / 4;
    const size_t sidx = ((size_t) h * T + t) * HD4 + d4;
    float4 sv;
    if (IN_F32) {
        sv = ((device const float4 *) sdpa)[sidx];
    } else {
        sv = float4(((device const half4 *) sdpa)[sidx]);
    }
    const size_t gidx = ((size_t) t * NH * 2 + 2 * h + 1) * HD4 + d4;
    const float4 gv = ((device const float4 *) qg)[gidx];
    ((device float4 *) out)[((size_t) t * NH + h) * HD4 + d4] = sv / (1.0f + metal::exp(-gv));
"#,
};

/// Fused cast(f32) + transpose `[1, NH, T, HD] -> [T, NH*HD]` + multiply by `sigmoid(gate)`.
pub fn attn_gate_out(sdpa: &Array, qg: &Array, nh: i32, hd: i32) -> Result<Array> {
    let t = qg.shape()[0];
    let in_f32 = sdpa.dtype() == Dtype::Float32;
    let hd4 = hd / 4;
    let osh = [t, nh * hd];
    let [o] = launch(
        &ATTN_GATE_OUT,
        &[sdpa, qg],
        &[(&osh, Dtype::Float32)],
        (hd4, nh, t),
        (hd4.min(256), 1, 1),
        &[("NH", nh), ("HD", hd), ("IN_F32", in_f32 as i32)],
    )?;
    Ok(o)
}

// ---------------------------------------------------------------------------------------------
// Gated DeltaNet

const GDN_GATES: Spec = Spec {
    name: "qwen4_gdn_gates",
    inputs: &["ba", "dt_bias", "a"],
    outputs: &["g", "beta"],
    header: "",
    source: r#"
    const uint h = thread_position_in_grid.x;
    const uint t = thread_position_in_grid.y;
    const float b = ba[(size_t) t * 2 * HV + h];
    const float x = ba[(size_t) t * 2 * HV + HV + h] + dt_bias[h];
    const float sp = x > 20.0f ? x : metal::log(1.0f + metal::exp(x));
    g[t * HV + h] = sp * a[h];
    beta[t * HV + h] = 1.0f / (1.0f + metal::exp(-b));
"#,
};

/// (g, beta) [T, HV] from the beta/alpha projection [T, 2*HV]:
/// beta = sigmoid(b), g = softplus(alpha + dt_bias) * a  (a = -exp(A_log)).
pub fn gdn_gates(ba: &Array, dt_bias: &Array, a: &Array) -> Result<(Array, Array)> {
    let t = ba.shape()[0];
    let hv = dt_bias.shape()[0];
    let osh = [t, hv];
    let [g, beta] = launch(
        &GDN_GATES,
        &[ba, dt_bias, a],
        &[(&osh, Dtype::Float32), (&osh, Dtype::Float32)],
        (hv, t, 1),
        (hv, 1, 1),
        &[("HV", hv)],
    )?;
    Ok((g, beta))
}

const GDN_CONV: Spec = Spec {
    name: "qwen4_gdn_conv_v2",
    inputs: &["state", "qkvz", "w", "eps"],
    outputs: &["qo", "ko", "vo", "new_state"],
    header: "",
    source: r#"
    // grid (32, C/DS, T), tg (32, 1, 1): single simdgroup per head (DS=128 = 1 float4 per lane, ZERO barriers!)
    const uint lane = thread_position_in_threadgroup.x;
    const uint grp  = threadgroup_position_in_grid.y;
    const uint t    = threadgroup_position_in_grid.z;
    const int  T    = qkvz_shape[0];
    constexpr int DS4 = DS / 4; // 32
    constexpr int C4  = C / 4;
    constexpr int LD4 = LD / 4;
    const uint c4 = grp * DS4 + lane;
    const uint c0 = c4 * 4;

    device const float4 * st4 = (device const float4 *) state;
    device const float4 * q4  = (device const float4 *) qkvz;
    device const float4 * w4  = (device const float4 *) w; // [C, 4] (KC == 4)

    const float4 wc0 = w4[c0 + 0];
    const float4 wc1 = w4[c0 + 1];
    const float4 wc2 = w4[c0 + 2];
    const float4 wc3 = w4[c0 + 3];
    const float4 wt0 = float4(wc0.x, wc1.x, wc2.x, wc3.x);
    const float4 wt1 = float4(wc0.y, wc1.y, wc2.y, wc3.y);
    const float4 wt2 = float4(wc0.z, wc1.z, wc2.z, wc3.z);
    const float4 wt3 = float4(wc0.w, wc1.w, wc2.w, wc3.w);

    const int r0 = (int) t;
    const int r1 = r0 + 1;
    const int r2 = r0 + 2;
    const int r3 = r0 + 3;
    const float4 x0 = r0 < 3 ? st4[(size_t) r0 * C4 + c4] : q4[(size_t)(r0 - 3) * LD4 + c4];
    const float4 x1 = r1 < 3 ? st4[(size_t) r1 * C4 + c4] : q4[(size_t)(r1 - 3) * LD4 + c4];
    const float4 x2 = r2 < 3 ? st4[(size_t) r2 * C4 + c4] : q4[(size_t)(r2 - 3) * LD4 + c4];
    const float4 x3 = q4[(size_t)(r3 - 3) * LD4 + c4];

    const float4 acc = fma(x0, wt0, fma(x1, wt1, fma(x2, wt2, x3 * wt3)));
    float4 y = acc / (1.0f + metal::exp(-acc));

    if (grp < 2 * HK) {
        const float tot = simd_sum(dot(y, y));
        y *= metal::rsqrt(tot + eps[0]);
        if (grp < HK) {
            ((device float4 *) qo)[((size_t) t * HK + grp) * DS4 + lane] = y;
        } else {
            ((device float4 *) ko)[((size_t) t * HK + grp - HK) * DS4 + lane] = y;
        }
    } else {
        ((device float4 *) vo)[((size_t) t * HV + grp - 2 * HK) * DS4 + lane] = y;
    }
    if (t == 0) {
        device float4 * ns4 = (device float4 *) new_state;
        #pragma clang loop unroll(full)
        for (int j = 0; j < 3; ++j) {
            const int r = T + j;
            ns4[(size_t) j * C4 + c4] = r < 3 ? st4[(size_t) r * C4 + c4] : q4[(size_t)(r - 3) * LD4 + c4];
        }
    }
"#,
};

/// Causal depthwise conv over [state ; qkvz[:, :C]] + SiLU, split into L2-normalized q, k and v,
/// plus the next conv state. state [KC-1, C]; qkvz [T, LD]; w [C, KC].
/// Returns (q [T,HK,DS], k [T,HK,DS], v [T,HV,DS], new_state [KC-1, C]).
pub fn gdn_conv(state: &Array, qkvz: &Array, w: &Array, hk: i32, hv: i32, ds: i32, eps: f32) -> Result<(Array, Array, Array, Array)> {
    let t = qkvz.shape()[0];
    let ld = qkvz.shape()[1];
    let (c, kc) = (w.shape()[0], w.shape()[1]);
    anyhow::ensure!(c == (2 * hk + hv) * ds && state.shape() == [kc - 1, c] && ds == 128 && kc == 4, "gdn_conv shapes");
    let eps_a = scalar_arr(eps);
    let qksh = [t, hk, ds];
    let vsh = [t, hv, ds];
    let stsh = [kc - 1, c];
    let [q, k, v, ns] = launch(
        &GDN_CONV,
        &[state, qkvz, w, &eps_a],
        &[
            (&qksh, Dtype::Float32),
            (&qksh, Dtype::Float32),
            (&vsh, Dtype::Float32),
            (&stsh, Dtype::Float32),
        ],
        (32, c / ds, t),
        (32, 1, 1),
        &[("DS", ds), ("C", c), ("KC", kc), ("LD", ld), ("HK", hk), ("HV", hv)],
    )?;
    Ok((q, k, v, ns))
}

const GDN_OUT: Spec = Spec {
    name: "qwen4_gdn_out_v2",
    inputs: &["o", "norm", "qkvz", "eps"],
    outputs: &["out"],
    header: "",
    source: r#"
    // grid (32, HV, T), tg (32, 1, 1): single simdgroup per head (DS=128 = 1 float4 per lane, ZERO barriers!)
    const uint lane = thread_position_in_threadgroup.x;
    const uint h    = threadgroup_position_in_grid.y;
    const uint t    = threadgroup_position_in_grid.z;
    constexpr int DS4 = DS / 4;
    const size_t base4 = ((size_t) t * HV + h) * DS4;
    const float4 x = ((device const float4 *) o)[base4 + lane];
    const float tot = simd_sum(dot(x, x));
    const float r = metal::rsqrt(tot / DS + eps[0]);
    const float4 nw = ((device const float4 *) norm)[lane];
    const float4 z  = ((device const float4 *)(qkvz + (size_t) t * LD + ZOFF + h * DS))[lane];
    ((device float4 *) out)[base4 + lane] = x * r * nw / (1.0f + metal::exp(-z));
"#,
};

/// rms_norm(o) * norm * sigmoid(z) with z = qkvz[:, zoff + h*DS + j]; o [T, HV, DS] -> [T, HV*DS].
pub fn gdn_out(o: &Array, norm: &Array, qkvz: &Array, zoff: i32, eps: f32) -> Result<Array> {
    let (t, hv, ds) = (o.shape()[0], o.shape()[1], o.shape()[2]);
    let ld = qkvz.shape()[1];
    anyhow::ensure!(ds == 128 && zoff % 4 == 0 && ld % 4 == 0, "gdn_out expects ds=128");
    let eps_a = scalar_arr(eps);
    let osh = [t, hv * ds];
    let [r] = launch(
        &GDN_OUT,
        &[o, norm, qkvz, &eps_a],
        &[(&osh, Dtype::Float32)],
        (32, hv, t),
        (32, 1, 1),
        &[("DS", ds), ("HV", hv), ("LD", ld), ("ZOFF", zoff)],
    )?;
    Ok(r)
}

// ---------------------------------------------------------------------------------------------
// MoE

const MOE_ROUTE: Spec = Spec {
    name: "qwen4_moe_route",
    inputs: &["logits", "scale"],
    outputs: &["ids", "w"],
    header: "",
    source: r#"
    // grid (E, T, 1), tg (E, 1, 1): softmax over E experts, top-K, renormalize
    constexpr int NS = E / 32;
    threadgroup float pf[NS];
    threadgroup int   pi[NS];
    const uint e    = thread_position_in_threadgroup.x;
    const uint t    = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    const uint sg   = simdgroup_index_in_threadgroup;
    const float l = logits[(size_t) t * LD + e];
    float m = simd_max(l);
    if (lane == 0) pf[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = pf[0];
    for (int n = 1; n < NS; ++n) m = metal::max(m, pf[n]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float p = metal::exp(l - m);
    float s = simd_sum(p);
    if (lane == 0) pf[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s = 0.0f;
    for (int n = 0; n < NS; ++n) s += pf[n];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    p /= s;
    float cur = p;
    float selw[K];
    int   seli[K];
    float wsum = 0.0f;
    for (int k = 0; k < K; ++k) {
        const float bm = simd_max(cur);
        const int bi = simd_min(cur == bm ? (int) e : 1 << 30);
        if (lane == 0) { pf[sg] = bm; pi[sg] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float best = pf[0];
        int besti = pi[0];
        for (int n = 1; n < NS; ++n) {
            if (pf[n] > best || (pf[n] == best && pi[n] < besti)) { best = pf[n]; besti = pi[n]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((int) e == besti) cur = -1.0f;
        selw[k] = best;
        seli[k] = besti;
        wsum += best;
    }
    if (e < (uint) K) {
        const float sc = scale[0];
        float wv = selw[e] / metal::max(wsum, 6.103515625e-5f);
        if (sc != 0.0f) wv *= sc;
        ids[t * K + e] = seli[e];
        w[t * K + e] = wv;
    }
"#,
};

/// Router: softmax over the first `n_expert` logits of each row, top-k, weights renormalized to
/// sum 1 (then scaled by `scale` when it is not 0). logits [T, LD] -> (ids [T,k] i32, w [T,k]).
pub fn moe_route(logits: &Array, n_expert: i32, k: i32, scale: f32) -> Result<(Array, Array)> {
    let t = logits.shape()[0];
    let ld = logits.shape()[1];
    anyhow::ensure!(n_expert % 32 == 0 && n_expert <= 1024 && k <= n_expert, "moe_route: {n_expert} experts");
    let sc_a = scalar_arr(scale);
    let osh = [t, k];
    let [ids, w] = launch(
        &MOE_ROUTE,
        &[logits, &sc_a],
        &[(&osh, Dtype::Int32), (&osh, Dtype::Float32)],
        (n_expert, t, 1),
        (n_expert, 1, 1),
        &[("E", n_expert), ("K", k), ("LD", ld)],
    )?;
    Ok((ids, w))
}

const SWIGLU: Spec = Spec {
    name: "qwen4_swiglu_v2",
    inputs: &["gu"],
    outputs: &["out"],
    header: "",
    source: r#"
    const uint i4 = thread_position_in_grid.x;
    const uint r = thread_position_in_grid.y;
    constexpr int F4 = F / 4;
    device const float4 * gu4 = (device const float4 *) gu;
    const float4 g = gu4[(size_t) r * 2 * F4 + i4];
    const float4 u = gu4[(size_t) r * 2 * F4 + F4 + i4];
    ((device float4 *) out)[(size_t) r * F4 + i4] = g / (1.0f + metal::exp(-g)) * u;
"#,
};

/// silu(gate) * up for rows laid out [gate (F) | up (F)]: [..., 2F] -> [..., F].
pub fn swiglu_split(gu: &Array) -> Result<Array> {
    let sh = gu.shape();
    let f2 = *sh.last().unwrap();
    let f = f2 / 2;
    let rows = gu.size() as i32 / f2;
    let mut out_shape = [0i32; 4];
    out_shape[..sh.len()].copy_from_slice(sh);
    out_shape[sh.len() - 1] = f;
    let f4 = f / 4;
    let [o] = launch(&SWIGLU, &[gu], &[(&out_shape[..sh.len()], Dtype::Float32)], (f4, rows, 1), (f4.min(256), 1, 1), &[("F", f)])?;
    Ok(o)
}

const SWIGLU2: Spec = Spec {
    name: "qwen4_swiglu2_v2",
    inputs: &["g", "u"],
    outputs: &["out"],
    header: "",
    source: r#"
    const uint i4 = thread_position_in_grid.x;
    const float4 gv = ((device const float4 *) g)[i4];
    const float4 uv = ((device const float4 *) u)[i4];
    ((device float4 *) out)[i4] = gv / (1.0f + metal::exp(-gv)) * uv;
"#,
};

/// silu(g) * u, element-wise.
pub fn swiglu(g: &Array, u: &Array) -> Result<Array> {
    let n4 = g.size() as i32 / 4;
    let [o] = launch(&SWIGLU2, &[g, u], &[(g.shape(), Dtype::Float32)], (n4, 1, 1), (n4.min(256), 1, 1), &[])?;
    Ok(o)
}

const MOE_SUM: Spec = Spec {
    name: "qwen4_moe_sum_v2",
    inputs: &["down", "w", "sh", "shg"],
    outputs: &["out"],
    header: "",
    source: r#"
    const uint d4 = thread_position_in_grid.x;
    const uint t = thread_position_in_grid.y;
    constexpr int D4 = D / 4;
    device const float4 * down4 = (device const float4 *) down;
    float4 acc = float4(0.0f);
    #pragma clang loop unroll(full)
    for (int k = 0; k < K; ++k) acc += w[t * K + k] * down4[((size_t) t * K + k) * D4 + d4];
    const float g = shg[(size_t) t * LG + GOFF];
    const float sc = 1.0f / (1.0f + metal::exp(-g));
    ((device float4 *) out)[(size_t) t * D4 + d4] = acc + ((device const float4 *) sh)[(size_t) t * D4 + d4] * sc;
"#,
};

/// Σ_k w[t,k] * down[t,k,:] + sh[t,:] * sigmoid(shg[t, goff]).
pub fn moe_sum(down: &Array, w: &Array, sh: &Array, shg: &Array, goff: i32) -> Result<Array> {
    let (t, k, d) = (down.shape()[0], down.shape()[1], down.shape()[2]);
    let lg = shg.shape()[1];
    let d4 = d / 4;
    let osh = [t, d];
    let [o] = launch(
        &MOE_SUM,
        &[down, w, sh, shg],
        &[(&osh, Dtype::Float32)],
        (d4, t, 1),
        (d4.min(256), 1, 1),
        &[("D", d), ("K", k), ("LG", lg), ("GOFF", goff)],
    )?;
    Ok(o)
}
