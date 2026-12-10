//! Gated DeltaNet recurrence as a single high-throughput Metal kernel (decode, verify, and prefill).
//!
//! Per value head h (key head h % HK, as the GGUF lays the heads out) and token t:
//!   S   *= exp(g[t,h])
//!   d    = (v[t,h] - S k) * beta[t,h]
//!   S   += d ⊗ k
//!   o    = (S q) / sqrt(DK)
//! S is stored as M[j][i] (j: value dim, i: key dim), f32.
//!
//! Optimization design:
//! - Each lane holds 4 contiguous key elements (`float4`, 128-bit coalesced loads/stores for DK=128).
//! - Each simdgroup owns `NR = 4` consecutive value rows `j..j+3` in registers, reusing `k`, `q`,
//!   `decay`, `beta` 4x and loading/storing `v` and `out` as single `float4` vectors on lane 0.
//! - For prefill (`T >= 8`), `NSG = 4` simdgroups (16 value rows) cooperatively stage tiles of
//!   `BT = 16` tokens of `k`, `q`, `exp(g)`, `beta` in threadgroup memory (16 KB), cutting device
//!   memory traffic for `k`/`q` and `exp()` evaluations by 16x while preserving exact FP32 accuracy.
//! - Optionally fuses `gdn_gates` (`ba`, `dt_bias`, `a`) directly into the kernel (`FUSED_GATES=1`).

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use anyhow::Result;
use mlx_rs::{Array, Dtype};

use crate::mx::{FastKernel, TArg};

const SOURCE_SHORT: &str = r#"
    // grid (32, (DV/4), HV), tg (32, 4, 1) -> each simdgroup owns 4 rows j0..j0+3 of state
    // FUSED_GATES = 0: inputs (q, k, v, g, beta, state)
    // FUSED_GATES = 1: inputs (q, k, v, ba, dt_bias, a, state)
    const uint lane = thread_position_in_threadgroup.x;
    const uint j0   = thread_position_in_grid.y * 4;
    const uint hv   = thread_position_in_grid.z;
    const uint hk   = hv % HK;
    constexpr int DK4 = DK / 4;
    const int T = v_shape[0];
    const float scale = rsqrt((float) DK);

    device const float4 * st4 = (device const float4 *)(state + ((size_t) hv * DV + j0) * DK);
    float4 s0 = st4[0 * DK4 + lane];
    float4 s1 = st4[1 * DK4 + lane];
    float4 s2 = st4[2 * DK4 + lane];
    float4 s3 = st4[3 * DK4 + lane];

    const float dtb = FUSED_GATES ? dt_bias[hv] : 0.0f;
    const float av  = FUSED_GATES ? a[hv] : 0.0f;

    for (int t = 0; t < T; ++t) {
        const float4 kr = ((device const float4 *)(k + ((size_t) t * HK + hk) * DK))[lane];
        const float4 qr = ((device const float4 *)(q + ((size_t) t * HK + hk) * DK))[lane];
        float decay, b;
        if (FUSED_GATES) {
            const float bv = ba[(size_t) t * 2 * HV + hv];
            const float xv = ba[(size_t) t * 2 * HV + HV + hv] + dtb;
            const float sp = xv > 20.0f ? xv : metal::log(1.0f + metal::exp(xv));
            decay = metal::exp(sp * av);
            b     = 1.0f / (1.0f + metal::exp(-bv));
        } else {
            decay = metal::exp(g[t * HV + hv]);
            b     = beta[t * HV + hv];
        }

        s0 *= decay; s1 *= decay; s2 *= decay; s3 *= decay;
        const float kv0 = simd_sum(dot(s0, kr));
        const float kv1 = simd_sum(dot(s1, kr));
        const float kv2 = simd_sum(dot(s2, kr));
        const float kv3 = simd_sum(dot(s3, kr));

        float4 vv = float4(0.0f);
        if (lane == 0) {
            vv = *(device const float4 *)(v + ((size_t) t * HV + hv) * DV + j0);
        }
        vv = simd_broadcast_first(vv);
        const float4 d4 = (vv - float4(kv0, kv1, kv2, kv3)) * b;

        s0 = fma(kr, d4.x, s0);
        s1 = fma(kr, d4.y, s1);
        s2 = fma(kr, d4.z, s2);
        s3 = fma(kr, d4.w, s3);

        const float o0 = simd_sum(dot(s0, qr));
        const float o1 = simd_sum(dot(s1, qr));
        const float o2 = simd_sum(dot(s2, qr));
        const float o3 = simd_sum(dot(s3, qr));

        if (lane == 0) {
            *(device float4 *)(out + ((size_t) t * HV + hv) * DV + j0) = float4(o0, o1, o2, o3) * scale;
        }
    }

    device float4 * so4 = (device float4 *)(state_out + ((size_t) hv * DV + j0) * DK);
    so4[0 * DK4 + lane] = s0;
    so4[1 * DK4 + lane] = s1;
    so4[2 * DK4 + lane] = s2;
    so4[3 * DK4 + lane] = s3;
"#;

const SOURCE_TILED: &str = r#"
    // grid (32, (DV/8), HV), tg (32, 4, 1) -> 4 simdgroups x NR=8 rows = 32 rows/tg share BT=16 staged tokens!
    // Stages k (8 KB), q (8 KB), v (2 KB), out (2 KB) in shmem (20 KB), 2 barriers/tile, 8 interleaved simd_sums.
    constexpr int BT = 16;
    constexpr int DK4 = DK / 4; // 32
    threadgroup float4 sk[BT * DK4];   // 8 KB
    threadgroup float4 sq[BT * DK4];   // 8 KB
    threadgroup float4 sv[BT * 8];     // 2 KB (16 tokens x 32 floats = 128 float4s)
    threadgroup float4 sout[BT * 8];   // 2 KB (separate from sv -> eliminates 3rd barrier!)
    threadgroup float  sdec[BT];
    threadgroup float  sbet[BT];

    const uint lane  = thread_position_in_threadgroup.x;
    const uint sgitg = thread_position_in_threadgroup.y;
    const uint tid   = sgitg * 32 + lane; // 0..127
    const uint j_tg  = threadgroup_position_in_grid.y * 32;
    const uint j0    = j_tg + sgitg * 8;
    const uint hv    = thread_position_in_grid.z;
    const uint hk    = hv % HK;
    const int  T     = v_shape[0];
    const float scale = rsqrt((float) DK);

    device const float4 * st4 = (device const float4 *)(state + ((size_t) hv * DV + j0) * DK);
    float4 s0 = st4[0 * DK4 + lane];
    float4 s1 = st4[1 * DK4 + lane];
    float4 s2 = st4[2 * DK4 + lane];
    float4 s3 = st4[3 * DK4 + lane];
    float4 s4 = st4[4 * DK4 + lane];
    float4 s5 = st4[5 * DK4 + lane];
    float4 s6 = st4[6 * DK4 + lane];
    float4 s7 = st4[7 * DK4 + lane];

    const float dtb = FUSED_GATES ? dt_bias[hv] : 0.0f;
    const float av  = FUSED_GATES ? a[hv] : 0.0f;

    for (int t0 = 0; t0 < T; t0 += BT) {
        const int ntok = min(BT, T - t0);
        // Cooperatively load k, q (4 float4s/thread), v (128 float4s = 1 per thread!), and gates
        #pragma clang loop unroll(full)
        for (int it = 0; it < 4; ++it) {
            const int tt = sgitg + it * 4;
            if (tt < ntok) {
                const size_t base = ((size_t)(t0 + tt) * HK + hk) * DK;
                sk[tt * DK4 + lane] = ((device const float4 *)(k + base))[lane];
                sq[tt * DK4 + lane] = ((device const float4 *)(q + base))[lane];
            }
        }
        if (tid < (uint)(ntok * 8)) {
            const int tt  = (int)(tid / 8);
            const int blk = (int)(tid % 8);
            sv[tid] = *(device const float4 *)(v + ((size_t)(t0 + tt) * HV + hv) * DV + j_tg + blk * 4);
        }
        if ((int) tid < ntok) {
            const int t = t0 + (int) tid;
            if (FUSED_GATES) {
                const float bv = ba[(size_t) t * 2 * HV + hv];
                const float xv = ba[(size_t) t * 2 * HV + HV + hv] + dtb;
                const float sp = xv > 20.0f ? xv : metal::log(1.0f + metal::exp(xv));
                sdec[tid] = metal::exp(sp * av);
                sbet[tid] = 1.0f / (1.0f + metal::exp(-bv));
            } else {
                sdec[tid] = metal::exp(g[t * HV + hv]);
                sbet[tid] = beta[t * HV + hv];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Zero device memory loads/stores inside the recurrence loop!
        for (int tt = 0; tt < ntok; ++tt) {
            const float4 kr = sk[tt * DK4 + lane];
            const float4 qr = sq[tt * DK4 + lane];
            const float decay = sdec[tt];
            const float b     = sbet[tt];
            const float4 vva  = sv[tt * 8 + sgitg * 2 + 0];
            const float4 vvb  = sv[tt * 8 + sgitg * 2 + 1];

            s0 *= decay; s1 *= decay; s2 *= decay; s3 *= decay;
            s4 *= decay; s5 *= decay; s6 *= decay; s7 *= decay;

            const float kv0 = simd_sum(dot(s0, kr));
            const float kv1 = simd_sum(dot(s1, kr));
            const float kv2 = simd_sum(dot(s2, kr));
            const float kv3 = simd_sum(dot(s3, kr));
            const float kv4 = simd_sum(dot(s4, kr));
            const float kv5 = simd_sum(dot(s5, kr));
            const float kv6 = simd_sum(dot(s6, kr));
            const float kv7 = simd_sum(dot(s7, kr));

            const float4 da = (vva - float4(kv0, kv1, kv2, kv3)) * b;
            const float4 db = (vvb - float4(kv4, kv5, kv6, kv7)) * b;

            s0 = fma(kr, da.x, s0);
            s1 = fma(kr, da.y, s1);
            s2 = fma(kr, da.z, s2);
            s3 = fma(kr, da.w, s3);
            s4 = fma(kr, db.x, s4);
            s5 = fma(kr, db.y, s5);
            s6 = fma(kr, db.z, s6);
            s7 = fma(kr, db.w, s7);

            const float o0 = simd_sum(dot(s0, qr));
            const float o1 = simd_sum(dot(s1, qr));
            const float o2 = simd_sum(dot(s2, qr));
            const float o3 = simd_sum(dot(s3, qr));
            const float o4 = simd_sum(dot(s4, qr));
            const float o5 = simd_sum(dot(s5, qr));
            const float o6 = simd_sum(dot(s6, qr));
            const float o7 = simd_sum(dot(s7, qr));

            if (lane == 0) {
                sout[tt * 8 + sgitg * 2 + 0] = float4(o0, o1, o2, o3) * scale;
                sout[tt * 8 + sgitg * 2 + 1] = float4(o4, o5, o6, o7) * scale;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Cooperatively write out[t0..t0+ntok] (1 float4 per thread in parallel); no barrier needed
        // after store because next iteration writes sk/sq/sv (not sout) before the load barrier!
        if (tid < (uint)(ntok * 8)) {
            const int tt  = (int)(tid / 8);
            const int blk = (int)(tid % 8);
            *(device float4 *)(out + ((size_t)(t0 + tt) * HV + hv) * DV + j_tg + blk * 4) = sout[tid];
        }
    }

    device float4 * so4 = (device float4 *)(state_out + ((size_t) hv * DV + j0) * DK);
    so4[0 * DK4 + lane] = s0;
    so4[1 * DK4 + lane] = s1;
    so4[2 * DK4 + lane] = s2;
    so4[3 * DK4 + lane] = s3;
    so4[4 * DK4 + lane] = s4;
    so4[5 * DK4 + lane] = s5;
    so4[6 * DK4 + lane] = s6;
    so4[7 * DK4 + lane] = s7;
"#;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum GdnKey {
    Short(bool),
    Tiled(bool),
}

thread_local! {
    static KERNELS: RefCell<HashMap<GdnKey, Rc<FastKernel>>> = RefCell::new(HashMap::new());
}

fn get_kernel(tiled: bool, fused_gates: bool) -> Result<Rc<FastKernel>> {
    let key = if tiled { GdnKey::Tiled(fused_gates) } else { GdnKey::Short(fused_gates) };
    if let Some(k) = KERNELS.with(|c| c.borrow().get(&key).cloned()) {
        return Ok(k);
    }
    let name = match (tiled, fused_gates) {
        (false, false) => "qwen4_gdn_short_v2",
        (false, true) => "qwen4_gdn_short_fg_v2",
        (true, false) => "qwen4_gdn_tiled_v2",
        (true, true) => "qwen4_gdn_tiled_fg_v2",
    };
    let inputs: &[&str] = if fused_gates {
        &["q", "k", "v", "ba", "dt_bias", "a", "state"]
    } else {
        &["q", "k", "v", "g", "beta", "state"]
    };
    // Provide dummy symbols for the inactive branch of `if (FUSED_GATES)` so Metal compiles cleanly.
    let header = if fused_gates {
        "constant float g[1] = {0.0f};\nconstant float beta[1] = {0.0f};\n"
    } else {
        "constant float ba[1] = {0.0f};\nconstant float dt_bias[1] = {0.0f};\nconstant float a[1] = {0.0f};\n"
    };
    let src = if tiled { SOURCE_TILED } else { SOURCE_SHORT };
    let k = Rc::new(FastKernel::new(name, inputs, &["out", "state_out"], src, header, true)?);
    KERNELS.with(|c| c.borrow_mut().insert(key, k.clone()));
    Ok(k)
}

/// No-op compatibility hook (the tiled float4 kernel is exact FP32 everywhere).
pub fn set_seq_only(_on: bool) {}

/// q, k: [T, HK, DK] f32 (L2-normalized); v: [T, HV, DV] f32; g, beta: [T, HV] f32;
/// state: [HV, DV, DK] f32. Returns (out [T, HV, DV] f32, new state).
pub fn gated_delta(
    q: &Array,
    k: &Array,
    v: &Array,
    g: &Array,
    beta: &Array,
    state: &Array,
) -> Result<(Array, Array)> {
    let t = v.shape()[0];
    let hk = q.shape()[1];
    let dk = q.shape()[2];
    let hv = v.shape()[1];
    let dv = v.shape()[2];
    anyhow::ensure!(dk == 128 && dv % 32 == 0, "gdn expects dk=128 and dv%32==0, got dk={dk}, dv={dv}");
    let tiled = t >= 8;
    let kernel = get_kernel(tiled, false)?;
    let gy = if tiled { dv / 8 } else { dv / 4 };
    let [out, st] = unsafe {
        kernel.apply_into(
            &[q, k, v, g, beta, state],
            &[(&[t, hv, dv], Dtype::Float32), (&[hv, dv, dk], Dtype::Float32)],
            (32, gy, hv),
            (32, 4, 1),
            &[
                ("DK", TArg::Int(dk)),
                ("DV", TArg::Int(dv)),
                ("HK", TArg::Int(hk)),
                ("HV", TArg::Int(hv)),
                ("FUSED_GATES", TArg::Int(0)),
            ],
        )?
    };
    Ok((out, st))
}

/// Same as `gated_delta`, but fuses `gdn_gates` directly from `ba [T, 2*HV]`, `dt_bias [HV]`, `a [HV]`.
pub fn gated_delta_fused_gates(
    q: &Array,
    k: &Array,
    v: &Array,
    ba: &Array,
    dt_bias: &Array,
    a: &Array,
    state: &Array,
) -> Result<(Array, Array)> {
    let t = v.shape()[0];
    let hk = q.shape()[1];
    let dk = q.shape()[2];
    let hv = v.shape()[1];
    let dv = v.shape()[2];
    anyhow::ensure!(dk == 128 && dv % 32 == 0, "gdn expects dk=128 and dv%32==0, got dk={dk}, dv={dv}");
    let tiled = t >= 8;
    let kernel = get_kernel(tiled, true)?;
    let gy = if tiled { dv / 8 } else { dv / 4 };
    let [out, st] = unsafe {
        kernel.apply_into(
            &[q, k, v, ba, dt_bias, a, state],
            &[(&[t, hv, dv], Dtype::Float32), (&[hv, dv, dk], Dtype::Float32)],
            (32, gy, hv),
            (32, 4, 1),
            &[
                ("DK", TArg::Int(dk)),
                ("DV", TArg::Int(dv)),
                ("HK", TArg::Int(hk)),
                ("HV", TArg::Int(hv)),
                ("FUSED_GATES", TArg::Int(1)),
            ],
        )?
    };
    Ok((out, st))
}
