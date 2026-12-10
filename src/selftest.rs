//! Consistency checks run against the real model: `qwen4 selftest`.
//!  1. the DeltaNet kernel against a CPU recurrence
//!  2. chunked prefill, token-by-token decode, checkpoint + rollback and snapshot restore against
//!     one-shot prefill (conv/recurrent/KV state handoff), with exact f32 kernels and the default ones
//!  3. perplexity of a fixed English passage (catches semantic errors)
//!  4. MTP speculative greedy decoding against plain greedy decoding

use anyhow::Result;
use mlx_rs::{Array, Dtype};
use rand::{Rng, SeedableRng};

use crate::engine::{Engine, Flow, GenParams};
use crate::kernels::gdn;
use crate::model::{Cache, Logits};
use crate::mx;
use crate::sampler::SamplingParams;

const PASSAGE: &str = "The history of the Roman Empire spans more than a thousand years. \
After the assassination of Julius Caesar in 44 BC, his adopted heir Octavian defeated Mark Antony \
and Cleopatra at the Battle of Actium and became the first emperor, taking the name Augustus. \
Under his rule the empire enjoyed a long period of relative peace and stability known as the Pax Romana. \
Roads, aqueducts and cities were built across Europe, North Africa and the Middle East, and Latin \
became the common language of administration in the western provinces, while Greek remained dominant in the east. \
In the third century the empire faced invasions, plague and civil war, and in 395 it was divided permanently \
into a western and an eastern half. The Western Roman Empire collapsed in 476, when the Germanic leader \
Odoacer deposed the emperor Romulus Augustulus, but the Eastern Roman Empire, often called the Byzantine Empire, \
survived until the fall of Constantinople to the Ottoman Turks in 1453.";

fn rel_diff(a: &[f32], b: &[f32]) -> f32 {
    let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>().sqrt();
    let den: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    num / den
}

pub fn check_gdn() -> Result<()> {
    for &t in &[5usize, 40, 135] {
    let (hk, hv, d) = (4usize, 8usize, 128usize);
    let mut rng = rand::rngs::StdRng::seed_from_u64(7 + t as u64);
    let mut rnd = |n: usize, s: f32| -> Vec<f32> { (0..n).map(|_| (rng.random::<f32>() - 0.5) * s).collect() };
    let norm = |v: &mut [f32]| {
        for c in v.chunks_mut(d) {
            let n = c.iter().map(|x| x * x).sum::<f32>().sqrt();
            c.iter_mut().for_each(|x| *x /= n);
        }
    };
    let mut q = rnd(t * hk * d, 2.0);
    let mut k = rnd(t * hk * d, 2.0);
    norm(&mut q);
    norm(&mut k);
    let v = rnd(t * hv * d, 2.0);
    let g: Vec<f32> = rnd(t * hv, 1.0).iter().map(|x| -x.abs()).collect();
    let beta: Vec<f32> = rnd(t * hv, 1.0).iter().map(|x| x.abs() + 0.2).collect();
    let s0 = rnd(hv * d * d, 0.2);

    // CPU: M[h][j][i]
    let mut s = s0.clone();
    let mut out = vec![0f32; t * hv * d];
    let scale = 1.0 / (d as f32).sqrt();
    for tt in 0..t {
        for h in 0..hv {
            let kh = h % hk;
            let kt = &k[(tt * hk + kh) * d..][..d];
            let qt = &q[(tt * hk + kh) * d..][..d];
            let m = &mut s[h * d * d..][..d * d];
            let decay = g[tt * hv + h].exp();
            m.iter_mut().for_each(|x| *x *= decay);
            for j in 0..d {
                let row = &mut m[j * d..][..d];
                let kv: f32 = row.iter().zip(kt).map(|(a, b)| a * b).sum();
                let delta = (v[(tt * hv + h) * d + j] - kv) * beta[tt * hv + h];
                row.iter_mut().zip(kt).for_each(|(a, b)| *a += b * delta);
                out[(tt * hv + h) * d + j] = row.iter().zip(qt).map(|(a, b)| a * b).sum::<f32>() * scale;
            }
        }
    }
    let a = |v: &[f32], sh: &[i32]| Array::from_slice(v, sh);
    let (o, st) = gdn::gated_delta(
        &a(&q, &[t as i32, hk as i32, d as i32]),
        &a(&k, &[t as i32, hk as i32, d as i32]),
        &a(&v, &[t as i32, hv as i32, d as i32]),
        &a(&g, &[t as i32, hv as i32]),
        &a(&beta, &[t as i32, hv as i32]),
        &a(&s0, &[hv as i32, d as i32, d as i32]),
    )?;
    let (o, st) = (mx::to_vec_f32(&o)?, mx::to_vec_f32(&st)?);
    let (e1, e2) = (rel_diff(&o, &out), rel_diff(&st, &s));
    println!("[1] gated delta kernel (T={t:<3}) vs CPU: out rel err {e1:.2e}, state rel err {e2:.2e}  {}", ok(e1 < 1e-4 && e2 < 1e-4));
    anyhow::ensure!(e1 < 1e-4 && e2 < 1e-4, "gdn T={t} mismatch: {e1:.2e}, {e2:.2e}");
    }
    Ok(())
}

fn rand_arr(rng: &mut rand::rngs::StdRng, shape: &[i32], scale: f32) -> Array {
    let n: i32 = shape.iter().product();
    let v: Vec<f32> = (0..n).map(|_| (rng.random::<f32>() - 0.5) * 2.0 * scale).collect();
    Array::from_slice(&v, shape)
}

fn report(name: &str, got: &Array, want: &Array, tol: f32) -> Result<bool> {
    let (g, w) = (mx::to_vec_f32(&mx::astype(got, Dtype::Float32)?)?, mx::to_vec_f32(&mx::astype(want, Dtype::Float32)?)?);
    anyhow::ensure!(g.len() == w.len(), "{name}: {} vs {} elements", g.len(), w.len());
    let e = rel_diff(&g, &w);
    let pass = e < tol && g.iter().all(|x| x.is_finite());
    println!("    {name:<16} rel err {e:.2e}  {}", ok(pass));
    Ok(pass)
}

/// Every fused element-wise kernel against the same computation in plain MLX ops.
pub fn check_fused() -> Result<bool> {
    use crate::kernels::fused;
    use crate::mx::{reshape, rms_norm, sigmoid, silu, slice};
    use mlx_rs::ops;
    let mut rng = rand::rngs::StdRng::seed_from_u64(11);
    let r = &mut rng;
    let (t, hc, d, rank) = (3, 4, 2048, 256);
    let eps = 1e-6;
    let mut all = true;
    println!("[0] fused kernels vs MLX ops:");

    let x = rand_arr(r, &[t, hc, d], 2.0);
    let w = rand_arr(r, &[hc, d], 1.0);
    let want = ops::multiply(&rms_norm(&x, None, eps)?, &w)?;
    let xn = fused::hc_norm(&x, &w, eps)?;
    all &= report("hc_norm", &xn, &want, 1e-5)?;
    // broadcast input (the first layer's residual)
    let e = rand_arr(r, &[t, 1, d], 1.0);
    let xb = ops::broadcast_to(&e, &[t, hc, d])?;
    all &= report("hc_norm(bcast)", &fused::hc_norm(&xb, &w, eps)?, &ops::multiply(&rms_norm(&xb, None, eps)?, &w)?, 1e-5)?;

    let li = rand_arr(r, &[t, rank + hc], 3.0);
    let want = silu(&ops::multiply(&slice(&li, 1, 0, rank)?, &mx::scalar(1.0 / hc as f32))?)?;
    all &= report("hc_lo", &fused::hc_lo(&li, rank, hc)?, &want, 1e-5)?;

    let gate = rand_arr(r, &[t, hc * d], 4.0);
    let want = ops::multiply(&xn, &sigmoid(&reshape(&gate, &[t, hc, d])?)?)?.mean_axis(1, false)?;
    all &= report("hc_gate_mean", &fused::hc_gate_mean(&xn, &gate)?, &want, 1e-5)?;

    let blk = rand_arr(r, &[t, d], 1.0);
    let inj = ops::multiply(&slice(&li, 1, rank, rank + hc)?, &mx::scalar(1.0 / hc as f32))?;
    let wgt = ops::multiply(&sigmoid(&inj)?, &mx::scalar(2.0))?;
    let want = ops::add(&x, &ops::multiply(&blk.expand_dims(1)?, &wgt.expand_dims(-1)?)?)?;
    all &= report("hc_combine", &fused::hc_combine(&x, &blk, &li, rank)?, &want, 1e-5)?;
    let want_xn2 = ops::multiply(&rms_norm(&want, None, eps)?, &w)?;
    let (got_res2, got_xn2) = fused::hc_combine_norm(&x, &blk, &li, rank, &w, eps)?;
    all &= report("hc_comb_n.res", &got_res2, &want, 1e-5)?;
    all &= report("hc_comb_n.xn", &got_xn2, &want_xn2, 1e-5)?;

    // hc_up_gate_mean_q8_0 vs hc_lo + qmatmul(Q8_0) + hc_gate_mean
    {
        use crate::kernels::quant::{QTensor, qmatmul};
        use crate::quant::GgmlType;
        let nb = (rank as usize) / 32;
        let mut raw = vec![0u8; (hc * d) as usize * nb * 34];
        for blk_bytes in raw.chunks_exact_mut(34) {
            let sc = half::f16::from_f32(0.01 * (r.random::<f32>() + 0.5));
            blk_bytes[0..2].copy_from_slice(&sc.to_le_bytes());
            for b in &mut blk_bytes[2..] {
                *b = r.random::<u8>();
            }
        }
        let w_up = QTensor::from_ggml(&raw, GgmlType::Q8_0, &[rank as u64, (hc * d) as u64])?;
        let lo = fused::hc_lo(&li, rank, hc)?;
        let gate_ref = qmatmul(&w_up, &lo)?;
        let want_m = fused::hc_gate_mean(&xn, &gate_ref)?;
        let got_m = fused::hc_up_gate_mean_q8_0(&w_up.data, &li, &xn, hc, d)?;
        all &= report("hc_up_gmean_q8", &got_m, &want_m, 1e-5)?;
        if crate::kernels::quant::use_tensor_api() {
            let t_mm = 40i32;
            let li_mm = rand_arr(r, &[t_mm, rank + hc], 2.0);
            let xn_mm = rand_arr(r, &[t_mm, hc, d], 1.0);
            let lo_mm = fused::hc_lo(&li_mm, rank, hc)?;
            let gate_mm = qmatmul(&w_up, &lo_mm)?;
            let want_mm = fused::hc_gate_mean(&xn_mm, &gate_mm)?;
            let got_mm = fused::hc_up_gate_mean_mm_q8_0(&w_up.data, &lo_mm, &xn_mm, hc, d)?;
            all &= report("hc_up_mm_q8", &got_mm, &want_mm, 1e-3)?;
        }
    }

    // attn_prep_qkv + attn_gate_out
    {
        let (nh, nkv, hd, n_rot, idx_dim, pos0, rope_base) = (16, 2, 256, 64, 128, 37, 1e7f32);
        let qg = rand_arr(r, &[t, nh * 2 * hd], 1.0);
        let kvi = rand_arr(r, &[t, 2 * nkv * hd + idx_dim], 1.0);
        let qn = rand_arr(r, &[hd], 1.0);
        let kn = rand_arr(r, &[hd], 1.0);
        let (got_q, got_k, got_v) = fused::attn_prep_qkv(&qg, &kvi, &qn, &kn, nh, nkv, hd, n_rot, pos0, eps, rope_base, false)?;
        let qg4 = reshape(&qg, &[t, nh, 2, hd])?;
        let q_ref = rms_norm(&reshape(&slice(&qg4, 2, 0, 1)?, &[t, nh, hd])?, Some(&qn), eps)?
            .transpose_axes(&[1, 0, 2])?.expand_dims(0)?;
        let q_ref = mx::astype(&mlx_rs::fast::rope(&q_ref, n_rot, false, rope_base, 1.0, pos0, None)?, Dtype::Float16)?;
        let k_ref = rms_norm(&reshape(&slice(&kvi, 1, 0, nkv * hd)?, &[t, nkv, hd])?, Some(&kn), eps)?
            .transpose_axes(&[1, 0, 2])?.expand_dims(0)?;
        let k_ref = mx::astype(&mlx_rs::fast::rope(&k_ref, n_rot, false, rope_base, 1.0, pos0, None)?, Dtype::Float16)?;
        let v_ref = mx::astype(&reshape(&slice(&kvi, 1, nkv * hd, 2 * nkv * hd)?, &[t, nkv, hd])?.transpose_axes(&[1, 0, 2])?.expand_dims(0)?, Dtype::Float16)?;
        all &= report("attn_prep.q", &got_q, &q_ref, 2e-3)?;
        all &= report("attn_prep.k", &got_k, &k_ref, 2e-3)?;
        all &= report("attn_prep.v", &got_v, &v_ref, 1e-4)?;

        let sdpa = mx::astype(&rand_arr(r, &[1, nh, t, hd], 1.0), Dtype::Float16)?;
        let gate_ref = reshape(&slice(&qg4, 2, 1, 2)?, &[t, nh * hd])?;
        let out_ref = ops::multiply(&reshape(&mx::astype(&sdpa, Dtype::Float32)?.squeeze_axes(&[0])?.transpose_axes(&[1, 0, 2])?, &[t, nh * hd])?, &sigmoid(&gate_ref)?)?;
        all &= report("attn_gate_out", &fused::attn_gate_out(&sdpa, &qg, nh, hd)?, &out_ref, 1e-5)?;
    }

    // GDN
    let (hk, hv, ds, kc) = (16, 32, 128, 4);
    let c = (2 * hk + hv) * ds;
    let ld = c + hv * ds;
    let ba = rand_arr(r, &[t, 2 * hv], 3.0);
    let dt = rand_arr(r, &[hv], 1.0);
    let a = ops::negative(&ops::abs(&rand_arr(r, &[hv], 2.0))?)?;
    let (g, beta) = fused::gdn_gates(&ba, &dt, &a)?;
    let want_g = ops::multiply(&mx::softplus(&ops::add(&slice(&ba, 1, hv, 2 * hv)?, &dt)?)?, &a)?;
    all &= report("gdn_gates.g", &g, &want_g, 1e-5)?;
    all &= report("gdn_gates.beta", &beta, &sigmoid(&slice(&ba, 1, 0, hv)?)?, 1e-5)?;

    let state = rand_arr(r, &[kc - 1, c], 1.0);
    let qkvz = rand_arr(r, &[t, ld], 1.0);
    let cw = rand_arr(r, &[c, kc], 1.0);
    let (q, k, v, ns) = fused::gdn_conv(&state, &qkvz, &cw, hk, hv, ds, eps)?;
    let padded = mx::concat(&[&state, &slice(&qkvz, 1, 0, c)?], 0)?;
    let mut conv = ops::multiply(&slice(&padded, 0, 0, t)?, &reshape(&slice(&cw, 1, 0, 1)?, &[c])?)?;
    for j in 1..kc {
        conv = ops::add(&conv, &ops::multiply(&slice(&padded, 0, j, j + t)?, &reshape(&slice(&cw, 1, j, j + 1)?, &[c])?)?)?;
    }
    let conv = silu(&conv)?;
    let l2 = |x: &Array| -> Result<Array> {
        let n = *x.shape().last().unwrap() as f32;
        Ok(ops::multiply(&rms_norm(x, None, eps / n)?, &mx::scalar(1.0 / n.sqrt()))?)
    };
    all &= report("gdn_conv.q", &q, &l2(&reshape(&slice(&conv, 1, 0, hk * ds)?, &[t, hk, ds])?)?, 1e-5)?;
    all &= report("gdn_conv.k", &k, &l2(&reshape(&slice(&conv, 1, hk * ds, 2 * hk * ds)?, &[t, hk, ds])?)?, 1e-5)?;
    all &= report("gdn_conv.v", &v, &reshape(&slice(&conv, 1, 2 * hk * ds, c)?, &[t, hv, ds])?, 1e-5)?;
    all &= report("gdn_conv.state", &ns, &slice(&padded, 0, t, t + kc - 1)?, 1e-6)?;
    // a single token keeps part of the old state
    let q1 = slice(&qkvz, 0, 0, 1)?;
    let (_, _, _, ns1) = fused::gdn_conv(&state, &q1, &cw, hk, hv, ds, eps)?;
    let p1 = mx::concat(&[&state, &slice(&q1, 1, 0, c)?], 0)?;
    all &= report("gdn_conv.state1", &ns1, &slice(&p1, 0, 1, kc)?, 1e-6)?;

    let o = rand_arr(r, &[t, hv, ds], 1.0);
    let nw = rand_arr(r, &[ds], 1.0);
    let z = reshape(&slice(&qkvz, 1, c, ld)?, &[t, hv, ds])?;
    let want = reshape(&ops::multiply(&rms_norm(&o, Some(&nw), eps)?, &sigmoid(&z)?)?, &[t, hv * ds])?;
    all &= report("gdn_out", &fused::gdn_out(&o, &nw, &qkvz, c, eps)?, &want, 1e-5)?;

    // MoE routing: compare the selected weight mass per token (order-free)
    let (ne, kk) = (256, 8);
    let logits = rand_arr(r, &[t, ne + 1], 4.0);
    let (ids, wts) = fused::moe_route(&logits, ne, kk, 0.0)?;
    let probs = ops::softmax_axis(&slice(&logits, 1, 0, ne)?, -1, true)?;
    let ref_ids = mx::astype(&slice(&ops::argsort_axis(&ops::negative(&probs)?, -1)?, 1, 0, kk)?, Dtype::Int32)?;
    let mut got_ids = mx::to_vec_i32(&ids)?;
    let mut want_ids = mx::to_vec_i32(&ref_ids)?;
    for row in 0..t as usize {
        got_ids[row * kk as usize..(row + 1) * kk as usize].sort();
        want_ids[row * kk as usize..(row + 1) * kk as usize].sort();
    }
    let same = got_ids == want_ids;
    println!("    {:<16} {}", "moe_route.ids", ok(same));
    all &= same;
    let pw = probs.take_along_axis(&ids, -1)?;
    let want_w = ops::divide(&pw, &pw.sum_axis(-1, true)?)?;
    all &= report("moe_route.w", &wts, &want_w, 1e-5)?;

    let gu = rand_arr(r, &[t, kk, 1024], 3.0);
    let want = ops::multiply(&silu(&slice(&gu, 2, 0, 512)?)?, &slice(&gu, 2, 512, 1024)?)?;
    all &= report("swiglu_split", &fused::swiglu_split(&gu)?, &want, 1e-5)?;
    all &= report("swiglu", &fused::swiglu(&slice(&gu, 2, 0, 512)?, &slice(&gu, 2, 512, 1024)?)?, &want, 1e-5)?;

    let down = rand_arr(r, &[t, kk, d], 1.0);
    let sh = rand_arr(r, &[t, d], 1.0);
    let routed = ops::multiply(&down, &wts.expand_dims(-1)?)?.sum_axis(1, false)?;
    let want = ops::add(&routed, &ops::multiply(&sh, &sigmoid(&slice(&logits, 1, ne, ne + 1)?)?)?)?;
    all &= report("moe_sum", &fused::moe_sum(&down, &wts, &sh, &logits, ne)?, &want, 1e-5)?;
    let want_cm = fused::hc_combine(&x, &want, &li, rank)?;
    let want_cm_xn = fused::hc_norm(&want_cm, &w, eps)?;
    let (got_cm, got_cm_xn) = fused::hc_combine_moe_norm(&x, &down, &wts, &sh, &logits, ne, &li, rank, &w, eps)?;
    all &= report("hc_comb_moe.res", &got_cm, &want_cm, 1e-5)?;
    all &= report("hc_comb_moe.xn", &got_cm_xn, &want_cm_xn, 1e-5)?;
    all &= report("hc_comb_moe", &fused::hc_combine_moe(&x, &down, &wts, &sh, &logits, ne, &li, rank)?, &want_cm, 1e-5)?;
    Ok(all)
}

fn ok(b: bool) -> &'static str {
    if b { "OK" } else { "FAIL" }
}

/// The logits of every position, feeding `toks` in pieces of `chunk`.
fn all_logits(engine: &Engine, cache: &mut Cache, toks: &[u32], chunk: usize) -> Result<Vec<Vec<f32>>> {
    let v = engine.model.cfg.n_vocab;
    let mut rows = Vec::with_capacity(toks.len());
    for c in toks.chunks(chunk) {
        let (out, _) = engine.model.forward(cache, c, Logits::All, false)?;
        let l = out.logits.unwrap();
        let mut ev: Vec<&Array> = cache.arrays();
        ev.push(&l);
        mlx_rs::transforms::eval(ev)?;
        rows.extend(mx::to_vec_f32(&l)?.chunks(v).map(<[f32]>::to_vec));
    }
    Ok(rows)
}

/// KL(softmax(want) || softmax(got)) in nats.
fn kl(want: &[f32], got: &[f32]) -> f64 {
    let lse = |v: &[f32]| {
        let m = v.iter().copied().fold(f32::MIN, f32::max) as f64;
        m + v.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln()
    };
    let (lw, lg) = (lse(want), lse(got));
    want.iter().zip(got).map(|(&w, &g)| {
        let lpw = w as f64 - lw;
        lpw.exp() * (lpw - (g as f64 - lg))
    }).sum()
}

/// How far `got` is from `want`, position by position.
struct Divergence {
    max_rel: f32,
    mean_kl: f64,
    max_kl: f64,
    agree: usize,
    n: usize,
}

impl Divergence {
    fn of(got: &[Vec<f32>], want: &[Vec<f32>]) -> Self {
        let am = |v: &[f32]| crate::sampler::argmax(v);
        let n = got.len().min(want.len());
        let kls: Vec<f64> = got.iter().zip(want).map(|(g, w)| kl(w, g)).collect();
        Self {
            max_rel: got.iter().zip(want).map(|(g, w)| rel_diff(g, w)).fold(0.0, f32::max),
            mean_kl: kls.iter().sum::<f64>() / n.max(1) as f64,
            max_kl: kls.iter().copied().fold(0.0, f64::max),
            agree: got.iter().zip(want).filter(|(g, w)| am(g) == am(w)).count(),
            n,
        }
    }

    /// Exact kernels: the state handoff must reproduce one-shot prefill to rounding.
    fn exact_ok(&self) -> bool {
        self.max_rel < 1e-4
    }

    /// Default kernels (f16 activations in the mat-mat kernels, f16 attention): small numeric
    /// differences, occasionally amplified by an MoE top-k flip at one position.
    fn close_ok(&self) -> bool {
        self.mean_kl < 1e-2 && self.agree * 10 >= self.n * 9
    }

    fn line(&self) -> String {
        format!(
            "max rel err {:.2e}, KL mean {:.1e} max {:.1e} nats, argmax {}/{}",
            self.max_rel, self.mean_kl, self.max_kl, self.agree, self.n
        )
    }
}

/// Runs `f` with every quant matmul on the f32 mat-vec kernels and attention in f32, so that the
/// result does not depend on how the tokens were batched.
fn exact<T>(f: impl FnOnce() -> Result<T>) -> Result<T> {
    use crate::kernels::quant::{Thresholds, set_thresholds};
    let mv = usize::MAX;
    set_thresholds(Some(Thresholds { mv_max: mv, mma_max: mv, mmaid_min: mv, mmid_min: mv }));
    crate::model::set_attention_f32(true);
    crate::kernels::gdn::set_seq_only(true);
    let r = f();
    set_thresholds(None);
    crate::model::set_attention_f32(false);
    crate::kernels::gdn::set_seq_only(false);
    r
}

/// The state-handoff checks: chunked prefill, rollback and snapshot restore against one-shot
/// prefill of the same tokens, as (name, divergence) per check.
fn handoff_checks(engine: &Engine, toks: &[u32]) -> Result<Vec<(&'static str, Divergence)>> {
    let cfg = &engine.model.cfg;
    let mut out = Vec::new();
    let one = all_logits(engine, &mut Cache::new(cfg)?, &toks[..64], 64)?;
    let chunked = all_logits(engine, &mut Cache::new(cfg)?, &toks[..64], 13)?;
    out.push(("13-token chunks", Divergence::of(&chunked, &one)));
    let decode = all_logits(engine, &mut Cache::new(cfg)?, &toks[..64], 1)?;
    out.push(("token by token", Divergence::of(&decode, &one)));

    // checkpoint 8 tokens, keep 3 of them, continue
    let mut c1 = Cache::new(cfg)?;
    let _ = all_logits(engine, &mut c1, &toks[..40], 40)?;
    let (_, ck) = engine.model.forward(&mut c1, &toks[40..48], Logits::None, true)?;
    c1.rollback(ck.unwrap(), 3)?; // keep 40..43
    let a = all_logits(engine, &mut c1, &toks[43..60], 17)?;
    out.push(("rollback, continue", Divergence::of(&a, &one[43..60])));

    // snapshot, a divergent "reply", restore, continue (multi-turn reuse)
    let mut c2 = Cache::new(cfg)?;
    let _ = all_logits(engine, &mut c2, &toks[..40], 40)?;
    let snap = c2.snapshot();
    let _ = all_logits(engine, &mut c2, &toks[50..58], 1)?;
    c2.restore(&snap);
    let a2 = all_logits(engine, &mut c2, &toks[40..60], 20)?;
    out.push(("snapshot restore, continue", Divergence::of(&a2, &one[40..60])));
    Ok(out)
}

pub fn run(engine: &Engine) -> Result<()> {
    check_fused()?;
    check_gdn()?;
    let cfg = &engine.model.cfg;
    let toks = engine.tok.encode_text(PASSAGE)?;
    let n = toks.len();

    // 2-3. state handoff. With exact kernels the batched paths must match one-shot prefill to
    // rounding; token by token is the exception, because MLX attends to <= 8 queries with a
    // different kernel, so it gets the same tolerance as the default kernels.
    println!("[2] chunked prefill, rollback, snapshot restore vs one-shot prefill (64 tokens):");
    for (name, d) in exact(|| handoff_checks(engine, &toks))? {
        let pass = if name == "token by token" { d.close_ok() } else { d.exact_ok() };
        println!("    exact kernels    {name:<27} {}  {}", d.line(), ok(pass));
    }
    for (name, d) in handoff_checks(engine, &toks)? {
        println!("    default kernels  {name:<27} {}  {}", d.line(), ok(d.close_ok()));
    }

    // 3. perplexity
    let mut cache = Cache::new(cfg)?;
    let (out, _) = engine.model.forward(&mut cache, &toks, Logits::All, false)?;
    let l = out.logits.unwrap();
    let l = mx::astype(&l, Dtype::Float32)?;
    let lp = mlx_rs::ops::subtract(&l, &l.logsumexp_axis(-1, true)?)?;
    let tgt: Vec<i32> = toks[1..].iter().map(|&t| t as i32).collect();
    let tgt = Array::from_slice(&tgt, &[(n - 1) as i32, 1]);
    let picked = mx::slice(&lp, 0, 0, (n - 1) as i32)?.take_along_axis(&tgt, -1)?;
    let nll = -mx::to_vec_f32(&mx::astype(&picked, Dtype::Float32)?)?.iter().sum::<f32>() / (n - 1) as f32;
    println!("[3] perplexity on a {n}-token English passage: {:.3}  {}", nll.exp(), ok(nll.exp() < 12.0));

    // 4. speculative decoding is lossless (greedy)
    if engine.model.mtp.is_some() {
        let p = GenParams {
            max_tokens: 48,
            sampling: SamplingParams { temperature: 0.0, ..Default::default() },
            json_grammar: None,
            images: Vec::new(),
        };
        let prompt = engine.tok.encode_chat(&[crate::tokenizer::Message::new("user", "List the first ten prime numbers, separated by commas.")], crate::tokenizer::Effort::Off)?;
        let mut plain = Vec::new();
        let mut s0 = engine.new_session_with(false)?;
        engine.generate(&mut s0, &prompt, &p, |t| {
            plain.push(t);
            Flow::Continue
        })?;
        drop(s0);
        let mut spec = Vec::new();
        let mut s1 = engine.new_session_with(true)?;
        let st = engine.generate(&mut s1, &prompt, &p, |t| {
            spec.push(t);
            Flow::Continue
        })?;
        let same = plain.iter().zip(&spec).take_while(|(a, b)| a == b).count();
        println!(
            "[4] MTP speculative vs plain greedy: {same}/{} tokens identical, accepted {}/{} drafts  {}\n    plain: {:?}\n    spec:  {:?}",
            plain.len().min(spec.len()),
            st.accepted,
            st.drafted,
            ok(same == plain.len().min(spec.len())),
            engine.tok.decode(&plain),
            engine.tok.decode(&spec)
        );
    }
    Ok(())
}
