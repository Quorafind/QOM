//! Accuracy and speed check of the quantized Metal matmul kernels (`kernels::quant`) against the
//! CPU reference dequantization (`quant::cpu`) on the tensors of a GGUF file.
//!
//! usage: quant_selftest <model.gguf> [--no-test] [--no-bench] [--types Q4_K,IQ3_S,...] [--tune]

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use mlx_rs::{Array, Dtype};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

use qwen4::gguf::{GgufFile, TensorInfo};
use qwen4::kernels::quant::{self as kq, QTensor, dequantize, qmatmul, qmatmul_id};
use qwen4::quant::{GgmlType, cpu};

const ALL_TYPES: &[GgmlType] = &[
    GgmlType::F32,
    GgmlType::F16,
    GgmlType::BF16,
    GgmlType::Q8_0,
    GgmlType::Q2K,
    GgmlType::Q3K,
    GgmlType::Q4K,
    GgmlType::Q5K,
    GgmlType::Q6K,
    GgmlType::IQ4NL,
    GgmlType::IQ4XS,
    GgmlType::IQ3S,
    GgmlType::IQ3XXS,
    GgmlType::IQ2S,
    GgmlType::IQ2XS,
    GgmlType::IQ2XXS,
    GgmlType::IQ1S,
    GgmlType::IQ1M,
];

/// Relative L2 error target.
const TOL: f64 = 3e-3;

struct Files {
    files: Vec<GgufFile>,
}

impl Files {
    fn open(path: &Path) -> Result<Self> {
        let mut files = vec![GgufFile::open(path)?];
        // the other shards of a split GGUF, when present
        let s = path.to_string_lossy();
        if let Some(p) = s.find("-00001-of-") {
            let count: usize = s[p + 10..p + 15].parse().unwrap_or(1);
            for i in 2..=count {
                let other = PathBuf::from(format!("{}-{:05}-of-{}", &s[..p], i, &s[p + 10..]));
                if other.exists() && !PathBuf::from(format!("{}.aria2", other.display())).exists() {
                    files.push(GgufFile::open(&other)?);
                }
            }
        }
        Ok(Self { files })
    }

    fn all(&self) -> Vec<(usize, &TensorInfo)> {
        let mut v: Vec<(usize, &TensorInfo)> =
            self.files.iter().enumerate().flat_map(|(i, f)| f.tensors.values().map(move |t| (i, t))).collect();
        v.sort_by(|a, b| a.1.name.cmp(&b.1.name));
        v
    }
}

fn randn(rng: &mut StdRng, n: usize) -> Vec<f32> {
    (0..n)
        .map(|_| {
            let u1: f64 = rng.random::<f64>().max(1e-12);
            let u2: f64 = rng.random::<f64>();
            ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
        })
        .collect()
}

fn round_trip(v: &[f32], dtype: Dtype) -> Vec<f32> {
    match dtype {
        Dtype::Bfloat16 => v.iter().map(|&x| half::bf16::from_f32(x).to_f32()).collect(),
        Dtype::Float16 => v.iter().map(|&x| half::f16::from_f32(x).to_f32()).collect(),
        _ => v.to_vec(),
    }
}

/// A weight under test: GPU tensor plus its raw bytes for the CPU reference.
struct Case {
    label: String,
    ty: GgmlType,
    k: usize,
    n: usize,
    ne: usize,
    bytes: Vec<u8>,
}

impl Case {
    fn row(&self, expert: usize, r: usize) -> Vec<f32> {
        let rb = self.ty.row_bytes(self.k);
        let off = (expert * self.n + r) * rb;
        let mut out = vec![0f32; self.k];
        cpu::dequantize_row(self.ty, &self.bytes[off..off + rb], &mut out);
        out
    }

    fn upload(&self) -> Result<QTensor> {
        let mut dims = vec![self.k as u64, self.n as u64];
        if self.ne > 1 {
            dims.push(self.ne as u64);
        }
        QTensor::from_ggml(&self.bytes, self.ty, &dims)
    }
}

/// Random but well-formed blocks of `ty` (for the types the model does not use).
fn synth(ty: GgmlType, k: usize, rows: usize, rng: &mut StdRng) -> Vec<u8> {
    if ty.is_float() {
        let v = randn(rng, k * rows);
        return match ty {
            GgmlType::F32 => v.iter().flat_map(|x| (x * 0.05).to_le_bytes()).collect(),
            GgmlType::F16 => v.iter().flat_map(|x| half::f16::from_f32(x * 0.05).to_le_bytes()).collect(),
            _ => v.iter().flat_map(|x| half::bf16::from_f32(x * 0.05).to_le_bytes()).collect(),
        };
    }
    let bb = ty.block_bytes();
    let nblk = rows * k / ty.block_elems();
    let mut b: Vec<u8> = (0..nblk * bb).map(|_| rng.random::<u8>()).collect();
    let d_offsets: &[usize] = match ty {
        GgmlType::Q2K => &[80, 82],
        GgmlType::Q3K => &[108],
        GgmlType::Q4K | GgmlType::Q5K => &[0, 2],
        GgmlType::Q6K => &[208],
        GgmlType::IQ1M => &[],
        _ => &[0],
    };
    for blk in b.chunks_exact_mut(bb) {
        for &o in d_offsets {
            let d = half::f16::from_f32(0.002 + 0.002 * rng.random::<f32>());
            blk[o..o + 2].copy_from_slice(&d.to_le_bytes());
        }
        if ty == GgmlType::IQ1M {
            // f16 scale 0x2400 spread over the top nibbles of the four u16 scales
            for (i, nib) in [0u8, 0, 4, 2].iter().enumerate() {
                let hi = &mut blk[48 + 2 * i + 1];
                *hi = (*hi & 0x0f) | (nib << 4);
            }
        }
    }
    b
}

fn rel_err(y: &[f32], r: &[f64]) -> (f64, f64) {
    let mut num = 0f64;
    let mut den = 0f64;
    let mut maxd = 0f64;
    let mut maxr = 0f64;
    for (a, b) in y.iter().zip(r) {
        let d = *a as f64 - b;
        num += d * d;
        den += b * b;
        maxd = maxd.max(d.abs());
        maxr = maxr.max(b.abs());
    }
    ((num / den.max(1e-300)).sqrt(), maxd / maxr.max(1e-300))
}

fn status(e: f64) -> &'static str {
    if e.is_finite() && e < TOL { "ok" } else { "FAIL" }
}

/// Checks `dequantize`, `qmatmul` (dense; experts are checked one matrix at a time via qmatmul_id).
fn test_case(c: &Case, rng: &mut StdRng, fails: &mut usize) -> Result<()> {
    let w = c.upload()?;
    let rows: Vec<usize> = {
        let mut r: Vec<usize> = if c.n <= 384 { (0..c.n).collect() } else { (0..256).map(|_| rng.random_range(0..c.n)).collect() };
        r.push(0);
        r.push(c.n - 1);
        r.sort();
        r.dedup();
        r
    };
    let mut ref_rows: HashMap<(usize, usize), Vec<f32>> = HashMap::new();
    let mut get = |e: usize, r: usize| -> Vec<f32> { ref_rows.entry((e, r)).or_insert_with(|| c.row(e, r)).clone() };

    // dequantize (sampled rows, first expert and last expert)
    {
        let dq = dequantize(&w, Dtype::Float32)?;
        let dq = if c.ne > 1 { dq.reshape(&[(c.ne * c.n) as i32, c.k as i32])? } else { dq };
        dq.eval()?;
        let all = dq.as_slice::<f32>();
        let mut maxd = 0f64;
        let mut maxr = 0f64;
        for &e in &[0, c.ne - 1] {
            for &r in &rows {
                let rr = get(e, r);
                let g = &all[(e * c.n + r) * c.k..(e * c.n + r + 1) * c.k];
                for (a, b) in g.iter().zip(&rr) {
                    maxd = maxd.max((*a as f64 - *b as f64).abs());
                    maxr = maxr.max((*b as f64).abs());
                }
            }
        }
        let e = maxd / maxr.max(1e-30);
        let st = if e < 1e-3 { "ok" } else { "FAIL" };
        if st != "ok" {
            *fails += 1;
        }
        println!("  {:<40} dequantize            max|d|/max|w| {e:.2e} {st}", c.label);
        // bf16 dequantize smoke check
        let dqb = dequantize(&w, Dtype::Bfloat16)?.as_dtype(Dtype::Float32)?;
        let dqb = if c.ne > 1 { dqb.reshape(&[(c.ne * c.n) as i32, c.k as i32])? } else { dqb };
        dqb.eval()?;
        let allb = dqb.as_slice::<f32>();
        let r0 = rows[rows.len() / 2];
        let g = &allb[r0 * c.k..(r0 + 1) * c.k];
        let rr = get(0, r0);
        let rmax = rr.iter().fold(0f32, |a, b| a.max(b.abs()));
        let bad = g.iter().zip(&rr).filter(|(a, b)| (**a - **b).abs() > 0.008 * b.abs() + 1e-3 * rmax).count();
        if bad > 0 {
            *fails += 1;
            println!("  {:<40} dequantize bf16       {bad} mismatches FAIL", c.label);
        }
    }

    let ms: &[usize] = &[1, 2, 3, 8, 12, 16, 37, 64, 160];
    if c.ne == 1 {
        for &m in ms {
            for &xdt in &[Dtype::Float32, Dtype::Bfloat16] {
                if xdt == Dtype::Bfloat16 && m != 3 && m != 37 {
                    continue;
                }
                let xv = round_trip(&randn(rng, m * c.k), xdt);
                let x = Array::from_slice(&xv, &[m as i32, c.k as i32]).as_dtype(xdt)?;
                let y = qmatmul(&w, &x)?;
                y.eval()?;
                let yv = y.as_slice::<f32>();
                let mut got = Vec::new();
                let mut want = Vec::new();
                let refs: Vec<(usize, Vec<f32>)> = rows.iter().map(|&r| (r, get(0, r))).collect();
                for t in 0..m {
                    let xt = &xv[t * c.k..(t + 1) * c.k];
                    let dots: Vec<f64> = refs
                        .par_iter()
                        .map(|(_, wr)| wr.iter().zip(xt).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>())
                        .collect();
                    for (i, (r, _)) in refs.iter().enumerate() {
                        got.push(yv[t * c.n + r]);
                        want.push(dots[i]);
                    }
                }
                let (e, emax) = rel_err(&got, &want);
                if status(e) != "ok" {
                    *fails += 1;
                }
                println!(
                    "  {:<40} qmatmul    m={m:<3} x={:<4} rel {e:.2e} max {emax:.2e} {}",
                    c.label,
                    if xdt == Dtype::Float32 { "f32" } else { "bf16" },
                    status(e)
                );
            }
        }
    } else {
        let nsel = 8.min(c.ne);
        let def = kq::default_thresholds();
        let paths: [(&str, kq::Thresholds); 4] = [
            ("auto", def),
            ("mv_id", kq::Thresholds { mmaid_min: usize::MAX, mmid_min: usize::MAX, ..def }),
            ("mma_id", kq::Thresholds { mmaid_min: 1, mmid_min: usize::MAX, ..def }),
            ("mm_id", kq::Thresholds { mmid_min: 1, ..def }),
        ];
        for &(m, path) in &[(1usize, 0usize), (3, 0), (37, 0), (64, 0), (200, 0), (3, 2), (37, 2), (3, 3), (37, 3), (100, 1)] {
            let (pname, th) = paths[path];
            kq::set_thresholds(Some(th));
            for bcast in [true, false] {
                if !bcast && m >= 64 {
                    continue;
                }
                let mut ids = Vec::with_capacity(m * nsel);
                for _ in 0..m {
                    let mut chosen: Vec<i32> = Vec::new();
                    while chosen.len() < nsel {
                        let e = rng.random_range(0..c.ne) as i32;
                        if !chosen.contains(&e) {
                            chosen.push(e);
                        }
                    }
                    ids.extend(chosen);
                }
                let xrows = if bcast { m } else { m * nsel };
                let xv = randn(rng, xrows * c.k);
                let x = if bcast {
                    Array::from_slice(&xv, &[m as i32, c.k as i32])
                } else {
                    Array::from_slice(&xv, &[m as i32, nsel as i32, c.k as i32])
                };
                let idsa = Array::from_slice(&ids, &[m as i32, nsel as i32]);
                let y = qmatmul_id(&w, &x, &idsa)?;
                y.eval()?;
                let yv = y.as_slice::<f32>();
                // check a subset of rows for every (token, slot)
                let sub: Vec<usize> = rows.iter().copied().step_by((rows.len() / 24).max(1)).collect();
                let mut got = Vec::new();
                let mut want = Vec::new();
                for t in 0..m {
                    for s in 0..nsel {
                        let ex = ids[t * nsel + s] as usize;
                        let xr = if bcast { t } else { t * nsel + s };
                        let xt = &xv[xr * c.k..(xr + 1) * c.k];
                        for &r in &sub {
                            let wr = get(ex, r);
                            want.push(wr.iter().zip(xt).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>());
                            got.push(yv[(t * nsel + s) * c.n + r]);
                        }
                    }
                }
                let (e, emax) = rel_err(&got, &want);
                if status(e) != "ok" {
                    *fails += 1;
                }
                println!(
                    "  {:<40} qmatmul_id m={m:<3} {pname:<6} x={:<7} rel {e:.2e} max {emax:.2e} {}",
                    c.label,
                    if bcast { "[m,k]" } else { "[m,e,k]" },
                    status(e)
                );
            }
            kq::set_thresholds(None);
        }
    }
    Ok(())
}

fn gbps(bytes: usize, secs: f64) -> f64 {
    bytes as f64 / secs / 1e9
}

/// Median seconds of one pass of `f`: each of `rounds` measurements builds `reps` passes and
/// evaluates them together, so the fixed cost of an eval (submit + completion wait, ~0.5 ms) is
/// amortized the way it is in a forward pass.
fn time_it(rounds: usize, reps: usize, mut f: impl FnMut() -> Result<Vec<Array>>) -> Result<f64> {
    // warm-up (kernel compilation)
    let o = f()?;
    mlx_rs::transforms::eval(o.iter())?;
    let mut ts = Vec::new();
    for _ in 0..rounds {
        let t0 = Instant::now();
        let mut o = Vec::new();
        for _ in 0..reps {
            o.extend(f()?);
        }
        mlx_rs::transforms::eval(o.iter())?;
        ts.push(t0.elapsed().as_secs_f64() / reps as f64);
    }
    ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    Ok(ts[ts.len() / 2])
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        bail!("usage: quant_selftest <model.gguf> [--no-test] [--no-bench] [--types A,B] [--tune]");
    }
    let path = PathBuf::from(&args[1]);
    let no_test = args.iter().any(|a| a == "--no-test");
    let no_bench = args.iter().any(|a| a == "--no-bench");
    let tune = args.iter().any(|a| a == "--tune");
    let only: Option<Vec<String>> =
        args.iter().position(|a| a == "--types").map(|i| args[i + 1].split(',').map(|s| s.to_uppercase()).collect());
    let want = |ty: GgmlType| only.as_ref().is_none_or(|v| v.iter().any(|s| s == ty.name()));

    let files = Files::open(&path).with_context(|| format!("opening {}", path.display()))?;
    let all = files.all();
    let mut by_type: BTreeMap<&str, (Vec<(usize, &TensorInfo)>, Vec<(usize, &TensorInfo)>)> = BTreeMap::new();
    for &(fi, t) in &all {
        let e = by_type.entry(t.ty.name()).or_default();
        match t.dims.len() {
            2 if t.dims[1] > 1 => e.0.push((fi, t)),
            3 => e.1.push((fi, t)),
            _ => {}
        }
    }
    println!(
        "{} tensors in {} file(s); tensor-API mat-mat kernels: {}",
        all.len(),
        files.files.len(),
        if kq::use_tensor_api() { "on" } else { "off" }
    );
    for (ty, (d, x)) in &by_type {
        println!("  {ty:<8} dense {:>4}  experts {:>4}", d.len(), x.len());
    }

    let mut rng = StdRng::seed_from_u64(1234);
    if args.iter().any(|a| a == "--overhead") {
        return overhead(&files, &by_type, &mut rng);
    }
    let bytes_of = |fi: usize, t: &TensorInfo| -> Vec<u8> { files.files[fi].bytes(t).to_vec() };

    // ------------------------------------------------------------------ accuracy
    let mut fails = 0usize;
    if !no_test {
        println!("\n== accuracy (relative L2 error vs f64 dot products of the CPU dequantization) ==");
        for &ty in ALL_TYPES {
            if !want(ty) {
                continue;
            }
            let (dense, exps) = by_type.get(ty.name()).cloned().unwrap_or_default();
            let mut cases: Vec<Case> = Vec::new();
            // dense: the smallest 2-D tensor with n >= 64
            if let Some(&(fi, t)) = dense
                .iter()
                .filter(|(_, t)| t.dims[1] >= 64 && t.dims[0] >= 256)
                .min_by_key(|(_, t)| t.dims[0] * t.dims[1])
            {
                cases.push(Case {
                    label: t.name.clone(),
                    ty,
                    k: t.dims[0] as usize,
                    n: t.dims[1] as usize,
                    ne: 1,
                    bytes: bytes_of(fi, t),
                });
            }
            // a dense tensor whose row count is not a multiple of the 64-row tile, when present
            if let Some(&(fi, t)) = dense
                .iter()
                .filter(|(_, t)| t.dims[1] % 64 != 0 && t.dims[1] < 100_000 && t.dims[0] >= 256)
                .min_by_key(|(_, t)| t.dims[0] * t.dims[1])
            {
                cases.push(Case {
                    label: t.name.clone(),
                    ty,
                    k: t.dims[0] as usize,
                    n: t.dims[1] as usize,
                    ne: 1,
                    bytes: bytes_of(fi, t),
                });
            }
            // experts: one with k=2048 and one with k=512 when present
            let mut seen_k = Vec::new();
            for &(fi, t) in &exps {
                let k = t.dims[0];
                if seen_k.contains(&k) || seen_k.len() >= 2 {
                    continue;
                }
                seen_k.push(k);
                let b = bytes_of(fi, t);
                let (k, n, ne) = (t.dims[0] as usize, t.dims[1] as usize, t.dims[2] as usize);
                if cases.iter().all(|c| c.ne > 1) && seen_k.len() == 1 {
                    // no dense tensor of this type: test dense kernels on one expert matrix
                    let rb = ty.row_bytes(k);
                    let e0 = rng.random_range(0..ne);
                    cases.push(Case {
                        label: format!("{}[{e0}]", t.name),
                        ty,
                        k,
                        n,
                        ne: 1,
                        bytes: b[e0 * n * rb..(e0 + 1) * n * rb].to_vec(),
                    });
                }
                cases.push(Case { label: t.name.clone(), ty, k, n, ne, bytes: b });
            }
            if cases.is_empty() {
                // not in the model: synthetic blocks
                for (k, n) in [(2048usize, 512usize), (512, 1024)] {
                    cases.push(Case {
                        label: format!("synthetic {} {k}x{n}", ty.name()),
                        ty,
                        k,
                        n,
                        ne: 1,
                        bytes: synth(ty, k, n, &mut rng),
                    });
                }
                cases.push(Case {
                    label: format!("synthetic {} experts 2048x256x32", ty.name()),
                    ty,
                    k: 2048,
                    n: 256,
                    ne: 32,
                    bytes: synth(ty, 2048, 256 * 32, &mut rng),
                });
            } else if !cases.iter().any(|c| c.ne > 1) {
                // no expert tensor of this type: view a dense one as 8 experts
                let c0 = &cases[0];
                if c0.n % 8 == 0 {
                    cases.push(Case {
                        label: format!("{} as 8 experts", c0.label),
                        ty,
                        k: c0.k,
                        n: c0.n / 8,
                        ne: 8,
                        bytes: c0.bytes.clone(),
                    });
                }
            }
            println!("{}:", ty.name());
            for c in &cases {
                test_case(c, &mut rng, &mut fails)?;
            }
        }
        println!("accuracy: {} failure(s)", fails);
    }

    // ------------------------------------------------------------------ speed
    if !no_bench {
        println!("\n== m=1 GEMV bandwidth (weights read once per call, ~30 tensors per round) ==");
        let target_bytes: usize = 1 << 30;
        for &ty in ALL_TYPES {
            if !want(ty) {
                continue;
            }
            let Some((dense, exps)) = by_type.get(ty.name()) else { continue };
            // dense tensors of model shapes; expert-only types use 16-expert slices as [k, 16 n]
            let mut ws: Vec<QTensor> = Vec::new();
            let mut total = 0usize;
            let mut shapes: BTreeMap<String, usize> = BTreeMap::new();
            let max_tensors = 30;
            let cand: Vec<(usize, &TensorInfo)> =
                dense.iter().filter(|(_, t)| t.dims[0] >= 256 && t.dims[1] < 200_000).copied().collect();
            if !cand.is_empty() {
                // spread the picks over the layers
                let step = (cand.len() / max_tensors).max(1);
                for &(fi, t) in cand.iter().step_by(step).take(max_tensors) {
                    if total >= target_bytes {
                        break;
                    }
                    let q = QTensor::from_ggml(files.files[fi].bytes(t), ty, &t.dims)?;
                    total += ty.row_bytes(q.k) * q.n;
                    *shapes.entry(format!("{}x{}", q.k, q.n)).or_default() += 1;
                    ws.push(q);
                }
            } else {
                for &(fi, t) in exps.iter() {
                    if ws.len() >= max_tensors {
                        break;
                    }
                    let (k, n, ne) = (t.dims[0] as usize, t.dims[1] as usize, t.dims[2] as usize);
                    let rb = ty.row_bytes(k);
                    let b = files.files[fi].bytes(t);
                    let e0 = 16 * rng.random_range(0..ne / 16);
                    let slice = &b[e0 * n * rb..(e0 + 16) * n * rb];
                    let q = QTensor::from_ggml(slice, ty, &[k as u64, 16 * n as u64])?;
                    total += slice.len();
                    *shapes.entry(format!("{}x{}", k, 16 * n)).or_default() += 1;
                    ws.push(q);
                }
            }
            if ws.is_empty() {
                continue;
            }
            let xs: Vec<Array> = {
                let mut ks: Vec<usize> = ws.iter().map(|w| w.k).collect();
                ks.sort();
                ks.dedup();
                ks.iter().map(|&k| Array::from_slice(&randn(&mut rng, k), &[1, k as i32])).collect()
            };
            let xfor = |k: usize| xs.iter().find(|x| x.shape()[1] as usize == k).unwrap();
            let reps = 300usize.div_ceil(ws.len());
            let secs = time_it(7, reps, || ws.iter().map(|w| qmatmul(w, xfor(w.k))).collect())?;
            let shapes_s: Vec<String> = shapes.iter().map(|(s, c)| format!("{c}x[{s}]")).collect();
            println!(
                "  {:<8} {:>7.1} GB/s  ({:>3} calls, {:>6.1} MB, {:>6.0} us/call)  {}",
                ty.name(),
                gbps(total, secs),
                ws.len(),
                total as f64 / 1e6,
                secs * 1e6 / ws.len() as f64,
                shapes_s.join(" ")
            );
        }

        println!("\n== MoE m=1: 8 of n_expert experts, bytes = 8 selected expert matrices ==");
        for &ty in ALL_TYPES {
            if !want(ty) {
                continue;
            }
            let Some((_, exps)) = by_type.get(ty.name()) else { continue };
            for kk in [2048u64, 512] {
                let sel: Vec<(usize, &TensorInfo)> = exps.iter().filter(|(_, t)| t.dims[0] == kk).take(8).copied().collect();
                if sel.is_empty() {
                    continue;
                }
                let ws: Vec<QTensor> =
                    sel.iter().map(|&(fi, t)| QTensor::from_ggml(files.files[fi].bytes(t), ty, &t.dims)).collect::<Result<_>>()?;
                let (k, n, ne) = (ws[0].k, ws[0].n, ws[0].n_expert);
                let x = Array::from_slice(&randn(&mut rng, k), &[1, k as i32]);
                // 30 calls per round, each with its own random experts
                let calls = 30;
                let idsets: Vec<Array> = (0..calls)
                    .map(|_| {
                        let mut chosen: Vec<i32> = Vec::new();
                        while chosen.len() < 8 {
                            let e = rng.random_range(0..ne) as i32;
                            if !chosen.contains(&e) {
                                chosen.push(e);
                            }
                        }
                        Array::from_slice(&chosen, &[1, 8])
                    })
                    .collect();
                let secs = time_it(9, 10, || (0..calls).map(|i| qmatmul_id(&ws[i % ws.len()], &x, &idsets[i])).collect())?;
                let bytes = calls * 8 * n * ty.row_bytes(k);
                println!(
                    "  {:<8} k={k:<5} n={n:<5} {:>7.1} GB/s  ({:>5.0} us/call, {} tensors)",
                    ty.name(),
                    gbps(bytes, secs),
                    secs * 1e6 / calls as f64,
                    ws.len()
                );
            }
        }

    }
    if tune {
        bench_small_m(&files, &by_type, &mut rng, &want)?;
    }

    if fails > 0 {
        bail!("{fails} accuracy failure(s)");
    }
    Ok(())
}

/// Kernel choice benchmarks: mat-vec vs mma for few rows, mat-mat vs dequantize+matmul for many,
/// mv_id vs mm_id (vs dequantize + MLX gather_mm) for MoE prefill.
fn bench_small_m(
    files: &Files,
    by_type: &BTreeMap<&str, (Vec<(usize, &TensorInfo)>, Vec<(usize, &TensorInfo)>)>,
    rng: &mut StdRng,
    want: &dyn Fn(GgmlType) -> bool,
) -> Result<()> {
    use kq::Thresholds;
    if std::env::var("QUANT_TILES").is_ok() {
        return bench_tiles(files, by_type, rng, want);
    }
    let def = kq::default_thresholds();
    println!("\n== dense, us per call (rotating over several tensors): auto = default kernel choice ({def:?}) ==");
    for &ty in ALL_TYPES {
        if !want(ty) {
            continue;
        }
        let Some((dense, exps)) = by_type.get(ty.name()) else { continue };
        let mut ws: Vec<QTensor> = Vec::new();
        let first = dense.iter().find(|(_, t)| t.dims[0] == 2048 && t.dims[1] >= 4096 && t.dims[1] < 100000);
        if let Some(&(_, t0)) = first {
            for &(fi, t) in dense.iter().filter(|(_, t)| t.dims == t0.dims).take(8) {
                ws.push(QTensor::from_ggml(files.files[fi].bytes(t), ty, &t.dims)?);
            }
        } else {
            for &(fi, t) in exps.iter().filter(|(_, t)| t.dims[0] == 2048).take(8) {
                let (k, n) = (t.dims[0] as usize, t.dims[1] as usize);
                let rb = ty.row_bytes(k);
                ws.push(QTensor::from_ggml(&files.files[fi].bytes(t)[..16 * n * rb], ty, &[k as u64, 16 * n as u64])?);
            }
        }
        if ws.is_empty() {
            continue;
        }
        let (k, n) = (ws[0].k, ws[0].n);
        let wbytes = ty.row_bytes(k) * n;
        println!("  {} [{}x{}] {:.1} MB x {} tensors", ty.name(), k, n, wbytes as f64 / 1e6, ws.len());
        for &m in &[1usize, 2, 3, 4, 8, 12, 16, 32, 64, 128, 512] {
            let x = Array::from_slice(&randn(rng, m * k), &[m as i32, k as i32]);
            let ctr = std::cell::Cell::new(0usize);
            let next = || {
                let i = ctr.get();
                ctr.set(i + 1);
                &ws[i % ws.len()]
            };
            let run = |t: Option<Thresholds>| -> Result<f64> {
                kq::set_thresholds(t);
                let r = time_it(5, 40, || Ok(vec![qmatmul(next(), &x)?]));
                kq::set_thresholds(None);
                r
            };
            let mut res = vec![("auto", run(None)?)];
            if m <= 32 {
                res.push(("mv", run(Some(Thresholds { mv_max: usize::MAX, ..def }))?));
            }
            if (2..=16).contains(&m) && k % 64 == 0 {
                res.push(("mma", run(Some(Thresholds { mv_max: 0, mma_max: usize::MAX, ..def }))?));
            }
            if m >= 8 {
                res.push(("mm", run(Some(Thresholds { mv_max: 0, mma_max: 0, ..def }))?));
                if ty.is_float() && kq::use_tensor_api() {
                    kq::set_tensor_direct(true);
                    res.push(("mm-direct", run(Some(Thresholds { mv_max: 0, mma_max: 0, ..def }))?));
                    kq::set_tensor_direct(false);
                }
                let base = if ty.is_float() {
                    let xw = x.as_dtype(ws[0].data.dtype())?;
                    time_it(5, 40, || Ok(vec![xw.matmul(next().data.t())?.as_dtype(Dtype::Float32)?]))?
                } else {
                    let xh = x.as_dtype(Dtype::Float16)?;
                    time_it(5, 40, || {
                        let wd = dequantize(next(), Dtype::Float16)?;
                        Ok(vec![xh.matmul(wd.t())?.as_dtype(Dtype::Float32)?])
                    })?
                };
                res.push((if ty.is_float() { "mlx" } else { "deq+mlx" }, base));
            }
            let s: Vec<String> = res.iter().map(|(n, t)| format!("{n} {:>5.0}", t * 1e6)).collect();
            println!("    m={m:<4} {}", s.join("  "));
        }
    }

    println!("\n== MoE, us per call (rotating over several tensors), 8 of n_expert experts per token (x [m, k]) ==");
    for &ty in ALL_TYPES {
        if !want(ty) {
            continue;
        }
        let Some((_, exps)) = by_type.get(ty.name()) else { continue };
        for kk in [2048u64, 512] {
        let ws: Vec<QTensor> = exps
            .iter()
            .filter(|(_, t)| t.dims[0] == kk)
            .take(6)
            .map(|&(fi, t)| QTensor::from_ggml(files.files[fi].bytes(t), ty, &t.dims))
            .collect::<Result<_>>()?;
        if ws.is_empty() {
            continue;
        }
        let (k, n, ne) = (ws[0].k, ws[0].n, ws[0].n_expert);
        println!("  {} [{}x{}x{}] x {} tensors", ty.name(), k, n, ne, ws.len());
        for &m in &[1usize, 2, 4, 8, 16, 32, 64, 128, 256, 512] {
            let x = Array::from_slice(&randn(rng, m * k), &[m as i32, k as i32]);
            let mut ids = Vec::new();
            for _ in 0..m {
                let mut chosen: Vec<i32> = Vec::new();
                while chosen.len() < 8 {
                    let e = rng.random_range(0..ne) as i32;
                    if !chosen.contains(&e) {
                        chosen.push(e);
                    }
                }
                ids.extend(chosen);
            }
            let idsa = Array::from_slice(&ids, &[m as i32, 8]);
            let ctr = std::cell::Cell::new(0usize);
            let next = || {
                let i = ctr.get();
                ctr.set(i + 1);
                &ws[i % ws.len()]
            };
            let run = |t: Option<Thresholds>| -> Result<f64> {
                kq::set_thresholds(t);
                let r = time_it(5, 24, || Ok(vec![qmatmul_id(next(), &x, &idsa)?]));
                kq::set_thresholds(None);
                r
            };
            let mut res = vec![("auto", run(None)?)];
            res.push(("mv_id", run(Some(Thresholds { mmaid_min: usize::MAX, mmid_min: usize::MAX, ..def }))?));
            if m >= 2 {
                res.push(("mma_id", run(Some(Thresholds { mmaid_min: 1, mmid_min: usize::MAX, ..def }))?));
            }
            if m >= 4 {
                res.push(("mm_id", run(Some(Thresholds { mmid_min: 1, ..def }))?));
            }
            if m >= 32 {
                // dequantize all experts to f16, then MLX gather_mm
                let xh = x.as_dtype(Dtype::Float16)?.reshape(&[m as i32, 1, 1, k as i32])?;
                let base = time_it(3, 2, || {
                    let wd = dequantize(next(), Dtype::Float16)?.swap_axes(-1, -2)?;
                    let y = mlx_rs::ops::gather_mm(&xh, &wd, None, &idsa, false)?;
                    Ok(vec![y.as_dtype(Dtype::Float32)?])
                })?;
                res.push(("deq+gather_mm", base));
            }
            let s: Vec<String> = res.iter().map(|(n, t)| format!("{n} {:>6.0}", t * 1e6)).collect();
            println!("    m={m:<4} {}", s.join("  "));
        }
        }
    }
    Ok(())
}

/// Per-call cost of graph construction and evaluation, vs plain MLX matmuls of the same weights.
fn overhead(
    files: &Files,
    by_type: &BTreeMap<&str, (Vec<(usize, &TensorInfo)>, Vec<(usize, &TensorInfo)>)>,
    rng: &mut StdRng,
) -> Result<()> {
    {
        // memory roofline: a streaming elementwise op over 1 GiB
        let a = mlx_rs::random::uniform::<_, f32>(0.0, 1.0, &[1 << 28], None)?;
        a.eval()?;
        for _ in 0..4 {
            let t0 = Instant::now();
            let b = a.multiply(&Array::from_f32(2.0))?;
            b.eval()?;
            let dt = t0.elapsed().as_secs_f64();
            println!("stream copy-scale 1 GiB: {:.1} GB/s (read+write)", 2.0 * (1u64 << 30) as f64 / dt / 1e9);
        }
        let t0 = Instant::now();
        let s = a.sum(None)?;
        s.eval()?;
        println!("sum 1 GiB: {:.1} GB/s (read)", (1u64 << 30) as f64 / t0.elapsed().as_secs_f64() / 1e9);
        let t0 = Instant::now();
        let s = a.sum(None)?;
        s.eval()?;
        println!("sum 1 GiB: {:.1} GB/s (read)", (1u64 << 30) as f64 / t0.elapsed().as_secs_f64() / 1e9);
    }
    for name in ["BF16", "Q8_0", "Q4_K"] {
        let (dense, _) = &by_type[name];
        let cand: Vec<_> = dense.iter().filter(|(_, t)| t.dims[0] == 2048 && t.dims[1] <= 512).take(30).collect();
        let ws: Vec<QTensor> =
            cand.iter().map(|&&(fi, t)| QTensor::from_ggml(files.files[fi].bytes(t), t.ty, &t.dims)).collect::<Result<_>>()?;
        let x = Array::from_slice(&randn(rng, 2048), &[1, 2048]);
        let bytes: usize = ws.iter().map(|w| w.ty.row_bytes(w.k) * w.n).sum();
        for round in 0..4 {
            let t0 = Instant::now();
            let outs: Vec<Array> = ws.iter().map(|w| qmatmul(w, &x)).collect::<Result<_>>()?;
            let t1 = Instant::now();
            mlx_rs::transforms::eval(outs.iter())?;
            let t2 = Instant::now();
            println!(
                "{name} round {round}: {} calls, {:.1} MB: build {:.1} us/call, eval {:.1} us/call",
                ws.len(),
                bytes as f64 / 1e6,
                (t1 - t0).as_secs_f64() * 1e6 / ws.len() as f64,
                (t2 - t1).as_secs_f64() * 1e6 / ws.len() as f64
            );
        }
        if name == "BF16" {
            // pure dispatch cost: chains of tiny elementwise ops
            for &len in &[30usize, 300] {
                let a = Array::from_slice(&randn(rng, 1024), &[1024]);
                let t0 = Instant::now();
                let mut v = a.clone();
                for _ in 0..len {
                    v = v.add(&a)?;
                }
                v.eval()?;
                let t1 = Instant::now();
                println!("  {len} chained adds: {:.1} us/op", (t1 - t0).as_secs_f64() * 1e6 / len as f64);
                let t0 = Instant::now();
                let outs: Vec<Array> = (0..len).map(|_| a.add(&a)).collect::<Result<_, _>>()?;
                mlx_rs::transforms::eval(outs.iter())?;
                let t1 = Instant::now();
                println!("  {len} independent adds: {:.1} us/op", (t1 - t0).as_secs_f64() * 1e6 / len as f64);
            }
            let xb = x.as_dtype(Dtype::Bfloat16)?;
            for round in 0..3 {
                let t0 = Instant::now();
                let outs: Vec<Array> = ws.iter().map(|w| xb.matmul(w.data.t())).collect::<Result<_, _>>()?;
                let t1 = Instant::now();
                mlx_rs::transforms::eval(outs.iter())?;
                let t2 = Instant::now();
                println!(
                    "  mlx matmul round {round}: build {:.1} us/call, eval {:.1} us/call",
                    (t1 - t0).as_secs_f64() * 1e6 / ws.len() as f64,
                    (t2 - t1).as_secs_f64() * 1e6 / ws.len() as f64
                );
            }
        }
    }
    Ok(())
}

/// Tile shape sweep of the tensor-API dense kernel.
fn bench_tiles(
    files: &Files,
    by_type: &BTreeMap<&str, (Vec<(usize, &TensorInfo)>, Vec<(usize, &TensorInfo)>)>,
    rng: &mut StdRng,
    want: &dyn Fn(GgmlType) -> bool,
) -> Result<()> {
    use kq::{TensorTile, Thresholds};
    let def = kq::default_thresholds();
    for &ty in ALL_TYPES {
        if !want(ty) {
            continue;
        }
        let Some((dense, exps)) = by_type.get(ty.name()) else { continue };
        let w = if let Some(&(fi, t)) = dense.iter().find(|(_, t)| t.dims[0] >= 2048 && t.dims[1] >= 2048 && t.dims[1] < 100000) {
            QTensor::from_ggml(files.files[fi].bytes(t), ty, &t.dims)?
        } else if let Some(&(fi, t)) = exps.iter().find(|(_, t)| t.dims[0] == 2048) {
            let (k, n) = (t.dims[0] as usize, t.dims[1] as usize);
            let rb = ty.row_bytes(k);
            QTensor::from_ggml(&files.files[fi].bytes(t)[..16 * n * rb], ty, &[k as u64, 16 * n as u64])?
        } else {
            continue;
        };
        println!("{} [{}x{}]", ty.name(), w.k, w.n);
        kq::set_thresholds(Some(Thresholds { mv_max: 0, mma_max: 0, ..def }));
        for &m in &[16usize, 32, 128, 512, 2048] {
            let x = Array::from_slice(&randn(rng, m * w.k), &[m as i32, w.k as i32]);
            let mut line = format!("  m={m:<5}");
            for nrb in [16usize, 32, 64, 128] {
                if nrb > 2 * m.max(16) || (m >= 512 && nrb < 64) {
                    continue;
                }
                for (nra, nkt, nsg) in [(64usize, 32usize, 4usize), (64, 64, 4), (128, 32, 4), (128, 64, 4), (128, 32, 8), (64, 32, 8)] {
                    kq::set_tensor_tile(Some(TensorTile { nrb, nra, nkt, nsg }));
                    let r = time_it(3, 20, || Ok(vec![qmatmul(&w, &x)?]));
                    match r {
                        Ok(t) => line += &format!(" {nrb}/{nra}/{nkt}/{nsg}:{:.0}", t * 1e6),
                        Err(e) => line += &format!(" {nrb}/{nra}/{nkt}/{nsg}:ERR({})", e.to_string().chars().take(60).collect::<String>()),
                    }
                }
            }
            println!("{line}");
        }
        kq::set_tensor_tile(None);
        kq::set_thresholds(None);
    }
    Ok(())
}
