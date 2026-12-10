//! Pure-CPU Qwen4 / Qwen3-VL Vision Encoder (`mmproj-Qwen4-35B-A3B-BF16.gguf`).
//!
//! Runs 100% on CPU using macOS `Accelerate` AMX (`cblas_sgemm`) + `rayon` — consumes **0 bytes
//! of GPU VRAM** so the language model keeps 100% of unified GPU wired memory, while allowing
//! Claude Code / Cursor / OpenAI / Anthropic / Responses clients to pass error screenshots directly.

use std::path::Path;
use std::process::Command;

use anyhow::{Context, Result, bail, ensure};
use rayon::prelude::*;

use crate::gguf::GgufFile;
use crate::quant::cpu;

// Link macOS Accelerate framework for Apple AMX-accelerated CPU SGEMM (~1500+ GFLOPS, 0 GPU VRAM).
#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn cblas_sgemm(
        order: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

const CBLAS_ROW_MAJOR: i32 = 101;
const CBLAS_NO_TRANS: i32 = 111;
const CBLAS_TRANS: i32 = 112;

/// Computes `C[m, n] = A[m, k] @ B[n, k]^T` (row-major) on Apple AMX CPU.
fn sgemm_nt(a: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut c = vec![0f32; m * n];
    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_TRANS,
            m as i32,
            n as i32,
            k as i32,
            1.0,
            a.as_ptr(),
            k as i32,
            b.as_ptr(),
            k as i32,
            0.0,
            c.as_mut_ptr(),
            n as i32,
        );
    }
    c
}

/// Computes `C[m, n] = A[m, k] @ B[k, n]` (row-major) on Apple AMX CPU.
fn sgemm_nn(a: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut c = vec![0f32; m * n];
    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_NO_TRANS,
            m as i32,
            n as i32,
            k as i32,
            1.0,
            a.as_ptr(),
            k as i32,
            b.as_ptr(),
            n as i32,
            0.0,
            c.as_mut_ptr(),
            n as i32,
        );
    }
    c
}

fn load_tensor_f32(f: &GgufFile, name: &str) -> Result<Vec<f32>> {
    let info = f.tensors.get(name).with_context(|| format!("mmproj missing tensor {name}"))?;
    let n_elems: usize = info.dims.iter().map(|&d| d as usize).product();
    let row_elems = info.dims[0] as usize;
    let row_bytes = info.ty.row_bytes(row_elems);
    let mut out = vec![0f32; n_elems];
    let base = info.offset as usize;
    out.par_chunks_mut(row_elems).enumerate().for_each(|(r, dst)| {
        let off = base + r * row_bytes;
        cpu::dequantize_row(info.ty, &f.mmap[off..off + row_bytes], dst);
    });
    Ok(out)
}

fn add_bias_inplace(x: &mut [f32], bias: &[f32]) {
    let d = bias.len();
    x.par_chunks_mut(d).for_each(|row| {
        for (v, &b) in row.iter_mut().zip(bias) {
            *v += b;
        }
    });
}

fn layer_norm(x: &[f32], w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let d = w.len();
    let mut out = vec![0f32; x.len()];
    out.par_chunks_mut(d).zip(x.par_chunks(d)).for_each(|(dst, src)| {
        let mean: f32 = src.iter().sum::<f32>() / d as f32;
        let var: f32 = src.iter().map(|&v| {
            let z = v - mean;
            z * z
        }).sum::<f32>() / d as f32;
        let inv = 1.0 / (var + eps).sqrt();
        for i in 0..d {
            dst[i] = (src[i] - mean) * inv * w[i] + b[i];
        }
    });
    out
}

#[inline]
fn gelu_tanh(x: f32) -> f32 {
    // PyTorch `gelu_pytorch_tanh`: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    const K: f32 = 0.7978845608;
    0.5 * x * (1.0 + (K * (x + 0.044715 * x * x * x)).tanh())
}

struct VitBlock {
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    qkv_w: Vec<f32>,  // [3*D, D]
    qkv_b: Vec<f32>,  // [3*D]
    out_w: Vec<f32>,  // [D, D]
    out_b: Vec<f32>,  // [D]
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    up_w: Vec<f32>,   // [FFN, D]
    up_b: Vec<f32>,   // [FFN]
    down_w: Vec<f32>, // [D, FFN]
    down_b: Vec<f32>, // [D]
}

/// CPU-only Qwen4 Vision Encoder (0 GPU VRAM).
pub struct VisionEncoder {
    pub patch_size: usize,
    pub merge_size: usize,
    pub dim: usize,
    pub ffn_dim: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub proj_dim: usize,
    pub pos_grid: usize,
    pub eps: f32,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    /// Pre-summed still-image patch conv kernel (`patch_embd.weight + patch_embd.weight.1`), [dim, 3*P*P]
    patch_w: Vec<f32>,
    patch_b: Vec<f32>,
    /// Learned 2D position embeddings [pos_grid * pos_grid, dim]
    pos_embd: Vec<f32>,
    blocks: Vec<VitBlock>,
    post_ln_w: Vec<f32>,
    post_ln_b: Vec<f32>,
    mm0_w: Vec<f32>, // [4*dim, 4*dim]
    mm0_b: Vec<f32>, // [4*dim]
    mm2_w: Vec<f32>, // [proj_dim, 4*dim]
    mm2_b: Vec<f32>, // [proj_dim]
}

/// Encoded image ready to inject into `Model::forward_with_images`.
#[derive(Clone, Debug)]
pub struct EncodedImage {
    pub n_tokens: usize,
    pub dim: usize,
    /// Flat row-major `[n_tokens, dim]` f32 visual embeddings.
    pub embeds: Vec<f32>,
}

impl VisionEncoder {
    /// Loads a Qwen4 / Qwen3-VL `mmproj*.gguf` file purely into CPU RAM (0 bytes GPU VRAM).
    pub fn load(path: &Path) -> Result<Self> {
        let t0 = std::time::Instant::now();
        let f = GgufFile::open(path)?;
        let patch_size = f.u64_or("clip.vision.patch_size", 16) as usize;
        let merge_size = f.u64_or("clip.vision.spatial_merge_size", 2) as usize;
        let dim = f.u64_or("clip.vision.embedding_length", 1152) as usize;
        let ffn_dim = f.u64_or("clip.vision.feed_forward_length", 4304) as usize;
        let n_layers = f.u64_or("clip.vision.block_count", 27) as usize;
        let n_heads = f.u64_or("clip.vision.attention.head_count", 16) as usize;
        let proj_dim = f.u64_or("clip.vision.projection_dim", 2048) as usize;
        let eps = f.f64_or("clip.vision.attention.layer_norm_epsilon", 1e-6) as f32;
        let head_dim = dim / n_heads;

        let mut patch_w = load_tensor_f32(&f, "v.patch_embd.weight")?;
        if f.tensors.contains_key("v.patch_embd.weight.1") {
            let w1 = load_tensor_f32(&f, "v.patch_embd.weight.1")?;
            for (a, b) in patch_w.iter_mut().zip(w1.iter()) {
                *a += *b;
            }
        }
        let patch_b = load_tensor_f32(&f, "v.patch_embd.bias")?;
        let pos_embd = load_tensor_f32(&f, "v.position_embd.weight")?;
        let n_pos = pos_embd.len() / dim;
        let pos_grid = (n_pos as f64).sqrt().round() as usize;
        ensure!(pos_grid * pos_grid == n_pos, "position_embd {n_pos} is not a square grid");

        let mut blocks = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            blocks.push(VitBlock {
                ln1_w: load_tensor_f32(&f, &format!("v.blk.{i}.ln1.weight"))?,
                ln1_b: load_tensor_f32(&f, &format!("v.blk.{i}.ln1.bias"))?,
                qkv_w: load_tensor_f32(&f, &format!("v.blk.{i}.attn_qkv.weight"))?,
                qkv_b: load_tensor_f32(&f, &format!("v.blk.{i}.attn_qkv.bias"))?,
                out_w: load_tensor_f32(&f, &format!("v.blk.{i}.attn_out.weight"))?,
                out_b: load_tensor_f32(&f, &format!("v.blk.{i}.attn_out.bias"))?,
                ln2_w: load_tensor_f32(&f, &format!("v.blk.{i}.ln2.weight"))?,
                ln2_b: load_tensor_f32(&f, &format!("v.blk.{i}.ln2.bias"))?,
                up_w: load_tensor_f32(&f, &format!("v.blk.{i}.ffn_up.weight"))?,
                up_b: load_tensor_f32(&f, &format!("v.blk.{i}.ffn_up.bias"))?,
                down_w: load_tensor_f32(&f, &format!("v.blk.{i}.ffn_down.weight"))?,
                down_b: load_tensor_f32(&f, &format!("v.blk.{i}.ffn_down.bias"))?,
            });
        }

        let post_ln_w = load_tensor_f32(&f, "v.post_ln.weight")?;
        let post_ln_b = load_tensor_f32(&f, "v.post_ln.bias")?;
        let mm0_w = load_tensor_f32(&f, "mm.0.weight")?;
        let mm0_b = load_tensor_f32(&f, "mm.0.bias")?;
        let mm2_w = load_tensor_f32(&f, "mm.2.weight")?;
        let mm2_b = load_tensor_f32(&f, "mm.2.bias")?;

        eprintln!(
            "  loaded CPU vision encoder (mmproj, {n_layers} ViT layers, 0 GPU VRAM) in {:.2}s",
            t0.elapsed().as_secs_f64()
        );
        Ok(Self {
            patch_size,
            merge_size,
            dim,
            ffn_dim,
            n_heads,
            head_dim,
            proj_dim,
            pos_grid,
            eps,
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
            patch_w,
            patch_b,
            pos_embd,
            blocks,
            post_ln_w,
            post_ln_b,
            mm0_w,
            mm0_b,
            mm2_w,
            mm2_b,
        })
    }

    /// Decodes raw PNG/JPEG/WebP/BMP image bytes via macOS native `sips` and encodes them into
    /// `[n_tokens, 2048]` visual embeddings on CPU.
    pub fn encode_image_bytes(&self, raw_bytes: &[u8]) -> Result<EncodedImage> {
        let (rgb, w, h) = decode_and_resize_image(raw_bytes, self.patch_size * self.merge_size, 512 * 512)?;
        self.encode_rgb(&rgb, w, h)
    }

    /// Encodes a pre-resized RGB buffer (`w`, `h` multiples of `patch_size * merge_size`) on CPU.
    pub fn encode_rgb(&self, rgb: &[u8], w: usize, h: usize) -> Result<EncodedImage> {
        let t0 = std::time::Instant::now();
        let p = self.patch_size;
        let m = self.merge_size;
        ensure!(w % (p * m) == 0 && h % (p * m) == 0, "image {w}x{h} not multiple of {}", p * m);
        let gh = h / p;
        let gw = w / p;
        let n_patches = gh * gw;
        let patch_dim = 3 * p * p;

        // 1. Extract patches in 2x2 merge-block order so spatial merge is a zero-copy reshape!
        let mut patches = vec![0f32; n_patches * patch_dim];
        let mut coords: Vec<(usize, usize)> = Vec::with_capacity(n_patches);
        for by in 0..(gh / m) {
            for bx in 0..(gw / m) {
                for dy in 0..m {
                    for dx in 0..m {
                        let py = by * m + dy;
                        let px = bx * m + dx;
                        let idx = coords.len();
                        coords.push((py, px));
                        let dst = &mut patches[idx * patch_dim..(idx + 1) * patch_dim];
                        for c in 0..3 {
                            let mean = self.image_mean[c];
                            let inv_std = 1.0 / self.image_std[c];
                            for iy in 0..p {
                                let y = py * p + iy;
                                for ix in 0..p {
                                    let x = px * p + ix;
                                    let pix = rgb[(y * w + x) * 3 + c] as f32 / 255.0;
                                    dst[c * p * p + iy * p + ix] = (pix - mean) * inv_std;
                                }
                            }
                        }
                    }
                }
            }
        }

        // 2. Patch embedding: [N, 768] @ [dim, 768]^T + bias
        let mut x = sgemm_nt(&patches, &self.patch_w, n_patches, self.dim, patch_dim);
        add_bias_inplace(&mut x, &self.patch_b);

        // 3. Add 2D bilinearly interpolated position embeddings (48x48 -> gh x gw)
        let pg = self.pos_grid;
        let dim = self.dim;
        x.par_chunks_mut(dim).enumerate().for_each(|(i, row)| {
            let (py, px) = coords[i];
            let fy = if gh > 1 { py as f32 * (pg - 1) as f32 / (gh - 1) as f32 } else { 0.0 };
            let fx = if gw > 1 { px as f32 * (pg - 1) as f32 / (gw - 1) as f32 } else { 0.0 };
            let y0 = (fy.floor() as usize).min(pg - 1);
            let x0 = (fx.floor() as usize).min(pg - 1);
            let y1 = (y0 + 1).min(pg - 1);
            let x1 = (x0 + 1).min(pg - 1);
            let wy1 = fy - y0 as f32;
            let wx1 = fx - x0 as f32;
            let wy0 = 1.0 - wy1;
            let wx0 = 1.0 - wx1;
            let p00 = &self.pos_embd[(y0 * pg + x0) * dim..][..dim];
            let p01 = &self.pos_embd[(y0 * pg + x1) * dim..][..dim];
            let p10 = &self.pos_embd[(y1 * pg + x0) * dim..][..dim];
            let p11 = &self.pos_embd[(y1 * pg + x1) * dim..][..dim];
            let w00 = wy0 * wx0;
            let w01 = wy0 * wx1;
            let w10 = wy1 * wx0;
            let w11 = wy1 * wx1;
            for d in 0..dim {
                row[d] += w00 * p00[d] + w01 * p01[d] + w10 * p10[d] + w11 * p11[d];
            }
        });

        // 4. Precompute 2D Vision M-RoPE cos/sin tables for each patch coordinate (half_d = head_dim / 2 = 36)
        let half_d = self.head_dim / 2; // 36
        let quarter_d = half_d / 2;     // 18
        let inv_freq: Vec<f32> = (0..quarter_d)
            .map(|k| 1.0 / 10000.0f32.powf((2 * k) as f32 / half_d as f32))
            .collect();
        let mut rope_cos = vec![0f32; n_patches * half_d];
        let mut rope_sin = vec![0f32; n_patches * half_d];
        for (i, &(py, px)) in coords.iter().enumerate() {
            for k in 0..quarter_d {
                let ay = py as f32 * inv_freq[k];
                let ax = px as f32 * inv_freq[k];
                rope_cos[i * half_d + k] = ay.cos();
                rope_sin[i * half_d + k] = ay.sin();
                rope_cos[i * half_d + quarter_d + k] = ax.cos();
                rope_sin[i * half_d + quarter_d + k] = ax.sin();
            }
        }

        // 5. Run 27 ViT blocks on CPU (Apple AMX SGEMM + Rayon multi-head attention)
        let nh = self.n_heads;
        let hd = self.head_dim;
        let scale = 1.0 / (hd as f32).sqrt();
        for blk in &self.blocks {
            // Attention sub-block
            let x1 = layer_norm(&x, &blk.ln1_w, &blk.ln1_b, self.eps);
            let mut qkv = sgemm_nt(&x1, &blk.qkv_w, n_patches, 3 * dim, dim);
            add_bias_inplace(&mut qkv, &blk.qkv_b);

            // Split into per-head Q, K, V `[nh, n_patches, hd]` and apply 2D Vision RoPE
            let mut attn_concat = vec![0f32; n_patches * dim];
            let head_outs: Vec<Vec<f32>> = (0..nh)
                .into_par_iter()
                .map(|h| {
                    let mut qh = vec![0f32; n_patches * hd];
                    let mut kh = vec![0f32; n_patches * hd];
                    let mut vh = vec![0f32; n_patches * hd];
                    for t in 0..n_patches {
                        let base = t * 3 * dim;
                        let q_src = &qkv[base + h * hd..base + (h + 1) * hd];
                        let k_src = &qkv[base + dim + h * hd..base + dim + (h + 1) * hd];
                        let v_src = &qkv[base + 2 * dim + h * hd..base + 2 * dim + (h + 1) * hd];
                        vh[t * hd..(t + 1) * hd].copy_from_slice(v_src);
                        let rc = &rope_cos[t * half_d..(t + 1) * half_d];
                        let rs = &rope_sin[t * half_d..(t + 1) * half_d];
                        for j in 0..half_d {
                            let c = rc[j];
                            let s = rs[j];
                            qh[t * hd + j] = q_src[j] * c - q_src[j + half_d] * s;
                            qh[t * hd + j + half_d] = q_src[j + half_d] * c + q_src[j] * s;
                            kh[t * hd + j] = k_src[j] * c - k_src[j + half_d] * s;
                            kh[t * hd + j + half_d] = k_src[j + half_d] * c + k_src[j] * s;
                        }
                    }
                    // Scores [N, N] = Q @ K^T * scale
                    let mut scores = sgemm_nt(&qh, &kh, n_patches, n_patches, hd);
                    for row in scores.chunks_mut(n_patches) {
                        let mut mx = f32::NEG_INFINITY;
                        for v in row.iter_mut() {
                            *v *= scale;
                            if *v > mx {
                                mx = *v;
                            }
                        }
                        let mut sum = 0.0f32;
                        for v in row.iter_mut() {
                            *v = (*v - mx).exp();
                            sum += *v;
                        }
                        let inv = 1.0 / sum;
                        for v in row.iter_mut() {
                            *v *= inv;
                        }
                    }
                    // Out [N, hd] = Scores @ V
                    sgemm_nn(&scores, &vh, n_patches, hd, n_patches)
                })
                .collect();

            for (h, ho) in head_outs.iter().enumerate() {
                for t in 0..n_patches {
                    attn_concat[t * dim + h * hd..t * dim + (h + 1) * hd]
                        .copy_from_slice(&ho[t * hd..(t + 1) * hd]);
                }
            }
            let mut proj = sgemm_nt(&attn_concat, &blk.out_w, n_patches, dim, dim);
            add_bias_inplace(&mut proj, &blk.out_b);
            x.par_iter_mut().zip(proj.par_iter()).for_each(|(a, &b)| *a += b);

            // MLP sub-block
            let x2 = layer_norm(&x, &blk.ln2_w, &blk.ln2_b, self.eps);
            let mut up = sgemm_nt(&x2, &blk.up_w, n_patches, self.ffn_dim, dim);
            add_bias_inplace(&mut up, &blk.up_b);
            up.par_iter_mut().for_each(|v| *v = gelu_tanh(*v));
            let mut down = sgemm_nt(&up, &blk.down_w, n_patches, dim, self.ffn_dim);
            add_bias_inplace(&mut down, &blk.down_b);
            x.par_iter_mut().zip(down.par_iter()).for_each(|(a, &b)| *a += b);
        }

        // 6. Post-LN -> 2x2 Spatial Merge -> MLP Projector (`mm.0` + GELU + `mm.2`) -> [N/4, 2048]
        let normed = layer_norm(&x, &self.post_ln_w, &self.post_ln_b, self.eps);
        let n_tokens = n_patches / (m * m);
        let merge_dim = dim * m * m; // 4608
        let mut h0 = sgemm_nt(&normed, &self.mm0_w, n_tokens, merge_dim, merge_dim);
        add_bias_inplace(&mut h0, &self.mm0_b);
        h0.par_iter_mut().for_each(|v| *v = gelu_tanh(*v));
        let mut embeds = sgemm_nt(&h0, &self.mm2_w, n_tokens, self.proj_dim, merge_dim);
        add_bias_inplace(&mut embeds, &self.mm2_b);

        eprintln!(
            "  [vision CPU] encoded {w}x{h} -> {n_tokens} tokens in {:.0}ms (0 GPU VRAM)",
            t0.elapsed().as_secs_f64() * 1000.0
        );
        Ok(EncodedImage { n_tokens, dim: self.proj_dim, embeds })
    }
}

/// Decodes arbitrary PNG/JPEG/WebP/HEIC/BMP image bytes using macOS native `sips` and smart-resizes
/// to multiples of `factor` (32 px) within `max_pixels` while preserving aspect ratio.
fn decode_and_resize_image(raw: &[u8], factor: usize, max_pixels: usize) -> Result<(Vec<u8>, usize, usize)> {
    let dir = std::env::temp_dir().join(format!("qom_img_{:016x}", rand::random::<u64>()));
    std::fs::create_dir_all(&dir)?;
    let res = (|| -> Result<(Vec<u8>, usize, usize)> {
        let in_path = dir.join("in.img");
        std::fs::write(&in_path, raw)?;

        // Query original dimensions via `sips -g pixelWidth -g pixelHeight`
        let out = Command::new("sips")
            .args(["-g", "pixelWidth", "-g", "pixelHeight"])
            .arg(&in_path)
            .output()
            .context("sips failed")?;
        if !out.status.success() {
            bail!("sips could not read image");
        }
        let info = String::from_utf8_lossy(&out.stdout);
        let mut ow = 0usize;
        let mut oh = 0usize;
        for line in info.lines() {
            if let Some(v) = line.trim().strip_prefix("pixelWidth:") {
                ow = v.trim().parse().unwrap_or(0);
            } else if let Some(v) = line.trim().strip_prefix("pixelHeight:") {
                oh = v.trim().parse().unwrap_or(0);
            }
        }
        ensure!(ow > 0 && oh > 0, "invalid image dimensions {ow}x{oh}");

        let (tw, th) = smart_resize_dims(ow, oh, factor, max_pixels);
        let bmp_path = dir.join("out.bmp");
        let st = Command::new("sips")
            .args(["-s", "format", "bmp", "-z", &th.to_string(), &tw.to_string()])
            .arg(&in_path)
            .arg("--out")
            .arg(&bmp_path)
            .output()?
            .status;
        ensure!(st.success(), "sips resize to {tw}x{th} failed");

        let bmp = std::fs::read(&bmp_path)?;
        ensure!(bmp.len() > 54 && &bmp[0..2] == b"BM", "invalid BMP output from sips");
        let px_off = u32::from_le_bytes(bmp[10..14].try_into().unwrap()) as usize;
        let bw = i32::from_le_bytes(bmp[18..22].try_into().unwrap()) as usize;
        let bh_raw = i32::from_le_bytes(bmp[22..26].try_into().unwrap());
        let top_down = bh_raw < 0;
        let bh = bh_raw.unsigned_abs() as usize;
        let bpp = u16::from_le_bytes(bmp[28..30].try_into().unwrap()) as usize;
        let ch = bpp / 8;
        ensure!(bw == tw && bh == th && (ch == 3 || ch == 4), "unexpected BMP {bw}x{bh} {bpp}bpp");
        let stride = ((bw * ch + 3) / 4) * 4;
        let mut rgb = vec![0u8; bw * bh * 3];
        for y in 0..bh {
            let sy = if top_down { y } else { bh - 1 - y };
            let row = px_off + sy * stride;
            for x in 0..bw {
                let p = row + x * ch;
                let o = (y * bw + x) * 3;
                rgb[o] = bmp[p + 2];
                rgb[o + 1] = bmp[p + 1];
                rgb[o + 2] = bmp[p];
            }
        }
        Ok((rgb, bw, bh))
    })();
    let _ = std::fs::remove_dir_all(&dir);
    res
}

pub fn smart_resize_dims(w: usize, h: usize, factor: usize, max_pixels: usize) -> (usize, usize) {
    let mut scale = 1.0f64;
    if w * h > max_pixels {
        scale = (max_pixels as f64 / (w * h) as f64).sqrt();
    }
    let rw = (((w as f64 * scale) / factor as f64).round() as usize).max(1) * factor;
    let rh = (((h as f64 * scale) / factor as f64).round() as usize).max(1) * factor;
    (rw, rh)
}

/// Decodes a `data:image/...;base64,...` data URI or raw base64 string into bytes.
pub fn decode_base64_image(s: &str) -> Option<Vec<u8>> {
    let b64 = match s.find("base64,") {
        Some(idx) => &s[idx + "base64,".len()..],
        None => s,
    };
    let clean: String = b64.chars().filter(|c| !c.is_whitespace()).collect();
    base64_decode(&clean)
}

fn base64_decode(s: &str) -> Option<Vec<u8>> {
    fn val(c: u8) -> Option<u8> {
        match c {
            b'A'..=b'Z' => Some(c - b'A'),
            b'a'..=b'z' => Some(c - b'a' + 26),
            b'0'..=b'9' => Some(c - b'0' + 52),
            b'+' | b'-' => Some(62),
            b'/' | b'_' => Some(63),
            _ => None,
        }
    }
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() * 3 / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for &b in bytes {
        if b == b'=' {
            break;
        }
        let v = val(b)?;
        buf = (buf << 6) | v as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((buf >> bits) as u8);
        }
    }
    if out.is_empty() { None } else { Some(out) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smart_resize_preserves_factor_32() {
        let (w, h) = smart_resize_dims(1920, 1080, 32, 512 * 512);
        assert_eq!(w % 32, 0);
        assert_eq!(h % 32, 0);
        assert!(w * h <= 512 * 512 + 32 * 1024);
    }

    #[test]
    fn decodes_data_uri_base64() {
        let raw = decode_base64_image("data:image/png;base64,SGVsbG8=").unwrap();
        assert_eq!(raw, b"Hello");
    }
}
