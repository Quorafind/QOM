//! CPU reference dequantization of the ggml storage types.
//!
//! Ported from llama.cpp's ggml/src/ggml-quants.c (`dequantize_row_*`).
//! Original code: MIT License, Copyright (c) 2023-2024 The ggml authors.
//! https://github.com/ggml-org/llama.cpp

use super::GgmlType;

#[allow(dead_code)]
mod tables {
    include!("../kernels/metal/ggml_tables.rs");
}
pub use tables::*;

#[inline]
fn f16(b: &[u8], off: usize) -> f32 {
    half::f16::from_bits(u16::from_le_bytes([b[off], b[off + 1]])).to_f32()
}

#[inline]
fn u16le(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
fn u32le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
fn grid8(g: u64) -> [u8; 8] {
    g.to_le_bytes()
}

#[inline]
fn grid4(g: u32) -> [u8; 4] {
    g.to_le_bytes()
}

#[inline]
fn sign(signs: u8, j: usize) -> f32 {
    if signs & KMASK_IQ2XS[j] != 0 { -1.0 } else { 1.0 }
}

fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Dequantize one row (`dst.len()` elements, a multiple of the block size) of type `ty` stored
/// in `src` (at least `ty.row_bytes(dst.len())` bytes).
pub fn dequantize_row(ty: GgmlType, src: &[u8], dst: &mut [f32]) {
    let k = dst.len();
    let be = ty.block_elems();
    let bb = ty.block_bytes();
    assert_eq!(k % be, 0, "row length {k} is not a multiple of the {} block size", ty.name());
    assert!(src.len() >= k / be * bb, "source too short for {k} {} elements", ty.name());

    match ty {
        GgmlType::F32 => {
            for (i, y) in dst.iter_mut().enumerate() {
                *y = f32::from_le_bytes(src[4 * i..4 * i + 4].try_into().unwrap());
            }
        }
        GgmlType::F16 => {
            for (i, y) in dst.iter_mut().enumerate() {
                *y = f16(src, 2 * i);
            }
        }
        GgmlType::BF16 => {
            for (i, y) in dst.iter_mut().enumerate() {
                *y = half::bf16::from_bits(u16le(src, 2 * i)).to_f32();
            }
        }
        _ => {
            for (x, y) in src.chunks_exact(bb).zip(dst.chunks_exact_mut(be)) {
                dequantize_block(ty, x, y);
            }
        }
    }
}

fn dequantize_block(ty: GgmlType, x: &[u8], y: &mut [f32]) {
    match ty {
        GgmlType::Q8_0 => {
            let d = f16(x, 0);
            for j in 0..32 {
                y[j] = (x[2 + j] as i8) as f32 * d;
            }
        }
        GgmlType::Q2K => {
            // scales[16], qs[64], d, dmin
            let scales = &x[0..16];
            let d = f16(x, 80);
            let min = f16(x, 82);
            let mut yi = 0;
            let mut is = 0;
            for n in 0..2 {
                let q = &x[16 + 32 * n..16 + 32 * n + 32];
                let mut shift = 0;
                for _ in 0..4 {
                    for half in 0..2 {
                        let sc = scales[is];
                        is += 1;
                        let dl = d * (sc & 0xF) as f32;
                        let ml = min * (sc >> 4) as f32;
                        for l in 0..16 {
                            y[yi] = dl * ((q[l + 16 * half] >> shift) & 3) as f32 - ml;
                            yi += 1;
                        }
                    }
                    shift += 2;
                }
            }
        }
        GgmlType::Q3K => {
            // hmask[32], qs[64], scales[12], d
            let hm = &x[0..32];
            let d_all = f16(x, 108);
            let kmask1 = 0x03030303u32;
            let kmask2 = 0x0f0f0f0fu32;
            let mut aux = [u32le(x, 96), u32le(x, 100), u32le(x, 104), 0u32];
            let tmp = aux[2];
            aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
            aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
            aux[0] = (aux[0] & kmask2) | ((tmp & kmask1) << 4);
            aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
            let mut scales = [0i8; 16];
            for i in 0..4 {
                for (j, b) in aux[i].to_le_bytes().iter().enumerate() {
                    scales[4 * i + j] = *b as i8;
                }
            }
            let mut yi = 0;
            let mut is = 0;
            let mut m = 1u8;
            for n in 0..2 {
                let q = &x[32 + 32 * n..32 + 32 * n + 32];
                let mut shift = 0;
                for _ in 0..4 {
                    for half in 0..2 {
                        let dl = d_all * (scales[is] as i32 - 32) as f32;
                        is += 1;
                        for l in 0..16 {
                            let l2 = l + 16 * half;
                            let qv = ((q[l2] >> shift) & 3) as i32 - if hm[l2] & m != 0 { 0 } else { 4 };
                            y[yi] = dl * qv as f32;
                            yi += 1;
                        }
                    }
                    shift += 2;
                    m <<= 1;
                }
            }
        }
        GgmlType::Q4K => {
            // d, dmin, scales[12], qs[128]
            let d = f16(x, 0);
            let min = f16(x, 2);
            let scales = &x[4..16];
            let mut yi = 0;
            for j in 0..4 {
                let q = &x[16 + 32 * j..16 + 32 * j + 32];
                let (sc1, m1) = get_scale_min_k4(2 * j, scales);
                let (sc2, m2) = get_scale_min_k4(2 * j + 1, scales);
                let (d1, m1) = (d * sc1 as f32, min * m1 as f32);
                let (d2, m2) = (d * sc2 as f32, min * m2 as f32);
                for l in 0..32 {
                    y[yi + l] = d1 * (q[l] & 0xF) as f32 - m1;
                    y[yi + 32 + l] = d2 * (q[l] >> 4) as f32 - m2;
                }
                yi += 64;
            }
        }
        GgmlType::Q5K => {
            // d, dmin, scales[12], qh[32], qs[128]
            let d = f16(x, 0);
            let min = f16(x, 2);
            let scales = &x[4..16];
            let qh = &x[16..48];
            let mut yi = 0;
            let (mut u1, mut u2) = (1u8, 2u8);
            for j in 0..4 {
                let ql = &x[48 + 32 * j..48 + 32 * j + 32];
                let (sc1, m1) = get_scale_min_k4(2 * j, scales);
                let (sc2, m2) = get_scale_min_k4(2 * j + 1, scales);
                let (d1, m1) = (d * sc1 as f32, min * m1 as f32);
                let (d2, m2) = (d * sc2 as f32, min * m2 as f32);
                for l in 0..32 {
                    let h1 = if qh[l] & u1 != 0 { 16 } else { 0 };
                    let h2 = if qh[l] & u2 != 0 { 16 } else { 0 };
                    y[yi + l] = d1 * ((ql[l] & 0xF) as i32 + h1) as f32 - m1;
                    y[yi + 32 + l] = d2 * ((ql[l] >> 4) as i32 + h2) as f32 - m2;
                }
                yi += 64;
                u1 <<= 2;
                u2 <<= 2;
            }
        }
        GgmlType::Q6K => {
            // ql[128], qh[64], scales[16], d
            let d = f16(x, 208);
            for n in 0..2 {
                let ql = &x[64 * n..64 * n + 64];
                let qh = &x[128 + 32 * n..128 + 32 * n + 32];
                let sc = &x[192 + 8 * n..192 + 8 * n + 8];
                let yy = &mut y[128 * n..128 * n + 128];
                for l in 0..32 {
                    let is = l / 16;
                    let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i32 - 32;
                    let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                    let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                    let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                    yy[l] = d * (sc[is] as i8) as f32 * q1 as f32;
                    yy[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                    yy[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                    yy[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
                }
            }
        }
        GgmlType::IQ2XXS => {
            // d, qs[32] u16
            let d = f16(x, 0);
            for ib32 in 0..8 {
                let a0 = u32le(x, 2 + 8 * ib32);
                let a1 = u32le(x, 2 + 8 * ib32 + 4);
                let aux8 = a0.to_le_bytes();
                let db = d * (0.5 + (a1 >> 28) as f32) * 0.25;
                for l in 0..4 {
                    let grid = grid8(IQ2XXS_GRID[aux8[l] as usize]);
                    let signs = KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize];
                    for j in 0..8 {
                        y[32 * ib32 + 8 * l + j] = db * grid[j] as f32 * sign(signs, j);
                    }
                }
            }
        }
        GgmlType::IQ2XS => {
            // d, qs[32] u16, scales[8]
            let d = f16(x, 0);
            for ib32 in 0..8 {
                let sc = x[66 + ib32];
                let db = [d * (0.5 + (sc & 0xf) as f32) * 0.25, d * (0.5 + (sc >> 4) as f32) * 0.25];
                for l in 0..4 {
                    let q = u16le(x, 2 + 2 * (4 * ib32 + l));
                    let grid = grid8(IQ2XS_GRID[(q & 511) as usize]);
                    let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
                    for j in 0..8 {
                        y[32 * ib32 + 8 * l + j] = db[l / 2] * grid[j] as f32 * sign(signs, j);
                    }
                }
            }
        }
        GgmlType::IQ2S => {
            // d, qs[64] (grid low bits [32] + signs [32]), qh[8], scales[8]
            let d = f16(x, 0);
            let qs = &x[2..34];
            let signs = &x[34..66];
            let qh = &x[66..74];
            let scales = &x[74..82];
            for ib32 in 0..8 {
                let db = [
                    d * (0.5 + (scales[ib32] & 0xf) as f32) * 0.25,
                    d * (0.5 + (scales[ib32] >> 4) as f32) * 0.25,
                ];
                for l in 0..4 {
                    let idx = qs[4 * ib32 + l] as usize | (((qh[ib32] as usize) << (8 - 2 * l)) & 0x300);
                    let grid = grid8(IQ2S_GRID[idx]);
                    let s = signs[4 * ib32 + l];
                    for j in 0..8 {
                        y[32 * ib32 + 8 * l + j] = db[l / 2] * grid[j] as f32 * sign(s, j);
                    }
                }
            }
        }
        GgmlType::IQ3XXS => {
            // d, qs[64] grid indices, then 8 x u32 scales+signs
            let d = f16(x, 0);
            for ib32 in 0..8 {
                let qs = &x[2 + 8 * ib32..2 + 8 * ib32 + 8];
                let aux32 = u32le(x, 2 + 64 + 4 * ib32);
                let db = d * (0.5 + (aux32 >> 28) as f32) * 0.5;
                for l in 0..4 {
                    let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
                    let g1 = grid4(IQ3XXS_GRID[qs[2 * l] as usize]);
                    let g2 = grid4(IQ3XXS_GRID[qs[2 * l + 1] as usize]);
                    for j in 0..4 {
                        y[32 * ib32 + 8 * l + j] = db * g1[j] as f32 * sign(signs, j);
                        y[32 * ib32 + 8 * l + j + 4] = db * g2[j] as f32 * sign(signs, j + 4);
                    }
                }
            }
        }
        GgmlType::IQ3S => {
            // d, qs[64], qh[8], signs[32], scales[4]
            let d = f16(x, 0);
            let qs = &x[2..66];
            let qh = &x[66..74];
            let signs = &x[74..106];
            let scales = &x[106..110];
            for ib32 in 0..8 {
                let sc = (scales[ib32 / 2] >> (4 * (ib32 % 2))) & 0xf;
                let db = d * (1 + 2 * sc as i32) as f32;
                let h = qh[ib32] as usize;
                for l in 0..4 {
                    let i1 = qs[8 * ib32 + 2 * l] as usize | ((h << (8 - 2 * l)) & 256);
                    let i2 = qs[8 * ib32 + 2 * l + 1] as usize | ((h << (7 - 2 * l)) & 256);
                    let g1 = grid4(IQ3S_GRID[i1]);
                    let g2 = grid4(IQ3S_GRID[i2]);
                    let s = signs[4 * ib32 + l];
                    for j in 0..4 {
                        y[32 * ib32 + 8 * l + j] = db * g1[j] as f32 * sign(s, j);
                        y[32 * ib32 + 8 * l + j + 4] = db * g2[j] as f32 * sign(s, j + 4);
                    }
                }
            }
        }
        GgmlType::IQ1S => {
            // d, qs[32], qh[8] u16
            let d = f16(x, 0);
            for ib in 0..8 {
                let qh = u16le(x, 34 + 2 * ib) as usize;
                let dl = d * (2 * ((qh >> 12) & 7) + 1) as f32;
                let delta = if qh & 0x8000 != 0 { -0.125 } else { 0.125 };
                for l in 0..4 {
                    let idx = x[2 + 4 * ib + l] as usize | (((qh >> (3 * l)) & 7) << 8);
                    let grid = grid8(IQ1S_GRID[idx]);
                    for j in 0..8 {
                        y[32 * ib + 8 * l + j] = dl * ((grid[j] as i8) as f32 + delta);
                    }
                }
            }
        }
        GgmlType::IQ1M => {
            // qs[32], qh[16], scales[8]
            let sc = [u16le(x, 48), u16le(x, 50), u16le(x, 52), u16le(x, 54)];
            let su = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
            let d = half::f16::from_bits(su).to_f32();
            for ib in 0..8 {
                let s = sc[ib / 2] as usize;
                let dl1 = d * (2 * ((s >> (6 * (ib % 2))) & 7) + 1) as f32;
                let dl2 = d * (2 * ((s >> (6 * (ib % 2) + 3)) & 7) + 1) as f32;
                let qs = &x[4 * ib..4 * ib + 4];
                let qh = [x[32 + 2 * ib] as usize, x[32 + 2 * ib + 1] as usize];
                let idx = [
                    qs[0] as usize | ((qh[0] << 8) & 0x700),
                    qs[1] as usize | ((qh[0] << 4) & 0x700),
                    qs[2] as usize | ((qh[1] << 8) & 0x700),
                    qs[3] as usize | ((qh[1] << 4) & 0x700),
                ];
                let dlt = |b: bool| if b { -0.125f32 } else { 0.125f32 };
                let delta = [dlt(qh[0] & 0x08 != 0), dlt(qh[0] & 0x80 != 0), dlt(qh[1] & 0x08 != 0), dlt(qh[1] & 0x80 != 0)];
                for l in 0..4 {
                    let grid = grid8(IQ1S_GRID[idx[l]]);
                    let dl = if l < 2 { dl1 } else { dl2 };
                    for j in 0..8 {
                        y[32 * ib + 8 * l + j] = dl * ((grid[j] as i8) as f32 + delta[l]);
                    }
                }
            }
        }
        GgmlType::IQ4NL => {
            let d = f16(x, 0);
            for j in 0..16 {
                let q = x[2 + j];
                y[j] = d * KVALUES_IQ4NL[(q & 0xf) as usize] as f32;
                y[j + 16] = d * KVALUES_IQ4NL[(q >> 4) as usize] as f32;
            }
        }
        GgmlType::IQ4XS => {
            // d, scales_h u16, scales_l[4], qs[128]
            let d = f16(x, 0);
            let scales_h = u16le(x, 2) as i32;
            for ib in 0..8 {
                let ls = ((x[4 + ib / 2] as i32 >> (4 * (ib % 2))) & 0xf) | (((scales_h >> (2 * ib)) & 3) << 4);
                let dl = d * (ls - 32) as f32;
                let qs = &x[8 + 16 * ib..8 + 16 * ib + 16];
                for j in 0..16 {
                    y[32 * ib + j] = dl * KVALUES_IQ4NL[(qs[j] & 0xf) as usize] as f32;
                    y[32 * ib + j + 16] = dl * KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32;
                }
            }
        }
        GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 => unreachable!(),
    }
}
