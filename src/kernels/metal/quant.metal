// Quantized mat-vec / mat-mat kernels for the ggml storage types, ported from llama.cpp's Metal
// backend (ggml/src/ggml-metal/kernels/{dequantize.h,mul_mv.metal,mul_mv_mma.metal,mul_mm.metal}).
//
// Original code: MIT License, Copyright (c) 2023-2024 The ggml authors.
// https://github.com/ggml-org/llama.cpp
//
// Changes from upstream:
// - kernels are split into sections ("//@@ name" markers) that the Rust side assembles into the
//   per-kernel `header` of an MLX custom kernel (`mlx_fast_metal_kernel`); kernel bodies live in
//   src/kernels/quant.rs.
// - ggml's kargs structs / function constants are replaced by a small `mv_args` struct filled from
//   the MLX input shapes, and compile-time template parameters.
// - the i-quant lookup grids live in one `tab` device buffer (see TAB_* offsets) instead of
//   program-scope constant arrays, which keeps the per-call kernel source small.
// - the src1 (activation) element type is a template parameter T (float, half or bfloat).
// - mat-vec impls receive pointers already offset to the expert matrix / token row / output row.
// - mul_mm_tensor_impl takes its tile shape (NRB x NRA, K step NKT, NSG simdgroups) as template
//   parameters and can stage bfloat; mul_mv_mma_id_impl (expert-grouped few-row kernel) is new.
// - Q4_K dequantization divides the scale in float (half d/16 can go subnormal).

//@@ common
#define FOR_UNROLL(x) _Pragma("clang loop unroll(full)") for (x)
#define N_SIMDWIDTH 32

#define QK_K 256
#define QK4_NL 32
#define QK8_0 32
#define QK_NL 16
#define IQ1S_DELTA 0.125f
#define IQ1M_DELTA 0.125f

typedef struct { half d; int8_t qs[QK8_0]; } block_q8_0;
typedef struct { uint8_t scales[QK_K/16]; uint8_t qs[QK_K/4]; half d; half dmin; } block_q2_K;
typedef struct { uint8_t hmask[QK_K/8]; uint8_t qs[QK_K/4]; uint8_t scales[12]; half d; } block_q3_K;
typedef struct { half d; half dmin; uint8_t scales[12]; uint8_t qs[QK_K/2]; } block_q4_K;
typedef struct { half d; half dmin; uint8_t scales[12]; uint8_t qh[QK_K/8]; uint8_t qs[QK_K/2]; } block_q5_K;
typedef struct { uint8_t ql[QK_K/2]; uint8_t qh[QK_K/4]; int8_t scales[QK_K/16]; half d; } block_q6_K;
typedef struct { half d; uint16_t qs[QK_K/8]; } block_iq2_xxs;
typedef struct { half d; uint16_t qs[QK_K/8]; uint8_t scales[QK_K/32]; } block_iq2_xs;
typedef struct { half d; uint8_t qs[QK_K/4]; uint8_t qh[QK_K/32]; uint8_t scales[QK_K/32]; } block_iq2_s;
typedef struct { half d; uint8_t qs[3*QK_K/8]; } block_iq3_xxs;
typedef struct { half d; uint8_t qs[QK_K/4]; uint8_t qh[QK_K/32]; uint8_t signs[QK_K/8]; uint8_t scales[QK_K/64]; } block_iq3_s;
typedef struct { half d; uint8_t qs[QK_K/8]; uint16_t qh[QK_K/32]; } block_iq1_s;
typedef struct { uint8_t qs[QK_K/8]; uint8_t qh[QK_K/16]; uint8_t scales[QK_K/32]; } block_iq1_m;
typedef struct { half d; uint8_t qs[QK4_NL/2]; } block_iq4_nl;
typedef struct { half d; uint16_t scales_h; uint8_t scales_l[QK_K/64]; uint8_t qs[QK_K/2]; } block_iq4_xs;

typedef union { half f16; uint16_t u16; } iq1m_scale_t;

typedef matrix<bfloat, 4, 4> bfloat4x4;

template <typename T> struct value_type;
template <> struct value_type<float4x4>  { typedef float  type; };
template <> struct value_type<half4x4>   { typedef half   type; };
template <> struct value_type<bfloat4x4> { typedef bfloat type; };

template <typename T> struct value_type_4x4;
template <> struct value_type_4x4<float>  { typedef float4x4  type; };
template <> struct value_type_4x4<half>   { typedef half4x4   type; };
template <> struct value_type_4x4<bfloat> { typedef bfloat4x4 type; };

constant uint8_t kmask_iq2xs[8] = {1, 2, 4, 8, 16, 32, 64, 128};

constant float kvalues_iq4nl_f[16] = {
    -127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f, 1.f, 13.f, 25.f, 38.f, 53.f, 69.f, 89.f, 113.f
};

// byte offsets of the i-quant grids in the `tab` buffer (built by kernels::quant::grid_table)
#define TAB_IQ2XXS  0      // uint64_t[256]
#define TAB_IQ2XS   2048   // uint64_t[512]
#define TAB_IQ2S    6144   // uint64_t[1024]
#define TAB_IQ3XXS  14336  // uint32_t[256]
#define TAB_IQ3S    15360  // uint32_t[512]
#define TAB_IQ1S    17408  // uint32_t[2048] (iq1s_grid_gpu)
#define TAB_BYTES   25600

#define IQ2XXS_GRID   ((device const uint64_t *)(tab + TAB_IQ2XXS))
#define IQ2XS_GRID    ((device const uint64_t *)(tab + TAB_IQ2XS))
#define IQ2S_GRID     ((device const uint64_t *)(tab + TAB_IQ2S))
#define IQ3XXS_GRID   ((device const uint32_t *)(tab + TAB_IQ3XXS))
#define IQ3S_GRID     ((device const uint32_t *)(tab + TAB_IQ3S))
#define IQ1S_GRID_GPU ((device const uint32_t *)(tab + TAB_IQ1S))

// mat-vec arguments (one weight matrix, one activation row, one output row)
struct mv_args {
    int32_t  ne00; // k: elements per row
    int32_t  ne01; // n: rows
    uint64_t nb01; // bytes per row
};

template<short NR0>
static inline void helper_mv_reduce_and_write(
        device float * dst_f32, float sumf[NR0], const int r0, const int ne01,
        ushort tiisg, ushort sgitg, threadgroup char * shmem) {
    constexpr short NW = N_SIMDWIDTH;

    threadgroup float * shmem_f32[NR0];

    for (short row = 0; row < NR0; ++row) {
        shmem_f32[row] = (threadgroup float *) shmem + NW*row;

        if (sgitg == 0) {
            shmem_f32[row][tiisg] = 0.0f;
        }

        sumf[row] = simd_sum(sumf[row]);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short row = 0; row < NR0; ++row) {
        if (tiisg == 0) {
            shmem_f32[row][sgitg] = sumf[row];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short row = 0; row < NR0 && r0 + row < ne01; ++row) {
        float tot = simd_sum(shmem_f32[row][tiisg]);

        if (tiisg == 0 && sgitg == 0) {
            dst_f32[r0 + row] = tot;
        }
    }
}

//@@ ksigns
constant uint8_t ksigns_iq2xs_c[128] = {
      0, 129, 130,   3, 132,   5,   6, 135, 136,   9,  10, 139,  12, 141, 142,  15,
    144,  17,  18, 147,  20, 149, 150,  23,  24, 153, 154,  27, 156,  29,  30, 159,
    160,  33,  34, 163,  36, 165, 166,  39,  40, 169, 170,  43, 172,  45,  46, 175,
     48, 177, 178,  51, 180,  53,  54, 183, 184,  57,  58, 187,  60, 189, 190,  63,
    192,  65,  66, 195,  68, 197, 198,  71,  72, 201, 202,  75, 204,  77,  78, 207,
     80, 209, 210,  83, 212,  85,  86, 215, 216,  89,  90, 219,  92, 221, 222,  95,
     96, 225, 226,  99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
    240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
};

//@@ deq_f32
template <typename type4x4>
void dequantize_f32(device const float4x4 * src, short il, thread type4x4 & reg, device const uint8_t * tab) {
    reg = (type4x4)(*src);
}

//@@ deq_f16
template <typename type4x4>
void dequantize_f16(device const half4x4 * src, short il, thread type4x4 & reg, device const uint8_t * tab) {
    reg = (type4x4)(*src);
}

//@@ deq_bf16
template <typename type4x4>
void dequantize_bf16(device const bfloat4x4 * src, short il, thread type4x4 & reg, device const uint8_t * tab) {
    for (int i = 0; i < 4; ++i) {
        const float4 v = float4((*src)[i]);
        for (int j = 0; j < 4; ++j) {
            reg[i][j] = (typename value_type<type4x4>::type) v[j];
        }
    }
}

//@@ deq_q8_0
template <typename type4x4>
void dequantize_q8_0(device const block_q8_0 *xb, short il, thread type4x4 & reg, device const uint8_t * tab) {
    using ST = typename value_type<type4x4>::type;
    using ST4 = vec<ST, 4>;
    device const packed_char4 * qs = (device const packed_char4 *) xb->qs;
    const ST d = (ST) xb->d;

    FOR_UNROLL (int i = 0; i < 4; ++i) {
        reg[i] = ST4(qs[4*il + i]) * d;
    }
}

//@@ deq_q2_K
template <typename type4x4>
void dequantize_q2_K(device const block_q2_K *xb, short il, thread type4x4 & reg, device const uint8_t * tab) {
    const float d = xb->d;
    const float min = xb->dmin;
    device const uint8_t * q = (device const uint8_t *)xb->qs;
    float dl, ml;
    uint8_t sc = xb->scales[il];

    q = q + 32*(il/8) + 16*(il&1);
    il = (il/2)%4;

    half  coef = il>1 ? (il>2 ? 1/64.h : 1/16.h) : (il>0 ? 1/4.h : 1.h);
    uchar mask = il>1 ? (il>2 ? 192    : 48)     : (il>0 ? 12    : 3);
    dl = d * (sc & 0xF) * coef, ml = min * (sc >> 4);
    for (int i = 0; i < 16; ++i) {
        reg[i/4][i%4] = (typename value_type<type4x4>::type) (dl * (q[i] & mask) - ml);
    }
}

//@@ deq_q3_K
template <typename type4x4>
void dequantize_q3_K(device const block_q3_K *xb, short il, thread type4x4 & reg, device const uint8_t * tab) {
    const half d_all = xb->d;
    device const uint8_t * q = (device const uint8_t *)xb->qs;
    device const uint8_t * h = (device const uint8_t *)xb->hmask;
    device const int8_t * scales = (device const int8_t *)xb->scales;

    q = q + 32 * (il/8) + 16 * (il&1);
    h = h + 16 * (il&1);
    uint8_t m = 1 << (il/2);
    uint16_t kmask1 = (il/4)>1 ? ((il/4)>2 ? 192 : 48) : \
                                 ((il/4)>0 ? 12  : 3);
    uint16_t kmask2 = il/8 ? 0xF0 : 0x0F;
    uint16_t scale_2 = scales[il%8], scale_1 = scales[8 + il%4];
    int16_t  dl_int = (il/4)&1 ? (scale_2&kmask2) | ((scale_1&kmask1) << 2)
                               : (scale_2&kmask2) | ((scale_1&kmask1) << 4);
    float dl = il<8 ? d_all * (dl_int - 32.f) : d_all * (dl_int / 16.f - 32.f);
    const float ml = 4.f * dl;

    il = (il/2) & 3;
    const half    coef = il>1 ? (il>2 ? 1/64.h : 1/16.h) : (il>0 ? 1/4.h : 1.h);
    const uint8_t mask = il>1 ? (il>2 ? 192    : 48)     : (il>0 ? 12    : 3);
    dl *= coef;

    for (int i = 0; i < 16; ++i) {
        reg[i/4][i%4] = (typename value_type<type4x4>::type) (dl * (q[i] & mask) - (h[i] & m ? 0 : ml));
    }
}

//@@ scale_min_k4
static inline uchar2 get_scale_min_k4_just2(int j, int k, device const uchar * q) {
    return j < 4 ? uchar2{uchar(q[j+0+k] & 63), uchar(q[j+4+k] & 63)}
                 : uchar2{uchar((q[j+4+k] & 0xF) | ((q[j-4+k] & 0xc0) >> 2)), uchar((q[j+4+k] >> 4) | ((q[j-0+k] & 0xc0) >> 2))};
}

//@@ deq_q4_K
template <typename type4x4>
void dequantize_q4_K(device const block_q4_K * xb, short il, thread type4x4 & reg, device const uint8_t * tab) {
    using ST = typename value_type<type4x4>::type;
    using ST4 = vec<ST, 4>;
    device const uchar * q = xb->qs;

    short is = (il/4) * 2;
    q = q + (il/4) * 32 + 16 * (il&1);
    il = il & 3;
    const uchar2 sc = get_scale_min_k4_just2(is, il/2, xb->scales);
    const float d   = il < 2 ? (float) xb->d : (float) xb->d / 16.f; // float: d/16 can be subnormal in half
    const float min = xb->dmin;
    const ST dl = (ST) (d * sc[0]);
    const ST ml = (ST) (min * sc[1]);

    const uchar mask = il < 2 ? 0x0F : 0xF0;
    device const packed_uchar4 * q4 = (device const packed_uchar4 *) q;
    FOR_UNROLL (int i = 0; i < 4; ++i) {
        const uchar4 v = uchar4(q4[i]) & mask;
        reg[i] = ST4(v) * dl - ml;
    }
}

//@@ deq_q5_K
template <typename type4x4>
void dequantize_q5_K(device const block_q5_K *xb, short il, thread type4x4 & reg, device const uint8_t * tab) {
    using ST = typename value_type<type4x4>::type;
    using ST4 = vec<ST, 4>;
    device const uint8_t * q  = xb->qs;
    device const uint8_t * qh = xb->qh;

    short is = (il/4) * 2;
    q  = q + 32 * (il/4) + 16 * (il&1);
    qh = qh + 16 * (il&1);
    uint8_t ul = 1 << (il/2);
    il = il & 3;
    const uchar2 sc = get_scale_min_k4_just2(is, il/2, xb->scales);
    const float d = il < 2 ? (float) xb->d : (float) xb->d / 16.f;
    const float min = xb->dmin;
    const ST dl = (ST) (d * sc[0]);
    const ST ml = (ST) (min * sc[1]);

    const uchar mask  = il<2 ? 0x0F : 0xF0;
    const ST qh_val = (ST) (il<2 ? 16.f : 256.f);
    device const packed_uchar4 * q4  = (device const packed_uchar4 *) q;
    device const packed_uchar4 * qh4 = (device const packed_uchar4 *) qh;
    FOR_UNROLL (int i = 0; i < 4; ++i) {
        const uchar4 qv = uchar4(q4[i]) & mask;
        const uchar4 hv = uchar4(qh4[i]) & ul;
        const ST4 h_add = select(ST4(0), ST4(qh_val), bool4(hv));
        reg[i] = (ST4(qv) + h_add) * dl - ml;
    }
}

//@@ deq_q6_K
template <typename type4x4>
void dequantize_q6_K(device const block_q6_K *xb, short il, thread type4x4 & reg, device const uint8_t * tab) {
    const half d_all = xb->d;
    device const uint16_t * ql = (device const uint16_t *)xb->ql;
    device const uint16_t * qh = (device const uint16_t *)xb->qh;
    device const int8_t * scales = (device const int8_t *)xb->scales;

    ql = ql + 32*(il/8) + 16*((il/2)&1) + 8*(il&1);
    qh = qh + 16*(il/8) + 8*(il&1);
    float sc = scales[(il%2) + 2 * ((il/2))];
    il = (il/2) & 3;

    const uint32_t kmask1 = il>1 ? (il>2 ? 0xC0C0C0C0 : 0x30303030) : (il>0 ? 0x0C0C0C0C : 0x03030303);
    const uint32_t kmask2 = il>1 ? 0xF0F0F0F0                       : 0x0F0F0F0F;
    const float ml = d_all * sc * 32.f;
    const float dl0 = d_all * sc;
    const float dl1 = dl0 / 256.f;
    const float dl2 = dl0 / (256.f * 256.f);
    const float dl3 = dl0 / (256.f * 256.f * 256.f);
    const uint8_t shr_h = il>2 ? 2 : 0;
    const uint8_t shl_h = il>1 ? 0 : (il>0 ? 2 : 4);
    const uint8_t shr_l = il>1 ? 4 : 0;
    for (int i = 0; i < 4; ++i) {
        const uint32_t  low = (ql[2*i] | (uint32_t)(ql[2*i+1] << 16)) & kmask2;
        const uint32_t high = (qh[2*i] | (uint32_t)(qh[2*i+1] << 16)) & kmask1;
        const uint32_t q = ((high << shl_h) >> shr_h) | (low >> shr_l);
        reg[i][0] = (typename value_type<type4x4>::type) (dl0 *  ((half)(q & 0xFF))       - ml);
        reg[i][1] = (typename value_type<type4x4>::type) (dl1 * ((float)(q & 0xFF00))     - ml);
        reg[i][2] = (typename value_type<type4x4>::type) (dl2 * ((float)(q & 0xFF0000))   - ml);
        reg[i][3] = (typename value_type<type4x4>::type) (dl3 * ((float)(q & 0xFF000000)) - ml);
    }
}

//@@ deq_iq2_xxs
template <typename type4x4>
void dequantize_iq2_xxs(device const block_iq2_xxs * xb, short il, thread type4x4 & reg, device const uint8_t * tab) {
    using ST = typename value_type<type4x4>::type;
    using ST4 = vec<ST, 4>;
    const float d = xb->d;
    const int ib32 = il/2;
    il = il%2;
    device const uint16_t * q2 = xb->qs + 4*ib32;
    const uint32_t aux32_g = q2[0] | ((uint32_t)q2[1] << 16);
    const uint32_t aux32_s = q2[2] | ((uint32_t)q2[3] << 16);
    const ST dl = (ST) (d * (0.5f + (aux32_s >> 28)) * 0.25f);
    const uint2 g0 = as_type<uint2>(IQ2XXS_GRID[(aux32_g >> (16*il + 0)) & 0xFF]);
    const uint2 g1 = as_type<uint2>(IQ2XXS_GRID[(aux32_g >> (16*il + 8)) & 0xFF]);
    const uint8_t s0 = ksigns_iq2xs_c[(aux32_s >> (14*il + 0)) & 127];
    const uint8_t s1 = ksigns_iq2xs_c[(aux32_s >> (14*il + 7)) & 127];
    const ST4 g0a = ST4(as_type<uchar4>(g0.x)) * dl;
    const ST4 g0b = ST4(as_type<uchar4>(g0.y)) * dl;
    const ST4 g1a = ST4(as_type<uchar4>(g1.x)) * dl;
    const ST4 g1b = ST4(as_type<uchar4>(g1.y)) * dl;
    reg[0] = select(g0a, -g0a, bool4(s0 & 1, s0 & 2, s0 & 4, s0 & 8));
    reg[1] = select(g0b, -g0b, bool4(s0 & 16, s0 & 32, s0 & 64, s0 & 128));
    reg[2] = select(g1a, -g1a, bool4(s1 & 1, s1 & 2, s1 & 4, s1 & 8));
    reg[3] = select(g1b, -g1b, bool4(s1 & 16, s1 & 32, s1 & 64, s1 & 128));
}

//@@ deq_iq2_xs
template <typename type4x4>
void dequantize_iq2_xs(device const block_iq2_xs * xb, short il, thread type4x4 & reg, device const uint8_t * tab) {
    using ST = typename value_type<type4x4>::type;
    using ST4 = vec<ST, 4>;
    const float d = xb->d;
    const int ib32 = il/2;
    il = il%2;
    device const uint16_t * q2 = xb->qs + 4*ib32;
    const ST dl = (ST) (d * (0.5f + ((xb->scales[ib32] >> 4*il) & 0xf)) * 0.25f);
    const uint16_t v0 = q2[2*il+0];
    const uint16_t v1 = q2[2*il+1];
    const uint2 g0 = as_type<uint2>(IQ2XS_GRID[v0 & 511]);
    const uint2 g1 = as_type<uint2>(IQ2XS_GRID[v1 & 511]);
    const uint8_t s0 = ksigns_iq2xs_c[v0 >> 9];
    const uint8_t s1 = ksigns_iq2xs_c[v1 >> 9];
    const ST4 g0a = ST4(as_type<uchar4>(g0.x)) * dl;
    const ST4 g0b = ST4(as_type<uchar4>(g0.y)) * dl;
    const ST4 g1a = ST4(as_type<uchar4>(g1.x)) * dl;
    const ST4 g1b = ST4(as_type<uchar4>(g1.y)) * dl;
    reg[0] = select(g0a, -g0a, bool4(s0 & 1, s0 & 2, s0 & 4, s0 & 8));
    reg[1] = select(g0b, -g0b, bool4(s0 & 16, s0 & 32, s0 & 64, s0 & 128));
    reg[2] = select(g1a, -g1a, bool4(s1 & 1, s1 & 2, s1 & 4, s1 & 8));
    reg[3] = select(g1b, -g1b, bool4(s1 & 16, s1 & 32, s1 & 64, s1 & 128));
}

//@@ deq_iq3_xxs
template <typename type4x4>
void dequantize_iq3_xxs(device const block_iq3_xxs * xb, short il, thread type4x4 & reg, device const uint8_t * tab) {
    using ST = typename value_type<type4x4>::type;
    using ST4 = vec<ST, 4>;
    const float d = xb->d;
    const int ib32 = il/2;
    il = il%2;
    const uchar4 q3 = uchar4(*(device const packed_uchar4 *)(xb->qs + 8*ib32 + 4*il));
    device const uint16_t * gas = (device const uint16_t *)(xb->qs + QK_K/4) + 2*ib32;
    const uint32_t aux32 = gas[0] | ((uint32_t)gas[1] << 16);
    const ST dl = (ST) (d * (0.5f + (aux32 >> 28)) * 0.5f);
    const ST4 g0 = ST4(as_type<uchar4>(IQ3XXS_GRID[q3[0]])) * dl;
    const ST4 g1 = ST4(as_type<uchar4>(IQ3XXS_GRID[q3[1]])) * dl;
    const ST4 g2 = ST4(as_type<uchar4>(IQ3XXS_GRID[q3[2]])) * dl;
    const ST4 g3 = ST4(as_type<uchar4>(IQ3XXS_GRID[q3[3]])) * dl;
    const uint8_t s0 = ksigns_iq2xs_c[(aux32 >> (14*il + 0)) & 127];
    const uint8_t s1 = ksigns_iq2xs_c[(aux32 >> (14*il + 7)) & 127];
    reg[0] = select(g0, -g0, bool4(s0 & 1, s0 & 2, s0 & 4, s0 & 8));
    reg[1] = select(g1, -g1, bool4(s0 & 16, s0 & 32, s0 & 64, s0 & 128));
    reg[2] = select(g2, -g2, bool4(s1 & 1, s1 & 2, s1 & 4, s1 & 8));
    reg[3] = select(g3, -g3, bool4(s1 & 16, s1 & 32, s1 & 64, s1 & 128));
}

//@@ deq_iq3_s
template <typename type4x4>
void dequantize_iq3_s(device const block_iq3_s * xb, short il, thread type4x4 & reg, device const uint8_t * tab) {
    using ST = typename value_type<type4x4>::type;
    using ST4 = vec<ST, 4>;
    const float d = xb->d;
    const int ib32 = il/2;
    il = il%2;
    const uchar4 qs = uchar4(*(device const packed_uchar4 *)(xb->qs + 8*ib32 + 4*il));
    device const uint8_t * signs = xb->signs + 4*ib32 + 2*il;
    const uint32_t qh = xb->qh[ib32] >> (4*il);
    const ST dl = (ST) (d * (1 + 2*((xb->scales[ib32/2] >> 4*(ib32%2)) & 0xf)));
    const ST4 g0 = ST4(as_type<uchar4>(IQ3S_GRID[qs[0] | ((qh << 8) & 256)])) * dl;
    const ST4 g1 = ST4(as_type<uchar4>(IQ3S_GRID[qs[1] | ((qh << 7) & 256)])) * dl;
    const ST4 g2 = ST4(as_type<uchar4>(IQ3S_GRID[qs[2] | ((qh << 6) & 256)])) * dl;
    const ST4 g3 = ST4(as_type<uchar4>(IQ3S_GRID[qs[3] | ((qh << 5) & 256)])) * dl;
    const uint8_t s0 = signs[0];
    const uint8_t s1 = signs[1];
    reg[0] = select(g0, -g0, bool4(s0 & 1, s0 & 2, s0 & 4, s0 & 8));
    reg[1] = select(g1, -g1, bool4(s0 & 16, s0 & 32, s0 & 64, s0 & 128));
    reg[2] = select(g2, -g2, bool4(s1 & 1, s1 & 2, s1 & 4, s1 & 8));
    reg[3] = select(g3, -g3, bool4(s1 & 16, s1 & 32, s1 & 64, s1 & 128));
}

//@@ deq_iq2_s
template <typename type4x4>
void dequantize_iq2_s(device const block_iq2_s * xb, short il, thread type4x4 & reg, device const uint8_t * tab) {
    using ST = typename value_type<type4x4>::type;
    using ST4 = vec<ST, 4>;
    const float d = xb->d;
    const int ib32 = il/2;
    il = il%2;
    device const uint8_t * qs = xb->qs + 4*ib32 + 2*il;
    device const uint8_t * signs = qs + QK_K/8;
    const uint32_t qh = xb->qh[ib32] >> (4*il);
    const ST dl = (ST) (d * (0.5f + ((xb->scales[ib32] >> 4*il) & 0xf)) * 0.25f);
    const uint2 g0 = as_type<uint2>(IQ2S_GRID[qs[0] | ((qh << 8) & 0x300)]);
    const uint2 g1 = as_type<uint2>(IQ2S_GRID[qs[1] | ((qh << 6) & 0x300)]);
    const uint8_t s0 = signs[0];
    const uint8_t s1 = signs[1];
    const ST4 g0a = ST4(as_type<uchar4>(g0.x)) * dl;
    const ST4 g0b = ST4(as_type<uchar4>(g0.y)) * dl;
    const ST4 g1a = ST4(as_type<uchar4>(g1.x)) * dl;
    const ST4 g1b = ST4(as_type<uchar4>(g1.y)) * dl;
    reg[0] = select(g0a, -g0a, bool4(s0 & 1, s0 & 2, s0 & 4, s0 & 8));
    reg[1] = select(g0b, -g0b, bool4(s0 & 16, s0 & 32, s0 & 64, s0 & 128));
    reg[2] = select(g1a, -g1a, bool4(s1 & 1, s1 & 2, s1 & 4, s1 & 8));
    reg[3] = select(g1b, -g1b, bool4(s1 & 16, s1 & 32, s1 & 64, s1 & 128));
}

//@@ deq_iq1_s
template <typename type4x4>
void dequantize_iq1_s(device const block_iq1_s * xb, short il, thread type4x4 & reg, device const uint8_t * tab) {
    // il is 0...15 for QK_K = 256 => index of block of 32 is il/2
    const int ib32 = il/2;
    il = il%2;
    const float d = xb->d;
    device const uint8_t  * qs = xb->qs + 4*ib32 + 2*il;
    device const uint16_t * qh = xb->qh;
    const float dl = d * (2*((qh[ib32] >> 12) & 7) + 1);
    const float ml = dl * (qh[ib32] & 0x8000 ? -1 - IQ1S_DELTA : -1 + IQ1S_DELTA);
    const uint16_t h = qh[ib32] >> 6*il;
    device const uint8_t * grid1 = (device const uint8_t *)(IQ1S_GRID_GPU + (qs[0] | ((h << 8) & 0x700)));
    device const uint8_t * grid2 = (device const uint8_t *)(IQ1S_GRID_GPU + (qs[1] | ((h << 5) & 0x700)));
    for (int i = 0; i < 4; ++i) {
        reg[0][i] = (typename value_type<type4x4>::type) (dl * (grid1[i] & 0xf) + ml);
        reg[1][i] = (typename value_type<type4x4>::type) (dl * (grid1[i] >>  4) + ml);
        reg[2][i] = (typename value_type<type4x4>::type) (dl * (grid2[i] & 0xf) + ml);
        reg[3][i] = (typename value_type<type4x4>::type) (dl * (grid2[i] >>  4) + ml);
    }
}

//@@ deq_iq1_m
template <typename type4x4>
void dequantize_iq1_m(device const block_iq1_m * xb, short il, thread type4x4 & reg, device const uint8_t * tab) {
    // il is 0...15 for QK_K = 256 => index of block of 32 is il/2
    const int ib32 = il/2;
    il = il%2;
    device const uint16_t * sc = (device const uint16_t *)xb->scales;

    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    const float d = scale.f16;

    device const uint8_t * qs = xb->qs + 4*ib32 + 2*il;
    device const uint8_t * qh = xb->qh + 2*ib32 + il;

    const float dl  = d * (2*((sc[ib32/2] >> (6*(ib32%2)+3*il)) & 7) + 1);
    const float ml1 = dl * (qh[0] & 0x08 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA);
    const float ml2 = dl * (qh[0] & 0x80 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA);
    device const uint8_t * grid1 = (device const uint8_t *)(IQ1S_GRID_GPU + (qs[0] | ((qh[0] << 8) & 0x700)));
    device const uint8_t * grid2 = (device const uint8_t *)(IQ1S_GRID_GPU + (qs[1] | ((qh[0] << 4) & 0x700)));
    for (int i = 0; i < 4; ++i) {
        reg[0][i] = (typename value_type<type4x4>::type) (dl * (grid1[i] & 0xf) + ml1);
        reg[1][i] = (typename value_type<type4x4>::type) (dl * (grid1[i] >>  4) + ml1);
        reg[2][i] = (typename value_type<type4x4>::type) (dl * (grid2[i] & 0xf) + ml2);
        reg[3][i] = (typename value_type<type4x4>::type) (dl * (grid2[i] >>  4) + ml2);
    }
}

//@@ deq_iq4_nl
template <typename type4x4>
void dequantize_iq4_nl(device const block_iq4_nl * xb, short il, thread type4x4 & reg, device const uint8_t * tab) {
    device const uint16_t * q4 = (device const uint16_t *)xb->qs;
    const float d = xb->d;
    uint32_t aux32;
    thread const uint8_t * q8 = (thread const uint8_t *)&aux32;
    for (int i = 0; i < 4; ++i) {
        aux32 = ((q4[2*i] | (q4[2*i+1] << 16)) >> 4*il) & 0x0f0f0f0f;
        reg[i][0] = (typename value_type<type4x4>::type) (d * kvalues_iq4nl_f[q8[0]]);
        reg[i][1] = (typename value_type<type4x4>::type) (d * kvalues_iq4nl_f[q8[1]]);
        reg[i][2] = (typename value_type<type4x4>::type) (d * kvalues_iq4nl_f[q8[2]]);
        reg[i][3] = (typename value_type<type4x4>::type) (d * kvalues_iq4nl_f[q8[3]]);
    }
}

//@@ deq_iq4_xs
template <typename type4x4>
void dequantize_iq4_xs(device const block_iq4_xs * xb, short il, thread type4x4 & reg, device const uint8_t * tab) {
    // il is 0...15 for QK_K = 256 => index of block of 32 is il/2
    const int ib32 = il/2;
    il = il%2;
    // il = 0 or 1. il = 0 processes the first 16 quants in a block of 32, il = 1 the second 16
    device const uint32_t * q4 = (device const uint32_t *)xb->qs + 4*ib32;
    const int ls = ((xb->scales_l[ib32/2] >> 4*(ib32%2)) & 0xf) | (((xb->scales_h >> 2*ib32) & 3) << 4);
    const float d = (float)xb->d * (ls - 32);
    uint32_t aux32;
    thread const uint8_t * q8 = (thread const uint8_t *)&aux32;
    for (int i = 0; i < 4; ++i) {
        aux32 = (q4[i] >> 4*il) & 0x0f0f0f0f;
        reg[i][0] = (typename value_type<type4x4>::type) (d * kvalues_iq4nl_f[q8[0]]);
        reg[i][1] = (typename value_type<type4x4>::type) (d * kvalues_iq4nl_f[q8[1]]);
        reg[i][2] = (typename value_type<type4x4>::type) (d * kvalues_iq4nl_f[q8[2]]);
        reg[i][3] = (typename value_type<type4x4>::type) (d * kvalues_iq4nl_f[q8[3]]);
    }
}

//@@ mv_float
// mat-vec / few-row mat-mat (M_ROWS = 1..4) for float weights.
// SPLIT_K=false: zero-barrier PerSg (high N). SPLIT_K=true: NSG simdgroups split K with 1 barrier (low N, high K).
template<typename T0, short NR0, short NSG, short M_ROWS, bool SPLIT_K, typename T>
void mul_mv_float_impl(
        mv_args args,
        device const char * src0,
        device const T * y,
        device float * dst,
        threadgroup char * shmem,
        uint tile,
        ushort tiisg,
        ushort sgitg) {
    typedef vec<T0, 4> T04;
    typedef vec<T, 4>  T14;

    const int first_row = SPLIT_K ? (int)(tile * NR0) : (int)((tile * NSG + sgitg) * NR0);
    if (first_row >= args.ne01) return;

    const int n4 = args.ne00 / 4;

    device const T04 * ax4[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (uint64_t) min(first_row + row, args.ne01 - 1) * args.nb01;
        ax4[row] = (device const T04 *) (src0 + offset0);
    }

    device const T14 * y4[M_ROWS];
    FOR_UNROLL (short m = 0; m < M_ROWS; ++m) {
        y4[m] = (device const T14 *) (y + (uint64_t) m * args.ne00);
    }

    float sumf[M_ROWS][NR0];
    FOR_UNROLL (short m = 0; m < M_ROWS; ++m) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            sumf[m][row] = 0.f;
        }
    }

    const int i0 = SPLIT_K ? (sgitg * N_SIMDWIDTH + tiisg) : tiisg;
    const int istep = SPLIT_K ? (NSG * N_SIMDWIDTH) : N_SIMDWIDTH;

    for (int i = i0; i < n4; i += istep) {
        float4 yl[M_ROWS];
        FOR_UNROLL (short m = 0; m < M_ROWS; ++m) {
            yl[m] = float4(y4[m][i]);
        }
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const float4 wv = float4(ax4[row][i]);
            FOR_UNROLL (short m = 0; m < M_ROWS; ++m) {
                sumf[m][row] += dot(wv, yl[m]);
            }
        }
    }

    if (SPLIT_K) {
        threadgroup float * sh = (threadgroup float *) shmem;
        FOR_UNROLL (short m = 0; m < M_ROWS; ++m) {
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                const float s = simd_sum(sumf[m][row]);
                if (tiisg == 0) sh[(m * NR0 + row) * NSG + sgitg] = s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0) {
            const short idx = tiisg;
            if (idx < M_ROWS * NR0) {
                const short m = idx / NR0;
                const short row = idx % NR0;
                if (first_row + row < args.ne01) {
                    float tot = 0.f;
                    FOR_UNROLL (short sg = 0; sg < NSG; ++sg) tot += sh[idx * NSG + sg];
                    dst[(uint64_t) m * args.ne01 + first_row + row] = tot;
                }
            }
        }
    } else {
        FOR_UNROLL (short m = 0; m < M_ROWS; ++m) {
            device float * drow = dst + (uint64_t) m * args.ne01;
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                const float tot = simd_sum(sumf[m][row]);
                if (tiisg == 0 && first_row + row < args.ne01) {
                    drow[first_row + row] = tot;
                }
            }
        }
    }
}

//@@ mv_q8_0
// Q8_0 mat-vec / few-row mat-mat (M_ROWS = 1..4) with vectorized packed_char4 loads.
// SPLIT_K=false: zero-barrier PerSg (4 lanes/block -> 8 blocks = 256 weights/iter, 100% active for k >= 256).
// SPLIT_K=true: NSG simdgroups split K with 1-barrier reduction (high occupancy for small N, large K like 8192x260).
template<short NR0, short NSG, short M_ROWS, bool SPLIT_K, typename T, bool SWIGLU = false>
void mul_mv_q8_0_impl(
        mv_args args,
        device const char * src0,
        device const T * y,
        device float * dst,
        threadgroup char * shmem,
        uint tile,
        ushort tiisg,
        ushort sgitg,
        device const uint8_t * tab) {
    const int nb = args.ne00 / QK8_0;
    const int half_n = args.ne01 / 2;
    constexpr short NPAIR = NR0 / 2;
    const int first_row = SWIGLU
        ? (int)((tile * NSG + sgitg) * NPAIR)
        : (SPLIT_K ? (int)(tile * NR0) : (int)((tile * NSG + sgitg) * NR0));
    if (first_row >= (SWIGLU ? half_n : args.ne01)) return;

    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int ridx = SWIGLU
            ? (row < NPAIR ? min(first_row + row, half_n - 1) : min(first_row + (row - NPAIR) + half_n, args.ne01 - 1))
            : min(first_row + row, args.ne01 - 1);
        const uint64_t offset0 = (uint64_t) ridx * args.nb01;
        ax[row] = (device const block_q8_0 *) (src0 + offset0);
    }

    const short ix = tiisg / 4; // 0..7 (block within group of 8)
    const short il = tiisg % 4; // 0..3 (quarter-block of 8 weights = 2x char4)
    const int ib0   = SPLIT_K ? (sgitg * 8 + ix) : ix;
    const int bstep = SPLIT_K ? (NSG * 8) : 8;

    typedef vec<T, 4> T4;
    device const T4 * yb[M_ROWS];
    FOR_UNROLL (short m = 0; m < M_ROWS; ++m) {
        yb[m] = (device const T4 *) (y + (uint64_t) m * args.ne00 + ib0 * QK8_0 + il * 8);
    }

    float sumf[M_ROWS][NR0];
    FOR_UNROLL (short m = 0; m < M_ROWS; ++m) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            sumf[m][row] = 0.f;
        }
    }

    for (int ib = ib0; ib < nb; ib += bstep) {
        float4 yl0[M_ROWS];
        float4 yl1[M_ROWS];
        FOR_UNROLL (short m = 0; m < M_ROWS; ++m) {
            yl0[m] = float4(yb[m][0]);
            yl1[m] = float4(yb[m][1]);
            yb[m] += bstep * (QK8_0 / 4);
        }

        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            device const block_q8_0 & xb = ax[row][ib];
            device const packed_char4 * qs4 = (device const packed_char4 *) (xb.qs + il * 8);
            const float4 q0 = float4(qs4[0]);
            const float4 q1 = float4(qs4[1]);
            const float d = float(xb.d);
            FOR_UNROLL (short m = 0; m < M_ROWS; ++m) {
                sumf[m][row] += (dot(q0, yl0[m]) + dot(q1, yl1[m])) * d;
            }
        }
    }

    if (SPLIT_K) {
        threadgroup float * sh = (threadgroup float *) shmem;
        FOR_UNROLL (short m = 0; m < M_ROWS; ++m) {
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                const float s = simd_sum(sumf[m][row]);
                if (tiisg == 0) sh[(m * NR0 + row) * NSG + sgitg] = s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0) {
            const short idx = tiisg;
            if (idx < M_ROWS * NR0) {
                const short m = idx / NR0;
                const short row = idx % NR0;
                if (first_row + row < args.ne01) {
                    float tot = 0.f;
                    FOR_UNROLL (short sg = 0; sg < NSG; ++sg) tot += sh[idx * NSG + sg];
                    dst[(uint64_t) m * args.ne01 + first_row + row] = tot;
                }
            }
        }
    } else if constexpr (SWIGLU) {
        FOR_UNROLL (short m = 0; m < M_ROWS; ++m) {
            device float * drow = dst + (uint64_t) m * half_n;
            FOR_UNROLL (short p = 0; p < NPAIR; ++p) {
                const float g = simd_sum(sumf[m][p]);
                const float u = simd_sum(sumf[m][p + NPAIR]);
                if (tiisg == 0 && first_row + p < half_n) {
                    drow[first_row + p] = (g / (1.0f + metal::exp(-g))) * u;
                }
            }
        }
    } else {
        FOR_UNROLL (short m = 0; m < M_ROWS; ++m) {
            device float * drow = dst + (uint64_t) m * args.ne01;
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                const float tot = simd_sum(sumf[m][row]);
                if (tiisg == 0 && first_row + row < args.ne01) {
                    drow[first_row + row] = tot;
                }
            }
        }
    }
}

//@@ mv_q2_K
template<short nr0, short NSG, typename T>
void mul_mv_q2_K_impl(
        mv_args args,
        device const char * src0,
        device const T * y,
        device float * dst,
        threadgroup char * shmem,
        uint tile,
        ushort tiisg,
        ushort sgitg,
        device const uint8_t * tab) {
    const int nb = args.ne00/QK_K;

    const int first_row = (tile * NSG + sgitg) * nr0;

    const uint64_t offset0 = (uint64_t)first_row*args.nb01;

    device const block_q2_K * x = (device const block_q2_K *) (src0 + offset0);

    float yl[32];
    float sumf[nr0]={0.f};

    const short ix = tiisg/8;  // 0...3
    const short it = tiisg%8;  // 0...7
    const short iq = it/4;     // 0 or 1
    const short ir = it%4;     // 0...3
    const short is = (8*ir)/16;// 0 or 1

    device const T * y4 = y + ix * QK_K + 128 * iq + 8 * ir;

    for (int ib = ix; ib < nb; ib += 4) {
        float4 sumy = {0.f, 0.f, 0.f, 0.f};
        for (short i = 0; i < 8; ++i) {
            yl[i+ 0] = y4[i+ 0]; sumy[0] += yl[i+ 0];
            yl[i+ 8] = y4[i+32]; sumy[1] += yl[i+ 8];
            yl[i+16] = y4[i+64]; sumy[2] += yl[i+16];
            yl[i+24] = y4[i+96]; sumy[3] += yl[i+24];
        }

        device const uint8_t  * sc = (device const uint8_t  *)x[ib].scales + 8*iq + is;
        device const uint16_t * qs = (device const uint16_t *)x[ib].qs + 16 * iq + 4 * ir;
        device const half     * dh = &x[ib].d;

        for (short row = 0; row < nr0; row++) {
            float4 acc1 = {0.f, 0.f, 0.f, 0.f};
            float4 acc2 = {0.f, 0.f, 0.f, 0.f};
            for (int i = 0; i < 8; i += 2) {
                acc1[0] += yl[i+ 0] * (qs[i/2] & 0x0003);
                acc2[0] += yl[i+ 1] * (qs[i/2] & 0x0300);
                acc1[1] += yl[i+ 8] * (qs[i/2] & 0x000c);
                acc2[1] += yl[i+ 9] * (qs[i/2] & 0x0c00);
                acc1[2] += yl[i+16] * (qs[i/2] & 0x0030);
                acc2[2] += yl[i+17] * (qs[i/2] & 0x3000);
                acc1[3] += yl[i+24] * (qs[i/2] & 0x00c0);
                acc2[3] += yl[i+25] * (qs[i/2] & 0xc000);
            }
            float dall = dh[0];
            float dmin = dh[1] * 1.f/16.f;
            sumf[row] += dall * ((acc1[0] + 1.f/256.f * acc2[0]) * (sc[0] & 0xF) * 1.f/ 1.f +
                                 (acc1[1] + 1.f/256.f * acc2[1]) * (sc[2] & 0xF) * 1.f/ 4.f +
                                 (acc1[2] + 1.f/256.f * acc2[2]) * (sc[4] & 0xF) * 1.f/16.f +
                                 (acc1[3] + 1.f/256.f * acc2[3]) * (sc[6] & 0xF) * 1.f/64.f) -
                         dmin * (sumy[0] * (sc[0] & 0xF0) + sumy[1] * (sc[2] & 0xF0) + sumy[2] * (sc[4] & 0xF0) + sumy[3] * (sc[6] & 0xF0));

            qs += args.nb01/2;
            sc += args.nb01;
            dh += args.nb01/2;
        }

        y4 += 4 * QK_K;
    }

    for (int row = 0; row < nr0 && first_row + row < args.ne01; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst[first_row + row] = sum_all;
        }
    }
}

//@@ mv_q3_K
template<short nr0, short NSG, typename T>
void mul_mv_q3_K_impl(
        mv_args args,
        device const char * src0,
        device const T * yy,
        device float * dst,
        threadgroup char * shmem,
        uint tile,
        ushort tiisg,
        ushort sgitg,
        device const uint8_t * tab) {
    const int nb = args.ne00/QK_K;

    const int first_row = (tile * NSG + sgitg) * nr0;

    const uint64_t offset0 = (uint64_t)first_row*args.nb01;

    device const block_q3_K * x = (device const block_q3_K *) (src0 + offset0);

    float yl[32];

    const short tid = tiisg/4;
    const short ix  = tiisg%4;
    const short ip  = tid/4;          // 0 or 1
    const short il  = 2*((tid%4)/2);  // 0 or 2
    const short ir  = tid%2;
    const short l0  = 8*ir;

    // Possible masks for the high bit
    const ushort4 mm[4] = {{0x0001, 0x0100, 0x0002, 0x0200},  // ip = 0, il = 0
                           {0x0004, 0x0400, 0x0008, 0x0800},  // ip = 0, il = 2
                           {0x0010, 0x1000, 0x0020, 0x2000},  // ip = 1, il = 0
                           {0x0040, 0x4000, 0x0080, 0x8000}}; // ip = 1, il = 2

    // Possible masks for the low 2 bits
    const int4 qm[2] = {{0x0003, 0x0300, 0x000c, 0x0c00}, {0x0030, 0x3000, 0x00c0, 0xc000}};

    const ushort4 hm = mm[2*ip + il/2];

    const short shift = 2*il;

    const float v1 = il == 0 ? 4.f : 64.f;
    const float v2 = 4.f * v1;

    const uint16_t s_shift1 = 4*ip;
    const uint16_t s_shift2 = s_shift1 + il;

    const short q_offset = 32*ip + l0;
    const short y_offset = 128*ip + 32*il + l0;

    device const T * y1 = yy + ix*QK_K + y_offset;

    uint32_t scales32, aux32;
    thread uint16_t * scales16 = (thread uint16_t *)&scales32;
    thread const int8_t * scales = (thread const int8_t *)&scales32;

    float sumf1[nr0] = {0.f};
    float sumf2[nr0] = {0.f};

    for (int i = ix; i < nb; i += 4) {
        for (short l = 0; l < 8; ++l) {
            yl[l+ 0] = y1[l+ 0];
            yl[l+ 8] = y1[l+16];
            yl[l+16] = y1[l+32];
            yl[l+24] = y1[l+48];
        }

        device const uint16_t * q = (device const uint16_t *)(x[i].qs + q_offset);
        device const uint16_t * h = (device const uint16_t *)(x[i].hmask + l0);
        device const uint16_t * a = (device const uint16_t *)(x[i].scales);
        device const half * dh = &x[i].d;

        for (short row = 0; row < nr0; ++row) {
            const float d_all = (float)dh[0];

            scales16[0] = a[4];
            scales16[1] = a[5];
            aux32 = ((scales32 >> s_shift2) << 4) & 0x30303030;
            scales16[0] = a[il+0];
            scales16[1] = a[il+1];
            scales32 = ((scales32 >> s_shift1) & 0x0f0f0f0f) | aux32;

            float s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0;
            for (short l = 0; l < 8; l += 2) {
                const int32_t qs = q[l/2];
                s1 += yl[l+0] * (qs & qm[il/2][0]);
                s2 += yl[l+1] * (qs & qm[il/2][1]);
                s3 += ((h[l/2] & hm[0]) ? 0.f : yl[l+0]) + ((h[l/2] & hm[1]) ? 0.f : yl[l+1]);
                s4 += yl[l+16] * (qs & qm[il/2][2]);
                s5 += yl[l+17] * (qs & qm[il/2][3]);
                s6 += ((h[l/2] & hm[2]) ? 0.f : yl[l+16]) + ((h[l/2] & hm[3]) ? 0.f : yl[l+17]);
            }
            float d1 = d_all * (s1 + 1.f/256.f * s2 - s3*v1);
            float d2 = d_all * (s4 + 1.f/256.f * s5 - s6*v2);
            sumf1[row] += d1 * (scales[0] - 32);
            sumf2[row] += d2 * (scales[2] - 32);

            s1 = s2 = s3 = s4 = s5 = s6 = 0;
            for (short l = 0; l < 8; l += 2) {
                const int32_t qs = q[l/2+8];
                s1 += yl[l+8] * (qs & qm[il/2][0]);
                s2 += yl[l+9] * (qs & qm[il/2][1]);
                s3 += ((h[l/2+8] & hm[0]) ? 0.f : yl[l+8]) + ((h[l/2+8] & hm[1]) ? 0.f : yl[l+9]);
                s4 += yl[l+24] * (qs & qm[il/2][2]);
                s5 += yl[l+25] * (qs & qm[il/2][3]);
                s6 += ((h[l/2+8] & hm[2]) ? 0.f : yl[l+24]) + ((h[l/2+8] & hm[3]) ? 0.f : yl[l+25]);
            }
            d1 = d_all * (s1 + 1.f/256.f * s2 - s3*v1);
            d2 = d_all * (s4 + 1.f/256.f * s5 - s6*v2);
            sumf1[row] += d1 * (scales[1] - 32);
            sumf2[row] += d2 * (scales[3] - 32);

            q  += args.nb01/2;
            h  += args.nb01/2;
            a  += args.nb01/2;
            dh += args.nb01/2;
        }

        y1 += 4 * QK_K;
    }

    for (int row = 0; row < nr0; ++row) {
        const float sumf = (sumf1[row] + 0.25f * sumf2[row]) / (1 << shift);
        sumf1[row] = simd_sum(sumf);
    }

    if (tiisg == 0) {
        for (int row = 0; row < nr0 && first_row + row < args.ne01; ++row) {
            dst[first_row + row] = sumf1[row];
        }
    }
}

//@@ mv_q4_K
template<short nr0, short NSG, short M_ROWS, typename T>
void mul_mv_q4_K_impl(
        mv_args args,
        device const char * src0,
        device const T * y,
        device float * dst,
        threadgroup char * shmem,
        uint tile,
        ushort tiisg,
        ushort sgitg,
        device const uint8_t * tab) {
    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short ix = tiisg/8;  // 0...3
    const short it = tiisg%8;  // 0...7
    const short iq = it/4;     // 0 or 1
    const short ir = it%4;     // 0...3

    const int nb = args.ne00/QK_K;
    const int first_row = (tile * NSG + sgitg) * nr0;
    if (first_row >= args.ne01) return;

    const uint64_t offset0 = (uint64_t)first_row*args.nb01;
    device const block_q4_K * x = (device const block_q4_K *) (src0 + offset0);

    float sumf[M_ROWS][nr0];
    FOR_UNROLL (short m = 0; m < M_ROWS; ++m) {
        FOR_UNROLL (short r = 0; r < nr0; ++r) sumf[m][r] = 0.f;
    }

    device const T * y4 = y + ix * QK_K + 64 * iq + 8 * ir;

    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *)sc16;

    for (int ib = ix; ib < nb; ib += 4) {
        device const uint16_t * sc = (device const uint16_t *)x[ib].scales + iq;
        device const uint16_t * q1 = (device const uint16_t *)x[ib].qs + 16 * iq + 4 * ir;
        device const half     * dh = &x[ib].d;

        if (M_ROWS == 1) {
            float yl[16], yh[16];
            float4 sumy = {0.f, 0.f, 0.f, 0.f};
            FOR_UNROLL (short i = 0; i < 8; ++i) {
                yl[i+0] = y4[i+  0]; sumy[0] += yl[i+0];
                yl[i+8] = y4[i+ 32]; sumy[1] += yl[i+8];
                yh[i+0] = y4[i+128]; sumy[2] += yh[i+0];
                yh[i+8] = y4[i+160]; sumy[3] += yh[i+8];
            }
            for (short row = 0; row < nr0; row++) {
                sc16[0] = sc[0] & kmask1;
                sc16[1] = sc[2] & kmask1;
                sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
                sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);
                device const uint16_t * q2 = q1 + 32;
                float4 acc1 = {0.f, 0.f, 0.f, 0.f};
                float4 acc2 = {0.f, 0.f, 0.f, 0.f};
                FOR_UNROLL (short i = 0; i < 4; ++i) {
                    const uint16_t v1 = q1[i];
                    const uint16_t v2 = q2[i];
                    acc1[0] += yl[2*i + 0] * (v1 & 0x000F);
                    acc1[1] += yl[2*i + 1] * (v1 & 0x0F00);
                    acc1[2] += yl[2*i + 8] * (v1 & 0x00F0);
                    acc1[3] += yl[2*i + 9] * (v1 & 0xF000);
                    acc2[0] += yh[2*i + 0] * (v2 & 0x000F);
                    acc2[1] += yh[2*i + 1] * (v2 & 0x0F00);
                    acc2[2] += yh[2*i + 8] * (v2 & 0x00F0);
                    acc2[3] += yh[2*i + 9] * (v2 & 0xF000);
                }
                sumf[0][row] += dh[0] * ((acc1[0] + 1.f/256.f * acc1[1]) * sc8[0] +
                                         (acc1[2] + 1.f/256.f * acc1[3]) * sc8[1] * 1.f/16.f +
                                         (acc2[0] + 1.f/256.f * acc2[1]) * sc8[4] +
                                         (acc2[2] + 1.f/256.f * acc2[3]) * sc8[5] * 1.f/16.f) -
                                dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);
                q1 += args.nb01/2;
                sc += args.nb01/2;
                dh += args.nb01/2;
            }
        } else {
            for (short row = 0; row < nr0; row++) {
                sc16[0] = sc[0] & kmask1;
                sc16[1] = sc[2] & kmask1;
                sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
                sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);
                device const uint16_t * q2 = q1 + 32;
                uint16_t v1[4], v2[4];
                FOR_UNROLL (short i = 0; i < 4; ++i) { v1[i] = q1[i]; v2[i] = q2[i]; }
                const float d0 = float(dh[0]);
                const float d1 = float(dh[1]);
                const float s0 = d0 * sc8[0], s1 = d0 * sc8[1] * (1.f/16.f);
                const float s4 = d0 * sc8[4], s5 = d0 * sc8[5] * (1.f/16.f);
                const float m2 = d1 * sc8[2], m3 = d1 * sc8[3], m6 = d1 * sc8[6], m7 = d1 * sc8[7];
                FOR_UNROLL (short m = 0; m < M_ROWS; ++m) {
                    device const T * ym = y4 + (uint64_t) m * args.ne00;
                    float4 acc1 = {0.f, 0.f, 0.f, 0.f};
                    float4 acc2 = {0.f, 0.f, 0.f, 0.f};
                    float4 sumy = {0.f, 0.f, 0.f, 0.f};
                    FOR_UNROLL (short i = 0; i < 4; ++i) {
                        const float y0 = ym[2*i+0],   y1 = ym[2*i+1];
                        const float y2 = ym[2*i+32],  y3 = ym[2*i+33];
                        const float y4v = ym[2*i+128], y5 = ym[2*i+129];
                        const float y6 = ym[2*i+160], y7 = ym[2*i+161];
                        sumy[0] += y0 + y1; sumy[1] += y2 + y3;
                        sumy[2] += y4v + y5; sumy[3] += y6 + y7;
                        acc1[0] += y0 * (v1[i] & 0x000F);
                        acc1[1] += y1 * (v1[i] & 0x0F00);
                        acc1[2] += y2 * (v1[i] & 0x00F0);
                        acc1[3] += y3 * (v1[i] & 0xF000);
                        acc2[0] += y4v * (v2[i] & 0x000F);
                        acc2[1] += y5  * (v2[i] & 0x0F00);
                        acc2[2] += y6  * (v2[i] & 0x00F0);
                        acc2[3] += y7  * (v2[i] & 0xF000);
                    }
                    sumf[m][row] += ((acc1[0] + 1.f/256.f * acc1[1]) * s0 +
                                     (acc1[2] + 1.f/256.f * acc1[3]) * s1 +
                                     (acc2[0] + 1.f/256.f * acc2[1]) * s4 +
                                     (acc2[2] + 1.f/256.f * acc2[3]) * s5) -
                                    (sumy[0] * m2 + sumy[1] * m3 + sumy[2] * m6 + sumy[3] * m7);
                }
                q1 += args.nb01/2;
                sc += args.nb01/2;
                dh += args.nb01/2;
            }
        }

        y4 += 4 * QK_K;
    }

    FOR_UNROLL (short m = 0; m < M_ROWS; ++m) {
        device float * drow = dst + (uint64_t) m * args.ne01;
        for (int row = 0; row < nr0 && first_row + row < args.ne01; ++row) {
            float sum_all = simd_sum(sumf[m][row]);
            if (tiisg == 0) {
                drow[first_row + row] = sum_all;
            }
        }
    }
}

//@@ mv_q5_K
template<short nr0, short NSG, short M_ROWS, typename T>
void mul_mv_q5_K_impl(
        mv_args args,
        device const char * src0,
        device const T * yy,
        device float * dst,
        threadgroup char * shmem,
        uint tile,
        ushort tiisg,
        ushort sgitg,
        device const uint8_t * tab) {
    const int nb = args.ne00/QK_K;
    const int first_row = (tile * NSG + sgitg) * nr0;
    if (first_row >= args.ne01) return;

    const uint64_t offset0 = (uint64_t)first_row*args.nb01;
    device const block_q5_K * x = (device const block_q5_K *) (src0 + offset0);

    float sumf[M_ROWS][nr0];
    FOR_UNROLL (short m = 0; m < M_ROWS; ++m) {
        FOR_UNROLL (short r = 0; r < nr0; ++r) sumf[m][r] = 0.f;
    }

    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short tid = tiisg/4;
    const short ix  = tiisg%4;
    const short iq  = tid/4;
    const short ir  = tid%4;

    const short l0 = 8*ir;
    const short q_offset = 32*iq + l0;
    const short y_offset = 64*iq + l0;

    const uint8_t hm1 = 1u << (2*iq);
    const uint8_t hm2 = hm1 << 1;
    const uint8_t hm3 = hm1 << 4;
    const uint8_t hm4 = hm2 << 4;

    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *)sc16;

    device const T * y1 = yy + ix*QK_K + y_offset;

    for (int i = ix; i < nb; i += 4) {
        device const uint8_t * q1 = x[i].qs + q_offset;
        device const uint8_t * qh = x[i].qh + l0;
        device const half * dh = &x[i].d;
        device const uint16_t * a = (device const uint16_t *)x[i].scales + iq;

        if (M_ROWS == 1) {
            float yl[16], yh[16];
            device const T * y2 = y1 + 128;
            float4 sumy = {0.f, 0.f, 0.f, 0.f};
            for (short l = 0; l < 8; ++l) {
                yl[l+0] = y1[l+ 0]; sumy[0] += yl[l+0];
                yl[l+8] = y1[l+32]; sumy[1] += yl[l+8];
                yh[l+0] = y2[l+ 0]; sumy[2] += yh[l+0];
                yh[l+8] = y2[l+32]; sumy[3] += yh[l+8];
            }
            for (short row = 0; row < nr0; ++row) {
                device const uint8_t * q2 = q1 + 64;
                sc16[0] = a[0] & kmask1;
                sc16[1] = a[2] & kmask1;
                sc16[2] = ((a[4] >> 0) & kmask2) | ((a[0] & kmask3) >> 2);
                sc16[3] = ((a[4] >> 4) & kmask2) | ((a[2] & kmask3) >> 2);
                float4 acc1 = {0.f};
                float4 acc2 = {0.f};
                FOR_UNROLL (short l = 0; l < 8; ++l) {
                    uint8_t h = qh[l];
                    acc1[0] += yl[l+0] * (q1[l] & 0x0F);
                    acc1[1] += yl[l+8] * (q1[l] & 0xF0);
                    acc1[2] += yh[l+0] * (q2[l] & 0x0F);
                    acc1[3] += yh[l+8] * (q2[l] & 0xF0);
                    acc2[0] += h & hm1 ? yl[l+0] : 0.f;
                    acc2[1] += h & hm2 ? yl[l+8] : 0.f;
                    acc2[2] += h & hm3 ? yh[l+0] : 0.f;
                    acc2[3] += h & hm4 ? yh[l+8] : 0.f;
                }
                sumf[0][row] += dh[0] * (sc8[0] * (acc1[0]      + 16.f*acc2[0]) +
                                         sc8[1] * (acc1[1]/16.f + 16.f*acc2[1]) +
                                         sc8[4] * (acc1[2]      + 16.f*acc2[2]) +
                                         sc8[5] * (acc1[3]/16.f + 16.f*acc2[3])) -
                                dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);
                q1 += args.nb01;
                qh += args.nb01;
                dh += args.nb01/2;
                a  += args.nb01/2;
            }
        } else {
            for (short row = 0; row < nr0; ++row) {
                device const uint8_t * q2 = q1 + 64;
                sc16[0] = a[0] & kmask1;
                sc16[1] = a[2] & kmask1;
                sc16[2] = ((a[4] >> 0) & kmask2) | ((a[0] & kmask3) >> 2);
                sc16[3] = ((a[4] >> 4) & kmask2) | ((a[2] & kmask3) >> 2);
                const float d0 = float(dh[0]);
                const float d1 = float(dh[1]);
                uint8_t bq1[8], bq2[8], bqh[8];
                FOR_UNROLL (short l = 0; l < 8; ++l) {
                    bq1[l] = q1[l];
                    bq2[l] = q2[l];
                    bqh[l] = qh[l];
                }
                FOR_UNROLL (short m = 0; m < M_ROWS; ++m) {
                    device const T * ym1 = y1 + (uint64_t) m * args.ne00;
                    device const T * ym2 = ym1 + 128;
                    float4 sumy = {0.f, 0.f, 0.f, 0.f};
                    float4 acc1 = {0.f, 0.f, 0.f, 0.f};
                    float4 acc2 = {0.f, 0.f, 0.f, 0.f};
                    FOR_UNROLL (short l = 0; l < 8; ++l) {
                        const float yl0 = ym1[l+ 0]; sumy[0] += yl0;
                        const float yl8 = ym1[l+32]; sumy[1] += yl8;
                        const float yh0 = ym2[l+ 0]; sumy[2] += yh0;
                        const float yh8 = ym2[l+32]; sumy[3] += yh8;
                        const uint8_t h = bqh[l];
                        acc1[0] += yl0 * (bq1[l] & 0x0F);
                        acc1[1] += yl8 * (bq1[l] & 0xF0);
                        acc1[2] += yh0 * (bq2[l] & 0x0F);
                        acc1[3] += yh8 * (bq2[l] & 0xF0);
                        acc2[0] += h & hm1 ? yl0 : 0.f;
                        acc2[1] += h & hm2 ? yl8 : 0.f;
                        acc2[2] += h & hm3 ? yh0 : 0.f;
                        acc2[3] += h & hm4 ? yh8 : 0.f;
                    }
                    sumf[m][row] += d0 * (sc8[0] * (acc1[0]      + 16.f*acc2[0]) +
                                          sc8[1] * (acc1[1]/16.f + 16.f*acc2[1]) +
                                          sc8[4] * (acc1[2]      + 16.f*acc2[2]) +
                                          sc8[5] * (acc1[3]/16.f + 16.f*acc2[3])) -
                                    d1 * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);
                }
                q1 += args.nb01;
                qh += args.nb01;
                dh += args.nb01/2;
                a  += args.nb01/2;
            }
        }

        y1 += 4 * QK_K;
    }

    FOR_UNROLL (short m = 0; m < M_ROWS; ++m) {
        device float * drow = dst + (uint64_t) m * args.ne01;
        for (int row = 0; row < nr0 && first_row + row < args.ne01; ++row) {
            const float tot = simd_sum(sumf[m][row]);
            if (tiisg == 0) {
                drow[first_row + row] = tot;
            }
        }
    }
}

//@@ mv_q6_K
template<short nr0, short NSG, short M_ROWS, typename T>
void mul_mv_q6_K_impl(
        mv_args args,
        device const char * src0,
        device const T * yy,
        device float * dst,
        threadgroup char * shmem,
        uint tile,
        ushort tiisg,
        ushort sgitg,
        device const uint8_t * tab) {
    constexpr uint8_t kmask1 = 0x03;
    constexpr uint8_t kmask2 = 0x0C;
    constexpr uint8_t kmask3 = 0x30;
    constexpr uint8_t kmask4 = 0xC0;

    const int nb = args.ne00/QK_K;
    const int first_row = (tile * NSG + sgitg) * nr0;
    if (first_row >= args.ne01) return;

    const uint64_t offset0 = (uint64_t)first_row*args.nb01;
    device const block_q6_K * x = (device const block_q6_K *) (src0 + offset0);

    float sumf[M_ROWS][nr0];
    FOR_UNROLL (short m = 0; m < M_ROWS; ++m) {
        FOR_UNROLL (short r = 0; r < nr0; ++r) sumf[m][r] = 0.f;
    }

    const short tid = tiisg/2;
    const short ix  = tiisg%2;
    const short ip  = tid/8;         // 0 or 1
    const short il  = tid%8;
    const short l0  = 4*il;
    const short is  = 8*ip + l0/16;

    const short y_offset   = 128*ip + l0;
    const short q_offset_l =  64*ip + l0;
    const short q_offset_h =  32*ip + l0;

    typedef vec<T, 4> T4;

    for (int i = ix; i < nb; i += 2) {
        device const uint8_t * q1 = x[i].ql + q_offset_l;
        device const uint8_t * q2 = q1 + 32;
        device const uint8_t * qh = x[i].qh + q_offset_h;
        device const int8_t  * sc = x[i].scales + is;
        device const half    * dh = &x[i].d;

        if constexpr (M_ROWS == 1) {
            device const T * y = yy + i * QK_K + y_offset;
            const float4 yl0 = float4(*(device const T4 *)(y +  0));
            const float4 yl1 = float4(*(device const T4 *)(y + 32));
            const float4 yl2 = float4(*(device const T4 *)(y + 64));
            const float4 yl3 = float4(*(device const T4 *)(y + 96));

            for (short row = 0; row < nr0; ++row) {
                const uchar4 bq1 = uchar4(*(device const packed_uchar4 *)q1);
                const uchar4 bq2 = uchar4(*(device const packed_uchar4 *)q2);
                const uchar4 bqh = uchar4(*(device const packed_uchar4 *)qh);
                const float4 w0 = float4(int4((bq1 & 0xF) | ((bqh & kmask1) << 4)) - 32);
                const float4 w1 = float4(int4((bq2 & 0xF) | ((bqh & kmask2) << 2)) - 32);
                const float4 w2 = float4(int4((bq1 >>  4) | ((bqh & kmask3) << 0)) - 32);
                const float4 w3 = float4(int4((bq2 >>  4) | ((bqh & kmask4) >> 2)) - 32);
                const float d = float(dh[0]);
                const float s0 = d * float(sc[0]);
                const float s1 = d * float(sc[2]);
                const float s2 = d * float(sc[4]);
                const float s3 = d * float(sc[6]);

                sumf[0][row] += dot(yl0, w0) * s0 + dot(yl1, w1) * s1 + dot(yl2, w2) * s2 + dot(yl3, w3) * s3;

                q1 += args.nb01;
                q2 += args.nb01;
                qh += args.nb01;
                sc += args.nb01;
                dh += args.nb01/2;
            }
        } else {
            // For M_ROWS > 1, read y from L1 cache inside the m loop to avoid spilling 16*M_ROWS regs.
            for (short row = 0; row < nr0; ++row) {
                const uchar4 bq1 = uchar4(*(device const packed_uchar4 *)q1);
                const uchar4 bq2 = uchar4(*(device const packed_uchar4 *)q2);
                const uchar4 bqh = uchar4(*(device const packed_uchar4 *)qh);
                const float4 w0 = float4(int4((bq1 & 0xF) | ((bqh & kmask1) << 4)) - 32);
                const float4 w1 = float4(int4((bq2 & 0xF) | ((bqh & kmask2) << 2)) - 32);
                const float4 w2 = float4(int4((bq1 >>  4) | ((bqh & kmask3) << 0)) - 32);
                const float4 w3 = float4(int4((bq2 >>  4) | ((bqh & kmask4) >> 2)) - 32);
                const float d = float(dh[0]);
                const float s0 = d * float(sc[0]);
                const float s1 = d * float(sc[2]);
                const float s2 = d * float(sc[4]);
                const float s3 = d * float(sc[6]);

                FOR_UNROLL (short m = 0; m < M_ROWS; ++m) {
                    device const T * y = yy + (uint64_t) m * args.ne00 + i * QK_K + y_offset;
                    const float4 yl0 = float4(*(device const T4 *)(y +  0));
                    const float4 yl1 = float4(*(device const T4 *)(y + 32));
                    const float4 yl2 = float4(*(device const T4 *)(y + 64));
                    const float4 yl3 = float4(*(device const T4 *)(y + 96));
                    sumf[m][row] += dot(yl0, w0) * s0 + dot(yl1, w1) * s1 + dot(yl2, w2) * s2 + dot(yl3, w3) * s3;
                }

                q1 += args.nb01;
                q2 += args.nb01;
                qh += args.nb01;
                sc += args.nb01;
                dh += args.nb01/2;
            }
        }
    }

    FOR_UNROLL (short m = 0; m < M_ROWS; ++m) {
        device float * drow = dst + (uint64_t) m * args.ne01;
        for (int row = 0; row < nr0 && first_row + row < args.ne01; ++row) {
            float sum_all = simd_sum(sumf[m][row]);
            if (tiisg == 0) {
                drow[first_row + row] = sum_all;
            }
        }
    }
}

//@@ mv_iq2_xxs
template<short nr0, short NSG, bool SPLIT, typename T, bool SWIGLU = false>
void mul_mv_iq2_xxs_impl(
        mv_args args,
        device const char * src0,
        device const T * y,
        device float * dst,
        threadgroup char * shmem,
        uint tile,
        ushort tiisg,
        ushort sgitg,
        device const uint8_t * tab) {
    const int nb = args.ne00/QK_K;
    const int half_n = args.ne01 / 2;
    constexpr short NPAIR = nr0 / 2;
    const int first_row = SWIGLU ? (tile * NSG + sgitg) * NPAIR : (tile * NSG + sgitg) * nr0;
    if (first_row >= (SWIGLU ? half_n : args.ne01)) return;

    const int nb32 = nb * (QK_K / 32);
    const short ntx  = SPLIT ? nb32 : 32;
    const short nrep = 32 / ntx;
    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;
    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;
    const short rcnt = row1 - row0;

    const uint64_t offset0 = (uint64_t)(first_row + row0)*args.nb01;
    device const block_iq2_xxs * x = (device const block_iq2_xxs *) (src0 + offset0);

    float4 yl4[8];
    float sumf[SPLIT ? 4 : nr0];
    FOR_UNROLL (short r = 0; r < (SPLIT ? 4 : nr0); ++r) sumf[r] = 0.f;

    typedef vec<T, 4> T4;
    device const T4 * y4 = (device const T4 *)(y + 32 * ix);

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        FOR_UNROLL (short i = 0; i < 8; ++i) {
            yl4[i] = float4(y4[i]);
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq2_xxs * xr = x + ibl;
        device const uint16_t * q2 = xr->qs + 4 * ib;
        device const half * dh = &xr->d;

        for (short r = 0; r < rcnt; ++r) {
            const float db = float(dh[0]);
            const uint32_t aux32_g = q2[0] | ((uint32_t)q2[1] << 16);
            const uint32_t aux32   = q2[2] | ((uint32_t)q2[3] << 16);
            const float d = db * (0.5f + (aux32 >> 28));

            float sum = 0.f;
            FOR_UNROLL (short l = 0; l < 4; ++l) {
                const uint32_t gidx = (aux32_g >> (8 * l)) & 0xFF;
                const uint2 g32 = as_type<uint2>(IQ2XXS_GRID[gidx]);
                const uint8_t signs = ksigns_iq2xs_c[(aux32 >> (7 * l)) & 127];
                const float4 y_a = select(yl4[2*l+0], -yl4[2*l+0], bool4(signs & 1, signs & 2, signs & 4, signs & 8));
                const float4 y_b = select(yl4[2*l+1], -yl4[2*l+1], bool4(signs & 16, signs & 32, signs & 64, signs & 128));
                sum += dot(y_a, float4(as_type<uchar4>(g32.x))) + dot(y_b, float4(as_type<uchar4>(g32.y)));
            }
            sumf[r] += d * sum;

            const uint64_t rstep = (SWIGLU && r == NPAIR - 1) ? (uint64_t)(half_n - NPAIR + 1) * args.nb01 : args.nb01;
            dh += rstep/2;
            q2 += rstep/2;
        }

        y4 += 8 * ntx;
    }

    if constexpr (SWIGLU && !SPLIT) {
        for (short p = 0; p < NPAIR; ++p) {
            const float g = simd_sum(sumf[p]) * 0.25f;
            const float u = simd_sum(sumf[p + NPAIR]) * 0.25f;
            if (tiisg == 0 && first_row + p < half_n) dst[first_row + p] = (g / (1.0f + metal::exp(-g))) * u;
        }
    } else {
        for (short r = 0; r < rcnt; ++r) {
            float s = sumf[r];
            if (SPLIT) {
                for (short off = ntx >> 1; off > 0; off >>= 1) s += simd_shuffle_xor(s, off);
                if (ix == 0 && first_row + row0 + r < args.ne01) dst[first_row + row0 + r] = s * 0.25f;
            } else {
                s = simd_sum(s);
                if (tiisg == 0 && first_row + r < args.ne01) dst[first_row + r] = s * 0.25f;
            }
        }
    }
}

//@@ mv_iq2_xs
template<short nr0, short NSG, bool SPLIT, typename T, bool SWIGLU = false>
void mul_mv_iq2_xs_impl(
        mv_args args,
        device const char * src0,
        device const T * y,
        device float * dst,
        threadgroup char * shmem,
        uint tile,
        ushort tiisg,
        ushort sgitg,
        device const uint8_t * tab) {
    const int nb = args.ne00/QK_K;
    const int half_n = args.ne01 / 2;
    constexpr short NPAIR = nr0 / 2;
    const int first_row = SWIGLU ? (tile * NSG + sgitg) * NPAIR : (tile * NSG + sgitg) * nr0;
    if (first_row >= (SWIGLU ? half_n : args.ne01)) return;

    const int nb32 = nb * (QK_K / 32);
    const short ntx  = SPLIT ? nb32 : 32;
    const short nrep = 32 / ntx;
    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;
    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;
    const short rcnt = row1 - row0;

    const uint64_t offset0 = (uint64_t)(first_row + row0)*args.nb01;
    device const block_iq2_xs * x = (device const block_iq2_xs *) (src0 + offset0);

    float4 yl4[8];
    float sumf[SPLIT ? 4 : nr0];
    FOR_UNROLL (short r = 0; r < (SPLIT ? 4 : nr0); ++r) sumf[r] = 0.f;

    typedef vec<T, 4> T4;
    device const T4 * y4 = (device const T4 *)(y + 32 * ix);

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        FOR_UNROLL (short i = 0; i < 8; ++i) {
            yl4[i] = float4(y4[i]);
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq2_xs * xr = x + ibl;
        device const uint16_t * q2 = xr->qs + 4 * ib;
        device const uint8_t  * sc = xr->scales + ib;
        device const half * dh = &xr->d;

        for (short r = 0; r < rcnt; ++r) {
            const float db = float(dh[0]);
            const uint8_t scv = sc[0];
            const float d1 = db * (0.5f + (scv & 0xf));
            const float d2 = db * (0.5f + (scv >>  4));

            float sum1 = 0.f, sum2 = 0.f;
            FOR_UNROLL (short l = 0; l < 2; ++l) {
                const uint16_t qv = q2[l];
                const uint2 g32 = as_type<uint2>(IQ2XS_GRID[qv & 511]);
                const uint8_t signs = ksigns_iq2xs_c[qv >> 9];
                const float4 y_a = select(yl4[2*l+0], -yl4[2*l+0], bool4(signs & 1, signs & 2, signs & 4, signs & 8));
                const float4 y_b = select(yl4[2*l+1], -yl4[2*l+1], bool4(signs & 16, signs & 32, signs & 64, signs & 128));
                sum1 += dot(y_a, float4(as_type<uchar4>(g32.x))) + dot(y_b, float4(as_type<uchar4>(g32.y)));
            }
            FOR_UNROLL (short l = 2; l < 4; ++l) {
                const uint16_t qv = q2[l];
                const uint2 g32 = as_type<uint2>(IQ2XS_GRID[qv & 511]);
                const uint8_t signs = ksigns_iq2xs_c[qv >> 9];
                const float4 y_a = select(yl4[2*l+0], -yl4[2*l+0], bool4(signs & 1, signs & 2, signs & 4, signs & 8));
                const float4 y_b = select(yl4[2*l+1], -yl4[2*l+1], bool4(signs & 16, signs & 32, signs & 64, signs & 128));
                sum2 += dot(y_a, float4(as_type<uchar4>(g32.x))) + dot(y_b, float4(as_type<uchar4>(g32.y)));
            }
            sumf[r] += d1 * sum1 + d2 * sum2;

            const uint64_t rstep = (SWIGLU && r == NPAIR - 1) ? (uint64_t)(half_n - NPAIR + 1) * args.nb01 : args.nb01;
            dh += rstep/2;
            q2 += rstep/2;
            sc += rstep;
        }

        y4 += 8 * ntx;
    }

    if constexpr (SWIGLU && !SPLIT) {
        for (short p = 0; p < NPAIR; ++p) {
            const float g = simd_sum(sumf[p]) * 0.25f;
            const float u = simd_sum(sumf[p + NPAIR]) * 0.25f;
            if (tiisg == 0 && first_row + p < half_n) dst[first_row + p] = (g / (1.0f + metal::exp(-g))) * u;
        }
    } else {
        for (short r = 0; r < rcnt; ++r) {
            float s = sumf[r];
            if (SPLIT) {
                for (short off = ntx >> 1; off > 0; off >>= 1) s += simd_shuffle_xor(s, off);
                if (ix == 0 && first_row + row0 + r < args.ne01) dst[first_row + row0 + r] = s * 0.25f;
            } else {
                s = simd_sum(s);
                if (tiisg == 0 && first_row + r < args.ne01) dst[first_row + r] = s * 0.25f;
            }
        }
    }
}

//@@ mv_iq3_xxs
template<short nr0, short NSG, bool SPLIT, typename T, bool SWIGLU = false>
void mul_mv_iq3_xxs_impl(
        mv_args args,
        device const char * src0,
        device const T * y,
        device float * dst,
        threadgroup char * shmem,
        uint tile,
        ushort tiisg,
        ushort sgitg,
        device const uint8_t * tab) {
    const int nb = args.ne00/QK_K;
    const int half_n = args.ne01 / 2;
    constexpr short NPAIR = nr0 / 2;
    const int first_row = SWIGLU ? (tile * NSG + sgitg) * NPAIR : (tile * NSG + sgitg) * nr0;
    if (first_row >= (SWIGLU ? half_n : args.ne01)) return;

    const int nb32 = nb * (QK_K / 32);
    const short ntx  = SPLIT ? nb32 : 32;
    const short nrep = 32 / ntx;
    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;
    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;
    const short rcnt = row1 - row0;

    const uint64_t offset0 = (uint64_t)(first_row + row0)*args.nb01;
    device const block_iq3_xxs * x = (device const block_iq3_xxs *) (src0 + offset0);

    float4 yl4[8];
    float sumf[SPLIT ? 4 : nr0];
    FOR_UNROLL (short r = 0; r < (SPLIT ? 4 : nr0); ++r) sumf[r] = 0.f;

    typedef vec<T, 4> T4;
    device const T4 * y4 = (device const T4 *)(y + 32 * ix);

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        FOR_UNROLL (short i = 0; i < 8; ++i) {
            yl4[i] = float4(y4[i]);
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq3_xxs * xr = x + ibl;
        device const uint8_t  * q3 = xr->qs + 8 * ib;
        device const uint16_t * gas = (device const uint16_t *)(xr->qs + QK_K/4) + 2 * ib;
        device const half * dh = &xr->d;

        for (short r = 0; r < rcnt; ++r) {
            const float db = float(dh[0]);
            const uint32_t aux32 = gas[0] | ((uint32_t)gas[1] << 16);
            const float d = db * (0.5f + (aux32 >> 28));
            const uchar4 q3a = uchar4(*(device const packed_uchar4 *)(q3));
            const uchar4 q3b = uchar4(*(device const packed_uchar4 *)(q3 + 4));

            float sum = 0.f;
            {
                const uint8_t s0 = ksigns_iq2xs_c[(aux32 >>  0) & 127];
                const uchar4 g0 = as_type<uchar4>(IQ3XXS_GRID[q3a[0]]);
                const uchar4 g1 = as_type<uchar4>(IQ3XXS_GRID[q3a[1]]);
                sum += dot(select(yl4[0], -yl4[0], bool4(s0 & 1, s0 & 2, s0 & 4, s0 & 8)), float4(g0))
                     + dot(select(yl4[1], -yl4[1], bool4(s0 & 16, s0 & 32, s0 & 64, s0 & 128)), float4(g1));
                const uint8_t s1 = ksigns_iq2xs_c[(aux32 >>  7) & 127];
                const uchar4 g2 = as_type<uchar4>(IQ3XXS_GRID[q3a[2]]);
                const uchar4 g3 = as_type<uchar4>(IQ3XXS_GRID[q3a[3]]);
                sum += dot(select(yl4[2], -yl4[2], bool4(s1 & 1, s1 & 2, s1 & 4, s1 & 8)), float4(g2))
                     + dot(select(yl4[3], -yl4[3], bool4(s1 & 16, s1 & 32, s1 & 64, s1 & 128)), float4(g3));
                const uint8_t s2 = ksigns_iq2xs_c[(aux32 >> 14) & 127];
                const uchar4 g4 = as_type<uchar4>(IQ3XXS_GRID[q3b[0]]);
                const uchar4 g5 = as_type<uchar4>(IQ3XXS_GRID[q3b[1]]);
                sum += dot(select(yl4[4], -yl4[4], bool4(s2 & 1, s2 & 2, s2 & 4, s2 & 8)), float4(g4))
                     + dot(select(yl4[5], -yl4[5], bool4(s2 & 16, s2 & 32, s2 & 64, s2 & 128)), float4(g5));
                const uint8_t s3 = ksigns_iq2xs_c[(aux32 >> 21) & 127];
                const uchar4 g6 = as_type<uchar4>(IQ3XXS_GRID[q3b[2]]);
                const uchar4 g7 = as_type<uchar4>(IQ3XXS_GRID[q3b[3]]);
                sum += dot(select(yl4[6], -yl4[6], bool4(s3 & 1, s3 & 2, s3 & 4, s3 & 8)), float4(g6))
                     + dot(select(yl4[7], -yl4[7], bool4(s3 & 16, s3 & 32, s3 & 64, s3 & 128)), float4(g7));
            }
            sumf[r] += d * sum;

            const uint64_t rstep = (SWIGLU && r == NPAIR - 1) ? (uint64_t)(half_n - NPAIR + 1) * args.nb01 : args.nb01;
            dh  += rstep/2;
            q3  += rstep;
            gas += rstep/2;
        }

        y4 += 8 * ntx;
    }

    if constexpr (SWIGLU && !SPLIT) {
        for (short p = 0; p < NPAIR; ++p) {
            const float g = simd_sum(sumf[p]) * 0.5f;
            const float u = simd_sum(sumf[p + NPAIR]) * 0.5f;
            if (tiisg == 0 && first_row + p < half_n) dst[first_row + p] = (g / (1.0f + metal::exp(-g))) * u;
        }
    } else {
        for (short r = 0; r < rcnt; ++r) {
            float s = sumf[r];
            if (SPLIT) {
                for (short off = ntx >> 1; off > 0; off >>= 1) s += simd_shuffle_xor(s, off);
                if (ix == 0 && first_row + row0 + r < args.ne01) dst[first_row + row0 + r] = s * 0.5f;
            } else {
                s = simd_sum(s);
                if (tiisg == 0 && first_row + r < args.ne01) dst[first_row + r] = s * 0.5f;
            }
        }
    }
}

//@@ mv_iq3_s
template<short nr0, short NSG, bool SPLIT, typename T, bool SWIGLU = false>
void mul_mv_iq3_s_impl(
        mv_args args,
        device const char * src0,
        device const T * y,
        device float * dst,
        threadgroup char * shmem,
        uint tile,
        ushort tiisg,
        ushort sgitg,
        device const uint8_t * tab) {
    const int nb = args.ne00/QK_K;
    const int half_n = args.ne01 / 2;
    constexpr short NPAIR = nr0 / 2;
    const int first_row = SWIGLU ? (tile * NSG + sgitg) * NPAIR : (tile * NSG + sgitg) * nr0;
    if (first_row >= (SWIGLU ? half_n : args.ne01)) return;

    const int nb32 = nb * (QK_K / 32);
    const short ntx  = SPLIT ? nb32 : 32;
    const short nrep = 32 / ntx;
    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;
    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;
    const short rcnt = row1 - row0;

    const uint64_t offset0 = (uint64_t)(first_row + row0)*args.nb01;
    device const block_iq3_s * x = (device const block_iq3_s *) (src0 + offset0);

    float4 yl4[8];
    float sumf[SPLIT ? 4 : nr0];
    FOR_UNROLL (short r = 0; r < (SPLIT ? 4 : nr0); ++r) sumf[r] = 0.f;

    threadgroup uint32_t * svalues = (threadgroup uint32_t *) shmem;
    {
        int nval = 8;
        int pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) svalues[pos + i] = IQ3S_GRID[pos + i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    typedef vec<T, 4> T4;
    device const T4 * y4 = (device const T4 *)(y + 32 * ix);

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        FOR_UNROLL (short i = 0; i < 8; ++i) {
            yl4[i] = float4(y4[i]);
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq3_s * xr = x + ibl;
        device const uint8_t * qs = xr->qs + 8 * ib;
        device const uint8_t * qh = xr->qh + ib;
        device const uint8_t * sc = xr->scales + (ib/2);
        device const uint8_t * signs = xr->signs + 4 * ib;
        device const half * dh = &xr->d;

        for (short r = 0; r < rcnt; ++r) {
            const float db = float(dh[0]);
            const float d = db * (1 + 2*((sc[0] >> 4*(ib%2)) & 0xf));
            const uint32_t qh0 = qh[0];
            const uchar4 qsa = uchar4(*(device const packed_uchar4 *)(qs));
            const uchar4 qsb = uchar4(*(device const packed_uchar4 *)(qs + 4));
            const uchar4 sg4 = uchar4(*(device const packed_uchar4 *)(signs));

            float sum = 0.f;
            {
                const uchar4 g0 = as_type<uchar4>(svalues[qsa[0] | ((qh0 << 8) & 256)]);
                const uchar4 g1 = as_type<uchar4>(svalues[qsa[1] | ((qh0 << 7) & 256)]);
                const uint8_t s0 = sg4[0];
                sum += dot(select(yl4[0], -yl4[0], bool4(s0 & 1, s0 & 2, s0 & 4, s0 & 8)), float4(g0))
                     + dot(select(yl4[1], -yl4[1], bool4(s0 & 16, s0 & 32, s0 & 64, s0 & 128)), float4(g1));

                const uchar4 g2 = as_type<uchar4>(svalues[qsa[2] | ((qh0 << 6) & 256)]);
                const uchar4 g3 = as_type<uchar4>(svalues[qsa[3] | ((qh0 << 5) & 256)]);
                const uint8_t s1 = sg4[1];
                sum += dot(select(yl4[2], -yl4[2], bool4(s1 & 1, s1 & 2, s1 & 4, s1 & 8)), float4(g2))
                     + dot(select(yl4[3], -yl4[3], bool4(s1 & 16, s1 & 32, s1 & 64, s1 & 128)), float4(g3));

                const uchar4 g4 = as_type<uchar4>(svalues[qsb[0] | ((qh0 << 4) & 256)]);
                const uchar4 g5 = as_type<uchar4>(svalues[qsb[1] | ((qh0 << 3) & 256)]);
                const uint8_t s2 = sg4[2];
                sum += dot(select(yl4[4], -yl4[4], bool4(s2 & 1, s2 & 2, s2 & 4, s2 & 8)), float4(g4))
                     + dot(select(yl4[5], -yl4[5], bool4(s2 & 16, s2 & 32, s2 & 64, s2 & 128)), float4(g5));

                const uchar4 g6 = as_type<uchar4>(svalues[qsb[2] | ((qh0 << 2) & 256)]);
                const uchar4 g7 = as_type<uchar4>(svalues[qsb[3] | ((qh0 << 1) & 256)]);
                const uint8_t s3 = sg4[3];
                sum += dot(select(yl4[6], -yl4[6], bool4(s3 & 1, s3 & 2, s3 & 4, s3 & 8)), float4(g6))
                     + dot(select(yl4[7], -yl4[7], bool4(s3 & 16, s3 & 32, s3 & 64, s3 & 128)), float4(g7));
            }
            sumf[r] += d * sum;

            const uint64_t rstep = (SWIGLU && r == NPAIR - 1) ? (uint64_t)(half_n - NPAIR + 1) * args.nb01 : args.nb01;
            dh    += rstep/2;
            qs    += rstep;
            qh    += rstep;
            sc    += rstep;
            signs += rstep;
        }

        y4 += 8 * ntx;
    }

    if constexpr (SWIGLU && !SPLIT) {
        for (short p = 0; p < NPAIR; ++p) {
            const float g = simd_sum(sumf[p]);
            const float u = simd_sum(sumf[p + NPAIR]);
            if (tiisg == 0 && first_row + p < half_n) dst[first_row + p] = (g / (1.0f + metal::exp(-g))) * u;
        }
    } else {
        for (short r = 0; r < rcnt; ++r) {
            float s = sumf[r];
            if (SPLIT) {
                for (short off = ntx >> 1; off > 0; off >>= 1) s += simd_shuffle_xor(s, off);
                if (ix == 0 && first_row + row0 + r < args.ne01) dst[first_row + row0 + r] = s;
            } else {
                s = simd_sum(s);
                if (tiisg == 0 && first_row + r < args.ne01) dst[first_row + r] = s;
            }
        }
    }
}

//@@ mv_iq2_s
template<short nr0, short NSG, bool SPLIT, typename T, bool SWIGLU = false>
void mul_mv_iq2_s_impl(
        mv_args args,
        device const char * src0,
        device const T * y,
        device float * dst,
        threadgroup char * shmem,
        uint tile,
        ushort tiisg,
        ushort sgitg,
        device const uint8_t * tab) {
    const int nb = args.ne00/QK_K;
    const int half_n = args.ne01 / 2;
    constexpr short NPAIR = nr0 / 2;
    const int first_row = SWIGLU ? (tile * NSG + sgitg) * NPAIR : (tile * NSG + sgitg) * nr0;
    if (first_row >= (SWIGLU ? half_n : args.ne01)) return;

    const int nb32 = nb * (QK_K / 32);
    const short ntx  = SPLIT ? nb32 : 32;
    const short nrep = 32 / ntx;
    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;
    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;
    const short rcnt = row1 - row0;

    const uint64_t offset0 = (uint64_t)(first_row + row0)*args.nb01;
    device const block_iq2_s * x = (device const block_iq2_s *) (src0 + offset0);

    float4 yl4[8];
    float sumf[SPLIT ? 4 : nr0];
    FOR_UNROLL (short r = 0; r < (SPLIT ? 4 : nr0); ++r) sumf[r] = 0.f;

    typedef vec<T, 4> T4;
    device const T4 * y4 = (device const T4 *)(y + 32 * ix);

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        FOR_UNROLL (short i = 0; i < 8; ++i) {
            yl4[i] = float4(y4[i]);
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq2_s * xr = x + ibl;
        device const uint8_t * qs = xr->qs + 4 * ib;
        device const uint8_t * qh = xr->qh + ib;
        device const uint8_t * sc = xr->scales + ib;
        device const uint8_t * signs = qs + QK_K/8;
        device const half * dh = &xr->d;

        for (short r = 0; r < rcnt; ++r) {
            const float db = float(dh[0]);
            const uint8_t scv = sc[0];
            const float d1 = db * (0.5f + (scv & 0xf));
            const float d2 = db * (0.5f + (scv >>  4));
            const uint32_t qh0 = qh[0];
            const uchar4 qs4 = uchar4(*(device const packed_uchar4 *)qs);
            const uchar4 sg4 = uchar4(*(device const packed_uchar4 *)signs);

            float sum0 = 0.f, sum1 = 0.f;
            FOR_UNROLL (short l = 0; l < 2; ++l) {
                const uint2 g1 = as_type<uint2>(IQ2S_GRID[qs4[l+0] | ((qh0 << (8-2*l)) & 0x300)]);
                const uint2 g2 = as_type<uint2>(IQ2S_GRID[qs4[l+2] | ((qh0 << (4-2*l)) & 0x300)]);
                const uint8_t s1 = sg4[l+0];
                const uint8_t s2 = sg4[l+2];
                sum0 += dot(select(yl4[2*l+0], -yl4[2*l+0], bool4(s1 & 1, s1 & 2, s1 & 4, s1 & 8)), float4(as_type<uchar4>(g1.x)))
                      + dot(select(yl4[2*l+1], -yl4[2*l+1], bool4(s1 & 16, s1 & 32, s1 & 64, s1 & 128)), float4(as_type<uchar4>(g1.y)));
                sum1 += dot(select(yl4[2*l+4], -yl4[2*l+4], bool4(s2 & 1, s2 & 2, s2 & 4, s2 & 8)), float4(as_type<uchar4>(g2.x)))
                      + dot(select(yl4[2*l+5], -yl4[2*l+5], bool4(s2 & 16, s2 & 32, s2 & 64, s2 & 128)), float4(as_type<uchar4>(g2.y)));
            }
            sumf[r] += d1 * sum0 + d2 * sum1;

            const uint64_t rstep = (SWIGLU && r == NPAIR - 1) ? (uint64_t)(half_n - NPAIR + 1) * args.nb01 : args.nb01;
            dh    += rstep/2;
            qs    += rstep;
            qh    += rstep;
            sc    += rstep;
            signs += rstep;
        }

        y4 += 8 * ntx;
    }

    if constexpr (SWIGLU && !SPLIT) {
        for (short p = 0; p < NPAIR; ++p) {
            const float g = simd_sum(sumf[p]) * 0.25f;
            const float u = simd_sum(sumf[p + NPAIR]) * 0.25f;
            if (tiisg == 0 && first_row + p < half_n) dst[first_row + p] = (g / (1.0f + metal::exp(-g))) * u;
        }
    } else {
        for (short r = 0; r < rcnt; ++r) {
            float s = sumf[r];
            if (SPLIT) {
                for (short off = ntx >> 1; off > 0; off >>= 1) s += simd_shuffle_xor(s, off);
                if (ix == 0 && first_row + row0 + r < args.ne01) dst[first_row + row0 + r] = s * 0.25f;
            } else {
                s = simd_sum(s);
                if (tiisg == 0 && first_row + r < args.ne01) dst[first_row + r] = s * 0.25f;
            }
        }
    }
}

//@@ mv_iq1_s
template<short nr0, short NSG, bool SPLIT, typename T>
void mul_mv_iq1_s_impl(
        mv_args args,
        device const char * src0,
        device const T * y,
        device float * dst,
        threadgroup char * shmem,
        uint tile,
        ushort tiisg,
        ushort sgitg,
        device const uint8_t * tab) {
    const int nb = args.ne00/QK_K;

    const int first_row = (tile * NSG + sgitg) * nr0;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = SPLIT ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (uint64_t)(first_row + row0)*args.nb01;

    device const block_iq1_s * x = (device const block_iq1_s *) (src0 + offset0);

    float yl[32];
    float sumf[nr0]={0.f};

    device const T * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        float sumy = 0;
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
            sumy += yl[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq1_s * xr = x + ibl;
        device const uint8_t  * qs = xr->qs + 4 * ib;
        device const uint16_t * qh = xr->qh + ib;
        device const half     * dh = &xr->d;

        for (short row = row0; row < row1; row++) {
            device const uint8_t * grid1 = (device const uint8_t *)(IQ1S_GRID_GPU + (qs[0] | ((qh[0] << 8) & 0x700)));
            device const uint8_t * grid2 = (device const uint8_t *)(IQ1S_GRID_GPU + (qs[1] | ((qh[0] << 5) & 0x700)));
            device const uint8_t * grid3 = (device const uint8_t *)(IQ1S_GRID_GPU + (qs[2] | ((qh[0] << 2) & 0x700)));
            device const uint8_t * grid4 = (device const uint8_t *)(IQ1S_GRID_GPU + (qs[3] | ((qh[0] >> 1) & 0x700)));

            float sum = 0;
            for (short j = 0; j < 4; ++j) {
                sum += yl[j+ 0] * (grid1[j] & 0xf) + yl[j+ 4] * (grid1[j] >> 4)
                     + yl[j+ 8] * (grid2[j] & 0xf) + yl[j+12] * (grid2[j] >> 4)
                     + yl[j+16] * (grid3[j] & 0xf) + yl[j+20] * (grid3[j] >> 4)
                     + yl[j+24] * (grid4[j] & 0xf) + yl[j+28] * (grid4[j] >> 4);
            }
            sumf[row] += (float)dh[0] * (sum + sumy * (qh[0] & 0x8000 ? -1 - IQ1S_DELTA : -1 + IQ1S_DELTA)) * (2*((qh[0] >> 12) & 7) + 1);

            dh += args.nb01/2;
            qs += args.nb01;
            qh += args.nb01/2;
        }

        y4 += 32 * ntx;
    }

    for (int row = 0; row < nr0 && first_row + row < args.ne01; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst[first_row + row] = sum_all;
        }
    }
}

//@@ mv_iq1_m
template<short nr0, short NSG, bool SPLIT, typename T>
void mul_mv_iq1_m_impl(
        mv_args args,
        device const char * src0,
        device const T * y,
        device float * dst,
        threadgroup char * shmem,
        uint tile,
        ushort tiisg,
        ushort sgitg,
        device const uint8_t * tab) {
    const int nb = args.ne00/QK_K;
    const int first_row = (tile * NSG + sgitg) * nr0;
    if (first_row >= args.ne01) return;

    const int nb32 = nb * (QK_K / 32);
    const short ntx  = SPLIT ? nb32 : 32;
    const short nrep = 32 / ntx;
    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;
    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;
    const short rcnt = row1 - row0;

    const uint64_t offset0 = (uint64_t)(first_row + row0)*args.nb01;
    device const block_iq1_m * x = (device const block_iq1_m *) (src0 + offset0);

    float4 yl4[8];
    float sumf[SPLIT ? 4 : nr0];
    FOR_UNROLL (short r = 0; r < (SPLIT ? 4 : nr0); ++r) sumf[r] = 0.f;

    typedef vec<T, 4> T4;
    device const T4 * y4 = (device const T4 *)(y + 32 * ix);

    iq1m_scale_t scale;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        float4 sumy;
        FOR_UNROLL (short i = 0; i < 8; ++i) {
            yl4[i] = float4(y4[i]);
        }
        const float4 ones = float4(1.f);
        sumy[0] = dot(yl4[0] + yl4[1], ones);
        sumy[1] = dot(yl4[2] + yl4[3], ones);
        sumy[2] = dot(yl4[4] + yl4[5], ones);
        sumy[3] = dot(yl4[6] + yl4[7], ones);

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq1_m * xr = x + ibl;
        device const uint8_t  * qs = xr->qs + 4 * ib;
        device const uint8_t  * qh = xr->qh + 2 * ib;
        device const uint16_t * sc = (device const uint16_t *)xr->scales;

        for (short r = 0; r < rcnt; ++r) {
            scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
            const uchar4 qs4 = uchar4(*(device const packed_uchar4 *)qs);
            const uint32_t qh0 = qh[0], qh1 = qh[1];

            const uchar4 g1 = as_type<uchar4>(IQ1S_GRID_GPU[qs4[0] | ((qh0 << 8) & 0x700)]);
            const uchar4 g2 = as_type<uchar4>(IQ1S_GRID_GPU[qs4[1] | ((qh0 << 4) & 0x700)]);
            const uchar4 g3 = as_type<uchar4>(IQ1S_GRID_GPU[qs4[2] | ((qh1 << 8) & 0x700)]);
            const uchar4 g4 = as_type<uchar4>(IQ1S_GRID_GPU[qs4[3] | ((qh1 << 4) & 0x700)]);

            const float sum0 = dot(yl4[0], float4(g1 & 0xf)) + dot(yl4[1], float4(g1 >> 4))
                             + dot(yl4[2], float4(g2 & 0xf)) + dot(yl4[3], float4(g2 >> 4));
            const float sum1 = dot(yl4[4], float4(g3 & 0xf)) + dot(yl4[5], float4(g3 >> 4))
                             + dot(yl4[6], float4(g4 & 0xf)) + dot(yl4[7], float4(g4 >> 4));
            const float delta1 = sumy[0] * (qh0 & 0x08 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA)
                               + sumy[1] * (qh0 & 0x80 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA);
            const float delta2 = sumy[2] * (qh1 & 0x08 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA)
                               + sumy[3] * (qh1 & 0x80 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA);

            sumf[r] += (float)scale.f16 * ((sum0 + delta1) * (2*((sc[ib/2] >> (6*(ib%2)+0)) & 7) + 1) +
                                           (sum1 + delta2) * (2*((sc[ib/2] >> (6*(ib%2)+3)) & 7) + 1));

            sc += args.nb01/2;
            qs += args.nb01;
            qh += args.nb01;
        }

        y4 += 8 * ntx;
    }

    for (short r = 0; r < rcnt; ++r) {
        float s = sumf[r];
        if (SPLIT) {
            for (short off = ntx >> 1; off > 0; off >>= 1) s += simd_shuffle_xor(s, off);
            if (ix == 0 && first_row + row0 + r < args.ne01) dst[first_row + row0 + r] = s;
        } else {
            s = simd_sum(s);
            if (tiisg == 0 && first_row + r < args.ne01) dst[first_row + r] = s;
        }
    }
}

//@@ mv_iq4_nl
template<short NR0, short NSG, typename T>
void mul_mv_iq4_nl_impl(
        mv_args args,
        device const char * src0,
        device const T * y,
        device float * dst,
        threadgroup char * shmem,
        uint tile,
        ushort tiisg,
        ushort sgitg,
        device const uint8_t * tab) {
    threadgroup float * shmem_f32 = (threadgroup float *) shmem;

    const int first_row = (tile * NSG + sgitg) * NR0;

    const uint64_t offset0 = (uint64_t)first_row*args.nb01;

    device const block_iq4_nl * x = (device const block_iq4_nl *) (src0 + offset0);

    const int nb   = args.ne00/QK4_NL;
    const int ns01 = nb;

    const short ix = tiisg/2;  // 0...15
    const short it = tiisg%2;  // 0 or 1

    shmem_f32[tiisg] = kvalues_iq4nl_f[tiisg%16];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 yl[4];
    float sumf[NR0]={0.f};

    device const T * yb = y + ix*QK4_NL + it*8;

    uint32_t aux32[2];
    thread const uint8_t * q8 = (thread const uint8_t *)aux32;

    float4 qf1, qf2;

    for (int ib = ix; ib < nb; ib += 16) {
        device const vec<T, 4> * y4 = (device const vec<T, 4> *)yb;
        yl[0] = float4(y4[0]);
        yl[1] = float4(y4[4]);
        yl[2] = float4(y4[1]);
        yl[3] = float4(y4[5]);

        for (short row = 0; row < NR0; row++) {
            device const block_iq4_nl & xb = x[row*ns01 + ib];
            device const uint16_t * q4 = (device const uint16_t *)(xb.qs + 8*it);

            float4 acc1 = {0.f}, acc2 = {0.f};

            aux32[0] = q4[0] | (q4[1] << 16);
            aux32[1] = (aux32[0] >> 4) & 0x0f0f0f0f;
            aux32[0] &= 0x0f0f0f0f;
            qf1 = {shmem_f32[q8[0]], shmem_f32[q8[1]], shmem_f32[q8[2]], shmem_f32[q8[3]]};
            qf2 = {shmem_f32[q8[4]], shmem_f32[q8[5]], shmem_f32[q8[6]], shmem_f32[q8[7]]};
            acc1 += yl[0] * qf1;
            acc2 += yl[1] * qf2;

            aux32[0] = q4[2] | (q4[3] << 16);
            aux32[1] = (aux32[0] >> 4) & 0x0f0f0f0f;
            aux32[0] &= 0x0f0f0f0f;
            qf1 = {shmem_f32[q8[0]], shmem_f32[q8[1]], shmem_f32[q8[2]], shmem_f32[q8[3]]};
            qf2 = {shmem_f32[q8[4]], shmem_f32[q8[5]], shmem_f32[q8[6]], shmem_f32[q8[7]]};
            acc1 += yl[2] * qf1;
            acc2 += yl[3] * qf2;

            acc1 += acc2;

            sumf[row] += (float)xb.d * (acc1[0] + acc1[1] + acc1[2] + acc1[3]);
        }

        yb += 16 * QK4_NL;
    }

    for (int row = 0; row < NR0 && first_row + row < args.ne01; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst[first_row + row] = sum_all;
        }
    }
}

//@@ mv_iq4_xs
template<short NR0, short NSG, short M_ROWS, typename T>
void mul_mv_iq4_xs_impl(
        mv_args args,
        device const char * src0,
        device const T * y,
        device float * dst,
        threadgroup char * shmem,
        uint tile,
        ushort tiisg,
        ushort sgitg,
        device const uint8_t * tab) {
    const int first_row = (tile * NSG + sgitg) * NR0;
    if (first_row >= args.ne01) return;

    const uint64_t offset0 = (uint64_t)first_row*args.nb01;
    device const block_iq4_xs * x = (device const block_iq4_xs *) (src0 + offset0);

    const int nb   = args.ne00/QK_K;
    const int ns01 = nb;

    const short ix = tiisg/16;  // 0 or 1
    const short it = tiisg%16;  // 0...15
    const short ib = it/2;
    const short il = it%2;

    float sumf[M_ROWS][NR0];
    FOR_UNROLL (short m = 0; m < M_ROWS; ++m) {
        FOR_UNROLL (short r = 0; r < NR0; ++r) sumf[m][r] = 0.f;
    }

    typedef vec<T, 4> T4;
    device const T * yb = y + ix * QK_K + ib * 32 + il * 8;

    for (int ibl = ix; ibl < nb; ibl += 2) {
        if constexpr (M_ROWS == 1) {
            device const T4 * y4 = (device const T4 *) yb;
            const float4 y0 = float4(y4[0]);
            const float4 y1 = float4(y4[4]);
            const float4 y2 = float4(y4[1]);
            const float4 y3 = float4(y4[5]);
            for (short row = 0; row < NR0; ++row) {
                device const block_iq4_xs & xb = x[row*ns01 + ibl];
                device const uint32_t * q4 = (device const uint32_t *)(xb.qs + 16*ib + 8*il);
                const uint32_t q4_0 = q4[0];
                const uint32_t q4_1 = q4[1];
                const uchar4 a0 = as_type<uchar4>(q4_0 & 0x0f0f0f0f);
                const uchar4 a1 = as_type<uchar4>((q4_0 >> 4) & 0x0f0f0f0f);
                const uchar4 b0 = as_type<uchar4>(q4_1 & 0x0f0f0f0f);
                const uchar4 b1 = as_type<uchar4>((q4_1 >> 4) & 0x0f0f0f0f);
                const float4 qf0 = {kvalues_iq4nl_f[a0[0]], kvalues_iq4nl_f[a0[1]], kvalues_iq4nl_f[a0[2]], kvalues_iq4nl_f[a0[3]]};
                const float4 qf1 = {kvalues_iq4nl_f[a1[0]], kvalues_iq4nl_f[a1[1]], kvalues_iq4nl_f[a1[2]], kvalues_iq4nl_f[a1[3]]};
                const float4 qf2 = {kvalues_iq4nl_f[b0[0]], kvalues_iq4nl_f[b0[1]], kvalues_iq4nl_f[b0[2]], kvalues_iq4nl_f[b0[3]]};
                const float4 qf3 = {kvalues_iq4nl_f[b1[0]], kvalues_iq4nl_f[b1[1]], kvalues_iq4nl_f[b1[2]], kvalues_iq4nl_f[b1[3]]};
                const int ls = (((xb.scales_l[ib/2] >> 4*(ib%2)) & 0xf) | (((xb.scales_h >> 2*ib) & 3) << 4)) - 32;
                const float d = (float)xb.d * ls;
                sumf[0][row] += d * (dot(y0, qf0) + dot(y1, qf1) + dot(y2, qf2) + dot(y3, qf3));
            }
        } else {
            for (short row = 0; row < NR0; ++row) {
                device const block_iq4_xs & xb = x[row*ns01 + ibl];
                device const uint32_t * q4 = (device const uint32_t *)(xb.qs + 16*ib + 8*il);
                const uint32_t q4_0 = q4[0];
                const uint32_t q4_1 = q4[1];
                const uchar4 a0 = as_type<uchar4>(q4_0 & 0x0f0f0f0f);
                const uchar4 a1 = as_type<uchar4>((q4_0 >> 4) & 0x0f0f0f0f);
                const uchar4 b0 = as_type<uchar4>(q4_1 & 0x0f0f0f0f);
                const uchar4 b1 = as_type<uchar4>((q4_1 >> 4) & 0x0f0f0f0f);
                const float4 qf0 = {kvalues_iq4nl_f[a0[0]], kvalues_iq4nl_f[a0[1]], kvalues_iq4nl_f[a0[2]], kvalues_iq4nl_f[a0[3]]};
                const float4 qf1 = {kvalues_iq4nl_f[a1[0]], kvalues_iq4nl_f[a1[1]], kvalues_iq4nl_f[a1[2]], kvalues_iq4nl_f[a1[3]]};
                const float4 qf2 = {kvalues_iq4nl_f[b0[0]], kvalues_iq4nl_f[b0[1]], kvalues_iq4nl_f[b0[2]], kvalues_iq4nl_f[b0[3]]};
                const float4 qf3 = {kvalues_iq4nl_f[b1[0]], kvalues_iq4nl_f[b1[1]], kvalues_iq4nl_f[b1[2]], kvalues_iq4nl_f[b1[3]]};
                const int ls = (((xb.scales_l[ib/2] >> 4*(ib%2)) & 0xf) | (((xb.scales_h >> 2*ib) & 3) << 4)) - 32;
                const float d = (float)xb.d * ls;
                FOR_UNROLL (short m = 0; m < M_ROWS; ++m) {
                    device const T4 * y4 = (device const T4 *)(yb + (uint64_t) m * args.ne00);
                    sumf[m][row] += d * (dot(float4(y4[0]), qf0) + dot(float4(y4[4]), qf1) + dot(float4(y4[1]), qf2) + dot(float4(y4[5]), qf3));
                }
            }
        }

        yb += 2 * QK_K;
    }

    FOR_UNROLL (short m = 0; m < M_ROWS; ++m) {
        device float * drow = dst + (uint64_t) m * args.ne01;
        for (int row = 0; row < NR0 && first_row + row < args.ne01; ++row) {
            float sum_all = simd_sum(sumf[m][row]);
            if (tiisg == 0) {
                drow[first_row + row] = sum_all;
            }
        }
    }
}

//@@ mma_gen
// few-row mat-mat (2..16 activation rows) on 8x8 simdgroup matrices for any type with a 16-weight
// dequantizer (ggml kernel_mul_mv_mma_gen): a lane dequantizes 16 consecutive weights of a
// 64-weight chunk once for all activation rows; the NSG simdgroups of a threadgroup split K.

// the A fragment row and the first B fragment column that lane l holds in an 8x8 simdgroup matrix
inline short mul_mv_mma_lane_fm(ushort l) { return ((l/4) & 4) + ((l/2) % 4); }
inline short mul_mv_mma_lane_fn(ushort l) { return ((l/4) & 2)*2 + (l % 2)*2; }

struct mma_args {
    int32_t  ne00; // k
    int32_t  ne01; // n (weight rows)
    int32_t  ne11; // m (activation rows)
    uint64_t nb01; // weight row bytes
};

template<short NT, short RT, short NSG, typename block_q, short nl,
         void (*dequantize_func)(device const block_q *, short, thread float4x4 &, device const uint8_t *), typename T>
void mul_mv_mma_gen_impl(
        mma_args args,
        device const char * src0,
        device const T * src1,
        device float * dst,
        threadgroup char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg,
        device const uint8_t * tab) {
    typedef vec<T, 4> T4;

    const short fm  = mul_mv_mma_lane_fm(tiisg);
    const short fn  = mul_mv_mma_lane_fn(tiisg);
    const int   i01 = tgpig.x*(8*NT);
    const int   i11 = tgpig.y*(8*RT);

    device const block_q * x[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        const int r = min(i01 + 8*t + fm, args.ne01 - 1);
        x[t] = (device const block_q *) (src0 + (uint64_t) r*args.nb01);
    }

    // B lane j = fm reads chunk values 16*(fm/2) + 8*(fm%2) .. +7
    device const T4 * y[RT][2];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            const int r = min(i11 + 8*rt + fn + e, args.ne11 - 1);
            y[rt][e] = (device const T4 *) (src1 + (uint64_t) r*args.ne00) + 4*(fm/2) + 2*(fm%2);
        }
    }

    simdgroup_float8x8 mc[RT][NT];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            mc[rt][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
    }

    const int nch = args.ne00/64;

    for (int g = sgitg; g < nch; g += NSG) {
        simdgroup_float8x8 mb[RT][8];
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            const float4 a0 = float4(y[rt][0][16*g + 0]);
            const float4 a1 = float4(y[rt][0][16*g + 1]);
            const float4 b0 = float4(y[rt][1][16*g + 0]);
            const float4 b1 = float4(y[rt][1][16*g + 1]);
            FOR_UNROLL (short s = 0; s < 4; ++s) {
                mb[rt][s    ].thread_elements()[0] = a0[s];
                mb[rt][s    ].thread_elements()[1] = b0[s];
                mb[rt][s + 4].thread_elements()[0] = a1[s];
                mb[rt][s + 4].thread_elements()[1] = b1[s];
            }
        }

        const int ci = 4*g + fn/2;

        FOR_UNROLL (short t = 0; t < NT; ++t) {
            float4x4 w;
            dequantize_func(x[t] + ci/nl, ci%nl, w, tab);

            FOR_UNROLL (short s = 0; s < 8; ++s) {
                simdgroup_float8x8 ma;
                ma.thread_elements()[0] = w[s/4    ][s%4];
                ma.thread_elements()[1] = w[s/4 + 2][s%4];

                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    simdgroup_multiply_accumulate(mc[rt][t], ma, mb[rt][s], mc[rt][t]);
                }
            }
        }
    }

    // add up the K slices of the NSG simdgroups and write the 8*NT x 8*RT output tile
    threadgroup float * red = (threadgroup float *) shmem;

    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            red[((sgitg*RT + rt)*NT + t)*64 + 2*tiisg + 0] = mc[rt][t].thread_elements()[0];
            red[((sgitg*RT + rt)*NT + t)*64 + 2*tiisg + 1] = mc[rt][t].thread_elements()[1];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short idx = sgitg*32 + tiisg; idx < RT*NT*64; idx += NSG*32) {
        float sum = 0.0f;
        for (short sg = 0; sg < NSG; ++sg) {
            sum += red[sg*(RT*NT*64) + idx];
        }

        const short rt = idx/(NT*64);
        const short t  = (idx/64) % NT;
        const short l  = (idx % 64)/2;
        const short e  = idx % 2;

        const int r0 = i01 + 8*t  + mul_mv_mma_lane_fm(l);
        const int r1 = i11 + 8*rt + mul_mv_mma_lane_fn(l) + e;

        if (r0 < args.ne01 && r1 < args.ne11) {
            dst[(uint64_t) r1*args.ne01 + r0] = sum;
        }
    }
}

//@@ mma_id
// expert-grouped few-row kernel: like mul_mv_mma_gen_impl, but the 8*RT activation rows of a
// threadgroup are the entries of one tile of the mul_mm_id_map0 grouping (all of one expert), so each
// active expert matrix is read once per tile instead of once per (token, slot).
struct mma_id_args {
    int32_t  ne00; // k
    int32_t  ne01; // n (rows per expert)
    int32_t  ne20; // experts per token
    int32_t  ne11; // activation rows per token: 1 (broadcast) or ne20
    uint64_t nb01; // weight row bytes
    uint64_t nb02; // expert matrix bytes
};

template<short NT, short RT, short NSG, typename block_q, short nl,
         void (*dequantize_func)(device const block_q *, short, thread float4x4 &, device const uint8_t *), typename T>
void mul_mv_mma_id_impl(
        mma_id_args args,
        device const char * src0,
        device const T * src1,
        device const uint32_t * tpe_u32,
        device const int32_t * ids_i32,
        device float * dst,
        threadgroup char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg,
        device const uint8_t * tab) {
    typedef vec<T, 4> T4;

    const int tile = tgpig.x;
    if (tile >= (int) tpe_u32[0]) {
        return;
    }

    const int im  = tpe_u32[1 + 3*tile];
    const int idb = tpe_u32[1 + 3*tile + 1];
    const int cnt = tpe_u32[1 + 3*tile + 2];

    const short fm  = mul_mv_mma_lane_fm(tiisg);
    const short fn  = mul_mv_mma_lane_fn(tiisg);
    const int   i01 = tgpig.y*(8*NT);

    device const char * base = src0 + (uint64_t) im*args.nb02;

    device const block_q * x[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        const int r = min(i01 + 8*t + fm, args.ne01 - 1);
        x[t] = (device const block_q *) (base + (uint64_t) r*args.nb01);
    }

    device const T4 * y[RT][2];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            const int j  = min(8*rt + fn + e, cnt - 1);
            const int id = ids_i32[idb + j];
            const int xr = (id / args.ne20)*args.ne11 + (id % args.ne20) % args.ne11;
            y[rt][e] = (device const T4 *) (src1 + (uint64_t) xr*args.ne00) + 4*(fm/2) + 2*(fm%2);
        }
    }

    simdgroup_float8x8 mc[RT][NT];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            mc[rt][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
    }

    const int nch = args.ne00/64;

    for (int g = sgitg; g < nch; g += NSG) {
        simdgroup_float8x8 mb[RT][8];
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            const float4 a0 = float4(y[rt][0][16*g + 0]);
            const float4 a1 = float4(y[rt][0][16*g + 1]);
            const float4 b0 = float4(y[rt][1][16*g + 0]);
            const float4 b1 = float4(y[rt][1][16*g + 1]);
            FOR_UNROLL (short s = 0; s < 4; ++s) {
                mb[rt][s    ].thread_elements()[0] = a0[s];
                mb[rt][s    ].thread_elements()[1] = b0[s];
                mb[rt][s + 4].thread_elements()[0] = a1[s];
                mb[rt][s + 4].thread_elements()[1] = b1[s];
            }
        }

        const int ci = 4*g + fn/2;

        FOR_UNROLL (short t = 0; t < NT; ++t) {
            float4x4 w;
            dequantize_func(x[t] + ci/nl, ci%nl, w, tab);

            FOR_UNROLL (short s = 0; s < 8; ++s) {
                simdgroup_float8x8 ma;
                ma.thread_elements()[0] = w[s/4    ][s%4];
                ma.thread_elements()[1] = w[s/4 + 2][s%4];

                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    simdgroup_multiply_accumulate(mc[rt][t], ma, mb[rt][s], mc[rt][t]);
                }
            }
        }
    }

    threadgroup float * red = (threadgroup float *) shmem;

    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            red[((sgitg*RT + rt)*NT + t)*64 + 2*tiisg + 0] = mc[rt][t].thread_elements()[0];
            red[((sgitg*RT + rt)*NT + t)*64 + 2*tiisg + 1] = mc[rt][t].thread_elements()[1];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short idx = sgitg*32 + tiisg; idx < RT*NT*64; idx += NSG*32) {
        const short rt = idx/(NT*64);
        const short t  = (idx/64) % NT;
        const short l  = (idx % 64)/2;
        const short e  = idx % 2;

        const int r0 = i01 + 8*t  + mul_mv_mma_lane_fm(l);
        const int j  = 8*rt + mul_mv_mma_lane_fn(l) + e;

        if (r0 < args.ne01 && j < cnt) {
            float sum = 0.0f;
            for (short sg = 0; sg < NSG; ++sg) {
                sum += red[sg*(RT*NT*64) + idx];
            }
            dst[(uint64_t) ids_i32[idb + j]*args.ne01 + r0] = sum;
        }
    }
}

//@@ mm
// tiled mat-mat (ggml kernel_mul_mm / kernel_mul_mm_id): each threadgroup (4 simdgroups) computes a
// 64 (weight rows) x 32 (activation rows) tile; weights are dequantized into threadgroup memory as S0,
// activations converted to S1, products accumulate in f32 8x8 simdgroup matrices.

struct mm_args {
    int32_t  ne00; // k
    int32_t  ne0;  // n (weight rows = output row length)
    int32_t  ne1;  // m (activation rows)
    uint64_t nb01; // weight row bytes
};

template<typename S0, typename S1, typename block_q, short nl,
         void (*dequantize_func)(device const block_q *, short, thread typename value_type_4x4<S0>::type &, device const uint8_t *),
         typename T1, bool BC_OUT>
void mul_mm_impl(
        mm_args args,
        device const char * src0,
        device const T1 * src1,
        device float * dst,
        threadgroup char * shmem,
        uint3  tgpig,
        ushort tiitg,
        ushort sgitg,
        device const uint8_t * tab) {
    typedef typename value_type_4x4<S0>::type S0_4x4;
    typedef simdgroup_matrix<S0, 8, 8> S0_8x8;
    typedef simdgroup_matrix<S1, 8, 8> S1_8x8;

    constexpr int NR0 = 64;
    constexpr int NR1 = 32;

    constexpr int NK  = 32;
    constexpr int NL0 = NK/16;
    constexpr int NL1 = NK/8;

    threadgroup S0 * sa = (threadgroup S0 *)(shmem);
    threadgroup S1 * sb = (threadgroup S1 *)(shmem + NR0*NK*sizeof(S0));

    const int r0 = tgpig.y*NR0;
    const int r1 = tgpig.x*NR1;

    // if this block is of 64x32 shape or smaller
    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;
    const short nr1 = (args.ne1 - r1 < NR1) ? (args.ne1 - r1) : NR1;

    // a thread shouldn't load data outside of the matrix
    const short lr0 = ((short)tiitg/NL0) < nr0 ? ((short)tiitg/NL0) : nr0 - 1; // 0 .. 63
    const short lr1 = ((short)tiitg/NL1) < nr1 ? ((short)tiitg/NL1) : nr1 - 1; // 0 .. 31

    const short il0 = (tiitg % NL0);

    short il = il0;

    const short offset1 = il0/nl;

    device const block_q * x = (device const block_q *)(src0 + args.nb01*(r0 + lr0)) + offset1;

    const short iy = 8*(tiitg % NL1);

    device const T1 * y = src1 + (uint64_t)(r1 + lr1)*args.ne00 + iy;

    S0_8x8 ma[4];
    S1_8x8 mb[2];

    simdgroup_float8x8 mc[8];

    for (short i = 0; i < 8; i++){
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {
        // load data and store to threadgroup memory
        {
            S0_4x4 temp_a;
            dequantize_func(x, il, temp_a, tab);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            FOR_UNROLL (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;

                const short ib = 8*sx + sy;

                *(sa + 64*ib + 8*ly + lx) = temp_a[i/4][i%4];
            }
        }

        {
            const short sx = (tiitg%NL1);
            const short sy = (tiitg/NL1)/8;

            const short ly = (tiitg/NL1)%8;

            const short ib = 4*sx + sy;

            const float4 v0 = float4(*((device const vec<T1, 4> *) y + 0));
            const float4 v1 = float4(*((device const vec<T1, 4> *) y + 1));

            *((threadgroup vec<S1, 4> *)(sb + 64*ib + 8*ly) + 0) = vec<S1, 4>(v0);
            *((threadgroup vec<S1, 4> *)(sb + 64*ib + 8*ly) + 1) = vec<S1, 4>(v1);
        }

        il = (il + 2 < nl) ? il + 2 : il % 2;
        x  = (il < 2) ? x + (2 + nl - 1)/nl : x;

        y += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // load matrices from threadgroup memory and conduct outer products
        threadgroup const S0 * lsma = (sa + 4*64*(sgitg%2));
        threadgroup const S1 * lsmb = (sb + 2*64*(sgitg/2));

        FOR_UNROLL (short ik = 0; ik < NK/8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 4; i++) {
                simdgroup_load(ma[i], lsma + 64*i, 8, 0, false);
            }

            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 2; i++) {
                simdgroup_load(mb[i], lsmb + 64*i, 8, 0, false);
            }

            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 8; i++){
                simdgroup_multiply_accumulate(mc[i], mb[i/4], ma[i%4], mc[i]);
            }

            lsma += 8*64;
            lsmb += 4*64;
        }
    }

    if (!BC_OUT || (r0 + NR0 <= args.ne0 && r1 + NR1 <= args.ne1)) {
        // if no bounds checks on the output are needed, we can directly write to device memory
        device float * C = dst +
            (r0 + 32*(sgitg &  1)) + \
            (uint64_t) (r1 + 16*(sgitg >> 1))*args.ne0;

        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], C + 8*(i%4) + (uint64_t) 8*args.ne0*(i/4), args.ne0, 0, false);
        }
    } else {
        // block is smaller than 64x32, we should avoid writing data outside of the matrix
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup float * temp_str = ((threadgroup float *) shmem) + 32*(sgitg&1) + (16*(sgitg >> 1))*NR0;

        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], temp_str + 8*(i%4) + 8*NR0*(i/4), NR0, 0, false);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgitg == 0) {
            for (int j = tiitg; j < nr1; j += NR1) {
                device float  * D  = dst + r0 + (uint64_t) (r1 + j)*args.ne0;
                device float4 * D4 = (device float4 *) D;

                threadgroup float  * C  = temp_str + (j*NR0);
                threadgroup float4 * C4 = (threadgroup float4 *) C;

                int i = 0;
                for (; i < nr0/4; i++) {
                    *(D4 + i) = *(C4 + i);
                }

                i *= 4;
                for (; i < nr0; i++) {
                    *(D + i) = *(C + i);
                }
            }
        }
    }
}

// expert-grouped tiles: htpe = [n_tiles, (expert, first entry, rows) * n_tiles], hids = entries
// (token*ne20 + slot) grouped by expert (see mul_mm_id_map0_impl)
struct mm_id_args {
    int32_t  ne00; // k
    int32_t  ne0;  // n
    int32_t  ne20; // experts per token
    int32_t  ne11; // activation rows per token: 1 (broadcast) or ne20
    uint64_t nb01; // weight row bytes
    uint64_t nb02; // expert matrix bytes
};

template<typename S0, typename S1, typename block_q, short nl,
         void (*dequantize_func)(device const block_q *, short, thread typename value_type_4x4<S0>::type &, device const uint8_t *),
         typename T1>
void mul_mm_id_impl(
        mm_id_args args,
        device const char * src0,
        device const T1 * src1,
        device const uint32_t * tpe_u32,
        device const int32_t * ids_i32,
        device float * dst,
        threadgroup char * shmem,
        uint3  tgpig,
        ushort tiitg,
        ushort tiisg,
        ushort sgitg,
        device const uint8_t * tab) {
    typedef typename value_type_4x4<S0>::type S0_4x4;
    typedef simdgroup_matrix<S0, 8, 8> S0_8x8;
    typedef simdgroup_matrix<S1, 8, 8> S1_8x8;

    constexpr int NR0 = 64;
    constexpr int NR1 = 32;

    constexpr int NK  = 32;
    constexpr int NL0 = NK/16;
    constexpr int NL1 = NK/8;

    threadgroup S0 * sa = (threadgroup S0 *)(shmem);
    threadgroup S1 * sb = (threadgroup S1 *)(shmem + NR0*NK*sizeof(S0));

    const int tile = tgpig.x; // entry tile, described by the prepass
    const int r0   = tgpig.y*NR0;

    // the grid is sized by a static upper bound, so the tail early exits
    if (tile >= (int) tpe_u32[0]) {
        return;
    }

    const int im  = tpe_u32[1 + 3*tile];     // expert
    const int idb = tpe_u32[1 + 3*tile + 1]; // first entry of this tile in hids

    // number of entries in this tile, always <= NR1
    const short nr1 = (short) ((tpe_u32[1 + 3*tile + 2] < NR1) ? tpe_u32[1 + 3*tile + 2] : NR1);

    // if this block is of 64x32 shape or smaller
    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;

    // a thread shouldn't load data outside of the matrix
    const short lr0 = ((short)tiitg/NL0) < nr0 ? ((short)tiitg/NL0) : nr0 - 1; // 0 .. 63

    const short il0 = (tiitg % NL0);

    const uint64_t offset0 = (uint64_t) im*args.nb02;
    const short    offset1 = il0/nl;

    const short iy = 8*(tiitg % NL1);

    // skip the upper half of the token tile when the expert did not fill it
    constexpr short NR1H = NR1/2;

    S0_8x8 ma[4];
    S1_8x8 mb[2];

    simdgroup_float8x8 mc[8];

    const short lr1 = ((short)tiitg/NL1) < nr1 ? ((short)tiitg/NL1) : nr1 - 1; // 0 .. 31

    short il = il0;

    const int id = ids_i32[idb + lr1];

    const int i11 = (id % args.ne20) % args.ne11;
    const int i12 = (id / args.ne20);

    device const block_q * x = (device const block_q *)(src0 + args.nb01*(r0 + lr0) + offset0) + offset1;

    device const T1 * y = src1 + ((uint64_t) i12*args.ne11 + i11)*args.ne00 + iy;

    const bool has_hi = nr1 > NR1H;

    for (short i = 0; i < 8; i++){
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    // simdgroups 2,3 own rows NR1H..NR1-1
    const bool sg_active = has_hi || sgitg < 2;

    for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {
        // load data and store to threadgroup memory
        {
            S0_4x4 temp_a;
            dequantize_func(x, il, temp_a, tab);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            FOR_UNROLL (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;

                const short ib = 8*sx + sy;

                *(sa + 64*ib + 8*ly + lx) = temp_a[i/4][i%4];
            }
        }

        {
            const short sx = (tiitg%NL1);
            const short sy = (tiitg/NL1)/8;

            const short ly = (tiitg/NL1)%8;

            const short ib = 4*sx + sy;

            const float4 v0 = float4(*((device const vec<T1, 4> *) y + 0));
            const float4 v1 = float4(*((device const vec<T1, 4> *) y + 1));

            *((threadgroup vec<S1, 4> *)(sb + 64*ib + 8*ly) + 0) = vec<S1, 4>(v0);
            *((threadgroup vec<S1, 4> *)(sb + 64*ib + 8*ly) + 1) = vec<S1, 4>(v1);
        }

        il = (il + 2 < nl) ? il + 2 : il % 2;
        x  = (il < 2) ? x + (2 + nl - 1)/nl : x;

        y += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            // load matrices from threadgroup memory and conduct outer products
            threadgroup const S0 * lsma = (sa + 4*64*(sgitg%2));
            threadgroup const S1 * lsmb = (sb + 2*64*(sgitg/2));

            FOR_UNROLL (short ik = 0; ik < NK/8; ik++) {
                simdgroup_barrier(mem_flags::mem_none);

                FOR_UNROLL (short i = 0; i < 4; i++) {
                    simdgroup_load(ma[i], lsma + 64*i, 8, 0, false);
                }

                simdgroup_barrier(mem_flags::mem_none);

                FOR_UNROLL (short i = 0; i < 2; i++) {
                    simdgroup_load(mb[i], lsmb + 64*i, 8, 0, false);
                }

                simdgroup_barrier(mem_flags::mem_none);

                FOR_UNROLL (short i = 0; i < 8; i++){
                    simdgroup_multiply_accumulate(mc[i], mb[i/4], ma[i%4], mc[i]);
                }

                lsma += 8*64;
                lsmb += 4*64;
            }
        }
    }

    // block is smaller than 64x32, we should avoid writing data outside of the matrix
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_active) {
        threadgroup float * temp_str = ((threadgroup float *) shmem) + 32*(sgitg&1) + (16*(sgitg >> 1))*NR0;

        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], temp_str + 8*(i%4) + 8*NR0*(i/4), NR0, 0, false);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short j = sgitg; j < nr1; j += 4) {
        const int id = ids_i32[idb + j];

        device float  * D  = dst + r0 + (uint64_t) id*args.ne0;
        device float4 * D4 = (device float4 *) D;

        threadgroup float  * C  = (threadgroup float  *) shmem + j*NR0;
        threadgroup float4 * C4 = (threadgroup float4 *) C;

        int i = tiisg;
        for (; i < nr0/4; i += 32) {
            *(D4 + i) = *(C4 + i);
        }

        i = (4*(nr0/4)) + tiisg;
        for (; i < nr0; i += 32) {
            *(D + i) = *(C + i);
        }
    }
}

//@@ mm_id_map0
// groups the (token, slot) entries by expert (ggml kernel_mul_mm_id_map0): one threadgroup with one
// thread per expert. Writes the tile descriptors (expert, first entry, valid rows <= NTILE) and the
// compact entry list (each expert slice padded by one entry for the uniform dummy store).
template<short NE02, short NE20, short NTILE>
void mul_mm_id_map0_impl(
        int ne21,
        device const int32_t * src2,
        device uint32_t * tpe_u32,
        device int32_t * ids_i32,
        threadgroup char * shmem,
        ushort tpitg,
        ushort ntg) {
    const short ide = tpitg; // expert id

    threadgroup uint32_t * cnt = (threadgroup uint32_t *) (shmem);
    threadgroup uint32_t * bas = cnt + NE02;

    // staging of the ids of ntg tokens
    threadgroup uint16_t * sids = (threadgroup uint16_t *) (bas + NE02);

    // pass 1: count the entries of this expert
    uint32_t n_all = 0;

    for (int i21 = 0; i21 < ne21; i21 += ntg) { // n_tokens
        if (i21 + tpitg < ne21) {
            device const int32_t * src2_i32 = src2 + (i21 + tpitg)*NE20;

            FOR_UNROLL (short i20 = 0; i20 < NE20; i20++) {
                const int32_t id = src2_i32[i20];
                sids[tpitg*NE20 + i20] = id == -1 ? 0xFFFF : (uint16_t) id;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (short t = 0; t < ntg; t++) {
            if (i21 + t >= ne21) {
                break;
            }

            threadgroup const uint16_t * sids_t = sids + t*NE20;

            FOR_UNROLL (short i20 = 0; i20 < NE20; i20++) {
                n_all += sids_t[i20] == ide;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    cnt[ide] = n_all;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tpitg == 0) {
        uint32_t base = 0;
        uint32_t tile = 0;

        for (int e = 0; e < NE02; ++e) {
            const uint32_t n = cnt[e];

            bas[e] = base;

            for (uint32_t k = 0; k < n; k += NTILE) {
                tpe_u32[1 + 3*tile    ] = e;
                tpe_u32[1 + 3*tile + 1] = base + k;
                tpe_u32[1 + 3*tile + 2] = n - k < NTILE ? n - k : NTILE;

                tile++;
            }

            base += n + 1;
        }

        tpe_u32[0] = tile;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // pass 2: write the entries of this expert into its slice of the compact list
    uint32_t ient = bas[ide];

    for (int i21 = 0; i21 < ne21; i21 += ntg) { // n_tokens
        if (i21 + tpitg < ne21) {
            device const int32_t * src2_i32 = src2 + (i21 + tpitg)*NE20;

            FOR_UNROLL (short i20 = 0; i20 < NE20; i20++) {
                sids[tpitg*NE20 + i20] = src2_i32[i20];
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (short t = 0; t < ntg; t++) {
            if (i21 + t >= ne21) {
                break;
            }

            threadgroup const uint16_t * sids_t = sids + t*NE20;

            short first = -1;
            short n_ents = 0;

            FOR_UNROLL (short i20 = 0; i20 < NE20; i20++) {
                const short hit = sids_t[i20] == ide;

                first = hit && first < 0 ? i20 : first;
                n_ents += hit;
            }

            // one store per token for every thread, regardless of the match; the dummy value of
            // the tokens without a match lands on the padding slot of this slice and is never read
            ids_i32[ient] = first >= 0 ? (i21 + t)*NE20 + first : 0;

            if (n_ents > 1) {
                // duplicate ids: the remaining matches of this token
                short j = 1;

                FOR_UNROLL (short i20 = 0; i20 < NE20; i20++) {
                    if (sids_t[i20] == ide && i20 != first) {
                        ids_i32[ient + j] = (i21 + t)*NE20 + i20;
                        j += 1;
                    }
                }
            }

            ient += n_ents;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

//@@ mm_tensor
// mat-mat on the Metal 4 tensor API (matmul2d on the GPU neural accelerators of M5 and later), ported
// from ggml kernel_mul_mm_tensor / kernel_mul_mm_tensor_direct / kernel_mul_mm_id_tensor
// (ggml-metal/kernels/mul_mm_tensor.metal): weights are dequantized to SA in threadgroup memory,
// the activation operand is read from device memory (dense) or staged (MoE).
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

#define MMT_SZ_SIMDGROUP 16
#define MMT_NK 2
#define MMT_NK_TOTAL (MMT_SZ_SIMDGROUP * MMT_NK)
#define MMT_BLOCK_X 4
#define MMT_BLOCK_Y 2
#define MMT_SG_X 2
#define MMT_SG_Y 2

// tile: NRA weight rows x NRB activation rows per threadgroup of NSG simdgroups, K step NKT
// (ggml: 64 x 128, 4 simdgroups, K step 32)
template<short NRB, short NRA, short NKT, short NSG, typename SA, typename block_q, short nl,
         void (*dequantize_func)(device const block_q *, short, thread typename value_type_4x4<SA>::type &, device const uint8_t *),
         typename T1>
void mul_mm_tensor_impl(
        mm_args args,
        device const char * srcA,
        device const T1 * srcB,
        device float * dst,
        threadgroup char * shmem,
        uint3  tgpig,
        ushort tiitg,
        device const uint8_t * tab) {
    using SA_4x4 = typename value_type_4x4<SA>::type;

    // A(M,K) x B(K,N) -> C(M,N)
    const int K = args.ne00;
    const int M = args.ne0;
    const int N = args.ne1;

    const int ra = tgpig.y * NRA;
    const int rb = tgpig.x * NRB;

    constexpr int SA_ELEMS = NRA * NKT;
    threadgroup SA * sa0 = (threadgroup SA *)(shmem);
    threadgroup SA * sa1 = sa0 + SA_ELEMS;

    constexpr int K_CHUNKS     = NKT / 16;
    constexpr int A_WORK_ITEMS = NRA * K_CHUNKS;
    constexpr int NUM_THREADS  = N_SIMDWIDTH * NSG;

    auto tA_proto = tensor(sa0, dextents<int32_t, 2>(NKT, NRA));

    device T1 * ptrB = (device T1 *) srcB;
    const int strideB = K;
    auto tB = tensor(ptrB, dextents<int32_t, 2>(K, N), array<int, 2>({1, strideB}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            NRB, NRA, static_cast<int>(dynamic_extent), false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<NSG>> mm;

    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA_proto), float>();

    auto load_a = [&](int loop_k, threadgroup SA * dst_sa) {
        if constexpr (A_WORK_ITEMS == 2 * NUM_THREADS && (K_CHUNKS % 2) == 0) {
            constexpr int PAIRS_PER_ROW = K_CHUNKS / 2;
            const int row = tiitg / PAIRS_PER_ROW;
            const int k_pair = (tiitg % PAIRS_PER_ROW) * 2;
            const int k_pos = loop_k + k_pair * 16;
            const short k_base = k_pair * 16;
            threadgroup vec<SA, 4> * sa4 = (threadgroup vec<SA, 4> *)(dst_sa + row * NKT + k_base);
            if (ra + row < M) {
                device const block_q * row_ptr = (device const block_q *)(srcA + args.nb01 * (ra + row));
                const int blk0 = k_pos / (16 * nl);
                const short il0 = (k_pos / 16) % nl;
                SA_4x4 temp0, temp1;
                dequantize_func(row_ptr + blk0, il0, temp0, tab);
                if constexpr (nl == 1) {
                    dequantize_func(row_ptr + blk0 + 1, 0, temp1, tab);
                } else {
                    dequantize_func(row_ptr + blk0, il0 + 1, temp1, tab);
                }
                FOR_UNROLL (short i = 0; i < 4; i++) sa4[i] = temp0[i];
                FOR_UNROLL (short i = 0; i < 4; i++) sa4[4 + i] = temp1[i];
            } else {
                FOR_UNROLL (short i = 0; i < 8; i++) sa4[i] = vec<SA, 4>((SA) 0);
            }
        } else {
            for (int work = tiitg; work < A_WORK_ITEMS; work += NUM_THREADS) {
                const int row = work / K_CHUNKS;
                const int k_chunk = work % K_CHUNKS;
                const int k_pos = loop_k + k_chunk * 16;
                const short k_base = k_chunk * 16;
                threadgroup vec<SA, 4> * sa4 = (threadgroup vec<SA, 4> *)(dst_sa + row * NKT + k_base);
                if (ra + row < M) {
                    const int block_idx = k_pos / (16 * nl);
                    const short il = (k_pos / 16) % nl;
                    device const block_q * row_ptr = (device const block_q *)(srcA + args.nb01 * (ra + row));
                    SA_4x4 temp_a;
                    dequantize_func(row_ptr + block_idx, il, temp_a, tab);
                    FOR_UNROLL (short i = 0; i < 4; i++) sa4[i] = temp_a[i];
                } else {
                    FOR_UNROLL (short i = 0; i < 4; i++) sa4[i] = vec<SA, 4>((SA) 0);
                }
            }
        }
    };

    // Double-buffered A staging: 1 barrier per K step instead of 2.
    load_a(0, sa0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int buf = 0;
    for (int loop_k = 0; loop_k < K; loop_k += NKT) {
        threadgroup SA * cur_sa = (buf == 0) ? sa0 : sa1;
        threadgroup SA * nxt_sa = (buf == 0) ? sa1 : sa0;

        const int kExt = min((int) NKT, K - loop_k);
        auto tAv = tensor(cur_sa, dextents<int32_t, 2>(kExt, NRA), array<int, 2>({1, NKT}));
        auto tBv = tensor(ptrB + loop_k + (uint64_t) rb * strideB, dextents<int32_t, 2>(kExt, N - rb), array<int, 2>({1, strideB}));

        mm.run(tBv, tAv, cT);

        if (loop_k + NKT < K) {
            load_a(loop_k + NKT, nxt_sa);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf ^= 1;
        }
    }

    const int tileM = min((int) NRA, M - ra);
    const int tileN = min((int) NRB, N - rb);

    device float * dstTile = dst + (uint64_t) rb * M + ra;

    auto tD = tensor(dstTile, dextents<int32_t, 2>(tileM, tileN), array<int, 2>({1, M}));
    cT.store(tD);
}

// weights already stored in the operand type SA (f16 / bf16): A wraps device memory directly
template<short NRB, typename SA, typename T1>
void mul_mm_tensor_direct_impl(
        mm_args args,
        device const char * srcA,
        device const T1 * srcB,
        device float * dst,
        uint3  tgpig) {
    const int K = args.ne00;
    const int M = args.ne0;
    const int N = args.ne1;

    constexpr int NRA = MMT_SZ_SIMDGROUP * MMT_BLOCK_Y * MMT_SG_Y;

    const int ra = tgpig.y * NRA;
    const int rb = tgpig.x * NRB;

    const int tileM = min((int) NRA, M - ra);
    const int tileN = min((int) NRB, N - rb);

    const int strideA = args.nb01 / sizeof(SA);
    const int strideB = K;

    auto tA = tensor((device SA *)(srcA + (uint64_t) ra * args.nb01),
                     dextents<int32_t, 2>(K, tileM), array<int, 2>({1, strideA}));
    auto tB = tensor((device T1 *)(srcB + (uint64_t) rb * strideB),
                     dextents<int32_t, 2>(K, tileN), array<int, 2>({1, strideB}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            NRB, NRA, static_cast<int>(dynamic_extent), false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<MMT_SG_X * MMT_SG_Y>> mm;

    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
    mm.run(tB, tA, cT);

    device float * dstTile = dst + (uint64_t) rb * M + ra;
    auto tD = tensor(dstTile, dextents<int32_t, 2>(tileM, tileN), array<int, 2>({1, M}));
    cT.store(tD);
}

// expert-grouped tiles (see mul_mm_id_impl): 64 weight rows x 32 entries, NK = 32, both operands staged
template<typename S0, typename S1, typename block_q, short nl,
         void (*dequantize_func)(device const block_q *, short, thread typename value_type_4x4<S0>::type &, device const uint8_t *),
         typename T1>
void mul_mm_id_tensor_impl(
        mm_id_args args,
        device const char * src0,
        device const T1 * src1,
        device const uint32_t * tpe_u32,
        device const int32_t * ids_i32,
        device float * dst,
        threadgroup char * shmem,
        uint3  tgpig,
        ushort tiitg,
        ushort tiisg,
        ushort sgitg,
        device const uint8_t * tab) {
    using S0_4x4 = typename value_type_4x4<S0>::type;

    constexpr int NR0 = 64;
    constexpr int NR1 = 32;

    constexpr int NK  = 32;
    constexpr int NL0 = NK/16;
    constexpr int NL1 = NK/8;

    threadgroup S0    * sa = (threadgroup S0    *)(shmem);
    threadgroup S1    * sb = (threadgroup S1    *)(shmem + NR0*NK*sizeof(S0));
    threadgroup float * sc = (threadgroup float *)(shmem);

    const int tile = tgpig.x;
    const int r0   = tgpig.y*NR0;

    if (tile >= (int) tpe_u32[0]) {
        return;
    }

    const int im  = tpe_u32[1 + 3*tile];
    const int idb = tpe_u32[1 + 3*tile + 1];

    const short nr1 = (short) ((tpe_u32[1 + 3*tile + 2] < NR1) ? tpe_u32[1 + 3*tile + 2] : NR1);
    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;

    const short row_a = (short)(tiitg / NL0);
    const short lr0 = row_a < nr0 ? row_a : nr0 - 1;
    const short il0 = (short)(tiitg % NL0);

    const uint64_t offset0 = (uint64_t) im*args.nb02;
    const short    offset1 = il0/nl;

    const short iy = 8*(tiitg % NL1);

    constexpr short NR1H = NR1/2;

    auto tA  = tensor<threadgroup S0, dextents<int32_t, 2>, tensor_inline>(sa,           dextents<int32_t, 2>(NK, NR0));
    auto tB0 = tensor<threadgroup S1, dextents<int32_t, 2>, tensor_inline>(sb,           dextents<int32_t, 2>(NK, NR1H));
    auto tB1 = tensor<threadgroup S1, dextents<int32_t, 2>, tensor_inline>(sb + NR1H*NK, dextents<int32_t, 2>(NK, NR1H));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(NR1H, NR0, NK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    const short row_b = (short)(tiitg / NL1);
    const bool b_valid = row_b < nr1;
    const short lr1 = b_valid ? row_b : nr1 - 1;

    short il = il0;

    const int id = ids_i32[idb + lr1];

    const int i11 = (id % args.ne20) % args.ne11;
    const int i12 = (id / args.ne20);

    device const block_q * x = (device const block_q *)(src0 + args.nb01*(r0 + lr0) + offset0) + offset1;

    device const T1 * y = src1 + ((uint64_t) i12*args.ne11 + i11)*args.ne00 + iy;

    const bool has_hi = nr1 > NR1H;

    auto cT0 = mm.get_destination_cooperative_tensor<decltype(tB0), decltype(tA), float>();
    auto cT1 = mm.get_destination_cooperative_tensor<decltype(tB1), decltype(tA), float>();

    for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {
        {
            S0_4x4 temp_a;
            dequantize_func(x, il, temp_a, tab);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup vec<S0, 4> * sa4 = (threadgroup vec<S0, 4> *)(sa + row_a * NK + 16 * il0);
            FOR_UNROLL (short i = 0; i < 4; i++) {
                sa4[i] = temp_a[i];
            }
        }

        if (b_valid) {
            const float4 v0 = float4(*((device const vec<T1, 4> *) y + 0));
            const float4 v1 = float4(*((device const vec<T1, 4> *) y + 1));

            threadgroup vec<S1, 4> * sb4 = (threadgroup vec<S1, 4> *)(sb + row_b * NK + iy);
            sb4[0] = vec<S1, 4>(v0);
            sb4[1] = vec<S1, 4>(v1);
        }

        il = (il + 2 < nl) ? il + 2 : il % 2;
        x  = (il < 2) ? x + (2 + nl - 1)/nl : x;

        y += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sA  = tA.slice(0, 0);
        auto sB0 = tB0.slice(0, 0);

        mm.run(sB0, sA, cT0);

        if (has_hi) {
            auto sB1 = tB1.slice(0, 0);
            mm.run(sB1, sA, cT1);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tC0 = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc, dextents<int32_t, 2>(NR0, NR1H));
    cT0.store(tC0);

    if (has_hi) {
        auto tC1 = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc + NR1H*NR0, dextents<int32_t, 2>(NR0, NR1H));
        cT1.store(tC1);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short j = sgitg; j < nr1; j += 4) {
        const int id = ids_i32[idb + j];

        device float  * D  = dst + r0 + (uint64_t) id*args.ne0;
        device float4 * D4 = (device float4 *) D;

        threadgroup float  * C  = (threadgroup float  *) shmem + j*NR0;
        threadgroup float4 * C4 = (threadgroup float4 *) C;

        int i = tiisg;
        for (; i < nr0/4; i += 32) {
            *(D4 + i) = *(C4 + i);
        }

        i = (4*(nr0/4)) + tiisg;
        for (; i < nr0; i += 32) {
            *(D + i) = *(C + i);
        }
    }
}
