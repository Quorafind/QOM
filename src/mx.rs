//! Thin helpers over mlx-rs / mlx-sys used by the model code.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::CString;

use anyhow::{Result, bail};
use mlx_rs::{Array, Dtype, Stream, ops};

fn check(code: i32, what: &str) -> Result<()> {
    if code != 0 {
        bail!("mlx {what} failed ({code})");
    }
    Ok(())
}

fn wrap(res: mlx_sys::mlx_array) -> Array {
    // SAFETY: `res` was produced by an mlx-c call that succeeded and is owned by us.
    unsafe { Array::from_ptr(res) }
}

pub fn stream() -> Stream {
    Stream::thread_local_or_default()
}

/// `a[..., start:end, ...]` along `axis` (negative axes allowed).
pub fn slice(a: &Array, axis: i32, start: i32, end: i32) -> Result<Array> {
    let nd = a.ndim();
    let ax = if axis < 0 { (axis + nd as i32) as usize } else { axis as usize };
    let shape = a.shape();
    let mut st = [0i32; 8];
    let mut en = [0i32; 8];
    let strides = [1i32; 8];
    en[..nd].copy_from_slice(shape);
    st[ax] = start;
    en[ax] = end;
    let s = stream();
    unsafe {
        let mut res = mlx_sys::mlx_array_new();
        check(
            mlx_sys::mlx_slice(
                &mut res,
                a.as_ptr(),
                st.as_ptr(),
                nd,
                en.as_ptr(),
                nd,
                strides.as_ptr(),
                nd,
                s.as_ptr(),
            ),
            "slice",
        )?;
        Ok(wrap(res))
    }
}

/// Returns `a` with `a[..., start:start+len(upd), ...] = upd` along `axis`.
pub fn slice_update(a: &Array, upd: &Array, axis: i32, start: i32) -> Result<Array> {
    let nd = a.ndim();
    let ax = if axis < 0 { (axis + nd as i32) as usize } else { axis as usize };
    let mut st = [0i32; 8];
    let mut en = [0i32; 8];
    let strides = [1i32; 8];
    en[..nd].copy_from_slice(a.shape());
    st[ax] = start;
    en[ax] = start + upd.shape()[ax];
    let s = stream();
    unsafe {
        let mut res = mlx_sys::mlx_array_new();
        check(
            mlx_sys::mlx_slice_update(
                &mut res,
                a.as_ptr(),
                upd.as_ptr(),
                st.as_ptr(),
                nd,
                en.as_ptr(),
                nd,
                strides.as_ptr(),
                nd,
                s.as_ptr(),
            ),
            "slice_update",
        )?;
        Ok(wrap(res))
    }
}

pub fn reshape(a: &Array, shape: &[i32]) -> Result<Array> {
    Ok(ops::reshape(a, shape)?)
}

pub fn astype(a: &Array, dt: Dtype) -> Result<Array> {
    if a.dtype() == dt {
        return Ok(a.clone());
    }
    Ok(a.as_dtype(dt)?)
}

pub fn concat(xs: &[&Array], axis: i32) -> Result<Array> {
    Ok(ops::concatenate(xs, axis)?)
}

pub fn scalar(v: f32) -> Array {
    Array::from_f32(v)
}

/// RMSNorm over the last axis, optionally scaled by `w`.
pub fn rms_norm(x: &Array, w: Option<&Array>, eps: f32) -> Result<Array> {
    Ok(mlx_rs::fast::rms_norm(x, w, eps)?)
}

pub fn sigmoid(x: &Array) -> Result<Array> {
    Ok(ops::sigmoid(x)?)
}

pub fn silu(x: &Array) -> Result<Array> {
    Ok(ops::multiply(x, &ops::sigmoid(x)?)?)
}

pub fn softplus(x: &Array) -> Result<Array> {
    // log(1 + exp(x)), stable for large x
    let zero = scalar(0.0);
    let m = ops::maximum(x, &zero)?;
    let ax = ops::abs(x)?;
    Ok(ops::add(&m, &ops::log1p(&ops::exp(&ops::negative(&ax)?)?)?)?)
}

/// x @ w^T for a float weight stored as [n, k].
pub fn linear(x: &Array, w_t: &Array) -> Result<Array> {
    Ok(ops::matmul(x, w_t)?)
}

/// Copy an MLX array to a host `Vec<f32>` (evaluates it).
pub fn to_vec_f32(a: &Array) -> Result<Vec<f32>> {
    let a = astype(a, Dtype::Float32)?.contiguous()?;
    a.eval()?;
    Ok(a.as_slice::<f32>().to_vec())
}

pub fn to_vec_i32(a: &Array) -> Result<Vec<i32>> {
    let a = astype(a, Dtype::Int32)?.contiguous()?;
    a.eval()?;
    Ok(a.as_slice::<i32>().to_vec())
}

/// Copies an MLX array's raw contiguous bytes (Float16 or Float32) to host memory with zero conversion.
pub fn to_raw_bytes(a: &Array) -> Result<(Vec<i32>, Dtype, Vec<u8>)> {
    let dt = a.dtype();
    let c = a.contiguous()?;
    c.eval()?;
    let shape = c.shape().to_vec();
    let nbytes = unsafe { mlx_sys::mlx_array_nbytes(c.as_ptr()) };
    if nbytes == 0 {
        return Ok((shape, dt, Vec::new()));
    }
    let ptr: *const u8 = match dt {
        Dtype::Float32 => unsafe { mlx_sys::mlx_array_data_float32(c.as_ptr()) as *const u8 },
        Dtype::Float16 => unsafe { mlx_sys::mlx_array_data_float16(c.as_ptr()) as *const u8 },
        Dtype::Bfloat16 => unsafe { mlx_sys::mlx_array_data_bfloat16(c.as_ptr()) as *const u8 },
        Dtype::Int8 => unsafe { mlx_sys::mlx_array_data_int8(c.as_ptr()) as *const u8 },
        other => bail!("to_raw_bytes: unsupported dtype {other:?}"),
    };
    if ptr.is_null() {
        bail!("to_raw_bytes: null data pointer after eval");
    }
    let bytes = unsafe { std::slice::from_raw_parts(ptr, nbytes) }.to_vec();
    Ok((shape, dt, bytes))
}

/// Creates a new MLX array directly from contiguous raw bytes (Float16 / Float32 / Bfloat16 / Int8).
pub fn from_raw_bytes(bytes: &[u8], shape: &[i32], dt: Dtype) -> Result<Array> {
    let elem_size = match dt {
        Dtype::Float32 => 4usize,
        Dtype::Float16 | Dtype::Bfloat16 => 2usize,
        Dtype::Int8 => 1usize,
        other => bail!("from_raw_bytes: unsupported dtype {other:?}"),
    };
    let expected: usize = shape.iter().map(|&d| d as usize).product::<usize>() * elem_size;
    if bytes.len() != expected {
        bail!("from_raw_bytes: byte length mismatch ({} vs expected {})", bytes.len(), expected);
    }
    let raw = unsafe {
        mlx_sys::mlx_array_new_data(
            bytes.as_ptr() as *const std::ffi::c_void,
            shape.as_ptr(),
            shape.len() as i32,
            dt.into(),
        )
    };
    if raw.ctx.is_null() {
        bail!("mlx_array_new_data failed");
    }
    Ok(wrap(raw))
}

/// The GPU's recommended maximum working set in bytes (the largest wired limit MLX accepts).
pub fn max_working_set() -> Option<usize> {
    // SAFETY: plain mlx-c queries on objects created and freed here.
    unsafe {
        let mut info = mlx_sys::mlx_device_info_new();
        let dev = mlx_sys::mlx_device_new_type(mlx_sys::mlx_device_type__MLX_GPU, 0);
        let mut v: usize = 0;
        let ok = mlx_sys::mlx_device_info_get(&mut info, dev) == 0
            && mlx_sys::mlx_device_info_get_size(&mut v, info, c"max_recommended_working_set_size".as_ptr()) == 0;
        mlx_sys::mlx_device_info_free(info);
        mlx_sys::mlx_device_free(dev);
        (ok && v > 0).then_some(v)
    }
}

/// Wires the loaded weights (plus 2 GB headroom for caches) and caps MLX's buffer cache.
/// Returns the wired limit in GB on success.
pub fn pin_weights() -> Option<f64> {
    const GB: usize = 1 << 30;
    let _ = mlx_rs::memory::set_cache_limit(2 * GB);
    let _ = mlx_rs::memory::clear_cache();
    let active = mlx_rs::memory::active_memory().unwrap_or(0);
    let max = max_working_set()?;
    let limit = (active + 2 * GB).min(max);
    match mlx_rs::memory::set_wired_limit(limit) {
        Ok(_) => {
            let gb = limit as f64 / 1e9;
            eprintln!("  wired {gb:.1} GB (weights + 2 GB headroom)");
            Some(gb)
        }
        Err(e) => {
            eprintln!("warning: could not wire the weights ({e}); they may be paged out under memory pressure");
            None
        }
    }
}

/// Zero-allocation Metal kernel launcher with persistent cached `mlx_fast_metal_kernel_config` handles.
/// Avoids the ~15 heap allocations per `mlx_rs::fast::MetalKernel::apply` call across ~650 kernel launches/token.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub enum TArg {
    Int(i32),
    Dtype(u8),
}

impl TArg {
    pub fn dtype(dt: Dtype) -> Self {
        Self::Dtype(mlx_sys::mlx_dtype::from(dt) as u8)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct OutDesc {
    ndim: u8,
    dtype: u8,
    shape: [i32; 4],
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct ConfigKey {
    n_out: u8,
    outs: [OutDesc; 4],
    grid: (i32, i32, i32),
    tg: (i32, i32, i32),
    n_tmpl: u8,
    tmpl: [(&'static str, TArg); 6],
}

struct OwnedConfig(mlx_sys::mlx_fast_metal_kernel_config);

impl Drop for OwnedConfig {
    fn drop(&mut self) {
        unsafe { mlx_sys::mlx_fast_metal_kernel_config_free(self.0) };
    }
}

pub struct FastKernel {
    raw: mlx_sys::mlx_fast_metal_kernel,
    configs: RefCell<HashMap<ConfigKey, OwnedConfig>>,
}

impl Drop for FastKernel {
    fn drop(&mut self) {
        unsafe { mlx_sys::mlx_fast_metal_kernel_free(self.raw) };
    }
}

struct ScratchVecs {
    in_vec: mlx_sys::mlx_vector_array,
    out_vec: mlx_sys::mlx_vector_array,
}

impl Drop for ScratchVecs {
    fn drop(&mut self) {
        unsafe {
            mlx_sys::mlx_vector_array_free(self.in_vec);
            mlx_sys::mlx_vector_array_free(self.out_vec);
        }
    }
}

thread_local! {
    static SCRATCH: RefCell<ScratchVecs> = RefCell::new(unsafe {
        ScratchVecs {
            in_vec: mlx_sys::mlx_vector_array_new(),
            out_vec: mlx_sys::mlx_vector_array_new(),
        }
    });
}

fn make_vec_string(items: &[&str]) -> Result<mlx_sys::mlx_vector_string> {
    let cstrs: Vec<CString> = items.iter().map(|s| CString::new(*s)).collect::<std::result::Result<_, _>>()?;
    let mut ptrs: Vec<*const std::ffi::c_char> = cstrs.iter().map(|c| c.as_ptr()).collect();
    Ok(unsafe { mlx_sys::mlx_vector_string_new_data(ptrs.as_mut_ptr(), ptrs.len()) })
}

impl FastKernel {
    pub fn new(
        name: &str,
        inputs: &[&str],
        outputs: &[&str],
        source: &str,
        header: &str,
        ensure_row_contiguous: bool,
    ) -> Result<Self> {
        let cname = CString::new(name)?;
        let csrc = CString::new(source)?;
        let chdr = CString::new(header)?;
        let in_names = make_vec_string(inputs)?;
        let out_names = make_vec_string(outputs)?;
        let raw = unsafe {
            let k = mlx_sys::mlx_fast_metal_kernel_new(
                cname.as_ptr(),
                in_names,
                out_names,
                csrc.as_ptr(),
                chdr.as_ptr(),
                ensure_row_contiguous,
                false,
            );
            mlx_sys::mlx_vector_string_free(in_names);
            mlx_sys::mlx_vector_string_free(out_names);
            k
        };
        if raw.ctx.is_null() {
            bail!("mlx_fast_metal_kernel_new({name}) failed");
        }
        Ok(Self { raw, configs: RefCell::new(HashMap::new()) })
    }

    fn get_config(
        &self,
        outputs: &[(&[i32], Dtype)],
        grid: (i32, i32, i32),
        tg: (i32, i32, i32),
        tmpl: &[(&'static str, TArg)],
    ) -> Result<mlx_sys::mlx_fast_metal_kernel_config> {
        debug_assert!(outputs.len() <= 4 && tmpl.len() <= 6);
        let mut outs = [OutDesc { ndim: 0, dtype: 0, shape: [0; 4] }; 4];
        for (i, &(sh, dt)) in outputs.iter().enumerate() {
            debug_assert!(sh.len() <= 4);
            let mut arr = [0i32; 4];
            arr[..sh.len()].copy_from_slice(sh);
            outs[i] = OutDesc { ndim: sh.len() as u8, dtype: mlx_sys::mlx_dtype::from(dt) as u8, shape: arr };
        }
        let mut tarr = [("", TArg::Int(0)); 6];
        for (i, &t) in tmpl.iter().enumerate() {
            tarr[i] = t;
        }
        let key = ConfigKey {
            n_out: outputs.len() as u8,
            outs,
            grid,
            tg,
            n_tmpl: tmpl.len() as u8,
            tmpl: tarr,
        };
        let mut map = self.configs.borrow_mut();
        if let Some(cfg) = map.get(&key) {
            return Ok(cfg.0);
        }
        unsafe {
            let cfg = mlx_sys::mlx_fast_metal_kernel_config_new();
            if cfg.ctx.is_null() {
                bail!("mlx_fast_metal_kernel_config_new failed");
            }
            for &(sh, dt) in outputs {
                check(
                    mlx_sys::mlx_fast_metal_kernel_config_add_output_arg(cfg, sh.as_ptr(), sh.len(), dt.into()),
                    "kernel_config_add_output_arg",
                )?;
            }
            check(mlx_sys::mlx_fast_metal_kernel_config_set_grid(cfg, grid.0, grid.1, grid.2), "kernel_config_set_grid")?;
            check(
                mlx_sys::mlx_fast_metal_kernel_config_set_thread_group(cfg, tg.0, tg.1, tg.2),
                "kernel_config_set_thread_group",
            )?;
            for &(name, val) in tmpl {
                let cn = CString::new(name)?;
                match val {
                    TArg::Int(v) => check(
                        mlx_sys::mlx_fast_metal_kernel_config_add_template_arg_int(cfg, cn.as_ptr(), v),
                        "kernel_config_add_template_arg_int",
                    )?,
                    TArg::Dtype(d) => check(
                        mlx_sys::mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, cn.as_ptr(), d as mlx_sys::mlx_dtype),
                        "kernel_config_add_template_arg_dtype",
                    )?,
                }
            }
            map.insert(key, OwnedConfig(cfg));
            Ok(cfg)
        }
    }

    /// Runs the kernel with cached config and zero heap allocations on cache hit.
    /// # Safety
    /// Caller guarantees kernel indexes inputs within bounds and writes each output element once.
    pub unsafe fn apply_into<const NOUT: usize>(
        &self,
        inputs: &[&Array],
        outputs: &[(&[i32], Dtype); NOUT],
        grid: (i32, i32, i32),
        tg: (i32, i32, i32),
        tmpl: &[(&'static str, TArg)],
    ) -> Result<[Array; NOUT]> {
        let cfg = self.get_config(outputs, grid, tg, tmpl)?;
        let mut in_ptrs = [mlx_sys::mlx_array { ctx: std::ptr::null_mut() }; 12];
        debug_assert!(inputs.len() <= in_ptrs.len());
        for (i, a) in inputs.iter().enumerate() {
            in_ptrs[i] = a.as_ptr();
        }
        let s = stream();
        SCRATCH.with(|sc| {
            let mut sc = sc.borrow_mut();
            unsafe {
                check(
                    mlx_sys::mlx_vector_array_set_data(&mut sc.in_vec, in_ptrs.as_ptr(), inputs.len()),
                    "vector_array_set_data",
                )?;
                check(
                    mlx_sys::mlx_fast_metal_kernel_apply(&mut sc.out_vec, self.raw, sc.in_vec, cfg, s.as_ptr()),
                    "fast_metal_kernel_apply",
                )?;
                let mut res: [Option<Array>; NOUT] = [const { None }; NOUT];
                for i in 0..NOUT {
                    let mut arr = mlx_sys::mlx_array_new();
                    check(mlx_sys::mlx_vector_array_get(&mut arr, sc.out_vec, i), "vector_array_get")?;
                    res[i] = Some(wrap(arr));
                }
                Ok(res.map(|x| x.unwrap()))
            }
        })
    }
}
