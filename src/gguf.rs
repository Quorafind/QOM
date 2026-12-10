//! Minimal GGUF v3 reader: metadata, tensor directory, and an mmap of the file.

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use memmap2::Mmap;

use crate::quant::GgmlType;

#[derive(Debug, Clone)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    Arr(Vec<Value>),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        Some(match *self {
            Value::U8(v) => v as u64,
            Value::I8(v) => v as u64,
            Value::U16(v) => v as u64,
            Value::I16(v) => v as u64,
            Value::U32(v) => v as u64,
            Value::I32(v) => v as u64,
            Value::U64(v) => v,
            Value::I64(v) => v as u64,
            Value::Bool(v) => v as u64,
            _ => return None,
        })
    }
    pub fn as_f64(&self) -> Option<f64> {
        Some(match *self {
            Value::F32(v) => v as f64,
            Value::F64(v) => v,
            _ => return self.as_u64().map(|v| v as f64),
        })
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_arr(&self) -> Option<&[Value]> {
        match self {
            Value::Arr(a) => Some(a),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// ggml order: dims[0] is the contiguous (input) dimension.
    pub dims: Vec<u64>,
    pub ty: GgmlType,
    /// Absolute byte offset in the file.
    pub offset: u64,
    pub nbytes: u64,
}

impl TensorInfo {
    pub fn n_elements(&self) -> u64 {
        self.dims.iter().product()
    }
}

pub struct GgufFile {
    pub path: PathBuf,
    pub meta: HashMap<String, Value>,
    pub tensors: HashMap<String, TensorInfo>,
    pub mmap: Mmap,
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        ensure!(self.pos + n <= self.buf.len(), "GGUF header truncated");
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<String> {
        let n = self.u64()? as usize;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    fn value(&mut self, ty: u32) -> Result<Value> {
        Ok(match ty {
            0 => Value::U8(self.take(1)?[0]),
            1 => Value::I8(self.take(1)?[0] as i8),
            2 => Value::U16(u16::from_le_bytes(self.take(2)?.try_into().unwrap())),
            3 => Value::I16(i16::from_le_bytes(self.take(2)?.try_into().unwrap())),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(self.u32()? as i32),
            6 => Value::F32(f32::from_le_bytes(self.take(4)?.try_into().unwrap())),
            7 => Value::Bool(self.take(1)?[0] != 0),
            8 => Value::Str(self.string()?),
            9 => {
                let et = self.u32()?;
                let n = self.u64()? as usize;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.value(et)?);
                }
                Value::Arr(v)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.u64()? as i64),
            12 => Value::F64(f64::from_le_bytes(self.take(8)?.try_into().unwrap())),
            t => bail!("unknown GGUF value type {t}"),
        })
    }
}

impl GgufFile {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        // SAFETY: the file is opened read-only; we never write through the map.
        let mmap = unsafe { Mmap::map(&file)? };
        let mut r = Reader { buf: &mmap, pos: 0 };
        ensure!(r.take(4)? == b"GGUF", "{} is not a GGUF file", path.display());
        let version = r.u32()?;
        ensure!(version >= 2, "unsupported GGUF version {version}");
        let n_tensors = r.u64()? as usize;
        let n_kv = r.u64()? as usize;
        let mut meta = HashMap::new();
        for _ in 0..n_kv {
            let k = r.string()?;
            let t = r.u32()?;
            let v = r.value(t)?;
            meta.insert(k, v);
        }
        let mut infos = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = r.string()?;
            let nd = r.u32()? as usize;
            let mut dims = Vec::with_capacity(nd);
            for _ in 0..nd {
                dims.push(r.u64()?);
            }
            let ty = GgmlType::from_id(r.u32()?)
                .with_context(|| format!("tensor {name} has an unsupported ggml type"))?;
            let off = r.u64()?;
            infos.push((name, dims, ty, off));
        }
        let align = meta
            .get("general.alignment")
            .and_then(|v| v.as_u64())
            .unwrap_or(32) as usize;
        let data_start = r.pos.div_ceil(align) * align;
        let mut tensors = HashMap::new();
        for (name, dims, ty, off) in infos {
            let n: u64 = dims.iter().product();
            let nbytes = ty.row_bytes(n as usize) as u64;
            let offset = data_start as u64 + off;
            ensure!(
                offset + nbytes <= mmap.len() as u64,
                "tensor {name} extends past the end of {}",
                path.display()
            );
            tensors.insert(name.clone(), TensorInfo { name, dims, ty, offset, nbytes });
        }
        #[cfg(unix)]
        unsafe {
            libc::madvise(mmap.as_ptr() as *mut _, mmap.len(), libc::MADV_RANDOM);
        }
        Ok(Self { path: path.to_path_buf(), meta, tensors, mmap })
    }

    pub fn bytes(&self, t: &TensorInfo) -> &[u8] {
        &self.mmap[t.offset as usize..(t.offset + t.nbytes) as usize]
    }

    /// A reader for one-time loads that bypasses the page cache.
    pub fn uncached(&self) -> Result<UncachedReader> {
        UncachedReader::open(&self.path)
    }

    pub fn tensor(&self, name: &str) -> Result<&TensorInfo> {
        self.tensors
            .get(name)
            .with_context(|| format!("tensor {name} not found in {}", self.path.display()))
    }

    pub fn get(&self, key: &str) -> Result<&Value> {
        self.meta.get(key).with_context(|| format!("GGUF key {key} missing"))
    }
    pub fn u64(&self, key: &str) -> Result<u64> {
        self.get(key)?.as_u64().with_context(|| format!("GGUF key {key} is not an integer"))
    }
    pub fn u64_or(&self, key: &str, d: u64) -> u64 {
        self.meta.get(key).and_then(|v| v.as_u64()).unwrap_or(d)
    }
    pub fn f64(&self, key: &str) -> Result<f64> {
        self.get(key)?.as_f64().with_context(|| format!("GGUF key {key} is not a number"))
    }
    pub fn f64_or(&self, key: &str, d: f64) -> f64 {
        self.meta.get(key).and_then(|v| v.as_f64()).unwrap_or(d)
    }
    pub fn str(&self, key: &str) -> Result<&str> {
        self.get(key)?.as_str().with_context(|| format!("GGUF key {key} is not a string"))
    }
    pub fn u64_arr(&self, key: &str) -> Result<Vec<u64>> {
        let a = self.get(key)?.as_arr().with_context(|| format!("GGUF key {key} is not an array"))?;
        a.iter()
            .map(|v| v.as_u64().with_context(|| format!("GGUF key {key} has a non-integer entry")))
            .collect()
    }
}

/// Reads tensors without caching the file (`F_NOCACHE`). Copying the weights out of the mmap
/// would leave the whole file in the page cache next to the copy: twice the model's size, enough
/// to push a 32 GB machine into compressing and swapping.
pub struct UncachedReader {
    file: File,
}

impl UncachedReader {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        #[cfg(target_os = "macos")]
        // SAFETY: fcntl on a file descriptor we own; F_NOCACHE only changes caching.
        unsafe {
            use std::os::fd::AsRawFd;
            libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1);
        }
        Ok(Self { file })
    }

    pub fn read(&self, t: &TensorInfo) -> Result<Vec<u8>> {
        use std::os::unix::fs::FileExt;
        let mut buf = vec![0u8; t.nbytes as usize];
        self.file.read_exact_at(&mut buf, t.offset).with_context(|| format!("reading tensor {}", t.name))?;
        Ok(buf)
    }
}
