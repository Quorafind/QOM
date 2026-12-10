//! Model discovery and user preferences persistence.
//!
//! Supports selecting any Qwen4 model folder or `.gguf` file directly from the UI,
//! remembering recently used models in `~/Library/Application Support/Qwen4 MLX/prefs.json`,
//! and CLI fallback scanning (`QWEN4_MODEL_DIR`, `~/models`, etc.).

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct AppPrefs {
    #[serde(default)]
    pub recent_models: Vec<PathBuf>,
    #[serde(default)]
    pub host: Option<String>,
    #[serde(default)]
    pub port: Option<u16>,
    #[serde(default)]
    pub draft: Option<usize>,
    #[serde(default)]
    pub effort: Option<String>,
    #[serde(default)]
    pub spec_mode: Option<String>,
    #[serde(default)]
    pub sam_draft: Option<usize>,
    #[serde(default)]
    pub cache_slots: Option<usize>,
    /// Cold NVMe SSD FlashKV budget in GB (0 = disabled, default = 4)
    #[serde(default)]
    pub ssd_cache_gb: Option<usize>,
    /// KV cache precision: "q8" (default) or "f16"
    #[serde(default)]
    pub kv_quant: Option<String>,
    /// Max context length guard (default: 32768)
    #[serde(default)]
    pub max_ctx: Option<usize>,
    /// Rows per page on the call log page (10 / 50 / 100 / 1000).
    #[serde(default)]
    pub log_page_size: Option<usize>,
}

impl AppPrefs {
    pub fn path() -> PathBuf {
        let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
        PathBuf::from(home).join("Library/Application Support/Qwen4 MLX/prefs.json")
    }

    pub fn load() -> Self {
        let p = Self::path();
        std::fs::read_to_string(&p)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }

    pub fn save(&self) {
        let p = Self::path();
        if let Some(parent) = p.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(json) = serde_json::to_string_pretty(self) {
            let _ = std::fs::write(p, json);
        }
    }

    pub fn remember_model(&mut self, model_path: &Path) {
        let canon = std::fs::canonicalize(model_path).unwrap_or_else(|_| model_path.to_path_buf());
        self.recent_models.retain(|p| {
            let pc = std::fs::canonicalize(p).unwrap_or_else(|_| p.clone());
            pc != canon
        });
        self.recent_models.insert(0, canon);
        self.recent_models.truncate(10);
        self.save();
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelFiles {
    pub dir: PathBuf,
    pub model: PathBuf,
    pub ngram: Option<PathBuf>,
    pub mmproj: Option<PathBuf>,
    pub dflash2: Option<PathBuf>,
    pub tokenizer: PathBuf,
    pub display_name: String,
    pub model_bytes: u64,
    pub ngram_bytes: u64,
}

fn find_dflash2_dir(dir: &Path) -> Option<PathBuf> {
    let is_valid = |p: &Path| p.join("config.json").is_file() && p.join("model.safetensors").is_file();
    for name in ["dflash2", "dflash", "Qwen4-35B-A3B-DFlash2", "Qwen4-35B-A3B-Dflash2"] {
        let cand = dir.join(name);
        if is_valid(&cand) {
            return Some(cand);
        }
    }
    if let Ok(rd) = std::fs::read_dir(dir) {
        for ent in rd.flatten() {
            let p = ent.path();
            if p.is_dir() {
                if let Some(n) = p.file_name().and_then(|s| s.to_str()) {
                    if n.to_ascii_lowercase().contains("dflash") && is_valid(&p) {
                        return Some(p);
                    }
                }
            }
        }
    }
    None
}

impl ModelFiles {
    /// Inspects a directory (or a `.gguf` file's parent directory) for a complete Qwen4 model set.
    pub fn from_path(path: &Path) -> Option<Self> {
        let dir = if path.is_file() { path.parent()?.to_path_buf() } else { path.to_path_buf() };
        if !dir.is_dir() {
            return None;
        }
        let model = if path.is_file()
            && path.extension().and_then(|e| e.to_str()) == Some("gguf")
            && !is_aux_gguf(path.file_name().and_then(|n| n.to_str()).unwrap_or(""))
        {
            path.to_path_buf()
        } else {
            find_in(&dir, |n| n.contains("IQ3_XXS") && n.ends_with("00001-of-00002.gguf"))
                .or_else(|| find_in(&dir, |n| n.ends_with(".gguf") && !is_aux_gguf(n)))?
        };
        let tokenizer = [dir.join("tokenizer/tokenizer.json"), dir.join("tokenizer.json")]
            .into_iter()
            .find(|p| p.is_file())?;
        let ngram = find_in(&dir.join("ngram"), |n| n.ends_with(".gguf"))
            .or_else(|| find_in(&dir, |n| n.ends_with("00002-of-00002.gguf")))
            .or_else(|| find_in(&dir, |n| n.ends_with(".gguf") && n.to_ascii_lowercase().contains("ngram")));
        let mmproj = find_in(&dir, |n| {
            let l = n.to_ascii_lowercase();
            l.starts_with("mmproj") && l.ends_with(".gguf")
        });
        let dflash2 = find_dflash2_dir(&dir);

        let display_name = model
            .file_stem()
            .and_then(|s| s.to_str())
            .map(|s| s.trim_end_matches("-00001-of-00002").to_string())
            .unwrap_or_else(|| "qwen4".to_string());
        let model_bytes = std::fs::metadata(&model).map(|m| m.len()).unwrap_or(0);
        let ngram_bytes = ngram.as_ref().and_then(|p| std::fs::metadata(p).ok()).map(|m| m.len()).unwrap_or(0);

        Some(Self { dir, model, ngram, mmproj, dflash2, tokenizer, display_name, model_bytes, ngram_bytes })
    }

    /// Resolves explicit CLI arguments or falls back to drop-in auto-discovery.
    pub fn resolve(
        model_dir: Option<&Path>,
        model: Option<&Path>,
        ngram: Option<&Path>,
        tokenizer: Option<&Path>,
    ) -> Result<Self> {
        if let Some(m) = model {
            let dir = model_dir
                .map(Path::to_path_buf)
                .or_else(|| m.parent().map(Path::to_path_buf))
                .unwrap_or_else(|| PathBuf::from("."));
            let tok = tokenizer
                .map(Path::to_path_buf)
                .or_else(|| {
                    [dir.join("tokenizer/tokenizer.json"), dir.join("tokenizer.json")]
                        .into_iter()
                        .find(|p| p.is_file())
                })
                .with_context(|| format!("tokenizer.json not found in {}", dir.display()))?;
            let ng = ngram
                .map(Path::to_path_buf)
                .or_else(|| find_in(&dir.join("ngram"), |n| n.ends_with(".gguf")))
                .or_else(|| find_in(&dir, |n| n.ends_with("00002-of-00002.gguf")));
            let display_name = m
                .file_stem()
                .and_then(|s| s.to_str())
                .map(|s| s.trim_end_matches("-00001-of-00002").to_string())
                .unwrap_or_else(|| "qwen4".to_string());
            let model_bytes = std::fs::metadata(m).map(|md| md.len()).unwrap_or(0);
            let ngram_bytes = ng.as_ref().and_then(|p| std::fs::metadata(p).ok()).map(|md| md.len()).unwrap_or(0);
            let mmproj = find_in(&dir, |n| {
                let l = n.to_ascii_lowercase();
                l.starts_with("mmproj") && l.ends_with(".gguf")
            });
            let dflash2 = find_dflash2_dir(&dir);
            return Ok(Self {
                dir,
                model: m.to_path_buf(),
                ngram: ng,
                mmproj,
                dflash2,
                tokenizer: tok,
                display_name,
                model_bytes,
                ngram_bytes,
            });
        }

        if let Some(dir) = model_dir {
            if let Some(mut f) = Self::from_path(dir) {
                if let Some(ng) = ngram {
                    f.ngram = Some(ng.to_path_buf());
                }
                if let Some(tk) = tokenizer {
                    f.tokenizer = tk.to_path_buf();
                }
                return Ok(f);
            }
            anyhow::bail!("no Qwen4 GGUF + tokenizer.json found in {}", dir.display());
        }

        let found = discover_all();
        found.into_iter().next().with_context(|| {
            let side = app_side_dir()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| default_home_model_dir().display().to_string());
            format!(
                "no Qwen4 model found. Place the model folder next to the app ({side}) or in {}",
                default_home_model_dir().display()
            )
        })
    }
}

fn is_aux_gguf(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("ngram") || lower.starts_with("mmproj") || lower.ends_with("00002-of-00002.gguf")
}

fn find_in(dir: &Path, pred: impl Fn(&str) -> bool) -> Option<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(&pred))
        .collect();
    v.sort();
    v.into_iter().next()
}

/// If running from `.../Foo.app/Contents/MacOS/bin`, returns `.../` (the folder containing `Foo.app`).
/// Otherwise returns the directory containing the executable.
pub fn app_side_dir() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let macos_dir = exe.parent()?;
    if macos_dir.file_name().and_then(|s| s.to_str()) == Some("MacOS") {
        let contents = macos_dir.parent()?;
        if contents.file_name().and_then(|s| s.to_str()) == Some("Contents") {
            let bundle = contents.parent()?;
            if bundle.extension().and_then(|s| s.to_str()) == Some("app") {
                return bundle.parent().map(Path::to_path_buf);
            }
        }
    }
    Some(macos_dir.to_path_buf())
}

/// If running inside `*.app/Contents/MacOS/bin`, returns `*.app/Contents/Resources`.
pub fn app_resources_dir() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let macos_dir = exe.parent()?;
    if macos_dir.file_name().and_then(|s| s.to_str()) == Some("MacOS") {
        let contents = macos_dir.parent()?;
        if contents.file_name().and_then(|s| s.to_str()) == Some("Contents") {
            let res = contents.join("Resources");
            if res.is_dir() {
                return Some(res);
            }
        }
    }
    None
}

pub fn default_home_model_dir() -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    PathBuf::from(home).join("models/Qwen4-35B-A3B-GSQ-RCO-GGUF")
}

/// Scans all standard drop-in locations in priority order and returns deduplicated discovered models.
pub fn discover_all() -> Vec<ModelFiles> {
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Ok(env_dir) = std::env::var("QWEN4_MODEL_DIR") {
        if !env_dir.trim().is_empty() {
            roots.push(PathBuf::from(env_dir));
        }
    }
    if let Some(side) = app_side_dir() {
        roots.push(side.clone());
        roots.push(side.join("models"));
    }
    if let Some(res) = app_resources_dir() {
        roots.push(res.join("model"));
        roots.push(res.join("models"));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(d) = exe.parent() {
            roots.push(d.to_path_buf());
            roots.push(d.join("models"));
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd.clone());
        roots.push(cwd.join("models"));
    }
    let home_model = default_home_model_dir();
    roots.push(home_model.clone());
    if let Some(home_models) = home_model.parent() {
        roots.push(home_models.to_path_buf());
    }

    let mut seen_models: HashSet<PathBuf> = HashSet::new();
    let mut out = Vec::new();
    let mut try_dir = |d: &Path| {
        if let Some(mf) = ModelFiles::from_path(d) {
            let canon = std::fs::canonicalize(&mf.model).unwrap_or_else(|_| mf.model.clone());
            if seen_models.insert(canon) {
                out.push(mf);
            }
        }
    };

    for root in &roots {
        if !root.is_dir() {
            continue;
        }
        try_dir(root);
        // Also scan 1-level subdirectories.
        if let Ok(entries) = std::fs::read_dir(root) {
            let mut subdirs: Vec<PathBuf> = entries
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.is_dir() && !p.extension().is_some_and(|ext| ext == "app"))
                .collect();
            subdirs.sort();
            for sub in subdirs {
                try_dir(&sub);
            }
        }
    }
    out
}

/// Returns recently selected models first, followed by any locally detected models (deduplicated).
pub fn known_models(prefs: &AppPrefs) -> Vec<ModelFiles> {
    let mut seen: HashSet<PathBuf> = HashSet::new();
    let mut out = Vec::new();
    for p in &prefs.recent_models {
        if let Some(mf) = ModelFiles::from_path(p) {
            let canon = std::fs::canonicalize(&mf.model).unwrap_or_else(|_| mf.model.clone());
            if seen.insert(canon) {
                out.push(mf);
            }
        }
    }
    for mf in discover_all() {
        let canon = std::fs::canonicalize(&mf.model).unwrap_or_else(|_| mf.model.clone());
        if seen.insert(canon) {
            out.push(mf);
        }
    }
    out
}
