//! Token sampling on the host (the logits row is copied once per step; 248k floats ≈ 1 MB).

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

#[derive(Clone, Debug)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub seed: Option<u64>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        // the model card's defaults for thinking mode
        Self { temperature: 1.0, top_p: 0.95, top_k: 20, min_p: 0.0, presence_penalty: 0.0, seed: None }
    }
}

pub struct Sampler {
    pub p: SamplingParams,
    rng: StdRng,
    idx: Vec<u32>,
}

impl Sampler {
    pub fn new(p: SamplingParams) -> Self {
        let rng = match p.seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => StdRng::from_os_rng(),
        };
        Self { p, rng, idx: Vec::new() }
    }

    pub fn is_greedy(&self) -> bool {
        self.p.temperature <= 0.0 || self.p.top_k == 1
    }

    /// Samples one token from a logits row. `seen` feeds the presence penalty.
    pub fn sample(&mut self, logits: &[f32], seen: &[u32]) -> u32 {
        if self.is_greedy() && self.p.presence_penalty == 0.0 {
            return argmax(logits);
        }
        let mut l: Vec<f32>;
        let logits = if self.p.presence_penalty != 0.0 && !seen.is_empty() {
            l = logits.to_vec();
            let mut mark = std::collections::HashSet::new();
            for &t in seen {
                if mark.insert(t) && (t as usize) < l.len() {
                    l[t as usize] -= self.p.presence_penalty;
                }
            }
            &l[..]
        } else {
            logits
        };
        if self.is_greedy() {
            return argmax(logits);
        }
        // top-k candidates (partial sort)
        let k = if self.p.top_k == 0 { logits.len() } else { self.p.top_k.min(logits.len()) };
        self.idx.clear();
        self.idx.extend(0..logits.len() as u32);
        if k < logits.len() {
            self.idx.select_nth_unstable_by(k - 1, |&a, &b| logits[b as usize].total_cmp(&logits[a as usize]));
            self.idx.truncate(k);
        }
        self.idx.sort_unstable_by(|&a, &b| logits[b as usize].total_cmp(&logits[a as usize]));
        let inv_t = 1.0 / self.p.temperature;
        let maxl = logits[self.idx[0] as usize];
        let mut probs: Vec<f32> = self.idx.iter().map(|&i| ((logits[i as usize] - maxl) * inv_t).exp()).collect();
        let sum: f32 = probs.iter().sum();
        probs.iter_mut().for_each(|p| *p /= sum);
        // min-p, then top-p
        let mut n = probs.len();
        if self.p.min_p > 0.0 {
            let thr = probs[0] * self.p.min_p;
            n = probs.iter().take_while(|&&p| p >= thr).count().max(1);
        }
        if self.p.top_p < 1.0 {
            let mut acc = 0.0;
            let mut m = 0;
            for &p in &probs[..n] {
                acc += p;
                m += 1;
                if acc >= self.p.top_p {
                    break;
                }
            }
            n = m.max(1);
        }
        let total: f32 = probs[..n].iter().sum();
        let mut r = self.rng.random::<f32>() * total;
        for i in 0..n {
            r -= probs[i];
            if r <= 0.0 {
                return self.idx[i];
            }
        }
        self.idx[n - 1]
    }
}

pub fn argmax(x: &[f32]) -> u32 {
    let mut best = 0;
    let mut bv = f32::NEG_INFINITY;
    for (i, &v) in x.iter().enumerate() {
        if v > bv {
            bv = v;
            best = i;
        }
    }
    best as u32
}
