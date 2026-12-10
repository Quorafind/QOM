//! The multi-token-prediction head: one QSA block fed by [enorm(emb(x_q)) ; hnorm(h_{q-1})] per
//! hyper-connection stream, at MTP position q. Its own residual output is the next draft step's h.

use anyhow::{Context, Result};
use mlx_rs::{Array, ops};

use crate::kernels::quant::qmatmul;
use crate::model::cache::MtpCache;
use crate::model::weights::Mixer;
use crate::model::{Logits, Model};
use crate::mx::{concat, reshape, rms_norm, slice};

impl Model {
    /// Runs the MTP block on `tokens` (x_q) paired with `h_prev` ([T, hc*D], h_{q-1}) at MTP
    /// positions cache.pos.. . Returns (logits, h_out [T, hc*D]).
    pub fn mtp_forward(&self, cache: &mut MtpCache, tokens: &[u32], h_prev: &Array, want: Logits) -> Result<(Option<Array>, Array)> {
        let mtp = self.mtp.as_ref().context("model loaded without the MTP head")?;
        let cfg = &self.cfg;
        let t = tokens.len() as i32;
        let hc = cfg.hc as i32;
        let d = cfg.n_embd as i32;

        let h_norm = reshape(&rms_norm(h_prev, Some(&mtp.hnorm), cfg.eps)?, &[t, hc, d])?;
        let e = rms_norm(&self.embed(tokens)?, Some(&mtp.enorm), cfg.eps)?;
        let e = ops::broadcast_to(&reshape(&e, &[t, 1, d])?, &[t, hc, d])?;
        let eh = reshape(&concat(&[&e, &h_norm], 2)?, &[t * hc, 2 * d])?;
        let res = reshape(&qmatmul(&mtp.eh_proj, &eh)?, &[t, hc, d])?;

        let layer = &mtp.layer;
        let (cur, inject) = self.hc_mix(&layer.attn_mix, &res)?;
        let Mixer::Attn(a) = &layer.mixer else { anyhow::bail!("MTP layer is not an attention layer") };
        let pos0 = cache.pos;
        let cur = self.attn(a, &mut cache.attn, &cur, pos0)?;
        let li1 = inject.as_ref().unwrap();
        let off1 = li1.shape()[1] - res.shape()[1];
        let (res, ffn_xn) = crate::kernels::fused::hc_combine_norm(&res, &cur, li1, off1, &layer.ffn_mix.norm, cfg.eps)?;
        let (cur, inject) = self.hc_mix_from_xn(&layer.ffn_mix, &ffn_xn)?;
        let (down, mw, sh, shg, goff) = self.moe_parts(&layer.moe, &cur)?;
        let li2 = inject.as_ref().unwrap();
        let off2 = li2.shape()[1] - res.shape()[1];
        let (res, head_xn) = if want == Logits::All || (want == Logits::Last && t == 1) {
            let (r, xn) = crate::kernels::fused::hc_combine_moe_norm(
                &res, &down, &mw, &sh, &shg, goff, li2, off2, &mtp.head_mix.norm, cfg.eps,
            )?;
            (r, Some(xn))
        } else {
            (crate::kernels::fused::hc_combine_moe(&res, &down, &mw, &sh, &shg, goff, li2, off2)?, None)
        };
        cache.pos = pos0 + tokens.len();

        let h_out = reshape(&res, &[t, hc * d])?;
        let logits = match want {
            Logits::None => None,
            Logits::Last => {
                if t == 1 {
                    Some(self.head_from_xn(&mtp.head_mix, head_xn.as_ref().unwrap())?)
                } else {
                    Some(self.head(&mtp.head_mix, &slice(&res, 0, t - 1, t)?)?)
                }
            }
            Logits::All => Some(self.head_from_xn(&mtp.head_mix, head_xn.as_ref().unwrap())?),
        };
        Ok((logits, h_out))
    }
}
