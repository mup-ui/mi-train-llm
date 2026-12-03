use candle_core::{Device, Result, Tensor, D};
use candle_nn::{embedding, linear_no_bias, ops, Module, VarBuilder};
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::collections::HashMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    pub n_layer: usize,
    pub n_head: usize,
    pub n_embd: usize,
    pub block_size: usize,
    pub vocab_size: usize,
}

fn rms_norm(x: &Tensor, w: &Tensor, eps: f64) -> Result<Tensor> {
    let var = x.sqr()?.mean_keepdim(D::Minus1)?;
    let normed = x.broadcast_div(&(var + eps)?.sqrt()?)?;
    normed.broadcast_mul(w)
}

#[derive(Default)]
pub struct LayerCache {
    pub k: Option<Tensor>,
    pub v: Option<Tensor>,
}

#[derive(Default)]
pub struct Cache {
    pub layers: Vec<LayerCache>,
}

struct Attention {
    qkv: candle_nn::Linear,
    proj: candle_nn::Linear,
    n_head: usize,
    head_dim: usize,
}

impl Attention {
    fn new(n_embd: usize, n_head: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            qkv: linear_no_bias(n_embd, 3 * n_embd, vb.pp("qkv"))?,
            proj: linear_no_bias(n_embd, n_embd, vb.pp("proj"))?,
            n_head,
            head_dim: n_embd / n_head,
        })
    }

    fn split(&self, x: &Tensor, b: usize, t: usize, c: usize, i: usize) -> Result<Tensor> {
        self.qkv
            .forward(x)?
            .narrow(D::Minus1, i * c, c)?
            .reshape((b, t, self.n_head, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()
    }

    fn forward(
        &self,
        x: &Tensor,
        mask: Option<&Tensor>,
        cache: Option<&mut LayerCache>,
    ) -> Result<Tensor> {
        let (b, t, c) = x.dims3()?;
        let q = self.split(x, b, t, c, 0)?;
        let mut k = self.split(x, b, t, c, 1)?;
        let mut v = self.split(x, b, t, c, 2)?;
        if let Some(lc) = cache {
            if let (Some(old_k), Some(old_v)) = (&lc.k, &lc.v) {
                k = Tensor::cat(&[old_k, &k], 2)?;
                v = Tensor::cat(&[old_v, &v], 2)?;
            }
            lc.k = Some(k.clone());
            lc.v = Some(v.clone());
        }
        let att = q
            .matmul(&k.t()?)?
            .affine(1.0 / (self.head_dim as f64).sqrt(), 0.0)?;
        let att = match mask {
            Some(m) => att.broadcast_add(m)?,
            None => att,
        };
        let att = ops::softmax(&att, D::Minus1)?;
        let y = att.matmul(&v)?.transpose(1, 2)?.reshape((b, t, c))?;
        self.proj.forward(&y)
    }
}

struct Mlp {
    fc: candle_nn::Linear,
    proj: candle_nn::Linear,
}

impl Mlp {
    fn new(n_embd: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            fc: linear_no_bias(n_embd, 4 * n_embd, vb.pp("fc"))?,
            proj: linear_no_bias(4 * n_embd, n_embd, vb.pp("proj"))?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.proj.forward(&self.fc.forward(x)?.silu()?)
    }
}

struct Block {
    attn: Attention,
    mlp: Mlp,
    ln1: Tensor,
    ln2: Tensor,
}

impl Block {
    fn new(cfg: &ModelConfig, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            attn: Attention::new(cfg.n_embd, cfg.n_head, vb.pp("attn"))?,
            mlp: Mlp::new(cfg.n_embd, vb.pp("mlp"))?,
            ln1: vb.get((cfg.n_embd,), "ln1")?,
            ln2: vb.get((cfg.n_embd,), "ln2")?,
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        mask: Option<&Tensor>,
        cache: Option<&mut LayerCache>,
    ) -> Result<Tensor> {
        let h = rms_norm(x, &self.ln1, 1e-5)?;
        let x = match cache {
            Some(lc) => (x + self.attn.forward(&h, mask, Some(lc))?)?,
            None => (x + self.attn.forward(&h, mask, None)?)?,
        };
        let h = rms_norm(&x, &self.ln2, 1e-5)?;
        x + self.mlp.forward(&h)?
    }
}

pub struct Model {
    tok_emb: candle_nn::Embedding,
    pos_emb: candle_nn::Embedding,
    blocks: Vec<Block>,
    ln_f: Tensor,
    lm_head: candle_nn::Linear,
    cfg: ModelConfig,
    masks: RefCell<HashMap<usize, Tensor>>,
}

impl Model {
    pub fn new(cfg: ModelConfig, vb: VarBuilder) -> Result<Self> {
        let tok_emb = embedding(cfg.vocab_size, cfg.n_embd, vb.pp("tok_emb"))?;
        let pos_emb = embedding(cfg.block_size, cfg.n_embd, vb.pp("pos_emb"))?;
        let blocks = (0..cfg.n_layer)
            .map(|i| Block::new(&cfg, vb.pp(format!("h{i}"))))
            .collect::<Result<Vec<_>>>()?;
        let ln_f = vb.get((cfg.n_embd,), "ln_f")?;
        let lm_head = linear_no_bias(cfg.n_embd, cfg.vocab_size, vb.pp("lm_head"))?;
        Ok(Self {
            tok_emb,
            pos_emb,
            blocks,
            ln_f,
            lm_head,
            cfg,
            masks: RefCell::new(HashMap::new()),
        })
    }

    pub fn config(&self) -> &ModelConfig {
        &self.cfg
    }

    pub fn new_cache(&self) -> Cache {
        Cache {
            layers: (0..self.cfg.n_layer)
                .map(|_| LayerCache::default())
                .collect(),
        }
    }

    fn mask(&self, t: usize, dev: &Device) -> Result<Tensor> {
        if let Some(m) = self.masks.borrow().get(&t) {
            return Ok(m.clone());
        }
        let data: Vec<f32> = (0..t)
            .flat_map(|i| (0..t).map(move |j| if j <= i { 0.0 } else { f32::NEG_INFINITY }))
            .collect();
        let m = Tensor::from_vec(data, (t, t), dev)?;
        self.masks.borrow_mut().insert(t, m.clone());
        Ok(m)
    }

    fn embed(&self, idx: &Tensor) -> Result<Tensor> {
        let (_, t) = idx.dims2()?;
        let pos = self
            .pos_emb
            .forward(&Tensor::arange(0u32, t as u32, idx.device())?)?;
        self.tok_emb.forward(idx)?.broadcast_add(&pos)
    }

    pub fn forward(&self, idx: &Tensor) -> Result<Tensor> {
        let (_, t) = idx.dims2()?;
        let mask = self.mask(t, idx.device())?;
        let mut h = self.embed(idx)?;
        for block in &self.blocks {
            h = block.forward(&h, Some(&mask), None)?;
        }
        let h = rms_norm(&h, &self.ln_f, 1e-5)?;
        self.lm_head.forward(&h)
    }

    pub fn prefill(&self, idx: &Tensor, cache: &mut Cache) -> Result<Tensor> {
        let (_, t) = idx.dims2()?;
        let mask = self.mask(t, idx.device())?;
        let mut h = self.embed(idx)?;
        for (block, lc) in self.blocks.iter().zip(cache.layers.iter_mut()) {
            h = block.forward(&h, Some(&mask), Some(lc))?;
        }
        let h = rms_norm(&h, &self.ln_f, 1e-5)?;
        self.lm_head.forward(&h)
    }

    pub fn step(&self, token: u32, cache: &mut Cache) -> Result<Tensor> {
        let dev = self.tok_emb.embeddings().device();
        let past = cache
            .layers
            .first()
            .and_then(|lc| lc.k.as_ref())
            .map(|k| k.dims()[2])
            .unwrap_or(0);
        let idx = Tensor::from_vec(vec![token], (1, 1), dev)?;
        let pos = self
            .pos_emb
            .forward(&Tensor::from_vec(vec![past as u32], (1, 1), dev)?)?;
        let mut h = self.tok_emb.forward(&idx)?.broadcast_add(&pos)?;
        for (block, lc) in self.blocks.iter().zip(cache.layers.iter_mut()) {
            h = block.forward(&h, None, Some(lc))?;
        }
        let h = rms_norm(&h, &self.ln_f, 1e-5)?;
        self.lm_head.forward(&h)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_json_round_trip() {
        let cfg = ModelConfig {
            n_layer: 2,
            n_head: 2,
            n_embd: 64,
            block_size: 48,
            vocab_size: 38,
        };
        let s = serde_json::to_string(&cfg).unwrap();
        let back: ModelConfig = serde_json::from_str(&s).unwrap();
        assert_eq!(back.vocab_size, 38);
    }
}
