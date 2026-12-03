use candle_core::{Device, Result, Tensor, D};
use candle_nn::{embedding, linear_no_bias, ops, Module, VarBuilder};
use serde::{Deserialize, Serialize};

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

    fn forward(&self, x: &Tensor, mask: &Tensor) -> Result<Tensor> {
        let (b, t, c) = x.dims3()?;
        let split = |i: usize| -> Result<Tensor> {
            self.qkv
                .forward(x)?
                .narrow(D::Minus1, i * c, c)?
                .reshape((b, t, self.n_head, self.head_dim))?
                .transpose(1, 2)?
                .contiguous()
        };
        let q = split(0)?;
        let k = split(1)?;
        let v = split(2)?;
        let att = q
            .matmul(&k.t()?)?
            .affine(1.0 / (self.head_dim as f64).sqrt(), 0.0)?;
        let att = att.broadcast_add(mask)?;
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
    eps: f64,
}

impl Block {
    fn new(cfg: &ModelConfig, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            attn: Attention::new(cfg.n_embd, cfg.n_head, vb.pp("attn"))?,
            mlp: Mlp::new(cfg.n_embd, vb.pp("mlp"))?,
            ln1: vb.get((cfg.n_embd,), "ln1")?,
            ln2: vb.get((cfg.n_embd,), "ln2")?,
            eps: 1e-5,
        })
    }

    fn forward(&self, x: &Tensor, mask: &Tensor) -> Result<Tensor> {
        let h = rms_norm(x, &self.ln1, self.eps)?;
        let x = (x + self.attn.forward(&h, mask)?)?;
        let h = rms_norm(&x, &self.ln2, self.eps)?;
        x + self.mlp.forward(&h)?
    }
}

pub struct Model {
    tok_emb: candle_nn::Embedding,
    pos_emb: candle_nn::Embedding,
    blocks: Vec<Block>,
    ln_f: Tensor,
    lm_head: candle_nn::Linear,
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
        })
    }

    fn causal_mask(t: usize, dev: &Device) -> Result<Tensor> {
        let data: Vec<f32> = (0..t)
            .flat_map(|i| (0..t).map(move |j| if j <= i { 0.0 } else { f32::NEG_INFINITY }))
            .collect();
        Tensor::from_vec(data, (t, t), dev)
    }

    pub fn forward(&self, idx: &Tensor) -> Result<Tensor> {
        let (_, t) = idx.dims2()?;
        let mask = Self::causal_mask(t, idx.device())?;
        let pos = self
            .pos_emb
            .forward(&Tensor::arange(0u32, t as u32, idx.device())?)?;
        let mut h = self.tok_emb.forward(idx)?.broadcast_add(&pos)?;
        for block in &self.blocks {
            h = block.forward(&h, &mask)?;
        }
        let h = rms_norm(&h, &self.ln_f, 1e-5)?;
        self.lm_head.forward(&h)
    }
}
