use crate::data::{Rng, Vocab};
use crate::model::{Model, ModelConfig};
use candle_core::{DType, Device, Tensor};
use candle_nn::{VarBuilder, VarMap};
use std::path::{Path, PathBuf};

pub struct GenOptions {
    pub temperature: f64,
    pub max_tokens: usize,
    pub seed: u64,
}

pub struct Generator {
    model: Model,
    vocab: Vocab,
    device: Device,
    block_size: usize,
}

pub fn find_runs(runs_dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(runs_dir) else {
        return vec![];
    };
    let mut runs: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir() && p.join("model.safetensors").exists())
        .collect();
    runs.sort();
    runs
}

pub fn newest_run(runs_dir: &Path) -> Option<PathBuf> {
    find_runs(runs_dir).into_iter().next_back()
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, String> {
    let data = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_str(&data).map_err(|e| format!("{}: {e}", path.display()))
}

pub fn save_run(
    run_dir: &Path,
    varmap: &VarMap,
    cfg: &ModelConfig,
    vocab: &Vocab,
) -> Result<(), String> {
    varmap
        .save(run_dir.join("model.safetensors"))
        .map_err(|e| format!("saving weights: {e}"))?;
    std::fs::write(
        run_dir.join("config.json"),
        serde_json::to_string_pretty(cfg).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    std::fs::write(
        run_dir.join("vocab.json"),
        serde_json::to_string_pretty(&vocab.chars).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    Ok(())
}

impl Generator {
    pub fn load(run_dir: &Path) -> Result<Self, String> {
        let cfg: ModelConfig = read_json(&run_dir.join("config.json"))?;
        let chars: Vec<char> = read_json(&run_dir.join("vocab.json"))?;
        let device = Device::Cpu;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        let model = Model::new(cfg.clone(), vb).map_err(|e| format!("building model: {e}"))?;
        let mut varmap = varmap;
        varmap
            .load(run_dir.join("model.safetensors"))
            .map_err(|e| format!("loading weights: {e}"))?;
        Ok(Self {
            model,
            vocab: Vocab::from_chars(chars),
            device,
            block_size: cfg.block_size,
        })
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    pub fn complete(
        &mut self,
        prompt: &str,
        opts: &GenOptions,
        mut on_char: impl FnMut(char) -> bool,
    ) -> Result<String, String> {
        let mut rng = Rng::new(opts.seed);
        let mut tokens = self.vocab.encode(prompt);
        if tokens.is_empty() {
            tokens.push(0);
        }
        let mut reply = String::new();
        for _ in 0..opts.max_tokens {
            let start = tokens.len().saturating_sub(self.block_size);
            let ctx = &tokens[start..];
            let idx = Tensor::from_vec(ctx.to_vec(), (1, ctx.len()), &self.device)
                .map_err(|e| format!("input: {e}"))?;
            let logits = self
                .model
                .forward(&idx)
                .map_err(|e| format!("forward: {e}"))?;
            let last = logits
                .narrow(1, ctx.len() - 1, 1)
                .and_then(|t| t.squeeze(1))
                .and_then(|t| t.squeeze(0))
                .and_then(|t| t.to_vec1::<f32>())
                .map_err(|e| format!("logits: {e}"))?;
            let next = sample(&last, opts.temperature, &mut rng);
            let c = self.vocab.decode(next as u32);
            tokens.push(next as u32);
            reply.push(c);
            if reply.ends_with("\nAssistant") {
                reply.truncate(reply.len() - "\nAssistant".len());
                break;
            }
            if reply.ends_with("\nUser") {
                reply.truncate(reply.len() - "\nUser".len());
                break;
            }
            if !on_char(c) {
                break;
            }
        }
        Ok(reply.trim_end().to_string())
    }
}

fn sample(logits: &[f32], temperature: f64, rng: &mut Rng) -> usize {
    if temperature < 0.05 {
        let mut best = 0;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best = i;
            }
        }
        return best;
    }
    let t = temperature as f32;
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&l| ((l - max) / t).exp()).collect();
    let sum: f32 = exps.iter().sum();
    let mut r = rng.next_f32() * sum;
    for (i, e) in exps.iter().enumerate() {
        r -= e;
        if r <= 0.0 {
            return i;
        }
    }
    logits.len().saturating_sub(1)
}
