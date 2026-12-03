use crate::data::{Rng, Vocab};
use crate::model::{Model, ModelConfig};
use crate::plugin::Plugin;
use candle_core::{DType, Device, Tensor};
use candle_nn::optim::{AdamW, Optimizer, ParamsAdamW};
use candle_nn::{VarBuilder, VarMap};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub struct GenOptions {
    pub temperature: f64,
    pub max_tokens: usize,
    pub seed: u64,
}

#[derive(Serialize, Deserialize, Default)]
pub struct Knowledge {
    pub entries: Vec<KnowledgeEntry>,
}

#[derive(Serialize, Deserialize)]
pub struct KnowledgeEntry {
    pub snapshot: String,
    pub text: String,
    pub steps: u32,
}

pub struct Generator {
    run_dir: PathBuf,
    model: Model,
    vocab: Vocab,
    device: Device,
    varmap: VarMap,
    plugin: Option<Plugin>,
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

fn knowledge_path(run_dir: &Path) -> PathBuf {
    run_dir.join("knowledge.json")
}

fn load_knowledge(run_dir: &Path) -> Knowledge {
    read_json(&knowledge_path(run_dir)).unwrap_or_default()
}

fn save_knowledge(run_dir: &Path, k: &Knowledge) -> Result<(), String> {
    std::fs::write(
        knowledge_path(run_dir),
        serde_json::to_string_pretty(k).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())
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
        let plugin = Plugin::load(run_dir, cfg.vocab_size)?;
        Ok(Self {
            run_dir: run_dir.to_path_buf(),
            model,
            vocab: Vocab::from_chars(chars),
            device,
            varmap,
            plugin,
            block_size: cfg.block_size,
        })
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    fn encode(&mut self, text: &str) -> Result<Vec<u32>, String> {
        match self.plugin.as_mut() {
            Some(p) if p.custom_tokenizer() => p.tokenize(text, self.vocab.chars.len()),
            _ => Ok(self.vocab.encode(text)),
        }
    }

    fn decode(&mut self, id: u32) -> Result<String, String> {
        match self.plugin.as_mut() {
            Some(p) if p.custom_detokenizer() => p.detokenize(&[id]),
            _ => Ok(self.vocab.decode(id).to_string()),
        }
    }

    pub fn on_turn(&mut self, user: &str) -> Result<(), String> {
        match self.plugin.as_mut() {
            Some(p) => p.on_turn(user),
            None => Ok(()),
        }
    }

    pub fn complete(
        &mut self,
        prompt: &str,
        opts: &GenOptions,
        mut on_chunk: impl FnMut(&str) -> bool,
    ) -> Result<String, String> {
        let mut rng = Rng::new(opts.seed);
        let mut tokens = self.encode(prompt)?;
        if tokens.is_empty() {
            tokens.push(0);
        }
        if tokens.len() > self.block_size {
            let start = tokens.len() - self.block_size;
            tokens.drain(..start);
        }
        let mut cache = self.model.new_cache();
        let idx = Tensor::from_vec(tokens.clone(), (1, tokens.len()), &self.device)
            .map_err(|e| format!("input: {e}"))?;
        let mut logits = self
            .model
            .prefill(&idx, &mut cache)
            .and_then(|l| l.narrow(1, tokens.len() - 1, 1))
            .and_then(|l| l.squeeze(1))
            .and_then(|l| l.squeeze(0))
            .and_then(|l| l.to_vec1::<f32>())
            .map_err(|e| format!("forward: {e}"))?;

        let stride = (self.block_size / 4).max(1);
        let mut cache_len = tokens.len();
        let mut reply = String::new();
        for _ in 0..opts.max_tokens {
            if let Some(p) = self.plugin.as_mut() {
                logits = p.filter_logits(&logits)?;
            }
            let next = sample(&logits, opts.temperature, &mut rng);
            tokens.push(next as u32);
            let chunk = self.decode(next as u32)?;
            reply.push_str(&chunk);
            if reply.ends_with("\nAssistant") {
                reply.truncate(reply.len() - "\nAssistant".len());
                break;
            }
            if reply.ends_with("\nUser") {
                reply.truncate(reply.len() - "\nUser".len());
                break;
            }
            if !on_chunk(&chunk) {
                break;
            }
            if cache_len + 1 > self.block_size {
                let window_len = (self.block_size - stride).max(1);
                let start = tokens.len() - window_len;
                let window = tokens[start..].to_vec();
                cache = self.model.new_cache();
                let idx = Tensor::from_vec(window, (1, window_len), &self.device)
                    .map_err(|e| format!("input: {e}"))?;
                logits = self
                    .model
                    .prefill(&idx, &mut cache)
                    .and_then(|l| l.narrow(1, window_len - 1, 1))
                    .and_then(|l| l.squeeze(1))
                    .and_then(|l| l.squeeze(0))
                    .and_then(|l| l.to_vec1::<f32>())
                    .map_err(|e| format!("forward: {e}"))?;
                cache_len = window_len;
            } else {
                logits = self
                    .model
                    .step(next as u32, &mut cache)
                    .and_then(|l| l.squeeze(0))
                    .and_then(|l| l.squeeze(0))
                    .and_then(|l| l.to_vec1::<f32>())
                    .map_err(|e| format!("forward: {e}"))?;
                cache_len += 1;
            }
        }
        Ok(reply.trim_end().to_string())
    }

    fn snapshot(&self) -> Result<PathBuf, String> {
        let knowledge = load_knowledge(&self.run_dir);
        let dir = self.run_dir.join("snapshots");
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let path = dir.join(format!("{:06}.safetensors", knowledge.entries.len() + 1));
        self.varmap
            .save(&path)
            .map_err(|e| format!("snapshot: {e}"))?;
        Ok(path)
    }

    pub fn teach(
        &mut self,
        text: &str,
        steps: u32,
        lr: f64,
        seed: u64,
        mut on_progress: impl FnMut(u32, u32, f32) -> bool,
    ) -> Result<(), String> {
        let text = text.trim();
        if text.is_empty() {
            return Err("nothing to teach (empty text)".into());
        }
        let snapshot = self.snapshot()?;
        let knowledge_tokens = self.vocab.encode(text);
        let replay_path = self.run_dir.join("dataset.txt");
        let replay_tokens: Vec<u32> = std::fs::read_to_string(&replay_path)
            .map(|base| self.vocab.encode(&base))
            .unwrap_or_default();
        if knowledge_tokens.len() < 2 {
            return Err("knowledge text has no characters the model knows".into());
        }

        let cfg = self.model.config().clone();
        let batch = 4;
        let device = Device::Cpu;
        let mut opt = AdamW::new(
            self.varmap.all_vars(),
            ParamsAdamW {
                lr,
                ..Default::default()
            },
        )
        .map_err(|e| format!("optimizer: {e}"))?;
        let mut rng = Rng::new(seed);
        for step in 1..=steps {
            let source = if !replay_tokens.is_empty() && step % 3 == 0 {
                &replay_tokens
            } else {
                &knowledge_tokens
            };
            let ctx = cfg.block_size.min(source.len().saturating_sub(2)).max(1);
            let (xs, ys) = crate::data::sample_batch(source, batch, ctx, &mut rng);
            let x = Tensor::from_vec(xs, (batch, ctx), &device).map_err(|e| e.to_string())?;
            let y = Tensor::from_vec(ys, (batch, ctx), &device).map_err(|e| e.to_string())?;
            let logits = self
                .model
                .forward(&x)
                .map_err(|e| format!("forward: {e}"))?;
            let logp = candle_nn::ops::log_softmax(&logits, candle_core::D::Minus1)
                .map_err(|e| e.to_string())?;
            let nll = logp
                .gather(&y.unsqueeze(2).map_err(|e| e.to_string())?, 2)
                .and_then(|t| t.affine(-1.0, 0.0))
                .map_err(|e| e.to_string())?;
            let loss = nll.mean_all().map_err(|e| e.to_string())?;
            opt.backward_step(&loss)
                .map_err(|e| format!("step {step}: {e}"))?;
            if !on_progress(step, steps, loss.to_scalar::<f32>().unwrap_or(f32::NAN)) {
                break;
            }
        }
        self.varmap
            .save(self.run_dir.join("model.safetensors"))
            .map_err(|e| format!("saving weights: {e}"))?;
        let mut knowledge = load_knowledge(&self.run_dir);
        knowledge.entries.push(KnowledgeEntry {
            snapshot: snapshot
                .file_name()
                .map(|n| format!("snapshots/{}", n.to_string_lossy()))
                .unwrap_or_default(),
            text: text.chars().take(200).collect(),
            steps,
        });
        save_knowledge(&self.run_dir, &knowledge)
    }

    pub fn forget(&mut self) -> Result<(), String> {
        let mut knowledge = load_knowledge(&self.run_dir);
        let entry = knowledge
            .entries
            .pop()
            .ok_or("nothing to forget (no knowledge fed)")?;
        let snapshot = self.run_dir.join(&entry.snapshot);
        self.varmap
            .load(&snapshot)
            .map_err(|e| format!("restoring snapshot: {e}"))?;
        self.varmap
            .save(self.run_dir.join("model.safetensors"))
            .map_err(|e| format!("saving weights: {e}"))?;
        std::fs::remove_file(&snapshot).map_err(|e| e.to_string())?;
        save_knowledge(&self.run_dir, &knowledge)
    }

    pub fn forget_all(&mut self) -> Result<usize, String> {
        let mut count = 0;
        while !load_knowledge(&self.run_dir).entries.is_empty() {
            self.forget()?;
            count += 1;
        }
        Ok(count)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_json_round_trip() {
        let dir = std::env::temp_dir().join("mitl-test-read-json");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.json");
        std::fs::write(
            &path,
            r#"{"n_layer":2,"n_head":2,"n_embd":64,"block_size":48,"vocab_size":38}"#,
        )
        .unwrap();
        let cfg: ModelConfig = read_json(&path).unwrap();
        assert_eq!(cfg.vocab_size, 38);
    }
}
