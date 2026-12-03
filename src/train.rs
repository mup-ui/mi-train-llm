use crate::data::{sample_batch, Rng, Vocab};
use crate::gen::save_run;
use crate::model::{Model, ModelConfig};
use candle_core::{DType, Device, Tensor, D};
use candle_nn::ops;
use candle_nn::optim::{AdamW, Optimizer, ParamsAdamW};
use candle_nn::{VarBuilder, VarMap};
use clap::Args;
use std::io::Write;
use std::path::PathBuf;

#[derive(Args, Debug, Clone)]
pub struct TrainArgs {
    /// Path to a UTF-8 text dataset
    #[arg(long)]
    pub dataset: String,
    /// Directory where runs are stored
    #[arg(long, default_value = "runs")]
    pub out: String,
    /// Name for this run (defaults to a timestamp)
    #[arg(long)]
    pub name: Option<String>,
    /// Training steps to run
    #[arg(long, default_value_t = 2000)]
    pub steps: u32,
    /// AdamW learning rate
    #[arg(long, default_value_t = 0.003)]
    pub lr: f64,
    /// Sequences per batch
    #[arg(long, default_value_t = 4)]
    pub batch: usize,
    /// Context length in tokens
    #[arg(long, default_value_t = 256)]
    pub ctx: usize,
    /// Transformer layers
    #[arg(long, default_value_t = 4)]
    pub layers: usize,
    /// Attention heads (must divide embd)
    #[arg(long, default_value_t = 4)]
    pub heads: usize,
    /// Embedding width
    #[arg(long, default_value_t = 128)]
    pub embd: usize,
    /// RNG seed
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
}

impl TrainArgs {
    pub fn run_name(&self) -> String {
        self.name.clone().unwrap_or_else(|| {
            let secs = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            format!("run-{secs}")
        })
    }
}

pub fn train_run(args: &TrainArgs) -> Result<(), String> {
    let text = std::fs::read_to_string(&args.dataset)
        .map_err(|e| format!("dataset {}: {e}", args.dataset))?;
    if text.chars().count() < 100 {
        return Err("dataset too small (need at least ~100 characters of text)".into());
    }
    let vocab = Vocab::build(&text);
    let tokens: Vec<u32> = vocab.encode(&text);
    if tokens.len() <= args.ctx + 1 {
        return Err(format!(
            "dataset has {} tokens, too short for --ctx {}; lower --ctx or add more text",
            tokens.len(),
            args.ctx
        ));
    }
    if args.batch == 0 || !args.embd.is_multiple_of(args.heads) {
        return Err("--embd must be divisible by --heads and --batch must be at least 1".into());
    }

    let run_dir = PathBuf::from(&args.out).join(args.run_name());
    std::fs::create_dir_all(&run_dir).map_err(|e| format!("{}: {e}", run_dir.display()))?;
    std::fs::write(run_dir.join("dataset.txt"), &text).map_err(|e| e.to_string())?;

    let device = Device::Cpu;
    let cfg = ModelConfig {
        n_layer: args.layers,
        n_head: args.heads,
        n_embd: args.embd,
        block_size: args.ctx,
        vocab_size: vocab.chars.len(),
    };
    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
    let model = Model::new(cfg.clone(), vb).map_err(|e| format!("model init: {e}"))?;
    let mut opt = AdamW::new(
        varmap.all_vars(),
        ParamsAdamW {
            lr: args.lr,
            ..Default::default()
        },
    )
    .map_err(|e| format!("optimizer: {e}"))?;

    let mut rng = Rng::new(args.seed);
    let started = std::time::Instant::now();
    let mut tokens_seen: u64 = 0;
    println!(
        "training on {} tokens, vocab {} chars, model {} layers x {} heads x {} embd, ctx {}",
        tokens.len(),
        vocab.chars.len(),
        args.layers,
        args.heads,
        args.embd,
        args.ctx
    );
    for step in 1..=args.steps {
        let (xs, ys) = sample_batch(&tokens, args.batch, args.ctx, &mut rng);
        let x = Tensor::from_vec(xs, (args.batch, args.ctx), &device)
            .map_err(|e| format!("batch: {e}"))?;
        let y = Tensor::from_vec(ys, (args.batch, args.ctx), &device)
            .map_err(|e| format!("batch: {e}"))?;
        let logits = model.forward(&x).map_err(|e| format!("forward: {e}"))?;
        let logp = ops::log_softmax(&logits, D::Minus1).map_err(|e| e.to_string())?;
        let nll = logp
            .gather(&y.unsqueeze(2).map_err(|e| e.to_string())?, 2)
            .and_then(|t| t.affine(-1.0, 0.0))
            .map_err(|e| e.to_string())?;
        let loss = nll.mean_all().map_err(|e| e.to_string())?;
        opt.backward_step(&loss)
            .map_err(|e| format!("step {step}: {e}"))?;
        tokens_seen += args.batch as u64 * args.ctx as u64;
        if step % 20 == 0 || step == args.steps {
            let secs = started.elapsed().as_secs_f64().max(1e-6);
            print!(
                "\rstep {}/{} loss {:.3} ({:.0} tok/s)   ",
                step,
                args.steps,
                loss.to_scalar::<f32>().map_err(|e| e.to_string())?,
                tokens_seen as f64 / secs
            );
            std::io::stdout().flush().ok();
        }
        if step % 500 == 0 {
            save_run(&run_dir, &varmap, &cfg, &vocab)?;
        }
    }
    save_run(&run_dir, &varmap, &cfg, &vocab)?;
    println!("\nmodel saved to {}", run_dir.display());
    println!(
        "chat with it: mi-train-llm chat --model {}",
        run_dir.display()
    );
    Ok(())
}
