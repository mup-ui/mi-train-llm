use crate::chat::resolve_model;
use crate::gen::Generator;
use clap::Args;

#[derive(Args, Debug, Clone)]
pub struct TeachArgs {
    /// Run directory to teach (defaults to the newest run)
    #[arg(long)]
    pub model: Option<String>,
    /// Text file with the knowledge to feed
    #[arg(long)]
    pub file: Option<String>,
    /// Knowledge as inline text (alternative to --file)
    #[arg(long)]
    pub text: Option<String>,
    /// Quick fine-tune steps on the fed text
    #[arg(long, default_value_t = 120)]
    pub steps: u32,
    /// Learning rate for the teach pass
    #[arg(long, default_value_t = 0.003)]
    pub lr: f64,
    /// RNG seed
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
}

pub fn run_teach(args: TeachArgs) -> Result<(), String> {
    let run_dir = resolve_model(args.model)?;
    let text = match (&args.file, &args.text) {
        (Some(f), _) => std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?,
        (None, Some(t)) => t.clone(),
        _ => return Err("provide --file <path> or --text \"...\"".into()),
    };
    println!("loading model from {}...", run_dir.display());
    let mut gen = Generator::load(&run_dir)?;
    gen.teach(
        &text,
        args.steps,
        args.lr,
        args.seed,
        |step, total, loss| {
            if step % 20 == 0 || step == total {
                print!("\rstep {step}/{total} loss {loss:.3}   ");
                use std::io::Write;
                std::io::stdout().flush().ok();
            }
            true
        },
    )?;
    println!(
        "\nknowledge fed ({} steps). remove it with:\n  mi-train-llm forget --model {}",
        args.steps,
        run_dir.display()
    );
    Ok(())
}

#[derive(Args, Debug, Clone)]
pub struct ForgetArgs {
    /// Run directory (defaults to the newest run)
    #[arg(long)]
    pub model: Option<String>,
    /// Remove every fed piece of knowledge, not just the last
    #[arg(long)]
    pub all: bool,
}

pub fn run_forget(args: ForgetArgs) -> Result<(), String> {
    let run_dir = resolve_model(args.model)?;
    let mut gen = Generator::load(&run_dir)?;
    let removed = if args.all {
        gen.forget_all()?
    } else {
        gen.forget()?;
        1
    };
    println!("removed {removed} fed knowledge item(s), weights restored from snapshots");
    Ok(())
}
