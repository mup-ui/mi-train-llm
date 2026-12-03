use crate::gen::{newest_run, GenOptions, Generator};
use clap::Args;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};

#[derive(Args, Debug, Clone)]
pub struct ChatArgs {
    /// Run directory to load (defaults to the newest run)
    #[arg(long)]
    pub model: Option<String>,
    /// System prompt used to prime the model
    #[arg(long)]
    pub system: Option<String>,
    /// Sampling temperature (0 = greedy)
    #[arg(long, default_value_t = 0.8)]
    pub temp: f64,
    /// Maximum characters generated per reply
    #[arg(long, default_value_t = 200)]
    pub max_tokens: usize,
    /// RNG seed
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
}

pub struct ChatSession {
    pub gen: Generator,
    pub system: String,
    pub turns: Vec<(String, String)>,
}

impl ChatSession {
    pub fn new(gen: Generator, system: String) -> Self {
        Self {
            gen,
            system,
            turns: Vec::new(),
        }
    }

    pub fn set_system(&mut self, system: String) {
        self.system = system;
        self.turns.clear();
    }

    pub fn reset(&mut self) {
        self.turns.clear();
    }

    pub fn send(
        &mut self,
        msg: &str,
        opts: &GenOptions,
        on_chunk: impl FnMut(&str) -> bool,
    ) -> Result<String, String> {
        self.gen.on_turn(msg)?;
        let prompt = self.build_prompt(msg);
        let reply = self.gen.complete(&prompt, opts, on_chunk)?;
        self.turns.push((msg.to_string(), reply.clone()));
        Ok(reply)
    }

    fn build_prompt(&self, msg: &str) -> String {
        let mut prompt = String::new();
        if !self.system.trim().is_empty() {
            prompt.push_str(&format!("System: {}\n", self.system.trim()));
        }
        for (user, assistant) in &self.turns {
            prompt.push_str(&format!("User: {user}\nAssistant: {assistant}\n"));
        }
        prompt.push_str(&format!("User: {msg}\nAssistant:"));
        let max_chars = self.gen.block_size() * 4;
        if prompt.chars().count() > max_chars {
            let skip = prompt.chars().count() - max_chars;
            prompt = prompt.chars().skip(skip).collect();
        }
        prompt
    }
}

pub fn resolve_model(model: Option<String>) -> Result<PathBuf, String> {
    match model {
        Some(m) => Ok(PathBuf::from(m)),
        None => newest_run(Path::new("runs")).ok_or(
            "no trained model found in runs/. train one first:\n  mi-train-llm train --dataset <text file>".to_string(),
        ),
    }
}

pub fn run_console(args: ChatArgs) -> Result<(), String> {
    let run_dir = resolve_model(args.model)?;
    println!("loading model from {}...", run_dir.display());
    let gen = Generator::load(&run_dir)?;
    let mut session = ChatSession::new(gen, args.system.unwrap_or_default());
    let mut temperature = args.temp;
    let mut max_tokens = args.max_tokens;
    let seed = args.seed;

    println!("console chat ready. /help shows commands.\n");
    let stdin = std::io::stdin();
    loop {
        print!("you> ");
        std::io::stdout().flush().ok();
        let mut line = String::new();
        if stdin
            .lock()
            .read_line(&mut line)
            .map_err(|e| e.to_string())?
            == 0
        {
            break;
        }
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        match line {
            "/exit" | "/quit" => break,
            "/help" => {
                println!("commands:");
                println!("  /system <text>  set the system prompt (resets the conversation)");
                println!("  /temp <f>       sampling temperature");
                println!("  /max <n>        max characters per reply");
                println!("  /new            clear the conversation");
                println!("  /feed <text>    teach the model some knowledge (100 quick steps)");
                println!("  /forget         undo the last /feed");
                println!("  /exit           quit");
            }
            "/new" => {
                session.reset();
                println!("conversation cleared");
            }
            s if s.starts_with("/system ") => {
                session.set_system(s["/system ".len()..].trim().to_string());
                println!("system prompt set, conversation cleared");
            }
            s if s.starts_with("/temp ") => match s["/temp ".len()..].trim().parse::<f64>() {
                Ok(t) if (0.0..=2.0).contains(&t) => temperature = t,
                _ => println!("temperature must be a number between 0 and 2"),
            },
            s if s.starts_with("/max ") => match s["/max ".len()..].trim().parse::<usize>() {
                Ok(n) if n > 0 => max_tokens = n,
                _ => println!("max must be a positive number"),
            },
            s if s.starts_with("/feed ") => {
                let text = &s["/feed ".len()..];
                print!("teaching... ");
                std::io::stdout().flush().ok();
                session
                    .gen
                    .teach(text, 100, 0.003, seed, |step, total, _| {
                        if step % 20 == 0 || step == total {
                            print!("\rteaching... step {step}/{total}  ");
                            std::io::stdout().flush().ok();
                        }
                        true
                    })?;
                println!("\nknowledge fed (100 steps). /forget removes it.");
            }
            "/forget" => {
                session.gen.forget()?;
                println!("last knowledge removed, weights restored");
            }
            msg => {
                let opts = GenOptions {
                    temperature,
                    max_tokens,
                    seed,
                };
                print!("assistant> ");
                std::io::stdout().flush().ok();
                let reply = session.send(msg, &opts, |chunk| {
                    print!("{chunk}");
                    std::io::stdout().flush().ok();
                    true
                })?;
                if reply.is_empty() {
                    println!("(no output)");
                } else {
                    println!();
                }
            }
        }
    }
    Ok(())
}
