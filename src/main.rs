mod app;
mod chat;
mod console;
mod data;
mod gen;
mod model;
mod plugin;
mod teach;
mod train;

use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(
    name = "mi-train-llm",
    version,
    about = "Train a small language model in the console and chat with it in the console or the chat UI"
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Open the chat UI (this is also the default with no arguments)
    Ui,
    /// Train a model on a text dataset, with live progress in the console
    Train(train::TrainArgs),
    /// Chat with a trained model in the console
    Chat(chat::ChatArgs),
    /// Feed knowledge into a trained model (quick fine-tune, snapshot kept)
    Teach(teach::TeachArgs),
    /// Remove fed knowledge, restoring weights from snapshots
    Forget(teach::ForgetArgs),
    /// Print the agent wiki: how to code plugins and feed knowledge
    Wiki,
}

fn main() {
    console::attach();
    let cli = Cli::parse();
    let code = match cli.command {
        None | Some(Command::Ui) => match app::run() {
            Ok(()) => 0,
            Err(e) => {
                eprintln!("error: {e}");
                1
            }
        },
        Some(Command::Train(args)) => match train::train_run(&args) {
            Ok(()) => 0,
            Err(e) => {
                eprintln!("error: {e}");
                1
            }
        },
        Some(Command::Chat(args)) => match chat::run_console(args) {
            Ok(()) => 0,
            Err(e) => {
                eprintln!("error: {e}");
                1
            }
        },
        Some(Command::Teach(args)) => match teach::run_teach(args) {
            Ok(()) => 0,
            Err(e) => {
                eprintln!("error: {e}");
                1
            }
        },
        Some(Command::Forget(args)) => match teach::run_forget(args) {
            Ok(()) => 0,
            Err(e) => {
                eprintln!("error: {e}");
                1
            }
        },
        Some(Command::Wiki) => {
            println!("{}", include_str!("../docs/WIKI.md"));
            0
        }
    };
    std::process::exit(code);
}
