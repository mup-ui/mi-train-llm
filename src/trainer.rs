use crate::config::TrainConfig;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

#[derive(Debug, Clone)]
pub enum TrainerEvent {
    Started,
    Step {
        step: u64,
        total: u64,
        loss: f32,
        lr: f32,
        tokens_per_sec: f32,
    },
    Finished {
        final_loss: f32,
    },
    Failed(String),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RunState {
    Idle,
    Running,
    Finished,
    Failed,
}

pub struct TrainerHandle {
    events: Receiver<TrainerEvent>,
    stop_flag: Arc<AtomicBool>,
    running: Arc<AtomicBool>,
}

impl TrainerHandle {
    pub fn start(config: TrainConfig) -> Self {
        let (tx, rx) = mpsc::channel();
        let stop_flag = Arc::new(AtomicBool::new(false));
        let running = Arc::new(AtomicBool::new(true));

        let stop = Arc::clone(&stop_flag);
        let alive = Arc::clone(&running);
        thread::spawn(move || {
            let total = config.epochs as u64 * 512;
            let _ = tx.send(TrainerEvent::Started);
            let mut step: u64 = 0;
            let mut loss = 4.2f32;
            let mut rng = config.seed | 1;
            while step < total {
                if stop.load(Ordering::Relaxed) {
                    let _ = tx.send(TrainerEvent::Failed("stopped by user".to_string()));
                    break;
                }
                thread::sleep(Duration::from_millis(40));
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let noise = ((rng % 2000) as f32 / 1000.0 - 1.0) * 0.03;
                let progress = step as f32 / total as f32;
                loss = 0.35 + (4.2 - 0.35) * (-6.0 * progress).exp() + noise;
                let tokens_per_sec = 1800.0 + (rng % 400) as f32;
                let lr = config.learning_rate * (1.0 - 0.5 * progress);
                step += 1;
                let _ = tx.send(TrainerEvent::Step {
                    step,
                    total,
                    loss,
                    lr,
                    tokens_per_sec,
                });
            }
            if step >= total {
                let _ = tx.send(TrainerEvent::Finished { final_loss: loss });
            }
            alive.store(false, Ordering::Relaxed);
        });

        Self {
            events: rx,
            stop_flag,
            running,
        }
    }

    pub fn stop(&self) {
        self.stop_flag.store(true, Ordering::Relaxed);
    }

    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::Relaxed)
    }

    pub fn try_recv(&self) -> Result<TrainerEvent, TryRecvError> {
        self.events.try_recv()
    }
}
