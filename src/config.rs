use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainConfig {
    pub model_path: String,
    pub dataset_path: String,
    pub output_dir: String,
    pub epochs: u32,
    pub learning_rate: f32,
    pub batch_size: u32,
    pub context_length: u32,
    pub lora_rank: u32,
    pub seed: u64,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            model_path: String::new(),
            dataset_path: String::new(),
            output_dir: "runs".to_string(),
            epochs: 3,
            learning_rate: 2e-4,
            batch_size: 8,
            context_length: 2048,
            lora_rank: 16,
            seed: 42,
        }
    }
}

impl TrainConfig {
    pub fn config_path() -> PathBuf {
        PathBuf::from("mi-train-llm.json")
    }

    pub fn save(&self) -> Result<(), String> {
        let path = Self::config_path();
        let data = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        std::fs::write(&path, data).map_err(|e| format!("{}: {}", path.display(), e))
    }

    pub fn load() -> Result<Self, String> {
        let path = Self::config_path();
        let data =
            std::fs::read_to_string(&path).map_err(|e| format!("{}: {}", path.display(), e))?;
        serde_json::from_str(&data).map_err(|e| e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_round_trip() {
        let config = TrainConfig {
            model_path: "model.safetensors".into(),
            ..Default::default()
        };
        let data = serde_json::to_string(&config).unwrap();
        let back: TrainConfig = serde_json::from_str(&data).unwrap();
        assert_eq!(config, back);
    }
}
