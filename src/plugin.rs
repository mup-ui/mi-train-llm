use rhai::{Array, Dynamic, Engine, Map};
use std::path::Path;

pub struct Plugin {
    engine: Engine,
    ast: rhai::AST,
    pub state: Map,
    has_on_logits: bool,
    has_on_turn: bool,
    has_tokenize: bool,
    has_detokenize: bool,
}

fn has_fn(ast: &rhai::AST, name: &str) -> bool {
    ast.iter_functions().any(|f| f.name == name)
}

impl Plugin {
    pub fn load(run_dir: &Path, vocab_size: usize) -> Result<Option<Self>, String> {
        let path = run_dir.join("plugin.rhai");
        let Ok(source) = std::fs::read_to_string(&path) else {
            return Ok(None);
        };
        let engine = Engine::new();
        let ast = engine
            .compile(&source)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let has_on_load = has_fn(&ast, "on_load");
        let has_on_logits = has_fn(&ast, "on_logits");
        let has_on_turn = has_fn(&ast, "on_turn");
        let has_tokenize = has_fn(&ast, "tokenize");
        let has_detokenize = has_fn(&ast, "detokenize");
        let mut plugin = Self {
            engine,
            ast,
            state: Map::new(),
            has_on_logits,
            has_on_turn,
            has_tokenize,
            has_detokenize,
        };
        if has_on_load {
            plugin.call_ctx("on_load", Map::new())?;
        }
        let _ = vocab_size;
        Ok(Some(plugin))
    }

    fn call_ctx(&mut self, hook: &str, mut ctx: Map) -> Result<Map, String> {
        ctx.insert("state".into(), Dynamic::from(self.state.clone()));
        let result: Dynamic = self
            .engine
            .call_fn(&mut rhai::Scope::new(), &self.ast, hook, (ctx,))
            .map_err(|e| format!("plugin.rhai {hook}: {e}"))?;
        let map = result
            .try_cast::<Map>()
            .ok_or_else(|| format!("plugin.rhai {hook} must return the ctx map"))?;
        self.state = map
            .get("state")
            .and_then(|s| s.clone().try_cast::<Map>())
            .unwrap_or_default();
        Ok(map)
    }

    pub fn on_turn(&mut self, user: &str) -> Result<(), String> {
        if !self.has_on_turn {
            return Ok(());
        }
        let mut ctx = Map::new();
        ctx.insert("user".into(), Dynamic::from(user.to_string()));
        self.call_ctx("on_turn", ctx)?;
        Ok(())
    }

    pub fn filter_logits(&mut self, logits: &[f32]) -> Result<Vec<f32>, String> {
        if !self.has_on_logits {
            return Ok(logits.to_vec());
        }
        let arr: Array = logits.iter().map(|&v| Dynamic::from(v as f64)).collect();
        let mut ctx = Map::new();
        ctx.insert("logits".into(), Dynamic::from(arr));
        let out = self.call_ctx("on_logits", ctx)?;
        let arr = out
            .get("logits")
            .and_then(|l| l.clone().try_cast::<Array>())
            .ok_or_else(|| "plugin.rhai on_logits must return ctx with logits array".to_string())?;
        if arr.len() != logits.len() {
            return Err(format!(
                "plugin.rhai on_logits changed logits length {} -> {}",
                logits.len(),
                arr.len()
            ));
        }
        let mut out = Vec::with_capacity(arr.len());
        for v in arr {
            let v = v
                .as_float()
                .or_else(|_| v.clone().try_cast::<i64>().map(|i| i as f64).ok_or(()))
                .map_err(|_: ()| "logits entries must be numbers")?;
            out.push(v as f32);
        }
        Ok(out)
    }

    pub fn tokenize(&mut self, text: &str, vocab_size: usize) -> Result<Vec<u32>, String> {
        let ids: Array = self
            .engine
            .call_fn(
                &mut rhai::Scope::new(),
                &self.ast,
                "tokenize",
                (text.to_string(), vocab_size as i64),
            )
            .map_err(|e| format!("plugin.rhai tokenize: {e}"))?;
        ids.iter()
            .map(|d| {
                let id = d
                    .as_int()
                    .map_err(|e| format!("tokenize must return integer ids: {e}"))?;
                if id < 0 || id as usize >= vocab_size {
                    return Err(format!("tokenize produced id {id} outside 0..{vocab_size}"));
                }
                Ok(id as u32)
            })
            .collect()
    }

    pub fn detokenize(&mut self, ids: &[u32]) -> Result<String, String> {
        let arg: Array = ids.iter().map(|&i| Dynamic::from(i as i64)).collect();
        let text: String = self
            .engine
            .call_fn(&mut rhai::Scope::new(), &self.ast, "detokenize", (arg,))
            .map_err(|e| format!("plugin.rhai detokenize: {e}"))?;
        Ok(text)
    }

    pub fn custom_tokenizer(&self) -> bool {
        self.has_tokenize
    }

    pub fn custom_detokenizer(&self) -> bool {
        self.has_detokenize
    }
}
