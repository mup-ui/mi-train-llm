use std::collections::HashMap;

pub struct Vocab {
    pub chars: Vec<char>,
    pub stoi: HashMap<char, u32>,
}

impl Vocab {
    pub fn build(text: &str) -> Self {
        let mut chars: Vec<char> = text.chars().collect::<Vec<_>>();
        chars.sort_unstable();
        chars.dedup();
        Self::from_chars(chars)
    }

    pub fn from_chars(chars: Vec<char>) -> Self {
        let stoi = chars
            .iter()
            .enumerate()
            .map(|(i, &c)| (c, i as u32))
            .collect();
        Self { chars, stoi }
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        text.chars()
            .filter_map(|c| self.stoi.get(&c).copied())
            .collect()
    }

    pub fn decode(&self, token: u32) -> char {
        self.chars
            .get(token as usize)
            .copied()
            .unwrap_or('\u{fffd}')
    }
}

pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() % (1 << 24)) as f32 / (1 << 24) as f32
    }

    pub fn range(&mut self, n: usize) -> usize {
        (self.next_u64() % n.max(1) as u64) as usize
    }
}

pub fn sample_batch(
    tokens: &[u32],
    batch: usize,
    ctx: usize,
    rng: &mut Rng,
) -> (Vec<u32>, Vec<u32>) {
    let mut xs = Vec::with_capacity(batch * ctx);
    let mut ys = Vec::with_capacity(batch * ctx);
    for _ in 0..batch {
        let start = rng.range(tokens.len() - ctx - 1);
        xs.extend_from_slice(&tokens[start..start + ctx]);
        ys.extend_from_slice(&tokens[start + 1..start + ctx + 1]);
    }
    (xs, ys)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vocab_round_trip() {
        let vocab = Vocab::build("abba cab");
        assert_eq!(vocab.chars, vec![' ', 'a', 'b', 'c']);
        let tokens = vocab.encode("ab c");
        let decoded: String = tokens.iter().map(|&t| vocab.decode(t)).collect();
        assert_eq!(decoded, "ab c");
    }

    #[test]
    fn batch_shapes() {
        let tokens: Vec<u32> = (0..64).collect();
        let mut rng = Rng::new(7);
        let (xs, ys) = sample_batch(&tokens, 2, 8, &mut rng);
        assert_eq!(xs.len(), 16);
        assert_eq!(ys.len(), 16);
        assert!(ys.iter().zip(xs.iter()).all(|(y, x)| *y == x + 1));
    }
}
