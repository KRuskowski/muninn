//! Tiny randomly initialised BERT models for tests, written in the
//! Hugging Face layout, so tests of muninn and muninn-embed run without
//! downloading anything. Not part of the stable API.

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::{Value, json};

/// Sizes of a tiny model.
#[derive(Clone, Copy, Debug)]
pub struct TinyConfig {
  /// Hidden size (vector dimension).
  pub hidden: usize,
  /// Transformer layers.
  pub layers: usize,
  /// Attention heads (must divide `hidden`).
  pub heads: usize,
  /// Feed-forward size.
  pub intermediate: usize,
  /// Positions (the longest text, in tokens).
  pub max_positions: usize,
  /// `hidden_act` of config.json.
  pub act: &'static str,
}

impl Default for TinyConfig {
  fn default() -> Self {
    TinyConfig {
      hidden: 32,
      layers: 2,
      heads: 4,
      intermediate: 64,
      max_positions: 512,
      act: "gelu",
    }
  }
}

/// The vocabulary: special tokens, a few words, and letters with their
/// `##` continuations, so every lowercase ASCII word tokenises.
pub fn vocab() -> Vec<String> {
  let mut v: Vec<String> = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    .iter()
    .map(|s| s.to_string())
    .collect();
  for w in [
    "the", "a", "database", "vector", "search", "fast", "text", "model",
    "meaning", "keyword", "rust", "python", "agent", "note", "cat", "dog", ".",
    ",", "!", "?",
  ] {
    v.push(w.into());
  }
  for c in ('a'..='z').chain('0'..='9') {
    v.push(c.to_string());
    v.push(format!("##{c}"));
  }
  v
}

/// The tokenizer.json of [`vocab`]: BERT's uncased normaliser and
/// pre-tokeniser, WordPiece, `[CLS] ... [SEP]`.
pub fn tokenizer_json() -> Value {
  let vocab: serde_json::Map<String, Value> = vocab()
    .into_iter()
    .enumerate()
    .map(|(i, t)| (t, json!(i)))
    .collect();
  let special = |id: usize, t: &str| {
    json!({"id": id, "content": t, "single_word": false, "lstrip": false,
           "rstrip": false, "normalized": false, "special": true})
  };
  json!({
    "version": "1.0",
    "truncation": null,
    "padding": null,
    "added_tokens": [
      special(0, "[PAD]"), special(1, "[UNK]"), special(2, "[CLS]"),
      special(3, "[SEP]"), special(4, "[MASK]"),
    ],
    "normalizer": {"type": "BertNormalizer", "clean_text": true,
                   "handle_chinese_chars": true, "strip_accents": null,
                   "lowercase": true},
    "pre_tokenizer": {"type": "BertPreTokenizer"},
    "post_processor": {
      "type": "TemplateProcessing",
      "single": [
        {"SpecialToken": {"id": "[CLS]", "type_id": 0}},
        {"Sequence": {"id": "A", "type_id": 0}},
        {"SpecialToken": {"id": "[SEP]", "type_id": 0}},
      ],
      "pair": [
        {"SpecialToken": {"id": "[CLS]", "type_id": 0}},
        {"Sequence": {"id": "A", "type_id": 0}},
        {"SpecialToken": {"id": "[SEP]", "type_id": 0}},
        {"Sequence": {"id": "B", "type_id": 1}},
        {"SpecialToken": {"id": "[SEP]", "type_id": 1}},
      ],
      "special_tokens": {
        "[CLS]": {"id": "[CLS]", "ids": [2], "tokens": ["[CLS]"]},
        "[SEP]": {"id": "[SEP]", "ids": [3], "tokens": ["[SEP]"]},
      },
    },
    "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": true},
    "model": {"type": "WordPiece", "unk_token": "[UNK]",
              "continuing_subword_prefix": "##",
              "max_input_chars_per_word": 100, "vocab": vocab},
  })
}

/// The tensors of a tiny model, by name, with their shapes.
pub type Tensors = BTreeMap<String, (Vec<usize>, Vec<f32>)>;

/// Random weights for `cfg` (deterministic for a `seed`), named like a
/// Hugging Face BERT checkpoint.
pub fn weights(cfg: &TinyConfig, seed: u64) -> Tensors {
  let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
  let mut rnd = move |scale: f32| {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0 * scale
  };
  let h = cfg.hidden;
  let i = cfg.intermediate;
  let mut t = Tensors::new();
  let mut put = |name: String, shape: Vec<usize>, scale: f32, base: f32| {
    let n = shape.iter().product();
    let data = (0..n).map(|_| base + rnd(scale)).collect();
    t.insert(name, (shape, data));
  };
  let v = vocab().len();
  put(
    "embeddings.word_embeddings.weight".into(),
    vec![v, h],
    1.0,
    0.0,
  );
  put(
    "embeddings.position_embeddings.weight".into(),
    vec![cfg.max_positions, h],
    0.5,
    0.0,
  );
  put(
    "embeddings.token_type_embeddings.weight".into(),
    vec![2, h],
    0.5,
    0.0,
  );
  put("embeddings.LayerNorm.weight".into(), vec![h], 0.2, 1.0);
  put("embeddings.LayerNorm.bias".into(), vec![h], 0.2, 0.0);
  let lin = 1.0 / (h as f32).sqrt();
  for l in 0..cfg.layers {
    let p = |s: &str| format!("encoder.layer.{l}.{s}");
    for part in ["query", "key", "value"] {
      put(
        p(&format!("attention.self.{part}.weight")),
        vec![h, h],
        lin,
        0.0,
      );
      put(p(&format!("attention.self.{part}.bias")), vec![h], 0.1, 0.0);
    }
    put(p("attention.output.dense.weight"), vec![h, h], lin, 0.0);
    put(p("attention.output.dense.bias"), vec![h], 0.1, 0.0);
    put(p("attention.output.LayerNorm.weight"), vec![h], 0.2, 1.0);
    put(p("attention.output.LayerNorm.bias"), vec![h], 0.2, 0.0);
    put(p("intermediate.dense.weight"), vec![i, h], lin, 0.0);
    put(p("intermediate.dense.bias"), vec![i], 0.1, 0.0);
    put(
      p("output.dense.weight"),
      vec![h, i],
      1.0 / (i as f32).sqrt(),
      0.0,
    );
    put(p("output.dense.bias"), vec![h], 0.1, 0.0);
    put(p("output.LayerNorm.weight"), vec![h], 0.2, 1.0);
    put(p("output.LayerNorm.bias"), vec![h], 0.2, 0.0);
  }
  t
}

/// The config.json of `cfg`.
pub fn config_json(cfg: &TinyConfig) -> Value {
  json!({
    "architectures": ["BertModel"],
    "model_type": "bert",
    "hidden_size": cfg.hidden,
    "num_hidden_layers": cfg.layers,
    "num_attention_heads": cfg.heads,
    "intermediate_size": cfg.intermediate,
    "hidden_act": cfg.act,
    "max_position_embeddings": cfg.max_positions,
    "type_vocab_size": 2,
    "vocab_size": vocab().len(),
    "layer_norm_eps": 1e-12,
    "pad_token_id": 0,
    "position_embedding_type": "absolute",
  })
}

/// Writes a tiny model into `dir` (created if needed) and returns its
/// weights.
pub fn write_model(
  dir: &Path,
  cfg: &TinyConfig,
  seed: u64,
) -> std::io::Result<Tensors> {
  std::fs::create_dir_all(dir)?;
  let w = weights(cfg, seed);
  let list: Vec<(&str, &[usize], &[f32])> = w
    .iter()
    .map(|(k, (s, d))| (k.as_str(), s.as_slice(), d.as_slice()))
    .collect();
  std::fs::write(
    dir.join(crate::WEIGHTS_FILE),
    crate::safetensors::write_f32(&list),
  )?;
  std::fs::write(
    dir.join(crate::CONFIG_FILE),
    serde_json::to_vec_pretty(&config_json(cfg))?,
  )?;
  std::fs::write(
    dir.join(crate::TOKENIZER_FILE),
    serde_json::to_vec(&tokenizer_json())?,
  )?;
  Ok(w)
}
