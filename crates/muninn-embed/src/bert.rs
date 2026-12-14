//! The BERT encoder: configuration, weights and the forward pass.
//!
//! Texts are not padded: a group of texts has its tokens stacked into
//! one matrix for the linear layers, and attention runs per text and
//! head, so no work is spent on padding and no mask is needed. Matrix
//! products are `gemm` calls (the crate candle uses for this), one per
//! fixed tile of rows and output columns, each single-threaded. Tiles
//! and attention heads run in parallel on the caller's rayon pool. Because
//! the tiling depends only on the texts, every number computed is the
//! same whatever the thread count.

use muninn_core::{Error, Result};
use rayon::prelude::*;

use crate::kernels::{self, Act};
use crate::safetensors::SafeTensors;

/// Output columns per matrix-product tile. Tiles are fixed (not derived
/// from the thread count), so results never depend on it.
const COL_TILE: usize = 192;
/// Rows per matrix-product tile.
const ROW_TILE: usize = 256;

/// What `config.json` says about the encoder.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Config {
  pub hidden: usize,
  pub layers: usize,
  pub heads: usize,
  pub intermediate: usize,
  pub act: Act,
  pub max_positions: usize,
  pub type_vocab: usize,
  pub vocab: usize,
  pub eps: f32,
}

impl Config {
  /// Parses a Hugging Face `config.json` of a BERT-family encoder.
  pub(crate) fn parse(text: &str) -> Result<Config> {
    let v: serde_json::Value = serde_json::from_str(text)
      .map_err(|e| Error::invalid(format!("config.json: {e}")))?;
    let num = |k: &str| -> Result<usize> {
      v.get(k)
        .and_then(|x| x.as_u64())
        .and_then(|x| usize::try_from(x).ok())
        .ok_or_else(|| {
          Error::invalid(format!("config.json: {k} is missing or not a number"))
        })
    };
    if let Some(t) = v.get("model_type").and_then(|t| t.as_str())
      && !matches!(t, "bert")
    {
      return Err(Error::invalid(format!(
        "config.json: model_type {t:?} is not supported; muninn runs \
         BERT encoders (model_type \"bert\")"
      )));
    }
    if let Some(p) = v.get("position_embedding_type").and_then(|t| t.as_str())
      && p != "absolute"
    {
      return Err(Error::invalid(format!(
        "config.json: position_embedding_type {p:?} is not supported \
         (only \"absolute\")"
      )));
    }
    let act_name = v
      .get("hidden_act")
      .and_then(|a| a.as_str())
      .unwrap_or("gelu");
    let act = Act::parse(act_name).ok_or_else(|| {
      Error::invalid(format!(
        "config.json: hidden_act {act_name:?} is not supported (gelu, \
         gelu_new, gelu_pytorch_tanh, relu)"
      ))
    })?;
    let c = Config {
      hidden: num("hidden_size")?,
      layers: num("num_hidden_layers")?,
      heads: num("num_attention_heads")?,
      intermediate: num("intermediate_size")?,
      act,
      max_positions: num("max_position_embeddings")?,
      type_vocab: num("type_vocab_size").unwrap_or(2),
      vocab: num("vocab_size")?,
      eps: v
        .get("layer_norm_eps")
        .and_then(|e| e.as_f64())
        .unwrap_or(1e-12) as f32,
    };
    let sane = |x: usize, max: usize| (1..=max).contains(&x);
    if !(sane(c.hidden, 16_384)
      && sane(c.layers, 256)
      && sane(c.heads, 1024)
      && sane(c.intermediate, 65_536)
      && sane(c.max_positions, 1 << 20)
      && sane(c.type_vocab, 1 << 20)
      && sane(c.vocab, 1 << 24)
      && c.hidden.is_multiple_of(c.heads))
    {
      return Err(Error::invalid(format!(
        "config.json: implausible sizes ({c:?})"
      )));
    }
    Ok(c)
  }
}

/// One transformer layer's weights. Matrices are `[in, out]`, row-major
/// (transposed from PyTorch's `[out, in]` at load), so a tile of output
/// columns reads contiguous rows.
struct Layer {
  /// Query, key and value side by side: `[hidden, 3 hidden]`.
  qkv_w: Vec<f32>,
  qkv_b: Vec<f32>,
  out_w: Vec<f32>,
  out_b: Vec<f32>,
  norm1_g: Vec<f32>,
  norm1_b: Vec<f32>,
  up_w: Vec<f32>,
  up_b: Vec<f32>,
  down_w: Vec<f32>,
  down_b: Vec<f32>,
  norm2_g: Vec<f32>,
  norm2_b: Vec<f32>,
}

/// A loaded encoder.
pub(crate) struct Bert {
  pub cfg: Config,
  word: Vec<f32>,
  pos: Vec<f32>,
  /// Row 0 of the token-type embeddings (every token is type 0).
  typ: Vec<f32>,
  norm_g: Vec<f32>,
  norm_b: Vec<f32>,
  layers: Vec<Layer>,
}

/// How a text's token vectors become one vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Pool {
  /// The first token's (`[CLS]`).
  Cls,
  /// The average of all tokens'.
  Mean,
}

impl Bert {
  /// Loads the weights of `cfg` from `st`. Tensor names may carry a
  /// `bert.` prefix (checkpoints saved with a task head).
  pub(crate) fn load(cfg: Config, st: &SafeTensors) -> Result<Bert> {
    let p = if st.contains("embeddings.word_embeddings.weight") {
      ""
    } else if st.contains("bert.embeddings.word_embeddings.weight") {
      "bert."
    } else {
      return Err(Error::invalid(
        "model.safetensors holds no BERT embeddings \
         (embeddings.word_embeddings.weight)",
      ));
    };
    let h = cfg.hidden;
    let i = cfg.intermediate;
    let get =
      |name: &str, shape: &[usize]| st.get(&format!("{p}{name}"), shape);
    let typ_all = get(
      "embeddings.token_type_embeddings.weight",
      &[cfg.type_vocab, h],
    )?;
    let mut layers = Vec::with_capacity(cfg.layers);
    for l in 0..cfg.layers {
      let at = |s: &str| format!("encoder.layer.{l}.{s}");
      let mut stacked = Vec::with_capacity(3 * h * h);
      let mut qkv_b = Vec::with_capacity(3 * h);
      for part in ["query", "key", "value"] {
        stacked
          .extend(get(&at(&format!("attention.self.{part}.weight")), &[h, h])?);
        qkv_b.extend(get(&at(&format!("attention.self.{part}.bias")), &[h])?);
      }
      let qkv_w = transpose(&stacked, 3 * h, h);
      layers.push(Layer {
        qkv_w,
        qkv_b,
        out_w: transpose(
          &get(&at("attention.output.dense.weight"), &[h, h])?,
          h,
          h,
        ),
        out_b: get(&at("attention.output.dense.bias"), &[h])?,
        norm1_g: get(&at("attention.output.LayerNorm.weight"), &[h])?,
        norm1_b: get(&at("attention.output.LayerNorm.bias"), &[h])?,
        up_w: transpose(&get(&at("intermediate.dense.weight"), &[i, h])?, i, h),
        up_b: get(&at("intermediate.dense.bias"), &[i])?,
        down_w: transpose(&get(&at("output.dense.weight"), &[h, i])?, h, i),
        down_b: get(&at("output.dense.bias"), &[h])?,
        norm2_g: get(&at("output.LayerNorm.weight"), &[h])?,
        norm2_b: get(&at("output.LayerNorm.bias"), &[h])?,
      });
    }
    Ok(Bert {
      word: get("embeddings.word_embeddings.weight", &[cfg.vocab, h])?,
      pos: get(
        "embeddings.position_embeddings.weight",
        &[cfg.max_positions, h],
      )?,
      typ: typ_all[..h].to_vec(),
      norm_g: get("embeddings.LayerNorm.weight", &[h])?,
      norm_b: get("embeddings.LayerNorm.bias", &[h])?,
      layers,
      cfg,
    })
  }

  /// The pooled (not normalised) vectors of a group of tokenised texts.
  /// Each text must be non-empty, at most `max_positions` long, with
  /// every id below the vocabulary size.
  ///
  /// The group's tokens are stacked into one matrix for the linear
  /// layers (each output row depends only on its own input row, so a
  /// text's numbers do not depend on its neighbours), and attention runs
  /// per text and head.
  pub(crate) fn forward(&self, texts: &[&[u32]], pool: Pool) -> Vec<Vec<f32>> {
    let h = self.cfg.hidden;
    let lens: Vec<usize> = texts.iter().map(|t| t.len()).collect();
    let total: usize = lens.iter().sum();
    debug_assert!(lens.iter().all(|&l| l > 0 && l <= self.cfg.max_positions));
    let mut x = vec![0f32; total * h];
    {
      let mut rows = x.chunks_exact_mut(h);
      for ids in texts {
        // ids first: zip pulls from its first iterator first, and must
        // not take a row the next text needs.
        for (t, (&id, row)) in ids.iter().zip(rows.by_ref()).enumerate() {
          let w = &self.word[id as usize * h..][..h];
          let p = &self.pos[t * h..][..h];
          for (((o, a), b), c) in row.iter_mut().zip(w).zip(p).zip(&self.typ) {
            *o = a + b + c;
          }
        }
      }
    }
    par_rows(&mut x, h, |r| {
      kernels::layer_norm(r, &self.norm_g, &self.norm_b, self.cfg.eps)
    });
    let all = Spans::new(lens.iter().map(|&l| (l, l)));
    let last = self.layers.len() - 1;
    let mut spans = all.clone();
    for (l, layer) in self.layers.iter().enumerate() {
      // CLS pooling needs only the first token of each text out of the
      // last layer; its keys and values still come from every token.
      let out = if l == last && pool == Pool::Cls {
        Spans::new(lens.iter().map(|&l| (l, 1)))
      } else {
        all.clone()
      };
      x = self.layer(layer, &x, &spans, &out);
      spans = out;
    }
    let mut vectors = Vec::with_capacity(texts.len());
    for (i, len) in lens.iter().enumerate() {
      let rows = &x[spans.out[i] * h..(spans.out[i] + spans.rows[i].1) * h];
      vectors.push(match pool {
        Pool::Cls => rows[..h].to_vec(),
        Pool::Mean => {
          let mut v = vec![0f32; h];
          for row in rows.chunks_exact(h) {
            for (o, x) in v.iter_mut().zip(row) {
              *o += x;
            }
          }
          let inv = 1.0 / *len as f32;
          v.iter_mut().for_each(|o| *o *= inv);
          v
        }
      });
    }
    vectors
  }

  /// One layer. `x` holds the rows of `inp` (per text, its tokens);
  /// returns the rows `out` asks for (per text, its first tokens).
  fn layer(&self, w: &Layer, x: &[f32], inp: &Spans, out: &Spans) -> Vec<f32> {
    let c = &self.cfg;
    let h = c.hidden;
    let n_in = inp.total();
    let n_out = out.total();
    let mut qkv = vec![0f32; n_in * 3 * h];
    matmul(x, n_in, h, &w.qkv_w, 3 * h, &mut qkv);
    par_rows(&mut qkv, 3 * h, |r| kernels::bias_act(r, &w.qkv_b, None));
    let ctx = self.attention(&qkv, inp, out);
    // The residual: the input rows that are kept.
    let kept: std::borrow::Cow<'_, [f32]> = if n_out == n_in {
      std::borrow::Cow::Borrowed(x)
    } else {
      let mut r = Vec::with_capacity(n_out * h);
      for (i, &(_, keep)) in out.rows.iter().enumerate() {
        r.extend_from_slice(&x[inp.out[i] * h..(inp.out[i] + keep) * h]);
      }
      std::borrow::Cow::Owned(r)
    };
    let mut a = vec![0f32; n_out * h];
    matmul(&ctx, n_out, h, &w.out_w, h, &mut a);
    par_rows2(&mut a, &kept, h, |r, res| {
      kernels::bias_residual_norm(
        r, &w.out_b, res, &w.norm1_g, &w.norm1_b, c.eps,
      )
    });
    let mut up = vec![0f32; n_out * c.intermediate];
    matmul(&a, n_out, h, &w.up_w, c.intermediate, &mut up);
    par_rows(&mut up, c.intermediate, |r| {
      kernels::bias_act(r, &w.up_b, Some(c.act))
    });
    let mut y = vec![0f32; n_out * h];
    matmul(&up, n_out, c.intermediate, &w.down_w, h, &mut y);
    par_rows2(&mut y, &a, h, |r, res| {
      kernels::bias_residual_norm(
        r, &w.down_b, res, &w.norm2_g, &w.norm2_b, c.eps,
      )
    });
    y
  }

  /// Multi-head self-attention, per text: its first `out` query rows
  /// over all its `inp` rows. `qkv` holds each token's query, key and
  /// value side by side.
  fn attention(&self, qkv: &[f32], inp: &Spans, out: &Spans) -> Vec<f32> {
    let h = self.cfg.hidden;
    let heads = self.cfg.heads;
    let d = h / heads;
    let scale = 1.0 / (d as f32).sqrt();
    let mut ctx = vec![0f32; out.total() * h];
    let dst = SyncPtr(ctx.as_mut_ptr());
    let jobs = inp.rows.len() * heads;
    (0..jobs).into_par_iter().for_each(|job| {
      let dst = &dst;
      let (text, head) = (job / heads, job % heads);
      let len = inp.rows[text].0;
      let rows = out.rows[text].1;
      let base = inp.out[text] * 3 * h;
      let mut scores = vec![0f32; rows * len];
      let q = qkv[base + head * d..].as_ptr();
      let k = qkv[base + h + head * d..].as_ptr();
      let v = qkv[base + 2 * h + head * d..].as_ptr();
      let s3 = (3 * h) as isize;
      // SAFETY: q, k and v address `rows` resp. `len` rows of stride 3h
      // and d columns from this head's offset in this text's rows, all
      // inside `qkv`; `scores` is rows x len.
      unsafe {
        gemm::gemm(
          rows,
          len,
          d,
          scores.as_mut_ptr(),
          1,
          len as isize,
          false,
          q,
          1,
          s3,
          k,
          s3,
          1,
          0.0f32,
          1.0f32,
          false,
          false,
          false,
          gemm::Parallelism::None,
        );
      }
      kernels::softmax_rows(&mut scores, len, scale);
      // SAFETY: the destination is this text's `rows` output rows of
      // stride h, columns head*d..head*d+d of `ctx`, which no other job
      // writes and which outlives this call (for_each returns when all
      // jobs are done); v as above.
      unsafe {
        gemm::gemm(
          rows,
          d,
          len,
          dst.0.add(out.out[text] * h + head * d),
          1,
          h as isize,
          false,
          scores.as_ptr(),
          1,
          len as isize,
          v,
          1,
          s3,
          0.0f32,
          1.0f32,
          false,
          false,
          false,
          gemm::Parallelism::None,
        );
      }
    });
    ctx
  }
}

/// Per text of a group: (tokens in, rows kept), and where each text's
/// rows start in the stacked matrix.
#[derive(Clone)]
struct Spans {
  rows: Vec<(usize, usize)>,
  /// Start row of each text's kept rows.
  out: Vec<usize>,
}

impl Spans {
  fn new(rows: impl Iterator<Item = (usize, usize)>) -> Spans {
    let rows: Vec<(usize, usize)> = rows.collect();
    let mut out = Vec::with_capacity(rows.len());
    let mut at = 0;
    for &(_, keep) in &rows {
      out.push(at);
      at += keep;
    }
    Spans { rows, out }
  }

  fn total(&self) -> usize {
    self.rows.iter().map(|r| r.1).sum()
  }
}

/// Rows per parallel task of the row-wise kernels.
const ROW_CHUNK: usize = 64;

/// Runs `f` on every row (of `width`) of `x`, in parallel chunks.
fn par_rows(x: &mut [f32], width: usize, f: impl Fn(&mut [f32]) + Sync) {
  x.par_chunks_mut(width * ROW_CHUNK).for_each(&f);
}

/// Like [`par_rows`], with the matching rows of `y` beside.
fn par_rows2(
  x: &mut [f32],
  y: &[f32],
  width: usize,
  f: impl Fn(&mut [f32], &[f32]) + Sync,
) {
  x.par_chunks_mut(width * ROW_CHUNK)
    .zip(y.par_chunks(width * ROW_CHUNK))
    .for_each(|(a, b)| f(a, b));
}

/// A raw pointer that tasks writing disjoint parts of one buffer share.
struct SyncPtr(*mut f32);
// SAFETY: used only to let parallel tasks write disjoint regions of a
// buffer that outlives them (see the users).
unsafe impl Sync for SyncPtr {}
// SAFETY: as above.
unsafe impl Send for SyncPtr {}

/// `[rows, cols]` row-major to `[cols, rows]`.
fn transpose(a: &[f32], rows: usize, cols: usize) -> Vec<f32> {
  let mut t = vec![0f32; a.len()];
  for r in 0..rows {
    for c in 0..cols {
      t[c * rows + r] = a[r * cols + c];
    }
  }
  t
}

/// `out[m x n] = x[m x k] * w`, `w` being `[k, n]`, in tiles of up to
/// [`ROW_TILE`] rows and [`COL_TILE`] columns run in parallel.
fn matmul(x: &[f32], m: usize, k: usize, w: &[f32], n: usize, out: &mut [f32]) {
  assert!(x.len() >= m * k && w.len() >= n * k && out.len() >= m * n);
  let dst = SyncPtr(out.as_mut_ptr());
  let cols = n.div_ceil(COL_TILE);
  let tiles = m.div_ceil(ROW_TILE) * cols;
  (0..tiles).into_par_iter().for_each(|t| {
    let dst = &dst;
    let (i0, j0) = ((t / cols) * ROW_TILE, (t % cols) * COL_TILE);
    let (mt, nt) = (ROW_TILE.min(m - i0), COL_TILE.min(n - j0));
    // SAFETY: rows i0..i0+mt of x (stride k) and columns j0..j0+nt of
    // w's k rows (stride n) are inside x and w; the destination block
    // (rows i0..i0+mt of stride n, columns j0..j0+nt) is inside `out`,
    // written by this tile only, and `out` outlives the call.
    unsafe {
      gemm::gemm(
        mt,
        nt,
        k,
        dst.0.add(i0 * n + j0),
        1,
        n as isize,
        false,
        x.as_ptr().add(i0 * k),
        1,
        k as isize,
        w.as_ptr().add(j0),
        1,
        n as isize,
        0.0f32,
        1.0f32,
        false,
        false,
        false,
        gemm::Parallelism::None,
      );
    }
  });
}

#[cfg(test)]
mod tests {
  use super::*;

  /// The tiled product equals a plain triple loop.
  #[test]
  fn matmul_matches_naive() {
    let mut seed = 3u64;
    let mut rnd = move || {
      seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
      (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    };
    for (m, k, n) in [(1, 1, 1), (3, 5, 7), (17, 33, 200), (40, 384, 1536)] {
      let x: Vec<f32> = (0..m * k).map(|_| rnd()).collect();
      let w: Vec<f32> = (0..n * k).map(|_| rnd()).collect();
      let mut out = vec![0f32; m * n];
      matmul(&x, m, k, &transpose(&w, n, k), n, &mut out);
      for i in 0..m {
        for j in 0..n {
          let want: f64 = (0..k)
            .map(|p| f64::from(x[i * k + p]) * f64::from(w[j * k + p]))
            .sum();
          let got = f64::from(out[i * n + j]);
          assert!((got - want).abs() < 1e-4, "{m}x{k}x{n} [{i},{j}]");
        }
      }
    }
  }
}
