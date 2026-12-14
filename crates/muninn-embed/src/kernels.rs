//! Element-wise math of the encoder: layer normalisation, softmax and the
//! activations.
//!
//! `std`'s `exp`, `tanh` and an `erf` from a maths library are calls per
//! element, which no compiler vectorises; a long text needs tens of
//! millions of them (softmax over every attention score). The versions
//! here are branch-free polynomials that the compiler turns into SIMD
//! code, built once for the baseline instruction set and once for AVX2
//! with FMA (x86-64, picked at runtime). Their accuracy (a few units in
//! the last place) is far below what changes an embedding; the tests
//! compare them with `f64` references.

/// `exp(x)` for `f32`, accurate to about 2 ulp over the whole range;
/// 0 below about -87.3, `exp(88.7)` above that.
#[inline(always)]
pub(crate) fn exp(x: f32) -> f32 {
  // Cephes `expf`: x = n ln2 + r, |r| <= ln2/2, exp(r) by a polynomial,
  // 2^n built in the exponent bits. Rounding to the nearest integer adds
  // and subtracts 1.5 * 2^23, which needs no rounding instruction.
  const LOG2E: f32 = std::f32::consts::LOG2_E;
  const LN2_HI: f32 = 0.693_359_4;
  const LN2_LO: f32 = -2.121_944_4e-4;
  const MAGIC: f32 = 12_582_912.0;
  let x = x.clamp(-87.336_55, 88.376_26);
  // After adding MAGIC the integer n sits in the low mantissa bits of t,
  // so it is read from the bits (a float-to-int conversion with Rust's
  // saturating `as` would not vectorise).
  let t = x * LOG2E + MAGIC;
  let n_bits = (t.to_bits() as i32).wrapping_sub(MAGIC.to_bits() as i32);
  let n = t - MAGIC;
  let r = x - n * LN2_HI - n * LN2_LO;
  let mut p = 1.987_569_1e-4;
  p = p * r + 1.398_199_9e-3;
  p = p * r + 8.333_452e-3;
  p = p * r + 4.166_579_6e-2;
  p = p * r + 1.666_666_5e-1;
  p = p * r + 5e-1;
  let y = p * r * r + r + 1.0;
  // n is in -126..=127 after the clamp, so the exponent never wraps.
  let scale = f32::from_bits((n_bits.wrapping_add(127) as u32) << 23);
  y * scale
}

/// `erf(x)` for `f32`, accurate to a few ulp (the rational approximation
/// Eigen and XLA use).
#[inline(always)]
pub(crate) fn erf(x: f32) -> f32 {
  let x = x.clamp(-4.0, 4.0);
  let x2 = x * x;
  let mut p = -2.726_142_3e-10;
  p = p * x2 + 2.770_681_4e-8;
  p = p * x2 - 2.101_024e-6;
  p = p * x2 - 5.692_506_4e-5;
  p = p * x2 - 7.349_906e-4;
  p = p * x2 - 2.954_6e-3;
  p = p * x2 - 1.609_603_3e-2;
  p *= x;
  let mut q = -1.456_607_2e-5;
  q = q * x2 - 2.133_740_6e-4;
  q = q * x2 - 1.682_827e-3;
  q = q * x2 - 7.373_329_4e-3;
  q = q * x2 - 1.426_474e-2;
  p / q
}

/// `tanh(x)` for `f32` from [`exp`].
#[inline(always)]
pub(crate) fn tanh(x: f32) -> f32 {
  // tanh(x) = 1 - 2 / (exp(2x) + 1); exact enough away from 0, and near
  // 0 the odd polynomial takes over.
  let small = x.abs() < 0.0625;
  let x2 = x * x;
  let poly = x * (1.0 + x2 * (-1.0 / 3.0 + x2 * (2.0 / 15.0)));
  let big = 1.0 - 2.0 / (exp(2.0 * x) + 1.0);
  if small { poly } else { big }
}

/// Runs the build of kernel `$f` for the best instruction set: AVX-512
/// or AVX2 with FMA on x86-64 processors that have them, else the
/// baseline build.
macro_rules! dispatch {
  ($f:ident($($a:expr),*)) => {{
    #[cfg(target_arch = "x86_64")]
    {
      match level() {
        Level::Avx512 => {
          // SAFETY: the processor has AVX-512F, AVX2 and FMA (checked at
          // runtime by `level`), all that `avx512` needs.
          return unsafe { avx512::$f($($a),*) };
        }
        Level::Avx2 => {
          // SAFETY: the processor has AVX2 and FMA (checked at runtime by
          // `level`), all that `avx2` needs.
          return unsafe { avx2::$f($($a),*) };
        }
        Level::Base => {}
      }
    }
    generic::$f($($a),*)
  }};
}
use dispatch;

/// Which build of the kernels runs.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Level {
  Base,
  Avx2,
  Avx512,
}

/// The best build this x86-64 processor runs, capped like every muninn
/// kernel by `MUNINN_ISA` (see `muninn-simd`), so results can be
/// compared across builds.
#[cfg(target_arch = "x86_64")]
fn level() -> Level {
  use std::sync::OnceLock;
  static LEVEL: OnceLock<Level> = OnceLock::new();
  *LEVEL.get_or_init(|| {
    use std::arch::is_x86_feature_detected as has;
    let avx2 = has!("avx2") && has!("fma");
    match muninn_simd::kernels().isa {
      muninn_simd::Isa::Avx512 if avx2 && has!("avx512f") => Level::Avx512,
      muninn_simd::Isa::Avx512 | muninn_simd::Isa::Avx2 if avx2 => Level::Avx2,
      _ => Level::Base,
    }
  })
}

/// The activation between the two layers of a feed-forward block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Act {
  /// GELU with the error function (`hidden_act = "gelu"`).
  Gelu,
  /// GELU's tanh approximation (`"gelu_new"`, `"gelu_pytorch_tanh"`).
  GeluTanh,
  /// `max(0, x)`.
  Relu,
}

impl Act {
  /// The activation named by a model's `hidden_act`.
  pub(crate) fn parse(name: &str) -> Option<Act> {
    match name {
      "gelu" => Some(Act::Gelu),
      "gelu_new" | "gelu_pytorch_tanh" | "gelu_fast" => Some(Act::GeluTanh),
      "relu" => Some(Act::Relu),
      _ => None,
    }
  }
}

/// Adds `bias` to every row of `x` (rows of `bias.len()`) and applies
/// `act`, if any.
pub(crate) fn bias_act(x: &mut [f32], bias: &[f32], act: Option<Act>) {
  dispatch!(bias_act_impl(x, bias, act))
}

/// Adds `bias` and `residual` to `x`, row by row, then normalises each
/// row: `(x - mean) / sqrt(var + eps) * gamma + beta`.
pub(crate) fn bias_residual_norm(
  x: &mut [f32],
  bias: &[f32],
  residual: &[f32],
  gamma: &[f32],
  beta: &[f32],
  eps: f32,
) {
  dispatch!(bias_residual_norm_impl(x, bias, residual, gamma, beta, eps))
}

/// Normalises each row of `x` like [`bias_residual_norm`], without bias
/// or residual.
pub(crate) fn layer_norm(x: &mut [f32], gamma: &[f32], beta: &[f32], eps: f32) {
  dispatch!(layer_norm_impl(x, gamma, beta, eps))
}

/// Replaces each row of `x` (rows of `cols`) by the softmax of the row
/// times `scale`.
pub(crate) fn softmax_rows(x: &mut [f32], cols: usize, scale: f32) {
  dispatch!(softmax_rows_impl(x, cols, scale))
}

/// The kernels' bodies, written once and compiled per instruction set.
macro_rules! bodies {
  ($($attr:meta)?) => {
    #[allow(unused_imports)]
    use crate::kernels::{Act, erf, exp, tanh};

    $(#[$attr])?
    pub(crate) unsafe fn bias_act_impl(
      x: &mut [f32],
      bias: &[f32],
      act: Option<Act>,
    ) {
      let n = bias.len();
      for row in x.chunks_exact_mut(n) {
        for (v, b) in row.iter_mut().zip(bias) {
          *v += b;
        }
        match act {
          None => {}
          Some(Act::Gelu) => {
            for v in row.iter_mut() {
              *v = 0.5 * *v * (1.0 + erf(*v * std::f32::consts::FRAC_1_SQRT_2));
            }
          }
          Some(Act::GeluTanh) => {
            const C: f32 = 0.797_884_6;
            for v in row.iter_mut() {
              let x = *v;
              *v = 0.5 * x * (1.0 + tanh(C * (x + 0.044_715 * x * x * x)));
            }
          }
          Some(Act::Relu) => {
            for v in row.iter_mut() {
              *v = v.max(0.0);
            }
          }
        }
      }
    }

    /// Sum in eight interleaved partial sums (lane `i` adds elements
    /// `i, i + 8, ...`), combined pairwise: a fixed order the compiler
    /// can keep in SIMD registers, the same in every build.
    #[inline(always)]
    fn sum(x: &[f32]) -> f32 {
      let mut acc = [0f32; 8];
      let mut chunks = x.chunks_exact(8);
      for c in &mut chunks {
        for i in 0..8 {
          acc[i] += c[i];
        }
      }
      for (i, v) in chunks.remainder().iter().enumerate() {
        acc[i] += v;
      }
      ((acc[0] + acc[4]) + (acc[2] + acc[6]))
        + ((acc[1] + acc[5]) + (acc[3] + acc[7]))
    }

    /// The largest element (`-inf` for none), in eight lanes like [`sum`].
    #[inline(always)]
    fn max(x: &[f32]) -> f32 {
      let mut acc = [f32::NEG_INFINITY; 8];
      let mut chunks = x.chunks_exact(8);
      for c in &mut chunks {
        for i in 0..8 {
          acc[i] = if c[i] > acc[i] { c[i] } else { acc[i] };
        }
      }
      for (i, &v) in chunks.remainder().iter().enumerate() {
        acc[i] = if v > acc[i] { v } else { acc[i] };
      }
      acc.iter().fold(f32::NEG_INFINITY, |m, &v| if v > m { v } else { m })
    }

    #[inline(always)]
    fn norm_row(row: &mut [f32], gamma: &[f32], beta: &[f32], eps: f32) {
      let n = row.len() as f32;
      let mean = sum(row) / n;
      for v in row.iter_mut() {
        *v -= mean;
      }
      let mut sq = [0f32; 8];
      let mut chunks = row.chunks_exact(8);
      for c in &mut chunks {
        for i in 0..8 {
          sq[i] += c[i] * c[i];
        }
      }
      for (i, v) in chunks.remainder().iter().enumerate() {
        sq[i] += v * v;
      }
      let var = sum(&sq) / n;
      let inv = 1.0 / (var + eps).sqrt();
      for ((v, g), b) in row.iter_mut().zip(gamma).zip(beta) {
        *v = *v * inv * g + b;
      }
    }

    $(#[$attr])?
    pub(crate) unsafe fn bias_residual_norm_impl(
      x: &mut [f32],
      bias: &[f32],
      residual: &[f32],
      gamma: &[f32],
      beta: &[f32],
      eps: f32,
    ) {
      let n = bias.len();
      for (row, res) in x.chunks_exact_mut(n).zip(residual.chunks_exact(n)) {
        for ((v, b), r) in row.iter_mut().zip(bias).zip(res) {
          *v += b + r;
        }
        norm_row(row, gamma, beta, eps);
      }
    }

    $(#[$attr])?
    pub(crate) unsafe fn layer_norm_impl(
      x: &mut [f32],
      gamma: &[f32],
      beta: &[f32],
      eps: f32,
    ) {
      for row in x.chunks_exact_mut(gamma.len()) {
        norm_row(row, gamma, beta, eps);
      }
    }

    $(#[$attr])?
    pub(crate) unsafe fn softmax_rows_impl(
      x: &mut [f32],
      cols: usize,
      scale: f32,
    ) {
      for row in x.chunks_exact_mut(cols) {
        let top = max(row) * scale;
        // Exponentials and their sum in one pass, in the lanes of [`sum`].
        let mut acc = [0f32; 8];
        let mut chunks = row.chunks_exact_mut(8);
        for c in &mut chunks {
          for i in 0..8 {
            c[i] = exp(c[i] * scale - top);
            acc[i] += c[i];
          }
        }
        for (i, v) in chunks.into_remainder().iter_mut().enumerate() {
          *v = exp(*v * scale - top);
          acc[i] += *v;
        }
        let inv = 1.0 / sum(&acc);
        for v in row.iter_mut() {
          *v *= inv;
        }
      }
    }
  };
}

mod generic {
  // The baseline build: safe to call anywhere. The functions are
  // `unsafe` only because the AVX2 build of the same bodies must be;
  // these wrappers make them safe again.
  mod inner {
    bodies!();
  }
  use super::Act;

  pub(crate) fn bias_act_impl(x: &mut [f32], bias: &[f32], act: Option<Act>) {
    // SAFETY: the baseline build needs no processor feature.
    unsafe { inner::bias_act_impl(x, bias, act) }
  }

  pub(crate) fn bias_residual_norm_impl(
    x: &mut [f32],
    bias: &[f32],
    residual: &[f32],
    gamma: &[f32],
    beta: &[f32],
    eps: f32,
  ) {
    // SAFETY: as above.
    unsafe {
      inner::bias_residual_norm_impl(x, bias, residual, gamma, beta, eps)
    }
  }

  pub(crate) fn layer_norm_impl(
    x: &mut [f32],
    gamma: &[f32],
    beta: &[f32],
    eps: f32,
  ) {
    // SAFETY: as above.
    unsafe { inner::layer_norm_impl(x, gamma, beta, eps) }
  }

  pub(crate) fn softmax_rows_impl(x: &mut [f32], cols: usize, scale: f32) {
    // SAFETY: as above.
    unsafe { inner::softmax_rows_impl(x, cols, scale) }
  }
}

/// The same bodies compiled for AVX2 and FMA. Calling them on a processor
/// without both is undefined behaviour.
#[cfg(target_arch = "x86_64")]
mod avx2 {
  bodies!(target_feature(enable = "avx2,fma"));
}

/// The same bodies compiled for AVX-512F (with AVX2 and FMA). Calling
/// them on a processor without these is undefined behaviour.
#[cfg(target_arch = "x86_64")]
mod avx512 {
  bodies!(target_feature(enable = "avx512f,avx2,fma"));
}

#[cfg(test)]
mod tests {
  use super::*;

  /// Units in the last place between `a` and the exact `b`.
  fn ulps(a: f32, b: f64) -> f64 {
    let b32 = b as f32;
    let ulp = (f32::from_bits(b32.abs().to_bits() + 1) - b32.abs()) as f64;
    ((a as f64) - b).abs() / ulp.max(f64::from(f32::MIN_POSITIVE))
  }

  fn erf_ref(x: f64) -> f64 {
    // Series for small |x|, continued fraction of erfc for large: exact
    // to double precision over the tested range.
    if x.abs() < 2.5 {
      let mut sum = x;
      let mut term = x;
      let mut n = 0.0;
      while term.abs() > 1e-17 * sum.abs() {
        n += 1.0;
        term *= -x * x / n;
        sum += term / (2.0 * n + 1.0);
      }
      2.0 / std::f64::consts::PI.sqrt() * sum
    } else {
      let a = x.abs();
      let mut f = 0.0;
      for k in (1..200).rev() {
        f = (k as f64 / 2.0) / (a + f);
      }
      let erfc = (-a * a).exp() / std::f64::consts::PI.sqrt() / (a + f);
      (1.0 - erfc).copysign(x)
    }
  }

  fn grid() -> impl Iterator<Item = f32> {
    (-20_000..=20_000).map(|i| i as f32 * 0.004_37)
  }

  #[test]
  fn exp_matches_f64() {
    for x in grid().chain([-87.0, -50.0, 0.0, 1e-8, 50.0, 88.0]) {
      let got = exp(x);
      let want = f64::from(x).exp();
      assert!(ulps(got, want) <= 3.0, "exp({x}) = {got}, want {want}");
    }
    assert_eq!(exp(-1000.0), exp(-87.336_55));
    assert!(exp(-1000.0) < 1e-37);
    assert!(exp(f32::NEG_INFINITY) < 1e-37);
  }

  #[test]
  fn erf_matches_f64() {
    for x in grid() {
      let got = erf(x);
      let want = erf_ref(f64::from(x));
      assert!(
        (f64::from(got) - want).abs() <= 4e-7,
        "erf({x}) = {got}, want {want}"
      );
    }
  }

  #[test]
  fn tanh_matches_f64() {
    for x in grid() {
      let got = tanh(x);
      let want = f64::from(x).tanh();
      assert!(
        (f64::from(got) - want).abs() <= 2e-7 + 4e-7 * want.abs(),
        "tanh({x}) = {got}, want {want}"
      );
    }
  }

  /// Every build of the kernels equals a plain `f64` computation.
  #[test]
  fn kernels_match_reference() {
    let mut seed = 7u64;
    let mut rnd = move || {
      seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
      ((seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 8.0
    };
    for cols in [1usize, 3, 8, 17, 64, 384] {
      let rows = 5;
      let x: Vec<f32> = (0..rows * cols).map(|_| rnd()).collect();
      let bias: Vec<f32> = (0..cols).map(|_| rnd()).collect();
      let res: Vec<f32> = (0..rows * cols).map(|_| rnd()).collect();
      let gamma: Vec<f32> = (0..cols).map(|_| rnd()).collect();
      let beta: Vec<f32> = (0..cols).map(|_| rnd()).collect();
      // f64 references.
      let gelu = |v: f64| 0.5 * v * (1.0 + erf_ref(v / 2f64.sqrt()));
      let gelu_tanh = |v: f64| {
        0.5 * v * (1.0 + (0.797_884_560_8 * (v + 0.044_715 * v * v * v)).tanh())
      };
      let norm = |row: &[f64]| -> Vec<f64> {
        let n = row.len() as f64;
        let m = row.iter().sum::<f64>() / n;
        let var = row.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / n;
        row
          .iter()
          .enumerate()
          .map(|(i, v)| {
            (v - m) / (var + 1e-12).sqrt() * f64::from(gamma[i])
              + f64::from(beta[i])
          })
          .collect()
      };
      let close = |got: &[f32], want: &[f64], tol: f64, what: &str| {
        for (g, w) in got.iter().zip(want) {
          assert!(
            (f64::from(*g) - w).abs() <= tol * (1.0 + w.abs()),
            "{what} cols={cols}: {g} vs {w}"
          );
        }
      };
      for build in builds() {
        let name = format!("{build:?}");
        for (act, f) in [
          (None, (&|v: f64| v) as &dyn Fn(f64) -> f64),
          (Some(Act::Gelu), &gelu),
          (Some(Act::GeluTanh), &gelu_tanh),
          (Some(Act::Relu), &|v: f64| v.max(0.0)),
        ] {
          let mut got = x.clone();
          run!(build, bias_act_impl(&mut got, &bias, act));
          let want: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, v)| f(f64::from(*v) + f64::from(bias[i % cols])))
            .collect();
          close(&got, &want, 1e-6, &format!("{name} bias_act {act:?}"));
        }
        let mut got = x.clone();
        run!(
          build,
          bias_residual_norm_impl(&mut got, &bias, &res, &gamma, &beta, 1e-12)
        );
        let want: Vec<f64> = x
          .chunks(cols)
          .zip(res.chunks(cols))
          .flat_map(|(r, s)| {
            let row: Vec<f64> = r
              .iter()
              .zip(s)
              .enumerate()
              .map(|(i, (a, b))| {
                f64::from(*a) + f64::from(bias[i]) + f64::from(*b)
              })
              .collect();
            norm(&row)
          })
          .collect();
        if cols > 1 {
          close(&got, &want, 2e-5, &format!("{name} norm"));
        }
        let mut got = x.clone();
        run!(build, softmax_rows_impl(&mut got, cols, 0.3));
        let want: Vec<f64> = x
          .chunks(cols)
          .flat_map(|r| {
            let m = r.iter().fold(f64::MIN, |m, v| m.max(f64::from(*v)));
            let e: Vec<f64> = r
              .iter()
              .map(|v| ((f64::from(*v) - m) * 0.3).exp())
              .collect();
            let s: f64 = e.iter().sum();
            e.into_iter().map(move |v| v / s)
          })
          .collect();
        close(&got, &want, 1e-6, &format!("{name} softmax"));
        let mut got = x.clone();
        run!(build, layer_norm_impl(&mut got, &gamma, &beta, 1e-12));
        let want: Vec<f64> = x
          .chunks(cols)
          .flat_map(|r| {
            norm(&r.iter().map(|v| f64::from(*v)).collect::<Vec<_>>())
          })
          .collect();
        if cols > 1 {
          close(&got, &want, 2e-5, &format!("{name} layer_norm"));
        }
      }
    }
  }

  /// The builds of the kernels this processor runs.
  #[derive(Clone, Copy, Debug)]
  enum Build {
    Generic,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx512,
  }

  fn builds() -> Vec<Build> {
    #[allow(unused_mut)]
    let mut b = vec![Build::Generic];
    #[cfg(target_arch = "x86_64")]
    {
      use std::arch::is_x86_feature_detected as has;
      if has!("avx2") && has!("fma") {
        b.push(Build::Avx2);
        if has!("avx512f") {
          b.push(Build::Avx512);
        }
      }
    }
    b
  }

  /// Calls the kernel of `build`.
  macro_rules! run {
    ($b:expr, $f:ident($($a:expr),*)) => {
      match $b {
        Build::Generic => generic::$f($($a),*),
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `builds` lists only builds the processor supports.
        Build::Avx2 => unsafe { avx2::$f($($a),*) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: as above.
        Build::Avx512 => unsafe { avx512::$f($($a),*) },
      }
    };
  }
  use run;
}
