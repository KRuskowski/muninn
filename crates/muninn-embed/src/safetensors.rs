//! Reads tensors from a `.safetensors` file: an 8-byte little-endian
//! header length, a JSON header naming each tensor's dtype, shape and
//! byte range, then the data. Only what an encoder needs is supported:
//! `F32`, `F16` and `BF16` tensors, converted to `f32`.

use std::collections::HashMap;

use muninn_core::{Error, Result};

/// One tensor's place in the file.
struct Entry {
  dtype: String,
  shape: Vec<usize>,
  start: usize,
  end: usize,
}

/// A parsed file: its bytes and the tensor table.
pub(crate) struct SafeTensors {
  bytes: Vec<u8>,
  data_start: usize,
  entries: HashMap<String, Entry>,
}

fn bad(msg: impl std::fmt::Display) -> Error {
  Error::corrupt(format!("model.safetensors: {msg}"))
}

impl SafeTensors {
  /// Parses the header of `bytes` (a whole file).
  pub(crate) fn parse(bytes: Vec<u8>) -> Result<SafeTensors> {
    let head: [u8; 8] = bytes
      .get(..8)
      .and_then(|b| b.try_into().ok())
      .ok_or_else(|| bad("shorter than its header"))?;
    let n = usize::try_from(u64::from_le_bytes(head))
      .map_err(|_| bad("header length out of range"))?;
    let data_start = 8usize
      .checked_add(n)
      .filter(|&e| e <= bytes.len())
      .ok_or_else(|| bad("header runs past the end of the file"))?;
    let header: serde_json::Value =
      serde_json::from_slice(&bytes[8..data_start])
        .map_err(|e| bad(format!("header is not JSON: {e}")))?;
    let header = header
      .as_object()
      .ok_or_else(|| bad("header not an object"))?;
    let data_len = bytes.len() - data_start;
    let mut entries = HashMap::new();
    for (name, v) in header {
      if name == "__metadata__" {
        continue;
      }
      let dtype = v
        .get("dtype")
        .and_then(|d| d.as_str())
        .ok_or_else(|| bad(format!("{name}: no dtype")))?
        .to_string();
      let shape = v
        .get("shape")
        .and_then(|s| s.as_array())
        .ok_or_else(|| bad(format!("{name}: no shape")))?
        .iter()
        .map(|d| d.as_u64().and_then(|d| usize::try_from(d).ok()))
        .collect::<Option<Vec<usize>>>()
        .ok_or_else(|| bad(format!("{name}: bad shape")))?;
      let off = v
        .get("data_offsets")
        .and_then(|o| o.as_array())
        .filter(|o| o.len() == 2)
        .and_then(|o| {
          let a = usize::try_from(o[0].as_u64()?).ok()?;
          let b = usize::try_from(o[1].as_u64()?).ok()?;
          Some((a, b))
        })
        .ok_or_else(|| bad(format!("{name}: bad data_offsets")))?;
      if off.0 > off.1 || off.1 > data_len {
        return Err(bad(format!("{name}: data outside the file")));
      }
      entries.insert(
        name.clone(),
        Entry {
          dtype,
          shape,
          start: off.0,
          end: off.1,
        },
      );
    }
    Ok(SafeTensors {
      bytes,
      data_start,
      entries,
    })
  }

  /// Whether a tensor called `name` exists.
  pub(crate) fn contains(&self, name: &str) -> bool {
    self.entries.contains_key(name)
  }

  /// Tensor `name` as `f32`, checked to have `shape`.
  pub(crate) fn get(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let e = self
      .entries
      .get(name)
      .ok_or_else(|| bad(format!("tensor {name} is missing")))?;
    if e.shape != shape {
      return Err(bad(format!(
        "tensor {name} has shape {:?}, expected {shape:?}",
        e.shape
      )));
    }
    let count: usize = shape.iter().product();
    let width = match e.dtype.as_str() {
      "F32" => 4,
      "F16" | "BF16" => 2,
      d => {
        return Err(Error::invalid(format!(
          "model.safetensors: tensor {name} has dtype {d}; muninn reads \
           F32, F16 and BF16"
        )));
      }
    };
    if e.end - e.start != count * width {
      return Err(bad(format!("tensor {name}: size does not match shape")));
    }
    let raw = &self.bytes[self.data_start + e.start..self.data_start + e.end];
    Ok(match e.dtype.as_str() {
      "F32" => raw
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect(),
      "F16" => raw
        .chunks_exact(2)
        .map(|b| muninn_simd::f16_to_f32(u16::from_le_bytes([b[0], b[1]])))
        .collect(),
      // bfloat16 is the upper half of an f32.
      _ => raw
        .chunks_exact(2)
        .map(|b| {
          f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16)
        })
        .collect(),
    })
  }
}

/// Writes a `.safetensors` file of `F32` tensors (for tests and tools).
pub(crate) fn write_f32(tensors: &[(&str, &[usize], &[f32])]) -> Vec<u8> {
  let mut header = serde_json::Map::new();
  let mut off = 0usize;
  for (name, shape, data) in tensors {
    let len = data.len() * 4;
    header.insert(
      (*name).to_string(),
      serde_json::json!({
        "dtype": "F32", "shape": shape, "data_offsets": [off, off + len]
      }),
    );
    off += len;
  }
  let mut h = serde_json::to_vec(&header).unwrap_or_default();
  while !h.len().is_multiple_of(8) {
    h.push(b' ');
  }
  let mut out = Vec::with_capacity(8 + h.len() + off);
  out.extend_from_slice(&(h.len() as u64).to_le_bytes());
  out.extend_from_slice(&h);
  for (_, _, data) in tensors {
    for v in *data {
      out.extend_from_slice(&v.to_le_bytes());
    }
  }
  out
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn round_trip_and_errors() {
    let b =
      write_f32(&[("a", &[2, 2], &[1.0, 2.0, 3.0, 4.0]), ("b", &[1], &[5.0])]);
    let t = SafeTensors::parse(b.clone()).unwrap();
    assert_eq!(t.get("a", &[2, 2]).unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
    assert_eq!(t.get("b", &[1]).unwrap(), vec![5.0]);
    assert!(t.get("a", &[4]).is_err());
    assert!(t.get("c", &[1]).is_err());
    // Data cut short: the table points past the end.
    assert!(SafeTensors::parse(b[..b.len() - 1].to_vec()).is_err());
    assert!(SafeTensors::parse(b[..7].to_vec()).is_err());
    let mut huge = b.clone();
    huge[..8].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(SafeTensors::parse(huge).is_err());
  }

  #[test]
  fn half_precision() {
    // 1.5 as F16 (0x3e00) and as BF16 (0x3fc0).
    let header = br#"{"h":{"dtype":"F16","shape":[1],"data_offsets":[0,2]},"b":{"dtype":"BF16","shape":[1],"data_offsets":[2,4]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    bytes.extend_from_slice(&0x3e00u16.to_le_bytes());
    bytes.extend_from_slice(&0x3fc0u16.to_le_bytes());
    let t = SafeTensors::parse(bytes).unwrap();
    assert_eq!(t.get("h", &[1]).unwrap(), vec![1.5]);
    assert_eq!(t.get("b", &[1]).unwrap(), vec![1.5]);
  }
}
