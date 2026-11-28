//! A minimal blocking HTTP/1.1 client for the command-line tool, enough
//! to ask a running server for a backup. Plain `http://` only: for a
//! server behind a TLS proxy, call the endpoint with any HTTP client.

use std::io::{Read, Write};
use std::net::TcpStream;

use serde_json::Value;

/// Sends `body` as JSON with `POST` to `path` under `base` (for example
/// `http://127.0.0.1:7700`, optionally with a path prefix) and returns
/// the status code and the JSON response.
pub(crate) fn post_json(
  base: &str,
  path: &str,
  body: &Value,
  api_key: Option<&str>,
) -> Result<(u16, Value), String> {
  let rest = base.strip_prefix("http://").ok_or_else(|| {
    if base.starts_with("https://") {
      format!(
        "{base}: https is not supported here; send POST {path} with an \
         HTTP client such as curl"
      )
    } else {
      format!("{base}: the server address must start with http://")
    }
  })?;
  let (authority, prefix) = match rest.find('/') {
    Some(i) => (&rest[..i], rest[i..].trim_end_matches('/')),
    None => (rest, ""),
  };
  if authority.is_empty() {
    return Err(format!("{base}: no host in the server address"));
  }
  let has_port = authority.rsplit_once(':').is_some_and(|(h, p)| {
    !p.is_empty()
      && p.bytes().all(|b| b.is_ascii_digit())
      && (!h.starts_with('[') || h.ends_with(']'))
  });
  let addr = if has_port {
    authority.to_string()
  } else {
    format!("{authority}:80")
  };
  let payload = body.to_string();
  let mut head = format!(
    "POST {prefix}{path} HTTP/1.1\r\nHost: {authority}\r\n\
     Content-Type: application/json\r\nContent-Length: {}\r\n\
     Connection: close\r\n",
    payload.len()
  );
  if let Some(k) = api_key {
    head += &format!("Authorization: Bearer {k}\r\n");
  }
  head += "\r\n";
  let fail = |e: std::io::Error| format!("talking to {base}: {e}");
  let mut s = TcpStream::connect(&addr).map_err(fail)?;
  s.write_all(head.as_bytes()).map_err(fail)?;
  s.write_all(payload.as_bytes()).map_err(fail)?;
  let mut resp = Vec::new();
  s.read_to_end(&mut resp).map_err(fail)?;
  parse_response(&resp).map_err(|e| format!("{base}: {e}"))
}

/// Splits a whole HTTP/1.1 response into status and JSON body.
fn parse_response(resp: &[u8]) -> Result<(u16, Value), String> {
  let split = resp
    .windows(4)
    .position(|w| w == b"\r\n\r\n")
    .ok_or("incomplete HTTP response")?;
  let head = String::from_utf8_lossy(&resp[..split]);
  let mut body = resp[split + 4..].to_vec();
  let mut lines = head.split("\r\n");
  let status = lines
    .next()
    .and_then(|l| l.split(' ').nth(1))
    .and_then(|c| c.parse().ok())
    .ok_or("malformed HTTP status line")?;
  let chunked = lines.any(|l| {
    l.split_once(':').is_some_and(|(k, v)| {
      k.trim().eq_ignore_ascii_case("transfer-encoding")
        && v.trim().eq_ignore_ascii_case("chunked")
    })
  });
  if chunked {
    body = dechunk(&body)?;
  }
  if body.iter().all(u8::is_ascii_whitespace) {
    return Ok((status, Value::Null));
  }
  let v = serde_json::from_slice(&body)
    .map_err(|e| format!("response is not JSON: {e}"))?;
  Ok((status, v))
}

/// Decodes a `Transfer-Encoding: chunked` body.
fn dechunk(mut b: &[u8]) -> Result<Vec<u8>, String> {
  let mut out = Vec::new();
  loop {
    let eol = b
      .windows(2)
      .position(|w| w == b"\r\n")
      .ok_or("truncated chunked body")?;
    let size = std::str::from_utf8(&b[..eol])
      .ok()
      .map(|s| s.split(';').next().unwrap_or("").trim())
      .and_then(|s| usize::from_str_radix(s, 16).ok())
      .ok_or("malformed chunk size")?;
    b = &b[eol + 2..];
    if size == 0 {
      return Ok(out);
    }
    if b.len() < size + 2 {
      return Err("truncated chunked body".into());
    }
    out.extend_from_slice(&b[..size]);
    b = &b[size + 2..];
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn parses_plain_and_chunked_responses() {
    let plain = b"HTTP/1.1 200 OK\r\ncontent-length: 8\r\n\r\n{\"a\": 1}";
    assert_eq!(
      parse_response(plain).unwrap(),
      (200, serde_json::json!({"a": 1}))
    );
    let chunked =
      b"HTTP/1.1 403 Forbidden\r\nTransfer-Encoding: chunked\r\n\r\n\
      4\r\n{\"a\"\r\n4\r\n: 2}\r\n0\r\n\r\n";
    assert_eq!(
      parse_response(chunked).unwrap(),
      (403, serde_json::json!({"a": 2}))
    );
    assert!(parse_response(b"HTTP/1.1 200 OK\r\n").is_err());
    assert!(dechunk(b"5\r\nab").is_err());
  }

  #[test]
  fn refuses_https_and_bad_addresses() {
    let v = serde_json::json!({});
    assert!(
      post_json("https://x", "/v1/backup", &v, None)
        .unwrap_err()
        .contains("https is not supported")
    );
    assert!(post_json("ftp://x", "/v1/backup", &v, None).is_err());
    assert!(post_json("http://", "/v1/backup", &v, None).is_err());
  }
}
