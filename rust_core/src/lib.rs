use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use std::fs;

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut out, "{:02x}", b);
    }
    out
}

/// Parallel file read + size/binary check + SHA-256 + UTF-8 decode.
/// Returns a list of (status, size_bytes, sha256_hex, text) aligned 1:1 with `paths`.
/// `status` is "ok" or one of "empty" | "too_large" | "binary" | "read_error".
#[pyfunction]
fn read_and_hash_files(
    py: Python<'_>,
    paths: Vec<String>,
    max_file_size_bytes: u64,
) -> Vec<(String, u64, String, String)> {
    py.allow_threads(|| {
        paths
            .par_iter()
            .map(|p| {
                let meta = match fs::metadata(p) {
                    Ok(m) if m.is_file() => m,
                    _ => return ("read_error".to_string(), 0, String::new(), String::new()),
                };
                let size = meta.len();
                if size == 0 {
                    return ("empty".to_string(), 0, String::new(), String::new());
                }
                if size > max_file_size_bytes {
                    return ("too_large".to_string(), size, String::new(), String::new());
                }
                let raw = match fs::read(p) {
                    Ok(b) => b,
                    Err(_) => return ("read_error".to_string(), 0, String::new(), String::new()),
                };
                let sample_len = raw.len().min(2048);
                if raw[..sample_len].contains(&0u8) {
                    return ("binary".to_string(), size, String::new(), String::new());
                }
                let hash = sha256_hex(&raw);
                let text = String::from_utf8_lossy(&raw).into_owned();
                ("ok".to_string(), size, hash, text)
            })
            .collect()
    })
}

/// Parallel dot-product over raw little-endian f32 SQLite BLOBs without stacking a 2D NumPy matrix.
/// Returns Vec<Option<f32>> (None if a blob's dimension doesn't match `query`).
#[pyfunction]
fn cosine_scores(
    py: Python<'_>,
    blobs: Vec<Bound<'_, PyBytes>>,
    query: Vec<f32>,
) -> Vec<Option<f32>> {
    let raw_slices: Vec<Vec<u8>> = blobs.into_iter().map(|b| b.as_bytes().to_vec()).collect();
    let expected_bytes = query.len() * 4;

    py.allow_threads(|| {
        raw_slices
            .par_iter()
            .map(|bytes| {
                if bytes.len() != expected_bytes {
                    return None;
                }
                let mut acc = 0.0f32;
                for (chunk, &q) in bytes.chunks_exact(4).zip(query.iter()) {
                    let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    acc += v * q;
                }
                Some(acc)
            })
            .collect()
    })
}

#[pymodule]
fn local_rag_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(read_and_hash_files, m)?)?;
    m.add_function(wrap_pyfunction!(cosine_scores, m)?)?;
    Ok(())
}
