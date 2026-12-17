use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine;

use crate::StatusCode;
use axum::Json;
use serde_json::{json, Value};

/// Decodes base64-encoded packed little-endian f32 triplets (`[N, 3]`) into `Vec<[f32; 3]>`.
pub fn decode_f32_triplets_b64(b64: &str) -> Result<Vec<[f32; 3]>, (StatusCode, Json<Value>)> {
    let raw = B64.decode(b64.as_bytes()).map_err(|e| {
        (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "success": false, "message": format!("base64 decode error: {e}") })),
        )
    })?;
    if raw.len() % 12 != 0 {
        return Err((
            StatusCode::BAD_GATEWAY,
            Json(json!({ "success": false, "message": format!("invalid f32x3 byte length: {}", raw.len()) })),
        ));
    }
    let mut out = Vec::with_capacity(raw.len() / 12);
    for chunk in raw.chunks_exact(12) {
        let x = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let y = f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        let z = f32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
        out.push([x, y, z]);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_f32_triplets() {
        let mut bytes = Vec::new();
        for v in [1.5_f32, -2.25_f32, 3.75_f32] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let b64 = B64.encode(&bytes);
        let decoded = decode_f32_triplets_b64(&b64).expect("should decode");
        assert_eq!(decoded, vec![[1.5_f32, -2.25_f32, 3.75_f32]]);
    }
}
