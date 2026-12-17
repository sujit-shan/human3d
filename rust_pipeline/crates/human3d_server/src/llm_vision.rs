use std::io::Cursor;
use std::time::{Duration, Instant};

use axum::extract::{Multipart, State};
use axum::http::StatusCode;
use axum::Json;
use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine;
use image::imageops::FilterType;
use image::ImageFormat;
use serde_json::{json, Value};

use crate::{json_err, AppState};

const SCHEMA_KEYS: &[&str] = &[
    "height",
    "chest_circumference_cm",
    "under_chest_circumference_cm",
    "waist_circumference_cm",
    "hips_circumference_cm",
    "pelvis_circumference_cm",
    "shoulder_width_cm",
    "front_build_cm",
    "neck_waist_length_front_cm",
    "arm_length_cm",
    "leg_length_cm",
    "thigh_circumference_cm",
    "neck_circumference_cm",
];

fn extract_json_dict(raw_text: &str) -> std::result::Result<serde_json::Map<String, Value>, String> {
    let mut txt = raw_text.trim();
    if txt.starts_with("```") {
        if let Some(nl) = txt.find('\n') {
            txt = &txt[nl + 1..];
        }
        txt = txt.trim_end_matches("```").trim();
    }
    let candidate = match (txt.find('{'), txt.rfind('}')) {
        (Some(s), Some(e)) if e >= s => &txt[s..=e],
        _ => txt,
    };
    let val: Value = serde_json::from_str(candidate).map_err(|e| format!("JSON parse error: {e}"))?;
    val.as_object()
        .cloned()
        .ok_or_else(|| "Model output was not a JSON object".to_string())
}

fn resize_jpeg_b64(raw_bytes: &[u8], max_dim: u32) -> String {
    let Ok(img) = image::load_from_memory(raw_bytes) else {
        return B64.encode(raw_bytes);
    };
    let (w, h) = (img.width(), img.height());
    let resized = if w.max(h) > max_dim {
        img.resize(max_dim, max_dim, FilterType::Triangle)
    } else {
        img
    };
    let mut out = Cursor::new(Vec::new());
    if resized.write_to(&mut out, ImageFormat::Jpeg).is_ok() {
        B64.encode(out.into_inner())
    } else {
        B64.encode(raw_bytes)
    }
}

async fn call_openai_vision(
    http: &reqwest::Client,
    endpoint_url: &str,
    label: &str,
    model_name: &str,
    api_key: &str,
    prompt: &str,
    front_bytes: &[u8],
    front_mime: &str,
    side_bytes: Option<&[u8]>,
    side_mime: &str,
    max_dim: Option<u32>,
    extra_body: Option<Value>,
    timeout_s: u64,
) -> std::result::Result<String, (StatusCode, Json<Value>)> {
    let (f_b64, f_mime) = match max_dim {
        Some(md) => (resize_jpeg_b64(front_bytes, md), "image/jpeg"),
        None => (B64.encode(front_bytes), front_mime),
    };
    let mut content_blocks = vec![
        json!({ "type": "text", "text": prompt }),
        json!({ "type": "image_url", "image_url": { "url": format!("data:{f_mime};base64,{f_b64}") } }),
    ];
    if let Some(sb) = side_bytes {
        let (s_b64, s_mime) = match max_dim {
            Some(md) => (resize_jpeg_b64(sb, md), "image/jpeg"),
            None => (B64.encode(sb), side_mime),
        };
        content_blocks.push(json!({
            "type": "image_url",
            "image_url": { "url": format!("data:{s_mime};base64,{s_b64}") }
        }));
    }

    let mut body = json!({
        "model": model_name,
        "temperature": 0.1,
        "max_tokens": 2200,
        "messages": [{ "role": "user", "content": content_blocks }]
    });
    if let (Some(obj), Some(extra)) = (body.as_object_mut(), extra_body.and_then(|v| v.as_object().cloned())) {
        for (k, v) in extra {
            obj.insert(k, v);
        }
    }

    let mut req = http
        .post(endpoint_url)
        .header("Content-Type", "application/json")
        .header("User-Agent", "curl/8.0")
        .timeout(Duration::from_secs(timeout_s));
    if !api_key.is_empty() {
        req = req.header("Authorization", format!("Bearer {api_key}"));
    }

    let resp = req
        .json(&body)
        .send()
        .await
        .map_err(|e| json_err(StatusCode::BAD_GATEWAY, format!("{label} request error: {e}")))?;

    let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let text = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        let preview: String = text.chars().take(300).collect();
        return Err(json_err(status, format!("{label} error ({status}) [{model_name}]: {preview}")));
    }

    let v: Value = serde_json::from_str(&text)
        .map_err(|e| json_err(StatusCode::BAD_GATEWAY, format!("{label} invalid JSON: {e}")))?;
    let msg = &v["choices"][0]["message"];
    let raw = msg["content"]
        .as_str()
        .or_else(|| msg["reasoning"].as_str())
        .unwrap_or("")
        .to_string();
    Ok(raw)
}

pub async fn measure_with_llm(
    State(st): State<AppState>,
    mut multipart: Multipart,
) -> std::result::Result<Json<Value>, (StatusCode, Json<Value>)> {
    let mut front_bytes: Vec<u8> = Vec::new();
    let mut front_mime = String::from("image/jpeg");
    let mut side_bytes: Option<Vec<u8>> = None;
    let mut side_mime = String::from("image/jpeg");
    let mut known_height = String::new();
    let mut weight = String::new();
    let mut gender = String::new();
    let mut clothing_type = String::from("casual");
    let mut api_key = String::new();
    let mut provider = String::from("gemini");
    let mut model = String::new();
    let mut base_url = String::new();

    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| json_err(StatusCode::BAD_REQUEST, format!("multipart error: {e}")))?
    {
        let name = field.name().unwrap_or("").to_string();
        match name.as_str() {
            "file" => {
                if let Some(ct) = field.content_type().filter(|c| c.starts_with("image/")) {
                    front_mime = ct.to_string();
                }
                front_bytes = field
                    .bytes()
                    .await
                    .map_err(|e| json_err(StatusCode::BAD_REQUEST, format!("file read error: {e}")))?
                    .to_vec();
            }
            "side_file" => {
                let has_name = field.file_name().map(|s| !s.is_empty()).unwrap_or(false);
                if let Some(ct) = field.content_type().filter(|c| c.starts_with("image/")) {
                    side_mime = ct.to_string();
                }
                let data = field.bytes().await.unwrap_or_default().to_vec();
                if has_name && !data.is_empty() {
                    side_bytes = Some(data);
                }
            }
            "known_height" => known_height = field.text().await.unwrap_or_default(),
            "weight" | "weight_kg" => {
                let t = field.text().await.unwrap_or_default();
                if !t.trim().is_empty() {
                    weight = t;
                }
            }
            "gender" => gender = field.text().await.unwrap_or_default(),
            "clothing_type" => clothing_type = field.text().await.unwrap_or_else(|_| "casual".into()),
            "api_key" => api_key = field.text().await.unwrap_or_default(),
            "provider" => provider = field.text().await.unwrap_or_else(|_| "gemini".into()),
            "model" => model = field.text().await.unwrap_or_default(),
            "base_url" => base_url = field.text().await.unwrap_or_default(),
            _ => {
                let _ = field.bytes().await;
            }
        }
    }

    if front_bytes.is_empty() {
        return Err(json_err(StatusCode::BAD_REQUEST, "Empty image upload."));
    }

    let mut prov = provider.trim().to_ascii_lowercase();
    let explicit_key = api_key.trim().to_string();
    if explicit_key.starts_with("sk-orca-") {
        prov = "orcarouter".into();
    } else if explicit_key.starts_with("sk-or-") {
        prov = "openrouter".into();
    } else if explicit_key.starts_with("gsk_") {
        prov = "groq".into();
    }

    let env_or_empty = |k: &str| std::env::var(k).unwrap_or_default().trim().to_string();
    let mut omni_base = String::new();
    let resolved_key = match prov.as_str() {
        "orcarouter" => {
            let k = if !explicit_key.is_empty() { explicit_key } else { env_or_empty("ORCA_API_KEY") };
            if k.is_empty() {
                return Err(json_err(StatusCode::BAD_REQUEST, "ORCA_API_KEY is not configured."));
            }
            k
        }
        "groq" => {
            let k = if !explicit_key.is_empty() { explicit_key } else { env_or_empty("GROQ_API_KEY") };
            if k.is_empty() {
                return Err(json_err(StatusCode::BAD_REQUEST, "GROQ_API_KEY is not configured."));
            }
            k
        }
        "flaqai" => {
            let k = if !explicit_key.is_empty() { explicit_key } else { env_or_empty("FLAQ_API_KEY") };
            if k.is_empty() {
                return Err(json_err(StatusCode::BAD_REQUEST, "FLAQ_API_KEY is not configured."));
            }
            k
        }
        "openrouter" => {
            let k = if !explicit_key.is_empty() { explicit_key } else { env_or_empty("OPENROUTER_API_KEY") };
            if k.is_empty() {
                return Err(json_err(StatusCode::BAD_REQUEST, "OPENROUTER_API_KEY is not configured."));
            }
            k
        }
        "omnirouter" => {
            let k = if !explicit_key.is_empty() { explicit_key } else { env_or_empty("OMNIROUTER_API_KEY") };
            let raw_b = if !base_url.trim().is_empty() {
                base_url.trim().to_string()
            } else {
                std::env::var("OMNIROUTER_BASE_URL").unwrap_or_else(|_| "http://localhost:20128/v1".into())
            };
            omni_base = raw_b.trim().trim_end_matches('/').to_string();
            if k.is_empty() && !omni_base.contains("localhost") && !omni_base.contains("127.0.0.1") {
                return Err(json_err(StatusCode::BAD_REQUEST, "OMNIROUTER_API_KEY is required for hosted OmniRouter URLs."));
            }
            k
        }
        _ => {
            prov = "gemini".into();
            let k = if !explicit_key.is_empty() { explicit_key } else { env_or_empty("GEMINI_API_KEY") };
            if k.is_empty() {
                return Err(json_err(StatusCode::BAD_REQUEST, "GEMINI_API_KEY is not configured."));
            }
            k
        }
    };

    let mut meta_parts = Vec::new();
    let is_set = |s: &str| !matches!(s.trim(), "" | "null" | "undefined" | "0");
    if is_set(&known_height) {
        meta_parts.push(format!("- Known Height: {} cm", known_height.trim()));
    }
    if is_set(&weight) {
        meta_parts.push(format!("- Known Weight: {} kg", weight.trim()));
    }
    if is_set(&gender) && !gender.trim().eq_ignore_ascii_case("auto") {
        meta_parts.push(format!("- Gender: {}", gender.trim()));
    }
    if !clothing_type.trim().is_empty() {
        meta_parts.push(format!("- Clothing: {}", clothing_type.trim()));
    }
    let meta_block = if meta_parts.is_empty() {
        "- No extra biometrics provided (estimate from visual proportions).".to_string()
    } else {
        meta_parts.join("\n")
    };

    let mut schema_map = serde_json::Map::new();
    for &k in SCHEMA_KEYS {
        schema_map.insert(k.to_string(), json!(0.0));
    }
    let schema_json = serde_json::to_string_pretty(&Value::Object(schema_map)).unwrap_or_default();

    let prompt = format!(
        "You are an expert anthropometry and tailoring measurement specialist.\n\
         Analyze the attached full-body photo(s) (front view, plus side profile if provided).\n\
         Subject metadata:\n{meta_block}\n\n\
         Use these exact tailoring definitions in centimeters (cm):\n\
         - height: total standing stature from sole to crown\n\
         - chest_circumference_cm: fullest chest / bust circumference\n\
         - under_chest_circumference_cm: ribcage band directly below bust / pectorals\n\
         - waist_circumference_cm: natural narrowest waist / navel circumference\n\
         - hips_circumference_cm: upper-hip / iliac crest circumference (just below waist)\n\
         - pelvis_circumference_cm: widest gluteal / seat circumference\n\
         - shoulder_width_cm: acromion-to-acromion shoulder breadth\n\
         - front_build_cm: anterior chest width across pectoral / axillary folds\n\
         - neck_waist_length_front_cm: front vertical distance from collarbone / neck base to waist\n\
         - arm_length_cm: shoulder tip to wrist\n\
         - leg_length_cm: outseam length from waist / hip beltline down to floor (NOT crotch inseam)\n\
         - thigh_circumference_cm: upper thigh circumference below gluteal fold\n\
         - neck_circumference_cm: neck circumference at base / mid-neck\n\n\
         Return ONLY valid JSON with these exact numeric keys:\n{schema_json}"
    );

    let t0 = Instant::now();
    let has_side = side_bytes.is_some();
    let sb_ref = side_bytes.as_deref();

    let (model_name, raw_text) = match prov.as_str() {
        "groq" => {
            let m = if !model.trim().is_empty() { model.trim().to_string() } else { std::env::var("GROQ_MODEL").unwrap_or_else(|_| "qwen/qwen3.8-27b".into()) };
            let r = call_openai_vision(
                &st.http, "https://api.groq.com/openai/v1/chat/completions", "Groq API",
                &m, &resolved_key, &prompt, &front_bytes, &front_mime, sb_ref, &side_mime,
                Some(512), Some(json!({ "temperature": 0.0, "max_tokens": 600, "response_format": { "type": "json_object" } })), 60,
            ).await?;
            (m, r)
        }
        "orcarouter" => {
            let m = if !model.trim().is_empty() { model.trim().to_string() } else { std::env::var("ORCA_MODEL").unwrap_or_else(|_| "anthropic/claude-sonnet-5.5".into()) };
            let r = call_openai_vision(
                &st.http, "https://api.orcarouter.ai/v1/chat/completions", "OrcaRouter",
                &m, &resolved_key, &prompt, &front_bytes, &front_mime, sb_ref, &side_mime,
                None, Some(json!({ "temperature": 0.0, "max_tokens": 600 })), 90,
            ).await?;
            (m, r)
        }
        "flaqai" => {
            let m = if !model.trim().is_empty() { model.trim().to_string() } else { std::env::var("FLAQ_MODEL").unwrap_or_else(|_| "gemini-3.7-flash-image-to-text".into()) };
            let r = call_openai_vision(
                &st.http, "https://api.flaq.ai/api/v1/chat/completions", "Flaq AI",
                &m, &resolved_key, &prompt, &front_bytes, &front_mime, sb_ref, &side_mime,
                Some(1024), None, 60,
            ).await?;
            (m, r)
        }
        "openrouter" => {
            let m = if !model.trim().is_empty() { model.trim().to_string() } else { std::env::var("OPENROUTER_MODEL").unwrap_or_else(|_| "nvidia/nemotron-3.5-super-vl:free".into()) };
            let r = call_openai_vision(
                &st.http, "https://openrouter.ai/api/v1/chat/completions", "OpenRouter",
                &m, &resolved_key, &prompt, &front_bytes, &front_mime, sb_ref, &side_mime,
                Some(768), Some(json!({ "temperature": 0.0, "max_tokens": 4000, "reasoning": { "effort": "low" } })), 60,
            ).await?;
            (m, r)
        }
        "omnirouter" => {
            let m = if !model.trim().is_empty() { model.trim().to_string() } else { std::env::var("OMNIROUTER_MODEL").unwrap_or_else(|_| "auto/best-free".into()) };
            let ep = if omni_base.ends_with("/chat/completions") { omni_base } else { format!("{omni_base}/chat/completions") };
            let r = call_openai_vision(
                &st.http, &ep, "OmniRouter",
                &m, &resolved_key, &prompt, &front_bytes, &front_mime, sb_ref, &side_mime,
                Some(768), Some(json!({ "temperature": 0.0, "max_tokens": 2500 })), 60,
            ).await?;
            (m, r)
        }
        _ => {
            let raw_m = if !model.trim().is_empty() { model.trim().to_string() } else { std::env::var("GEMINI_MODEL").unwrap_or_else(|_| "models/gemini-3-flash-preview".into()) };
            let mut m = if raw_m.starts_with("models/") { raw_m } else { format!("models/{raw_m}") };
            let mut parts = vec![
                json!({ "text": prompt }),
                json!({ "inline_data": { "mime_type": front_mime, "data": B64.encode(&front_bytes) } }),
            ];
            if let Some(sb) = sb_ref {
                parts.push(json!({ "inline_data": { "mime_type": side_mime, "data": B64.encode(sb) } }));
            }
            let payload = json!({
                "contents": [{ "role": "user", "parts": parts }],
                "generationConfig": { "temperature": 0.0, "responseMimeType": "application/json" }
            });
            let mut url = format!("https://generativelanguage.googleapis.com/v1beta/{m}:generateContent?key={resolved_key}");
            let mut resp = st.http.post(&url).json(&payload).timeout(Duration::from_secs(60)).send().await
                .map_err(|e| json_err(StatusCode::BAD_GATEWAY, format!("Gemini request error: {e}")))?;
            if resp.status().as_u16() == 429 && m != "models/gemini-3.1-flash-lite" {
                m = "models/gemini-3.1-flash-lite".into();
                url = format!("https://generativelanguage.googleapis.com/v1beta/{m}:generateContent?key={resolved_key}");
                resp = st.http.post(&url).json(&payload).timeout(Duration::from_secs(60)).send().await
                    .map_err(|e| json_err(StatusCode::BAD_GATEWAY, format!("Gemini retry error: {e}")))?;
            }
            let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
            let txt = resp.text().await.unwrap_or_default();
            if !status.is_success() {
                let preview: String = txt.chars().take(300).collect();
                return Err(json_err(status, format!("Gemini API error ({status}) [{m}]: {preview}")));
            }
            let gv: Value = serde_json::from_str(&txt)
                .map_err(|e| json_err(StatusCode::BAD_GATEWAY, format!("Gemini JSON parse error: {e}")))?;
            let r = gv["candidates"][0]["content"]["parts"][0]["text"].as_str().unwrap_or("").to_string();
            (m, r)
        }
    };

    let parsed = extract_json_dict(&raw_text)
        .map_err(|e| json_err(StatusCode::INTERNAL_SERVER_ERROR, format!("{} parsing failed: {e}", prov.to_ascii_uppercase())))?;
    let mut cleaned = serde_json::Map::new();
    for &k in SCHEMA_KEYS {
        if let Some(val) = parsed.get(k).and_then(|v| v.as_f64()) {
            cleaned.insert(k.to_string(), json!((val * 10.0).round() / 10.0));
        }
    }

    let elapsed_s = ((t0.elapsed().as_secs_f64()) * 100.0).round() / 100.0;
    Ok(Json(json!({
        "success": true,
        "provider": prov,
        "model": model_name,
        "dual_view": has_side,
        "elapsed_s": elapsed_s,
        "measurements": cleaned
    })))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_json_from_markdown_fence() {
        let raw = "```json\n{\"height\": 175.0, \"waist_circumference_cm\": 80.2}\n```";
        let map = extract_json_dict(raw).expect("should parse fenced json");
        assert_eq!(map["height"].as_f64(), Some(175.0));
    }
}
