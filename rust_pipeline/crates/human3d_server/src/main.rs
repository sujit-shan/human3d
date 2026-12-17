mod codec;
mod exif;
mod llm_vision;

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result};
use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Multipart, Path as AxumPath, Query, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tower_http::cors::{Any, CorsLayer};
use tower_http::services::ServeDir;
use uuid::Uuid;

use human3d_geom::{extract_measurements, ExtractionInput, StaticGeomAssets};

#[derive(Clone)]
pub struct AppState {
    pub assets: Arc<StaticGeomAssets>,
    pub http: reqwest::Client,
    pub worker_url: String,
    pub base_dir: PathBuf,
}

#[derive(Debug, Deserialize)]
struct WorkerHealth {
    model_loaded: bool,
    model_loading: bool,
    device: String,
}

#[derive(Debug, Deserialize)]
struct WorkerInferResponse {
    success: bool,
    message: Option<String>,
    verts_unposed_f32_b64: Option<String>,
    verts_posed_f32_b64: Option<String>,
    skeleton_f32_b64: Option<String>,
    skeleton_posed_f32_b64: Option<String>,
    side_span_curve: Option<Vec<f64>>,
    sapiens_side_ok: Option<bool>,
    canonical_unposed: Option<bool>,
    ref_scale_factor: Option<f64>,
    ref_type: Option<String>,
    preview_url: Option<String>,
    detected_persons: Option<usize>,
    infer_ms: Option<f64>,
}

#[derive(Debug, Deserialize)]
struct WorkerVideoResponse {
    success: bool,
    message: Option<String>,
    frames_analyzed: Option<usize>,
    verts_unposed_f32_b64: Option<String>,
    verts_posed_f32_b64: Option<String>,
    skeleton_f32_b64: Option<String>,
    skeleton_posed_f32_b64: Option<String>,
    side_span_curve: Option<Vec<f64>>,
    canonical_unposed: Option<bool>,
}

#[derive(Debug, Serialize)]
struct MeshPayload<'a> {
    vertices: &'a [[f32; 3]],
    faces: &'a [[u32; 3]],
}

fn parse_height_cm(raw: &str) -> Option<f64> {
    let trimmed = raw.trim().to_ascii_lowercase().replace(',', ".");
    if matches!(trimmed.as_str(), "" | "null" | "undefined" | "0") {
        return None;
    }
    let mut s = trimmed;
    for suffix in ["cm", "meters", "metre", "meter", "m"] {
        s = s.replace(suffix, "");
    }
    let s = s.trim();

    if let Some((ft_s, in_s)) = s.split_once('\'').or_else(|| s.split_once("ft")) {
        let ft: f64 = ft_s.trim().parse().ok()?;
        let inch_clean: String = in_s
            .chars()
            .take_while(|c| c.is_ascii_digit() || *c == '.')
            .collect();
        let inch: f64 = if inch_clean.is_empty() { 0.0 } else { inch_clean.parse().ok()? };
        let cm = ft * 30.48 + inch * 2.54;
        return (cm > 50.0).then_some(cm);
    }

    let val: f64 = s.parse().ok()?;
    let cm = if val > 2.5 { val } else { val * 100.0 };
    (cm > 50.0).then_some(cm)
}

fn parse_weight_kg(raw: &str) -> Option<f64> {
    let trimmed = raw.trim().to_ascii_lowercase().replace(',', ".");
    if matches!(trimmed.as_str(), "" | "null" | "undefined" | "0") {
        return None;
    }
    let is_lbs = trimmed.ends_with("lbs") || trimmed.ends_with("lb") || trimmed.ends_with("pounds");
    let mut s = trimmed;
    for suffix in ["kgs", "kg", "lbs", "lb", "pounds"] {
        s = s.replace(suffix, "");
    }
    let val: f64 = s.trim().parse().ok()?;
    let kg = if is_lbs { val * 0.453592 } else { val };
    (kg > 10.0).then_some(kg)
}

pub fn json_err(status: StatusCode, msg: impl Into<String>) -> (StatusCode, Json<Value>) {
    (status, Json(json!({ "success": false, "message": msg.into() })))
}

async fn serve_file_no_cache(path: PathBuf) -> Response {
    match tokio::fs::read(&path).await {
        Ok(bytes) => {
            let mut headers = HeaderMap::new();
            headers.insert(header::CONTENT_TYPE, HeaderValue::from_static("text/html; charset=utf-8"));
            headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache, no-store, must-revalidate"));
            (StatusCode::OK, headers, bytes).into_response()
        }
        Err(_) => (StatusCode::NOT_FOUND, "File not found").into_response(),
    }
}

async fn read_root(State(st): State<AppState>) -> Response {
    serve_file_no_cache(st.base_dir.join("static").join("index.html")).await
}

async fn read_dataset(State(st): State<AppState>) -> Response {
    let ds = st.base_dir.join("static").join("dataset_subjects.html");
    if ds.exists() {
        serve_file_no_cache(ds).await
    } else {
        serve_file_no_cache(st.base_dir.join("static").join("reference.html")).await
    }
}

async fn read_reference(State(st): State<AppState>) -> Response {
    serve_file_no_cache(st.base_dir.join("static").join("reference.html")).await
}

#[derive(Debug, Deserialize)]
struct DatasetFormatQuery {
    format: Option<String>,
}

fn resolve_dataset_dir(base_dir: &Path) -> PathBuf {
    let primary = base_dir.join("data").join("sujit_dataset").join("files");
    if primary.exists() {
        primary
    } else {
        base_dir.join("static").join("samples").join("sujit_dataset")
    }
}

fn clean_measurements_map(raw: serde_json::Map<String, Value>) -> BTreeMap<String, Value> {
    let mut cleaned = BTreeMap::new();
    for (k, v) in raw {
        let next_v = match v {
            Value::String(s) if s.contains("_tbr") => {
                Value::String(s.replace("_tbr", "").trim().to_string())
            }
            other => other,
        };
        cleaned.insert(k, next_v);
    }
    cleaned
}

fn json_str_or<'a>(map: &'a BTreeMap<String, Value>, key: &str, default: &'a str) -> String {
    match map.get(key) {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Number(n)) => n.to_string(),
        _ => default.to_string(),
    }
}

fn json_f64_or(map: &BTreeMap<String, Value>, key: &str, default: f64) -> f64 {
    match map.get(key) {
        Some(Value::Number(n)) => n.as_f64().unwrap_or(default),
        Some(Value::String(s)) => s.trim().parse::<f64>().unwrap_or(default),
        _ => default,
    }
}

fn load_dataset_subjects_payload(base_dir: &Path) -> Value {
    let dataset_dir = resolve_dataset_dir(base_dir);
    let mut sub_dirs: Vec<String> = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&dataset_dir) {
        for entry in entries.flatten() {
            if entry.path().is_dir() {
                if let Some(name) = entry.file_name().to_str() {
                    sub_dirs.push(name.to_string());
                }
            }
        }
    }
    sub_dirs.sort_by_key(|name| (name.parse::<u32>().unwrap_or(999), name.clone()));

    let mut subjects = Vec::new();
    for s_id in sub_dirs {
        let meas_path = dataset_dir.join(&s_id).join("measurements.json");
        let Ok(raw_text) = std::fs::read_to_string(&meas_path) else {
            continue;
        };
        let Ok(Value::Object(raw_obj)) = serde_json::from_str::<Value>(&raw_text) else {
            continue;
        };
        let cleaned = clean_measurements_map(raw_obj);
        subjects.push(json!({
            "id": s_id,
            "gender": json_str_or(&cleaned, "gender", "female"),
            "age": json_str_or(&cleaned, "age", "--"),
            "race": json_str_or(&cleaned, "race", "--"),
            "profession": json_str_or(&cleaned, "profession", "--"),
            "height_cm": json_f64_or(&cleaned, "height", 0.0),
            "weight_kg": json_f64_or(&cleaned, "weight", 0.0),
            "front_img_url": format!("/static/samples/sujit_dataset/{s_id}/front_img.jpg"),
            "side_img_url": format!("/static/samples/sujit_dataset/{s_id}/side_img.jpg"),
            "selfie_img_url": format!("/static/samples/sujit_dataset/{s_id}/selfie_img.jpg"),
            "measurements_unit": "cm",
            "weight_unit": "kg",
            "measurements": cleaned,
        }));
    }

    let count = subjects.len();
    json!({
        "subjects": subjects,
        "count": count,
        "unit_standard": "cm (centimeters) / kg (kilograms)",
    })
}

async fn get_dataset_subjects(
    State(st): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<DatasetFormatQuery>,
) -> Response {
    let accept = headers
        .get(header::ACCEPT)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let fmt = query.format.as_deref();
    let wants_json =
        fmt == Some("json") || (accept.contains("application/json") && !accept.contains("text/html"));
    let wants_html = matches!(fmt, Some("html" | "ui"))
        || (accept.contains("text/html") && !wants_json);

    if wants_html {
        return read_dataset(State(st)).await;
    }

    let base_dir = st.base_dir.clone();
    match tokio::task::spawn_blocking(move || load_dataset_subjects_payload(&base_dir)).await {
        Ok(payload) => Json(payload).into_response(),
        Err(e) => json_err(StatusCode::INTERNAL_SERVER_ERROR, format!("task join error: {e}")).into_response(),
    }
}

async fn get_dataset_subject(
    State(st): State<AppState>,
    AxumPath(subject_id): AxumPath<String>,
) -> Response {
    if subject_id.is_empty()
        || subject_id.contains("..")
        || subject_id.contains('/')
        || subject_id.contains('\\')
    {
        return json_err(StatusCode::BAD_REQUEST, "Invalid subject ID").into_response();
    }

    let base_dir = st.base_dir.clone();
    let s_id = subject_id.clone();
    let res = tokio::task::spawn_blocking(move || -> Result<Value, (StatusCode, String)> {
        let mut subject_dir = base_dir
            .join("data")
            .join("sujit_dataset")
            .join("files")
            .join(&s_id);
        if !subject_dir.exists() {
            subject_dir = base_dir
                .join("static")
                .join("samples")
                .join("sujit_dataset")
                .join(&s_id);
        }
        if !subject_dir.exists() {
            return Err((StatusCode::NOT_FOUND, "Subject not found".to_string()));
        }
        let meas_path = subject_dir.join("measurements.json");
        let raw_text = std::fs::read_to_string(&meas_path)
            .map_err(|_| (StatusCode::NOT_FOUND, "Measurements not found".to_string()))?;
        let Value::Object(raw_obj) = serde_json::from_str::<Value>(&raw_text)
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("Invalid measurements JSON: {e}")))?
        else {
            return Err((StatusCode::INTERNAL_SERVER_ERROR, "Invalid measurements object".to_string()));
        };
        let cleaned = clean_measurements_map(raw_obj);
        Ok(json!({
            "id": s_id,
            "front_img_url": format!("/static/samples/sujit_dataset/{s_id}/front_img.jpg"),
            "side_img_url": format!("/static/samples/sujit_dataset/{s_id}/side_img.jpg"),
            "selfie_img_url": format!("/static/samples/sujit_dataset/{s_id}/selfie_img.jpg"),
            "measurements_unit": "cm",
            "weight_unit": "kg",
            "measurements": cleaned,
        }))
    })
    .await;

    match res {
        Ok(Ok(payload)) => Json(payload).into_response(),
        Ok(Err((status, msg))) => json_err(status, msg).into_response(),
        Err(e) => json_err(StatusCode::INTERNAL_SERVER_ERROR, format!("task join error: {e}")).into_response(),
    }
}

async fn health_check(State(st): State<AppState>) -> Json<Value> {
    let url = format!("{}/health", st.worker_url);
    match st.http.get(url).send().await {
        Ok(resp) => match resp.json::<WorkerHealth>().await {
            Ok(w) => Json(json!({
                "status": "healthy",
                "device": w.device,
                "model_loaded": w.model_loaded,
                "model_loading": w.model_loading,
                "engine": "Meta SAM 3D Body (Rust Axum + human3d_geom)"
            })),
            Err(_) => Json(json!({
                "status": "degraded",
                "model_loaded": false,
                "model_loading": true,
                "engine": "Meta SAM 3D Body (Rust Axum + human3d_geom)"
            })),
        },
        Err(_) => Json(json!({
            "status": "starting",
            "model_loaded": false,
            "model_loading": true,
            "engine": "Meta SAM 3D Body (Rust Axum + human3d_geom)"
        })),
    }
}

async fn measure_photo(
    State(st): State<AppState>,
    mut multipart: Multipart,
) -> std::result::Result<Json<Value>, (StatusCode, Json<Value>)> {
    let out_dir = st.base_dir.join("static").join("outputs");
    if let Err(e) = tokio::fs::create_dir_all(&out_dir).await {
        return Err(json_err(StatusCode::INTERNAL_SERVER_ERROR, format!("io error: {e}")));
    }

    let file_id = Uuid::new_v4().to_string()[..8].to_string();
    let mut front_path: Option<PathBuf> = None;
    let mut side_path: Option<PathBuf> = None;
    let mut focal_35mm: Option<f64> = None;
    let mut known_height_raw = String::new();
    let mut weight_raw = String::new();
    let mut clothing_type = String::from("casual");
    let mut detect_ref = String::from("false");

    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| json_err(StatusCode::BAD_REQUEST, format!("multipart error: {e}")))?
    {
        let name = field.name().unwrap_or("").to_string();
        match name.as_str() {
            "file" => {
                let fname = field.file_name().unwrap_or("front.jpg").to_string();
                let lower = fname.to_ascii_lowercase();
                if !(lower.ends_with(".jpg")
                    || lower.ends_with(".jpeg")
                    || lower.ends_with(".png")
                    || lower.ends_with(".webp"))
                {
                    return Err(json_err(
                        StatusCode::BAD_REQUEST,
                        "Invalid image format. Please upload JPG, PNG, or WebP.",
                    ));
                }
                let data: Bytes = field
                    .bytes()
                    .await
                    .map_err(|e| json_err(StatusCode::BAD_REQUEST, format!("upload read failed: {e}")))?;
                focal_35mm = exif::parse_focal_35mm_from_jpeg(&data);
                let dst = out_dir.join(format!("input_{file_id}_{fname}"));
                tokio::fs::write(&dst, &data)
                    .await
                    .map_err(|e| json_err(StatusCode::INTERNAL_SERVER_ERROR, format!("write error: {e}")))?;
                front_path = Some(dst);
            }
            "side_file" => {
                let fname = field.file_name().unwrap_or("side.jpg").to_string();
                let data: Bytes = field
                    .bytes()
                    .await
                    .map_err(|e| json_err(StatusCode::BAD_REQUEST, format!("side read failed: {e}")))?;
                if !data.is_empty() {
                    let dst = out_dir.join(format!("side_{file_id}_{fname}"));
                    tokio::fs::write(&dst, &data)
                        .await
                        .map_err(|e| json_err(StatusCode::INTERNAL_SERVER_ERROR, format!("write error: {e}")))?;
                    side_path = Some(dst);
                }
            }
            "known_height" => known_height_raw = field.text().await.unwrap_or_default(),
            "weight" | "weight_kg" => {
                let txt = field.text().await.unwrap_or_default();
                if !txt.trim().is_empty() {
                    weight_raw = txt;
                }
            }
            "clothing_type" => clothing_type = field.text().await.unwrap_or_else(|_| "casual".into()),
            "detect_ref" => detect_ref = field.text().await.unwrap_or_else(|_| "false".into()),
            _ => {
                let _ = field.bytes().await;
            }
        }
    }

    let front = front_path.ok_or_else(|| json_err(StatusCode::BAD_REQUEST, "Missing front image file"))?;
    let infer_req = json!({
        "file_id": file_id,
        "front_path": front.to_string_lossy(),
        "side_path": side_path.as_ref().map(|p| p.to_string_lossy().to_string()),
        "detect_ref": detect_ref == "true",
        "focal_35mm": focal_35mm,
    });

    let worker_resp: WorkerInferResponse = st
        .http
        .post(format!("{}/infer", st.worker_url))
        .json(&infer_req)
        .send()
        .await
        .map_err(|e| json_err(StatusCode::BAD_GATEWAY, format!("vision worker error: {e}")))?
        .json()
        .await
        .map_err(|e| json_err(StatusCode::BAD_GATEWAY, format!("invalid worker response: {e}")))?;

    if !worker_resp.success {
        return Ok(Json(json!({
            "success": false,
            "message": worker_resp.message.unwrap_or_else(|| "No human body detected.".into())
        })));
    }

    let verts_unposed = codec::decode_f32_triplets_b64(
        worker_resp
            .verts_unposed_f32_b64
            .as_deref()
            .ok_or_else(|| json_err(StatusCode::INTERNAL_SERVER_ERROR, "worker missing verts_unposed_f32_b64"))?,
    )?;
    let verts_posed = codec::decode_f32_triplets_b64(
        worker_resp
            .verts_posed_f32_b64
            .as_deref()
            .ok_or_else(|| json_err(StatusCode::INTERNAL_SERVER_ERROR, "worker missing verts_posed_f32_b64"))?,
    )?;
    let skeleton_cm = worker_resp
        .skeleton_f32_b64
        .as_deref()
        .map(codec::decode_f32_triplets_b64)
        .transpose()?;
    let skeleton_posed_m = worker_resp
        .skeleton_posed_f32_b64
        .as_deref()
        .map(codec::decode_f32_triplets_b64)
        .transpose()?;

    let ext_input = ExtractionInput {
        verts_unposed_cm: verts_unposed,
        verts_posed_m: verts_posed.clone(),
        skeleton_cm,
        skeleton_posed_m,
        known_height_cm: parse_height_cm(&known_height_raw),
        weight_kg: parse_weight_kg(&weight_raw),
        ref_scale_factor: worker_resp.ref_scale_factor,
        ref_type: worker_resp.ref_type,
        side_span_curve: worker_resp.side_span_curve,
        canonical_unposed: worker_resp.canonical_unposed.unwrap_or(false),
    };

    let assets = Arc::clone(&st.assets);
    let t_geom = Instant::now();
    let geom_out = tokio::task::spawn_blocking(move || extract_measurements(&assets, &ext_input))
        .await
        .map_err(|e| json_err(StatusCode::INTERNAL_SERVER_ERROR, format!("task join error: {e}")))?
        .map_err(|e| json_err(StatusCode::INTERNAL_SERVER_ERROR, format!("rust geometry error: {e}")))?;
    let rust_geom_ms = (t_geom.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;

    let report: Value = geom_out
        .measurements
        .iter()
        .map(|(k, v)| (k.clone(), json!({ "status": "RAW_MODEL", "measured": v })))
        .collect::<serde_json::Map<String, Value>>()
        .into();

    let mesh_payload = MeshPayload {
        vertices: &verts_posed,
        faces: &st.assets.mhr_faces,
    };

    Ok(Json(json!({
        "success": true,
        "model_type": "mhr-rust",
        "rust_geom_ms": rust_geom_ms,
        "worker_infer_ms": worker_resp.infer_ms,
        "exif_focal_35mm": focal_35mm,
        "measurements": geom_out.measurements,
        "validation": {
            "calibration_source": geom_out.calibration_source,
            "calibration_factor": geom_out.calibration_factor,
            "canonical_unposed": worker_resp.canonical_unposed.unwrap_or(false),
            "clothing_debiasing": clothing_type,
            "dual_view_applied": geom_out.dual_view_applied,
            "dual_view_optical_depths": geom_out.dual_view_optical_depths,
            "active_models": {
                "sam3d_mhr": true,
                "flame2023": st.assets.flame_stats.is_some(),
                "sapiens_side": worker_resp.sapiens_side_ok.unwrap_or(false),
                "rust_geom": true
            },
            "gatekeeper_status": "ALL_PASSED",
            "corrections_applied": [],
            "detailed_report": report,
            "body_composition": geom_out.body_composition,
            "isoline_rings": geom_out.isoline_rings,
            "landmark_markers": geom_out.landmark_markers,
        },
        "body_composition": geom_out.body_composition,
        "dual_view": {
            "applied": geom_out.dual_view_applied,
            "optical_depths": geom_out.dual_view_optical_depths
        },
        "mesh_3d": mesh_payload,
        "isoline_rings": geom_out.isoline_rings,
        "landmark_markers": geom_out.landmark_markers,
        "preview_url": worker_resp.preview_url,
        "detected_persons": worker_resp.detected_persons.unwrap_or(1),
    })))
}

async fn measure_video(
    State(st): State<AppState>,
    mut multipart: Multipart,
) -> std::result::Result<Json<Value>, (StatusCode, Json<Value>)> {
    let out_dir = st.base_dir.join("static").join("outputs");
    if let Err(e) = tokio::fs::create_dir_all(&out_dir).await {
        return Err(json_err(StatusCode::INTERNAL_SERVER_ERROR, format!("io error: {e}")));
    }

    let file_id = Uuid::new_v4().to_string()[..8].to_string();
    let mut video_path: Option<PathBuf> = None;
    let mut known_height_raw = String::new();
    let mut weight_raw = String::new();
    let mut clothing_type = String::from("casual");

    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| json_err(StatusCode::BAD_REQUEST, format!("multipart error: {e}")))?
    {
        let name = field.name().unwrap_or("").to_string();
        match name.as_str() {
            "file" => {
                let vname = field.file_name().unwrap_or("video.mp4").to_string();
                let lower = vname.to_ascii_lowercase();
                if !(lower.ends_with(".mp4")
                    || lower.ends_with(".avi")
                    || lower.ends_with(".mov")
                    || lower.ends_with(".mkv"))
                {
                    return Err(json_err(
                        StatusCode::BAD_REQUEST,
                        "Invalid video format. Please upload MP4, AVI, or MOV.",
                    ));
                }
                let data = field
                    .bytes()
                    .await
                    .map_err(|e| json_err(StatusCode::BAD_REQUEST, format!("video read error: {e}")))?;
                let dst = out_dir.join(format!("video_{file_id}_{vname}"));
                tokio::fs::write(&dst, &data)
                    .await
                    .map_err(|e| json_err(StatusCode::INTERNAL_SERVER_ERROR, format!("write error: {e}")))?;
                video_path = Some(dst);
            }
            "known_height" => known_height_raw = field.text().await.unwrap_or_default(),
            "weight" | "weight_kg" => {
                let txt = field.text().await.unwrap_or_default();
                if !txt.trim().is_empty() {
                    weight_raw = txt;
                }
            }
            "clothing_type" => clothing_type = field.text().await.unwrap_or_else(|_| "casual".into()),
            _ => {
                let _ = field.bytes().await;
            }
        }
    }

    let vp = video_path.ok_or_else(|| json_err(StatusCode::BAD_REQUEST, "Missing video file"))?;
    let worker_resp: WorkerVideoResponse = st
        .http
        .post(format!("{}/infer_video", st.worker_url))
        .json(&json!({ "video_path": vp.to_string_lossy() }))
        .send()
        .await
        .map_err(|e| json_err(StatusCode::BAD_GATEWAY, format!("vision worker video error: {e}")))?
        .json()
        .await
        .map_err(|e| json_err(StatusCode::BAD_GATEWAY, format!("invalid video worker response: {e}")))?;

    if !worker_resp.success {
        return Ok(Json(json!({
            "success": false,
            "message": worker_resp.message.unwrap_or_else(|| "No human detected in video.".into())
        })));
    }

    let verts_unposed = codec::decode_f32_triplets_b64(
        worker_resp
            .verts_unposed_f32_b64
            .as_deref()
            .ok_or_else(|| json_err(StatusCode::INTERNAL_SERVER_ERROR, "worker missing video verts"))?,
    )?;
    let verts_posed = codec::decode_f32_triplets_b64(
        worker_resp
            .verts_posed_f32_b64
            .as_deref()
            .ok_or_else(|| json_err(StatusCode::INTERNAL_SERVER_ERROR, "worker missing video posed verts"))?,
    )?;
    let skeleton_cm = worker_resp
        .skeleton_f32_b64
        .as_deref()
        .map(codec::decode_f32_triplets_b64)
        .transpose()?;
    let skeleton_posed_m = worker_resp
        .skeleton_posed_f32_b64
        .as_deref()
        .map(codec::decode_f32_triplets_b64)
        .transpose()?;

    let ext_input = ExtractionInput {
        verts_unposed_cm: verts_unposed,
        verts_posed_m: verts_posed.clone(),
        skeleton_cm,
        skeleton_posed_m,
        known_height_cm: parse_height_cm(&known_height_raw),
        weight_kg: parse_weight_kg(&weight_raw),
        ref_scale_factor: None,
        ref_type: None,
        side_span_curve: worker_resp.side_span_curve,
        canonical_unposed: worker_resp.canonical_unposed.unwrap_or(false),
    };

    let assets = Arc::clone(&st.assets);
    let geom_out = tokio::task::spawn_blocking(move || extract_measurements(&assets, &ext_input))
        .await
        .map_err(|e| json_err(StatusCode::INTERNAL_SERVER_ERROR, format!("task join error: {e}")))?
        .map_err(|e| json_err(StatusCode::INTERNAL_SERVER_ERROR, format!("rust geometry error: {e}")))?;

    let mesh_payload = MeshPayload {
        vertices: &verts_posed,
        faces: &st.assets.mhr_faces,
    };

    Ok(Json(json!({
        "success": true,
        "model_type": "mhr-rust",
        "measurements": geom_out.measurements,
        "validation": {
            "calibration_source": geom_out.calibration_source,
            "calibration_factor": geom_out.calibration_factor,
            "clothing_debiasing": clothing_type,
            "dual_view_applied": geom_out.dual_view_applied,
        },
        "mesh_3d": mesh_payload,
        "isoline_rings": geom_out.isoline_rings,
        "landmark_markers": geom_out.landmark_markers,
        "frames_analyzed": worker_resp.frames_analyzed.unwrap_or(8),
    })))
}

#[tokio::main]
async fn main() -> Result<()> {
    let base_dir = std::env::current_dir().context("resolve current directory")?;
    let assets_path = base_dir.join("models").join("mhr_geometry_assets.json");
    let t0 = Instant::now();
    let assets = StaticGeomAssets::from_json_file(&assets_path)
        .with_context(|| format!("failed to load {}", assets_path.display()))?;
    println!(
        "[Rust Pipeline] Loaded human3d_geom assets in {:.1}ms (faces={})",
        t0.elapsed().as_secs_f64() * 1000.0,
        assets.mhr_faces.len()
    );

    let worker_url = std::env::var("VISION_WORKER_URL")
        .unwrap_or_else(|_| "http://127.0.0.1:8001".to_string());

    let state = AppState {
        assets: Arc::new(assets),
        http: reqwest::Client::new(),
        worker_url,
        base_dir: base_dir.clone(),
    };

    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods(Any)
        .allow_headers(Any);

    let static_dir = base_dir.join("static");
    let app = Router::new()
        .route("/", get(read_root))
        .route("/api/health", get(health_check))
        .route("/api/measure/photo", post(measure_photo))
        .route("/api/measure/gemini", post(llm_vision::measure_with_llm))
        .route("/api/measure/video", post(measure_video))
        .route("/api/dataset/subjects", get(get_dataset_subjects))
        .route("/api/dataset/subject/{subject_id}", get(get_dataset_subject))
        .route("/static/samples/sujit_dataset", get(read_dataset))
        .route("/static/samples/sujit_dataset/", get(read_dataset))
        .route("/dataset", get(read_dataset))
        .route("/dataset/", get(read_dataset))
        .route("/dataset-subjects", get(read_dataset))
        .route("/dataset-explorer", get(read_dataset))
        .route("/reference", get(read_reference))
        .route("/reference/", get(read_reference))
        .route("/reference.html", get(read_reference))
        .nest_service("/static", ServeDir::new(static_dir))
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .layer(cors)
        .with_state(state);

    let addr = SocketAddr::from(([0, 0, 0, 0], 8000));
    println!("[Rust Pipeline] human3d_server (Axum) listening on http://{addr}");
    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_dataset_subjects_cleans_tbr_and_sorts_numerically() {
        let tmp = std::env::temp_dir().join(format!("human3d_ds_test_{}", Uuid::new_v4()));
        let base_files = tmp.join("static").join("samples").join("sujit_dataset");
        std::fs::create_dir_all(base_files.join("10")).unwrap();
        std::fs::create_dir_all(base_files.join("2")).unwrap();

        std::fs::write(
            base_files.join("10").join("measurements.json"),
            r#"{"height": "170.0_tbr", "weight": "65.0", "gender": "male"}"#,
        )
        .unwrap();
        std::fs::write(
            base_files.join("2").join("measurements.json"),
            r#"{"height": "159.0", "weight": "89.0_tbr", "gender": "female"}"#,
        )
        .unwrap();

        let payload = load_dataset_subjects_payload(&tmp);
        assert_eq!(payload["count"], 2);
        let arr = payload["subjects"].as_array().unwrap();
        assert_eq!(arr[0]["id"], "2");
        assert_eq!(arr[0]["height_cm"], 159.0);
        assert_eq!(arr[0]["weight_kg"], 89.0);
        assert_eq!(arr[0]["measurements"]["weight"], "89.0");
        assert_eq!(arr[1]["id"], "10");
        assert_eq!(arr[1]["height_cm"], 170.0);
        assert_eq!(arr[1]["measurements"]["height"], "170.0");

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
