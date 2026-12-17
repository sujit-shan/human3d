use thiserror::Error;

/// Structured errors returned by the 3D anthropometric geometry engine.
#[derive(Debug, Error)]
pub enum GeomError {
    #[error("empty mesh: at least 4 vertices are required")]
    EmptyMesh,
    #[error("invalid vertex buffer length {len}: must be divisible by 3")]
    InvalidVertexBuffer { len: usize },
    #[error("invalid triangle index {idx} for {vertex_count} vertices")]
    InvalidFaceIndex { idx: usize, vertex_count: usize },
    #[error("assets error: {0}")]
    Assets(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("json parse error: {0}")]
    Json(#[from] serde_json::Error),
}

pub type Result<T> = std::result::Result<T, GeomError>;
