pub mod error;
pub mod hull2d;
pub mod math3d;
pub mod pipeline;
pub mod slicer;

pub use error::{GeomError, Result};
pub use pipeline::{extract_measurements, ExtractionInput, ExtractionOutput, StaticGeomAssets};
