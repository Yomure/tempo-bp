//! TEMPO-BP decoder core.

pub mod decoder;
pub mod graph;
pub mod params;
pub mod peeling;

pub use decoder::{shot_stream_key, DecodeOutput, TempoDecoder, TraceConfig};
pub use graph::CheckMatrix;
pub use params::Params;

use rayon::prelude::*;

/// Decode many syndromes in parallel. `syndromes` is row-major with
/// `decoder.num_checks()` columns; row `k` uses random stream `shots[k]`.
pub fn decode_batch(decoder: &TempoDecoder, syndromes: &[u8], shots: &[u64]) -> Vec<DecodeOutput> {
    let m = decoder.num_checks();
    assert_eq!(syndromes.len(), shots.len() * m, "batch shape");
    shots
        .par_iter()
        .enumerate()
        .map_init(
            || decoder.clone(),
            |worker, (k, &shot)| worker.decode(&syndromes[k * m..(k + 1) * m], shot),
        )
        .collect()
}

#[cfg(test)]
mod tests;
