//! Kiwibro native Rust core (`libkiwibro_native.so`).
//! Zero external dependencies so `cargo build --release --offline` always works.
//! Every exported C ABI function guards against panics and null pointers;
//! Python retains exact reference implementations when `KIWIBRO_NATIVE=0`.

pub mod compute;
pub mod ffi;
pub mod grep;
pub mod guard;
pub mod recall;
pub mod sense;
pub mod stream;

pub use compute::{kb_csv_profile, kb_csv_query};
pub use ffi::kb_free_buf;
pub use grep::kb_grep_files;
pub use guard::{kb_guard_prefilter, kb_shannon_entropy};
pub use recall::{kb_batch_cosine_f32, kb_bm25_scores, kb_mmr_select_f32};
pub use sense::{
    kb_embedding_sum, kb_feature_sums, kb_forward, kb_sense_feature_buckets, kb_sense_lexsim,
    kb_sense_repeat, kb_sense_text_mean_forward,
};
pub use stream::{kb_loop_start, kb_said_again_at};
