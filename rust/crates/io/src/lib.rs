//! The researcher-facing files a run writes beside its results: saved
//! posterior latent paths ([`trajectories`]), a particle filter's final states
//! ([`final_state`]) and the liveness heartbeat ([`progress`]).
//!
//! A posterior draw of the latent path is a [`sim::Trajectory`], the same type
//! `simulate` produces.

pub mod final_state;
pub mod progress;
pub mod trajectories;

pub use final_state::{final_states_bytes, read_final_states, write_final_states, FinalStates};
pub use progress::{
    Heartbeat, HeartbeatGuard, Phase, Progress, RunLiveness, RunState, SearchProgress, liveness,
    progress_file, read_progress, write_progress, ProgressSink, PROGRESS_FILE,
};
pub use trajectories::{
    Granularity, PosteriorDraw, TrajManifest, write_trajectories_tsv,
};
