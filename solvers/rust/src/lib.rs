//! Algorithm entry point. Edit solver.rs; CLI/OMMX support is provided.
pub mod bnb;
pub mod classify;
pub mod constructive;
pub mod lifted;
pub mod lp;
pub mod semantic_repair;
pub mod semantic_local_search;
pub mod semantics;
pub mod restricted_reopt;
pub mod solver;
pub use solver::solve;
