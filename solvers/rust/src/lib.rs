//! Algorithm entry point. Edit solver.rs; CLI/OMMX support is provided.
pub mod bnb;
pub mod classify;
pub mod lp;
pub mod semantics;
pub mod lifted;
pub mod constructive;
pub mod solver;
pub use solver::solve;
