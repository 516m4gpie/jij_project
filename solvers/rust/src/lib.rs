//! Algorithm entry point. Edit solver.rs; CLI/OMMX support is provided.
pub mod lp;
pub mod solver;
pub use solver::solve;
