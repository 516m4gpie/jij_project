//! Algorithm entry point. Edit solver.rs; CLI/OMMX support is provided.
#![recursion_limit = "256"]  //rust json! macro can recurse deeply now on large instances, without this rust complains about recursion limit
pub mod bnb;
pub mod classify;
pub mod constructive;
pub mod lifted;
pub mod lp;
pub mod semantic_repair;
pub mod semantic_local_search;
pub mod ejection_chain_repair;
pub mod destroy_and_repair;
pub mod semantics;
pub(crate) mod search_budget;
pub mod solver;
pub use solver::solve;

#[cfg(test)]
#[path = "solver_tests/common.rs"]
mod test_support;

#[cfg(test)]
#[path = "solver_tests/pipeline_test.rs"]
mod pipeline_tests;