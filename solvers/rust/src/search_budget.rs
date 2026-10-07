//! Parent-capped cooperative phase deadlines, never an infeasibility proof.
use anyhow::Result;
use std::{fmt, time::Instant};

#[derive(Debug)]
pub(crate) struct BudgetTimeout;
impl fmt::Display for BudgetTimeout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Phase time limit reached")
    }
}
impl std::error::Error for BudgetTimeout {}

#[derive(Clone, Copy)]
pub(crate) struct Deadline { start: Instant, seconds: f64 }
impl Deadline {
    pub(crate) fn new(start: Instant, seconds: f64) -> Self { Self { start, seconds } }
    pub(crate) fn unlimited() -> Self { Self::new(Instant::now(), f64::INFINITY) }
    pub(crate) fn remaining(self) -> f64 {
        (self.seconds - self.start.elapsed().as_secs_f64()).max(0.0)
    }
    /// A child can shorten its parent's deadline, never restart or extend it.
    /// Keep the same clock origin so passing budgets between phases adds no time.
    pub(crate) fn capped(self, seconds: f64) -> Self {
        Self { start: self.start,
            seconds: self.seconds.min(self.start.elapsed().as_secs_f64() + seconds.max(0.0)) }
    }
    pub(crate) fn check(self) -> Result<()> {
        if self.start.elapsed().as_secs_f64() >= self.seconds { Err(BudgetTimeout.into()) }
        else { Ok(()) }
    }
    /// Check long coefficient/variable scans at most 256 visits apart.
    pub(crate) fn poll(self, work: &mut usize) -> Result<()> {
        *work = work.wrapping_add(1);
        if *work & 255 == 0 { self.check()?; }
        Ok(())
    }
}

pub(crate) fn timed_out(error: &anyhow::Error) -> bool {
    error.downcast_ref::<BudgetTimeout>().is_some()
}
