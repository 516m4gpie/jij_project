//! Heuristic neighborhood selection only. Coherent move paths rank whole
//! blocks; they never fix a destination, discard a start, or prove feasibility.
use super::*;
use std::{cmp::Ordering, collections::BinaryHeap};

type Requests = BTreeMap<(usize, bool), f64>; // row, needs an increase, amount

#[derive(Default)]
pub(super) struct PlannerStats {
    pub directed_expansion_blocks: usize,
    pub escape_moves_evaluated: u64,
    pub blocking_rows_examined: u64,
    pub work: u64,
    pub truncated: bool,
    pub max_witness_path_rows: usize,
    pub witnesses_pruned: u64,
    pub equality_direction_flips: u64,
}

pub(super) struct Plan {
    pub selected: BTreeSet<usize>,
    pub core_blocks: usize,
    pub free_variables: usize,
    pub uncovered: Vec<u64>,
    pub timed_out: bool,
    pub stats: PlannerStats,
}

struct Budget {
    deadline: Deadline, limit: u64, timed_out: bool, stats: PlannerStats,
}
impl Budget {
    fn charge(&mut self, amount: usize) -> bool {
        self.timed_out |= self.deadline.remaining() <= 0.0;
        if self.stats.truncated || self.timed_out
            || self.stats.work.saturating_add(amount as u64) > self.limit {
            self.stats.truncated = true; return false;
        }
        self.stats.work += amount as u64; true
    }
}

// Smaller ranks are better. BinaryHeap exposes the worst retained candidate.
#[derive(Clone, Copy)]
struct Rank { score: f64, tie: (u64, usize), serial: u64 }
impl PartialEq for Rank { fn eq(&self, other: &Self) -> bool { self.cmp(other) == Ordering::Equal } }
impl Eq for Rank {}
impl PartialOrd for Rank {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> { Some(self.cmp(other)) }
}
impl Ord for Rank {
    fn cmp(&self, other: &Self) -> Ordering {
        other.score.total_cmp(&self.score).then_with(|| self.tie.cmp(&other.tie))
            .then_with(|| self.serial.cmp(&other.serial))
    }
}
struct Ranked<T> { rank: Rank, value: T }
impl<T> PartialEq for Ranked<T> { fn eq(&self, other: &Self) -> bool { self.rank == other.rank } }
impl<T> Eq for Ranked<T> {}
impl<T> PartialOrd for Ranked<T> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> { Some(self.cmp(other)) }
}
impl<T> Ord for Ranked<T> { fn cmp(&self, other: &Self) -> Ordering { self.rank.cmp(&other.rank) } }

struct TopK<T> { heap: BinaryHeap<Ranked<T>>, cap: usize, serial: u64 }
impl<T> TopK<T> {
    fn new(cap: usize) -> Self { Self { heap: BinaryHeap::new(), cap, serial: 0 } }
    fn offer(&mut self, value: T, score: f64, tie: (u64, usize), budget: &mut Budget) -> bool {
        // Charge heap maintenance AND its share of the final bounded ordering.
        let levels = (usize::BITS - self.cap.max(1).leading_zeros()) as usize;
        if !budget.charge(2 * levels + 2) { return false; }
        let rank = Rank { score, tie, serial: self.serial }; self.serial += 1;
        if self.cap == 0 { return true; }
        let entry = Ranked { rank, value };
        if self.heap.len() < self.cap { self.heap.push(entry); }
        else if self.heap.peek().is_some_and(|worst| entry.rank < worst.rank) {
            self.heap.pop(); self.heap.push(entry);
        }
        true
    }
    fn finish(self) -> Vec<T> {
        // At most 24 entries here, never a row's complete candidate universe.
        self.heap.into_sorted_vec().into_iter().map(|entry| entry.value).collect()
    }
}

#[derive(Clone, Default)]
struct PathState {
    delta: BTreeMap<usize, f64>,
    // Each block moves once per path, so its seed-relative delta is added once.
    chain: Vec<(usize, u64, u8)>,
}
struct EscapeMove { relief: f64, pressure: f64, blockers: Requests, path: PathState }
impl EscapeMove { fn score(&self) -> f64 { self.relief / (1.0 + self.pressure) } }
struct Witness { block: usize, movement: EscapeMove }

/// At most 512 frontier witnesses, with a separate per-block cap. Alternatives
/// retain their own cumulative deltas and requests; unrelated paths never mix.
struct WitnessPool {
    entries: BTreeMap<Rank, Witness>, by_block: BTreeMap<usize, BTreeSet<Rank>>,
    cap: usize, per_block: usize, serial: u64,
}
impl WitnessPool {
    fn new(block_cap: usize, per_block: usize) -> Self {
        Self { entries: BTreeMap::new(), by_block: BTreeMap::new(),
            cap: block_cap.saturating_mul(per_block).min(512), per_block, serial: 0 }
    }
    fn remove(&mut self, rank: Rank) {
        let witness = self.entries.remove(&rank).unwrap();
        let ranks = self.by_block.get_mut(&witness.block).unwrap();
        ranks.remove(&rank);
        if ranks.is_empty() { self.by_block.remove(&witness.block); }
    }
    fn offer(&mut self, witness: Witness, score: f64, tie: (u64, usize), budget: &mut Budget) {
        let levels = (usize::BITS - self.cap.max(1).leading_zeros()) as usize;
        if !budget.charge(4 * levels + self.per_block * (witness.movement.path.chain.len() + 1)) { return; }
        let rank = Rank { score, tie, serial: self.serial }; self.serial += 1;
        if let Some(ranks) = self.by_block.get(&witness.block) {
            if ranks.iter().any(|r| self.entries[r].movement.path.chain == witness.movement.path.chain) {
                budget.stats.witnesses_pruned += 1; return;
            }
            if ranks.len() >= self.per_block {
                let worst = *ranks.last().unwrap();
                budget.stats.witnesses_pruned += 1;
                if rank >= worst { return; }
                self.remove(worst);
            }
        }
        if self.cap == 0 { budget.stats.witnesses_pruned += 1; return; }
        self.by_block.entry(witness.block).or_default().insert(rank);
        self.entries.insert(rank, witness);
        if self.entries.len() > self.cap {
            let worst = *self.entries.last_key_value().unwrap().0;
            self.remove(worst); budget.stats.witnesses_pruned += 1;
        }
    }
    fn finish(self) -> Vec<Witness> { self.entries.into_values().collect() }
}

/// Recompute overloads across the entire hypothetical path, including upstream
/// rows the latest move does not touch. Exact search still enforces every RHS.
fn escape_moves(
    problem: &Problem<'_, '_>, block_index: usize, requests: &Requests, parent: &PathState,
    config: RestrictedReoptConfig, budget: &mut Budget,
) -> Result<Vec<EscapeMove>> {
    if !budget.charge(parent.chain.len() + 1)
        || parent.chain.iter().any(|&(b, _, _)| b == block_index) { return Ok(Vec::new()); }
    let block = &problem.blocks[block_index];
    let count = match &block.domain { Domain::OneOf(ids) => ids.len(), Domain::Binary(values) => values.len() };
    let mut moves = TopK::new(config.max_escape_moves);
    'destinations: for i in 0..count {
        let (id, value) = match &block.domain {
            Domain::OneOf(ids) => (ids[i], 1), Domain::Binary(values) => (block.variables[0], values[i]),
        };
        let effects = problem.lifted.candidate_effects(id).context("Missing escape effects")?;
        if !budget.charge(block.current_effects.len() + effects.row_effects.len() + requests.len() + 1) { break; }
        let mut delta = BTreeMap::<usize, f64>::new();
        for &(r, a) in &block.current_effects {
            delta.insert(r, -a);
            if delta.len() > config.max_path_rows { budget.stats.witnesses_pruned += 1; continue 'destinations; }
        }
        if value != 0 {
            for e in &effects.row_effects {
                *delta.entry(e.row_index).or_default() += e.coefficient;
                if delta.len() > config.max_path_rows { budget.stats.witnesses_pruned += 1; continue 'destinations; }
            }
        }
        if delta.values().all(|&d| d == 0.0) { continue; }
        budget.stats.escape_moves_evaluated += 1;
        let mut relief = 0.0;
        for (&(row, increase), &need) in requests {
            let d = delta.get(&row).copied().unwrap_or(0.0);
            let gain = if increase { d } else { -d };
            relief += gain.max(0.0).min(need) / problem.scales[row];
        }
        if relief <= 0.0 { continue; }
        if !budget.charge(parent.delta.len() + parent.chain.len() + delta.len()) { break; }
        let mut path = parent.clone();
        for (r, d) in delta {
            *path.delta.entry(r).or_default() += d;
            if path.delta.len() > config.max_path_rows { budget.stats.witnesses_pruned += 1; continue 'destinations; }
        }
        path.chain.push((block_index, id, value));
        budget.stats.max_witness_path_rows = budget.stats.max_witness_path_rows.max(path.delta.len());
        let mut blockers = Requests::new();
        let mut pressure = 0.0;
        for (&r, &d) in &path.delta {
            if !budget.charge(1) { break 'destinations; }
            let row = &problem.lifted.structure().rows[r];
            let seed_activity = problem.activities[r];
            let before = seed_activity + parent.delta.get(&r).copied().unwrap_or(0.0);
            let after = seed_activity + d;
            ensure!(before.is_finite() && after.is_finite(), "Escape activity overflow");
            let need = if row.equality == Equality::EqualToZero {
                // Always point toward the RHS: 12 -> 8 around RHS 10 must
                // request an increase, despite unchanged absolute violation.
                let old_gap = before - row.rhs;
                let gap = after - row.rhs;
                if (old_gap > FEASIBILITY_TOL && gap < -FEASIBILITY_TOL)
                    || (old_gap < -FEASIBILITY_TOL && gap > FEASIBILITY_TOL) {
                    budget.stats.equality_direction_flips += 1;
                }
                if gap > FEASIBILITY_TOL { Some((false, gap)) }
                else if gap < -FEASIBILITY_TOL { Some((true, -gap)) }
                else { None }
            } else {
                let allowance = row.rhs.max(seed_activity);
                if after > allowance + FEASIBILITY_TOL { Some((false, after - allowance)) }
                else { None }
            };
            if let Some((increase, amount)) = need {
                blockers.insert((r, increase), amount); pressure += amount / problem.scales[r];
                budget.stats.blocking_rows_examined += 1;
            }
        }
        ensure!(relief.is_finite() && pressure.is_finite(), "Escape score overflow");
        let movement = EscapeMove { relief, pressure, blockers, path };
        let score = movement.score();
        if !moves.offer(movement, score, (id, usize::from(value)), budget) { break; }
    }
    budget.charge(0);
    Ok(moves.finish())
}

fn gain_on(problem: &Problem<'_, '_>, block: usize, row: usize, increase: bool) -> f64 {
    let effects = &problem.blocks[block].effects;
    effects.binary_search_by_key(&row, |e| e.row).ok().map_or(0.0, |i| {
        if increase { effects[i].upper_delta } else { -effects[i].lower_delta }
    }).max(0.0)
}

fn propose_relievers(
    problem: &Problem<'_, '_>, requests: &Requests, parent: &PathState, weight: f64,
    selected: &BTreeSet<usize>, free: usize, block_cap: usize, var_cap: usize,
    config: RestrictedReoptConfig, attempt: usize, seed: u64,
    budget: &mut Budget, proposals: &mut WitnessPool,
) -> Result<()> {
    for (&(row, increase), &need) in requests {
        let mut candidates = TopK::new(config.max_blockers_per_row.saturating_mul(3).min(24));
        for &b in &problem.row_blocks[row] {
            if !budget.charge(parent.chain.len() + 1) { return Ok(()); }
            if parent.chain.iter().any(|&(old, _, _)| old == b) { continue; }
            let cost = if selected.contains(&b) { 0 } else { problem.blocks[b].free_count };
            if !selected.contains(&b) && (selected.len() >= block_cap || cost > var_cap.saturating_sub(free)) { continue; }
            let gain = gain_on(problem, b, row, increase).min(need);
            if gain > 0.0 && !candidates.offer(b, gain / (1.0 + cost as f64).sqrt(),
                tie_key(b, attempt, seed, config.diversify_ties), budget) { return Ok(()); }
        }
        let request = BTreeMap::from([((row, increase), need)]);
        let mut ranked = TopK::new(config.max_blockers_per_row);
        for b in candidates.finish() {
            if !budget.charge(1) { break; }
            let moves = escape_moves(problem, b, &request, parent, config, budget)?;
            if let Some(best) = moves.first() {
                let cost = if selected.contains(&b) { 0 } else { problem.blocks[b].free_count };
                let score = best.score() / (1.0 + cost as f64).sqrt();
                if !ranked.offer((b, moves, cost), score,
                    tie_key(b, attempt, seed, config.diversify_ties), budget) { break; }
            }
        }
        for (b, moves, cost) in ranked.finish() {
            for movement in moves {
                let score = weight * movement.score() / (1.0 + cost as f64).sqrt();
                proposals.offer(Witness { block: b, movement }, score,
                    tie_key(b, attempt, seed, config.diversify_ties), budget);
            }
        }
        if budget.stats.truncated { break; }
    }
    Ok(())
}

#[cfg(test)]
pub(super) fn plan(
    problem: &Problem<'_, '_>, config: RestrictedReoptConfig,
    attempt: usize, seed: u64, start: Instant,
) -> Result<Plan> {
    plan_with_deadline(problem, config, attempt, seed, Deadline::new(start, config.time_limit))
}

pub(super) fn plan_with_deadline(
    problem: &Problem<'_, '_>, config: RestrictedReoptConfig,
    attempt: usize, seed: u64, deadline: Deadline,
) -> Result<Plan> {
    let block_cap = grown_usize(config.initial_max_blocks, config.max_blocks, attempt);
    let var_cap = grown_usize(config.initial_max_free_variables, config.max_free_variables, attempt);
    let mut budget = Budget { deadline, limit: config.planning_work_limit,
        timed_out: false, stats: PlannerStats::default() };
    let mut selected = BTreeSet::new();
    let mut free = 0;
    // Cache intervals only for affected rows instead of cloning the full model.
    let mut intervals = BTreeMap::<usize, (f64, f64)>::new();
    let mut original = Requests::new();
    for &r in &problem.violated_rows {
        if !budget.charge(1) {
            return Ok(Plan { selected, core_blocks: 0, free_variables: 0,
                uncovered: vec![problem.lifted.structure().rows[r].constraint_id],
                timed_out: budget.timed_out, stats: budget.stats });
        }
        let row = &problem.lifted.structure().rows[r];
        let gap = problem.activities[r] - row.rhs;
        original.insert((r, gap < 0.0), gap.abs());
    }
    let mut deficits = original.clone();
    let empty_path = PathState::default();
    while !deficits.is_empty() && selected.len() < block_cap && budget.charge(1) {
        let mut scores = BTreeMap::<usize, f64>::new();
        for (&(row, increase), &need) in &deficits {
            for &b in &problem.row_blocks[row] {
                if !budget.charge(1) { break; }
                if selected.contains(&b) || problem.blocks[b].free_count > var_cap.saturating_sub(free) { continue; }
                let gain = gain_on(problem, b, row, increase);
                if gain > 0.0 { *scores.entry(b).or_default() += gain.min(need) / problem.scales[row]; }
            }
            if budget.stats.truncated { break; }
        }
        let mut shortlist = TopK::new(16);
        for (b, score) in scores {
            if !shortlist.offer(b, score / (1.0 + problem.blocks[b].free_count as f64).sqrt(),
                tie_key(b, attempt, seed, config.diversify_ties), &mut budget) { break; }
        }
        let ranked = shortlist.finish();
        let mut best: Option<(usize, f64)> = None;
        for &b in &ranked {
            if !budget.charge(1) { break; }
            let moves = escape_moves(problem, b, &deficits, &empty_path, config, &mut budget)?;
            if let Some(m) = moves.first() {
                let score = m.score() / (1.0 + problem.blocks[b].free_count as f64).sqrt();
                if best.is_none_or(|(old, old_score)| score > old_score || (score == old_score
                    && tie_key(b, attempt, seed, config.diversify_ties)
                        < tie_key(old, attempt, seed, config.diversify_ties))) { best = Some((b, score)); }
            }
        }
        let Some(b) = best.map(|(b, _)| b).or_else(|| ranked.first().copied()) else { break; };
        selected.insert(b); free += problem.blocks[b].free_count;
        for e in &problem.blocks[b].effects {
            if !budget.charge(1) { break; }
            let (lower, upper) = intervals.entry(e.row).or_insert((problem.activities[e.row], problem.activities[e.row]));
            *lower += e.lower_delta; *upper += e.upper_delta;
            ensure!(lower.is_finite() && upper.is_finite(), "Neighborhood interval overflow");
            deficits.remove(&(e.row, false)); deficits.remove(&(e.row, true));
            let row = &problem.lifted.structure().rows[e.row];
            if *lower > row.rhs + FEASIBILITY_TOL { deficits.insert((e.row, false), *lower - row.rhs); }
            else if row.equality == Equality::EqualToZero && *upper < row.rhs - FEASIBILITY_TOL {
                deficits.insert((e.row, true), row.rhs - *upper);
            }
        }
        if budget.stats.truncated { break; }
    }
    let uncovered = deficits.keys().map(|&(r, _)| problem.lifted.structure().rows[r].constraint_id).collect();
    let core_blocks = selected.len();
    if !deficits.is_empty() || budget.stats.truncated {
        return Ok(Plan { selected, core_blocks, free_variables: free, uncovered,
            timed_out: budget.timed_out, stats: budget.stats });
    }
    let mut initial = WitnessPool::new(block_cap, config.max_witnesses_per_block);
    if attempt.min(config.max_blocker_depth) > 0 {
        for &b in &selected {
            let moves = escape_moves(problem, b, &original, &empty_path, config, &mut budget)?;
            for movement in moves.into_iter().take(config.max_escape_moves.min(attempt.saturating_add(1))) {
                let score = movement.score();
                initial.offer(Witness { block: b, movement }, score,
                    tie_key(b, attempt, seed, config.diversify_ties), &mut budget);
            }
            if budget.stats.truncated { break; }
        }
    }
    let mut frontier = initial.finish();
    for depth in 0..attempt.min(config.max_blocker_depth) {
        if !budget.charge(1) { break; }
        let mut proposals = WitnessPool::new(block_cap, config.max_witnesses_per_block);
        for witness in frontier {
            let m = witness.movement;
            propose_relievers(problem, &m.blockers, &m.path, m.relief,
                &selected, free, block_cap, var_cap, config, attempt, seed, &mut budget, &mut proposals)?;
            if budget.stats.truncated { break; }
        }
        if depth == 0 && !budget.stats.truncated {
            propose_relievers(problem, &original, &empty_path, 0.25, &selected, free,
                block_cap, var_cap, config, attempt, seed, &mut budget, &mut proposals)?;
        }
        frontier = Vec::new();
        for witness in proposals.finish() {
            if !budget.charge(1) { break; }
            let b = witness.block;
            if !selected.contains(&b) {
                let cost = problem.blocks[b].free_count;
                if selected.len() >= block_cap || cost > var_cap.saturating_sub(free) { continue; }
                selected.insert(b); free += cost; budget.stats.directed_expansion_blocks += 1;
            }
            frontier.push(witness);
        }
        if frontier.is_empty() || budget.stats.truncated { break; }
    }
    if config.allow_full_release && attempt + 1 == config.max_attempts && budget.charge(1) {
        let mut total_free = 0_usize;
        for block in &problem.blocks {
            if !budget.charge(1) { break; }
            total_free = total_free.saturating_add(block.free_count);
        }
        if !budget.stats.truncated && problem.blocks.len() <= block_cap && total_free <= var_cap {
            selected.extend(0..problem.blocks.len()); free = total_free;
        }
    }
    budget.charge(0);
    Ok(Plan { selected, core_blocks, free_variables: free, uncovered,
        timed_out: budget.timed_out, stats: budget.stats })
}
