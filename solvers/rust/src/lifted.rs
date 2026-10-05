//! Read-only semantic decision views derived from the existing classifier.
//!
//! ChoiceGroup is the generic owning representation for an exactly-one decision.
//! JobChoice is a semantic enrichment of a ChoiceGroup when the classifier can
//! validate that the members are x[j,t] start alternatives for one job.
//! ForbiddenStart is a non-owning annotation on a start variable when one or
//! more algebraically verified FixedZero rows force that x[j,t] to zero.
//! ConflictGroup is a non-owning view of an algebraically verified at-most-one
//! row. Conflict memberships may overlap freely; unlike ChoiceGroup ownership,
//! one variable may participate in many ConflictGroups.
//! CapacityView, ResourceSlot and cumulative-resource records are overlapping
//! constraint-side views over the same canonical rows. CandidateEffects caches
//! sparse variable -> (row, coefficient) incidence for heuristic scoring, while
//! JobDomain explicitly combines bounds-based candidates with ForbiddenStart.
//!
//! This is a bounds snapshot, not a solution or a feasibility certificate. Keep
//! selections and row activities in a separate search state. Build from the same
//! unchanged Instance as Structure; rebuild after model/bounds changes.
//! Original constraints remain authoritative, including all unlifted variables.
//!
//! Ownership is logical: only ChoiceGroup owns a decision. JobChoice/JobDomain
//! are derived snapshots of that owner; they never allocate another decision.
//! Row views may overlap, so future activity/violation state must be keyed once
//! per Structure row, not once per view (otherwise penalties are double-counted).
//! Public accessors return shared references; caches cannot drift independently
//! inside a built LiftedModel. Row indices are valid only for its Structure.
use crate::classify::{ConstraintKind, ConstraintTag, Evidence, Structure};
use ommx::{Instance, Kind, VariableID};
use std::collections::{BTreeMap, HashMap, HashSet};

/// Plain bounds data, with no dependency on the LP implementation. This alias
/// is type-compatible with crate::lp::Bounds and the presolve bounds map.
pub type Bounds = HashMap<u64, (f64, f64)>;

/// Choice groups use their owning Structure.rows index as snapshot-local identity.
/// This is NOT an OMMX constraint ID.
pub type ChoiceGroupId = usize;

/// Generic exactly-one decision over original binary variables.
///
/// `variable_ids` is the complete owning group from the original row.
/// `available_variable_ids` is the bounds-based current domain after intersecting
/// original and optional supplied bounds. Row-based exclusions such as FixedZero
/// are represented separately by ForbiddenStart and are not silently folded into
/// this owning object. If exactly one variable remains available by bounds,
/// exactly-one semantics force it to be selected.
#[derive(Debug, Clone)]
pub struct ChoiceGroup {
    pub row_index: ChoiceGroupId,
    pub variable_ids: Vec<u64>,
    pub available_variable_ids: Vec<u64>,
}

impl ChoiceGroup {
    /// Forced by bounds or by being the only remaining exactly-one option.
    /// This is a domain property, not mutable heuristic state.
    pub fn forced_variable(&self) -> Option<u64> {
        (self.available_variable_ids.len() == 1).then(|| self.available_variable_ids[0])
    }

    pub fn contains(&self, variable_id: u64) -> bool {
        self.variable_ids.binary_search(&variable_id).is_ok()
    }

    pub fn is_available(&self, variable_id: u64) -> bool {
        self.available_variable_ids
            .binary_search(&variable_id)
            .is_ok()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StartCandidate {
    pub time: i64,
    pub variable_id: u64,
}

/// Non-owning semantic annotation for a job/start variable that is explicitly
/// forbidden by one or more algebraically verified FixedZero rows.
///
/// The original variable ID and Structure row indices remain canonical. Multiple
/// source rows are aggregated because release, deadline, blackout, or generic
/// fixed-zero constraints may independently forbid the same start. This object
/// does not alter bounds, ChoiceGroup ownership, or JobChoice candidates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForbiddenStart {
    pub job: i64,
    pub time: i64,
    pub variable_id: u64,
    /// Indices into Structure.rows, NOT OMMX constraint IDs. Sorted and unique.
    pub source_rows: Vec<usize>,
}

/// Conflict groups use their Structure.rows index as snapshot-local identity.
/// This is NOT an OMMX constraint ID.
pub type ConflictGroupId = usize;

/// Non-owning semantic view of one exact binary at-most-one row:
///```text
///     sum_{i in G} x_i <= 1
///```
/// after the classifier's exact coefficient normalization/check. The group keeps
/// original variable IDs only; current occupancy and violations belong in search
/// state. Conflict groups may overlap each other and ChoiceGroups arbitrarily.
#[derive(Debug, Clone)]
pub struct ConflictGroup {
    pub row_index: ConflictGroupId,
    /// Complete original membership of the at-most-one row, sorted by variable ID.
    pub variable_ids: Vec<u64>,
}

impl ConflictGroup {
    pub fn contains(&self, variable_id: u64) -> bool {
        self.variable_ids.binary_search(&variable_id).is_ok()
    }

    /// Variables in this group that conflict with `variable_id`.
    /// Returns None when `variable_id` is not a member of this group.
    pub fn peers(&self, variable_id: u64) -> Option<impl Iterator<Item = u64> + '_> {
        self.contains(variable_id).then(|| {
            self.variable_ids
                .iter()
                .copied()
                .filter(move |&id| id != variable_id)
        })
    }
}

/// Generic positive packing/capacity row view. The original classified row is
/// authoritative for coefficients, RHS and feasibility; this object is only a
/// semantic/indexing handle.
pub type CapacityViewId = usize;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CapacityView {
    pub row_index: CapacityViewId,
}

/// Resource family attached to a validated named capacity row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResourceKind {
    Line,
    Crew,
    RegionalOutage,
    DelayedReview,
    ContractorEntry,
}

/// Validated business resource/time annotation for one original capacity row.
///
/// `resource_ids` follows the validated constraint subscripts excluding the final
/// time coordinate. For example line/crew/region have one ID; contractor entry
/// has `[region, contractor]`. `time` is start time except for DelayedReview,
/// where it is review time. The original row remains authoritative.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResourceSlot {
    pub row_index: usize,
    pub kind: ResourceKind,
    pub resource_ids: Vec<i64>,
    pub time: i64,
}

/// One named cumulative-parts checkpoint `(part, through_time)` backed by an
/// original weighted-capacity row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CumulativeCheckpoint {
    pub row_index: usize,
    pub part: i64,
    pub through_time: i64,
}

/// Group of validated cumulative-parts checkpoints for one part. Checkpoint rows
/// are ordered by through_time through `cumulative_checkpoint(row)`.
/// This is an index of independent constraints, not a certified resource profile:
/// per-job weights/memberships need not agree across checkpoints. Equal times are
/// allowed and retain every source row. Do not infer missing checkpoints or use
/// prefix-difference updates without checking the actual row coefficients.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CumulativeResource {
    pub part: i64,
    pub checkpoint_rows: Vec<usize>,
}

/// Sparse effect of one original variable on one normalized Structure row.
/// Equality signs may differ from the raw OMMX expression. Use these coefficients
/// with Structure.rows activities/RHS, not activities of raw OMMX constraints.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RowEffect {
    pub row_index: usize,
    pub coefficient: f64,
}

/// Cached sparse incidence/coefficient profile for one original variable.
/// Mutable activity, slack and violation remain in heuristic state.
#[derive(Debug, Clone, PartialEq)]
pub struct CandidateEffects {
    pub variable_id: u64,
    pub row_effects: Vec<RowEffect>,
}

impl CandidateEffects {
    pub fn effect_on_row(&self, row_index: usize) -> Option<f64> {
        self.row_effects
            .binary_search_by_key(&row_index, |effect| effect.row_index)
            .ok()
            .map(|i| self.row_effects[i].coefficient)
    }
}

/// Explicit effective domain for one lifted job.
///
/// `bounds_available` mirrors JobChoice candidates after original/current bounds.
/// `forbidden_by_rows` contains every job start fixed to zero by verified rows,
/// including starts already unavailable by bounds. `effective_available` is the
/// bounds-available subset not covered by ForbiddenStart.
/// It can be empty, including when bounds force a row-forbidden start. That
/// contradiction is retained for the caller; it must not become "no job" or
/// cause a fallback to bounds_available. Other constraints can still rule out
/// effective candidates: this is not a complete feasibility/domain propagator.
#[derive(Debug, Clone)]
pub struct JobDomain {
    pub job: i64,
    pub choice_group: ChoiceGroupId,
    pub bounds_available: Vec<StartCandidate>,
    pub forbidden_by_rows: Vec<StartCandidate>,
    pub effective_available: Vec<StartCandidate>,
}

impl JobDomain {
    pub fn candidate(&self, time: i64) -> Option<&StartCandidate> {
        self.effective_available
            .binary_search_by_key(&time, |candidate| candidate.time)
            .ok()
            .map(|i| &self.effective_available[i])
    }

    pub fn is_empty(&self) -> bool {
        self.effective_available.is_empty()
    }

    pub fn forced_candidate(&self) -> Option<&StartCandidate> {
        (self.effective_available.len() == 1).then(|| &self.effective_available[0])
    }
}

/// Job/start semantic enrichment of one accepted ChoiceGroup.
///
/// `assignment_row` is deliberately retained for compatibility with the
/// existing constructor. It is also the ChoiceGroupId of the generic owning
/// exactly-one decision. `variable_ids` mirrors that group's complete ownership
/// for compatibility; new generic code should prefer `choice_group()`.
#[derive(Debug)]
pub struct JobChoice {
    pub job: i64,
    /// Index into Structure.rows, NOT an OMMX constraint ID.
    /// Also the ChoiceGroupId for this job's owning exactly-one group.
    pub assignment_row: ChoiceGroupId,
    /// All owned original IDs, including excluded choices.
    /// Kept for compatibility with the existing constructive heuristic.
    pub variable_ids: Vec<u64>,
    /// Bounds-available choices, sorted by time. Never empty for an accepted job.
    /// For row-filtered availability, use LiftedModel::job_domain/effective_candidates.
    pub candidates: Vec<StartCandidate>,
}

impl JobChoice {
    pub fn choice_group_id(&self) -> ChoiceGroupId {
        self.assignment_row
    }

    pub fn candidate(&self, time: i64) -> Option<&StartCandidate> {
        self.candidates
            .binary_search_by_key(&time, |c| c.time)
            .ok()
            .map(|i| &self.candidates[i])
    }

    /// Forced within the bounds-only domain; may still be forbidden by a row.
    /// This describes the domain; it is not a mutable current selection.
    pub fn forced_candidate(&self) -> Option<&StartCandidate> {
        (self.candidates.len() == 1).then(|| &self.candidates[0])
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkipReason {
    /// The generic exactly-one group exists, but it cannot be validated as one
    /// complete job/start decision.
    NoValidatedJobAssignment,
    /// A variable occurs in more than one recognized exactly-one group. Such a
    /// variable cannot have unique owning-decision semantics.
    OverlappingOwnership,
    NonBinaryVariable,
    InvalidJobStarts,
    IncompleteJob,
    InvalidBounds,
    EmptyBinaryDomain,
    MultipleForcedCandidates,
    NoAvailableCandidate,
}

/// Backward-compatible diagnostic for an exactly-one row that was not enriched
/// into JobChoice. The row may still exist as a generic ChoiceGroup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SkippedGroup {
    pub assignment_row: usize,
    pub reason: SkipReason,
}

/// Static semantic views. Original variable IDs and Structure row indices are
/// canonical identities; objects here reference them rather than copying a new
/// mathematical model or storing mutable solution state.
#[derive(Debug)]
pub struct LiftedModel<'a> {
    structure: &'a Structure,

    /// Generic owning exactly-one decisions, keyed by Structure.rows index.
    choice_groups: BTreeMap<ChoiceGroupId, ChoiceGroup>,
    /// Original variable ID -> unique owning ChoiceGroup.
    variable_owner: HashMap<u64, ChoiceGroupId>,

    /// Semantic enrichments of accepted choice groups known to be job starts.
    jobs: BTreeMap<i64, JobChoice>,
    /// Effective job domains combining JobChoice bounds with ForbiddenStart rows.
    job_domains: BTreeMap<i64, JobDomain>,

    /// Sparse original variable -> row/coefficient profiles.
    candidate_effects: HashMap<u64, CandidateEffects>,

    /// Generic positive packing/capacity rows, keyed by Structure.rows index.
    capacity_views: BTreeMap<CapacityViewId, CapacityView>,
    /// Original variable ID -> capacity rows containing it.
    variable_capacities: HashMap<u64, Vec<CapacityViewId>>,

    /// Validated named resource/time annotations keyed by original row index.
    resource_slots: BTreeMap<usize, ResourceSlot>,

    /// Named cumulative-parts checkpoints keyed by original row index.
    cumulative_checkpoints: BTreeMap<usize, CumulativeCheckpoint>,
    /// Named cumulative-parts resources keyed by part ID.
    cumulative_resources: BTreeMap<i64, CumulativeResource>,

    /// Non-owning at-most-one row views, keyed by Structure.rows index.
    conflict_groups: BTreeMap<ConflictGroupId, ConflictGroup>,
    /// Original variable ID -> all ConflictGroups containing it.
    /// Unlike variable_owner, this is intentionally many-to-many.
    variable_conflicts: HashMap<u64, Vec<ConflictGroupId>>,

    /// Row-derived, non-owning exclusions on x[j,t] variables.
    forbidden_starts: Vec<ForbiddenStart>,
    /// Original variable ID -> index into forbidden_starts.
    forbidden_start_by_variable: HashMap<u64, usize>,
    /// (job, time) -> index into forbidden_starts. job_starts metadata is unique,
    /// so this is a one-to-one semantic lookup for represented starts.
    forbidden_start_by_job_time: HashMap<(i64, i64), usize>,

    /// Historical diagnostic: rows that did not become JobChoice. Some of these
    /// may still be valid generic ChoiceGroups.
    skipped_groups: Vec<SkippedGroup>,

    /// Variables outside accepted job-enriched ChoiceGroups. This keeps the old
    /// constructor behavior intact: it still treats non-job variables as
    /// unlifted even if a future heuristic could operate on a generic ChoiceGroup.
    unlifted_variables: Vec<u64>,

    /// Variables with no accepted generic ChoiceGroup owner at all.
    unowned_variables: Vec<u64>,
}

impl<'a> LiftedModel<'a> {
    /// `current_bounds` may be sparse (only tightened variables) or complete.
    /// Entries are intersected with original bounds and {0,1}, never widened or
    /// tolerance-snapped. Unknown IDs do not affect any represented variable.
    /// None uses original bounds; this function does not run propagation.
    pub fn build(
        instance: &Instance,
        structure: &'a Structure,
        current_bounds: Option<&Bounds>,
    ) -> Self {
        let mut view = Self {
            structure,
            choice_groups: BTreeMap::new(),
            variable_owner: HashMap::new(),
            jobs: BTreeMap::new(),
            job_domains: BTreeMap::new(),
            candidate_effects: HashMap::new(),
            capacity_views: BTreeMap::new(),
            variable_capacities: HashMap::new(),
            resource_slots: BTreeMap::new(),
            cumulative_checkpoints: BTreeMap::new(),
            cumulative_resources: BTreeMap::new(),
            conflict_groups: BTreeMap::new(),
            variable_conflicts: HashMap::new(),
            forbidden_starts: Vec::new(),
            forbidden_start_by_variable: HashMap::new(),
            forbidden_start_by_job_time: HashMap::new(),
            skipped_groups: Vec::new(),
            unlifted_variables: Vec::new(),
            unowned_variables: Vec::new(),
        };

        // Count memberships BEFORE filtering bounds or semantic enrichment.
        // Ownership is unique: if x appears in two exactly-one rows, neither row
        // may claim it merely because one happens to be processed first.
        let mut memberships = HashMap::<u64, usize>::new();
        for &row_index in &structure.exactly_one_rows {
            for &(id, _) in &structure.rows[row_index].terms {
                *memberships.entry(id).or_default() += 1;
            }
        }

        // First build the generic decision layer. JobChoice will only enrich an
        // already accepted ChoiceGroup, so both views share exactly the same owner.
        let mut choice_rejections = HashMap::<ChoiceGroupId, SkipReason>::new();
        for &row_index in &structure.exactly_one_rows {
            match lift_choice_group(instance, structure, current_bounds, row_index, &memberships) {
                Ok(group) => {
                    for &id in &group.variable_ids {
                        let previous = view.variable_owner.insert(id, row_index);
                        debug_assert!(
                            previous.is_none(),
                            "accepted ChoiceGroups must have unique variable ownership"
                        );
                    }
                    view.choice_groups.insert(row_index, group);
                }
                Err(reason) => {
                    choice_rejections.insert(row_index, reason);
                }
            }
        }

        // Count semantic x[j,t] metadata independently of bounds. A JobChoice is
        // accepted only if its owning row contains the complete known job domain.
        let mut job_sizes = HashMap::<i64, usize>::new();
        for start in structure.job_starts.values() {
            *job_sizes.entry(start.job).or_default() += 1;
        }

        // Enrich generic choice groups with job/start semantics where validated.
        // Keep old skipped_groups behavior for diagnostics and existing callers.
        let mut job_owned = HashSet::new();
        for &row_index in &structure.exactly_one_rows {
            let result = if let Some(group) = view.choice_groups.get(&row_index) {
                lift_job_choice(structure, group, &job_sizes)
            } else {
                Err(*choice_rejections
                    .get(&row_index)
                    .expect("every rejected choice row records a reason"))
            };

            match result {
                Ok(job) => {
                    job_owned.extend(job.variable_ids.iter().copied());
                    view.jobs.insert(job.job, job);
                }
                Err(reason) => view.skipped_groups.push(SkippedGroup {
                    assignment_row: row_index,
                    reason,
                }),
            }
        }

        // Build non-owning at-most-one views. These are constraint-side semantic
        // annotations: they never claim variable ownership, and overlapping groups
        // are expected. The exact row remains authoritative for feasibility.
        let (conflict_groups, variable_conflicts) = build_conflict_groups(structure);
        view.conflict_groups = conflict_groups;
        view.variable_conflicts = variable_conflicts;

        // Build non-owning row-derived calendar/fixed-zero annotations after the
        // decision views. This does not change bounds-based ChoiceGroup domains or
        // JobChoice candidates; callers can combine both views explicitly.
        let (forbidden_starts, forbidden_start_by_variable, forbidden_start_by_job_time) =
            build_forbidden_starts(structure);
        view.forbidden_starts = forbidden_starts;
        view.forbidden_start_by_variable = forbidden_start_by_variable;
        view.forbidden_start_by_job_time = forbidden_start_by_job_time;

        // Explicitly combine bounds-based JobChoice candidates with row-derived
        // forbidden starts. This is a derived domain view only; JobChoice remains
        // unchanged for compatibility with the existing constructor.
        view.job_domains =
            build_job_domains(structure, &view.jobs, &view.forbidden_start_by_variable);

        // Cache sparse original coefficients once for semantic heuristics. This is
        // still a read-only view; activities/violations remain dynamic state.
        view.candidate_effects = build_candidate_effects(structure);

        // Generic positive packing rows, INCLUDING FixedZero overlaps. A row can
        // simultaneously forbid a start and define a zero-capacity resource slot.
        let (capacity_views, variable_capacities) = build_capacity_views(structure);
        view.capacity_views = capacity_views;
        view.variable_capacities = variable_capacities;

        // Business-labeled resource annotations are added only for rows whose
        // supplied names/subscripts were actually validated by classification.
        view.resource_slots = build_resource_slots(structure, &view.capacity_views);
        let (cumulative_checkpoints, cumulative_resources) =
            build_cumulative_resources(structure, &view.capacity_views);
        view.cumulative_checkpoints = cumulative_checkpoints;
        view.cumulative_resources = cumulative_resources;

        // Keep the old meaning for the existing constructor: outside JobChoice.
        view.unlifted_variables = instance
            .decision_variables()
            .keys()
            .map(|id| id.into_inner())
            .filter(|id| !job_owned.contains(id))
            .collect();

        // New generic ownership diagnostic: outside every accepted ChoiceGroup.
        view.unowned_variables = instance
            .decision_variables()
            .keys()
            .map(|id| id.into_inner())
            .filter(|id| !view.variable_owner.contains_key(id))
            .collect();

        view
    }

    pub fn structure(&self) -> &'a Structure {
        self.structure
    }

    pub fn choice_groups(&self) -> &BTreeMap<ChoiceGroupId, ChoiceGroup> {
        &self.choice_groups
    }

    pub fn choice_group(&self, id: ChoiceGroupId) -> Option<&ChoiceGroup> {
        self.choice_groups.get(&id)
    }

    pub fn choice_group_for_variable(&self, variable_id: u64) -> Option<&ChoiceGroup> {
        let id = *self.variable_owner.get(&variable_id)?;
        self.choice_group(id)
    }

    pub fn variable_owner(&self, variable_id: u64) -> Option<ChoiceGroupId> {
        self.variable_owner.get(&variable_id).copied()
    }

    pub fn candidate_effects(&self, variable_id: u64) -> Option<&CandidateEffects> {
        self.candidate_effects.get(&variable_id)
    }

    pub fn capacity_views(&self) -> &BTreeMap<CapacityViewId, CapacityView> {
        &self.capacity_views
    }

    pub fn capacity_view(&self, row_index: CapacityViewId) -> Option<&CapacityView> {
        self.capacity_views.get(&row_index)
    }

    pub fn capacity_row_ids_for_variable(&self, variable_id: u64) -> &[CapacityViewId] {
        self.variable_capacities
            .get(&variable_id)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    pub fn capacity_views_for_variable(
        &self,
        variable_id: u64,
    ) -> impl Iterator<Item = &CapacityView> {
        self.capacity_row_ids_for_variable(variable_id)
            .iter()
            .filter_map(|row| self.capacity_views.get(row))
    }

    pub fn resource_slots(&self) -> &BTreeMap<usize, ResourceSlot> {
        &self.resource_slots
    }

    pub fn resource_slot(&self, row_index: usize) -> Option<&ResourceSlot> {
        self.resource_slots.get(&row_index)
    }

    pub fn resource_slots_for_variable(
        &self,
        variable_id: u64,
    ) -> impl Iterator<Item = &ResourceSlot> {
        self.capacity_row_ids_for_variable(variable_id)
            .iter()
            .filter_map(|row| self.resource_slots.get(row))
    }

    pub fn cumulative_checkpoints(&self) -> &BTreeMap<usize, CumulativeCheckpoint> {
        &self.cumulative_checkpoints
    }

    pub fn cumulative_checkpoint(&self, row_index: usize) -> Option<&CumulativeCheckpoint> {
        self.cumulative_checkpoints.get(&row_index)
    }

    pub fn cumulative_resources(&self) -> &BTreeMap<i64, CumulativeResource> {
        &self.cumulative_resources
    }

    pub fn cumulative_resource(&self, part: i64) -> Option<&CumulativeResource> {
        self.cumulative_resources.get(&part)
    }

    pub fn cumulative_checkpoints_for_variable(
        &self,
        variable_id: u64,
    ) -> impl Iterator<Item = &CumulativeCheckpoint> {
        self.capacity_row_ids_for_variable(variable_id)
            .iter()
            .filter_map(|row| self.cumulative_checkpoints.get(row))
    }

    pub fn conflict_groups(&self) -> &BTreeMap<ConflictGroupId, ConflictGroup> {
        &self.conflict_groups
    }

    pub fn conflict_group(&self, id: ConflictGroupId) -> Option<&ConflictGroup> {
        self.conflict_groups.get(&id)
    }

    /// All at-most-one groups containing this original variable.
    /// The returned IDs are sorted by Structure.rows index.
    pub fn conflict_group_ids_for_variable(&self, variable_id: u64) -> &[ConflictGroupId] {
        self.variable_conflicts
            .get(&variable_id)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// Iterator over all at-most-one group views containing this variable.
    pub fn conflict_groups_for_variable(
        &self,
        variable_id: u64,
    ) -> impl Iterator<Item = &ConflictGroup> {
        self.conflict_group_ids_for_variable(variable_id)
            .iter()
            .filter_map(|id| self.conflict_groups.get(id))
    }

    /// Sorted, deduplicated union of all peer variables that share any exact
    /// at-most-one row with `variable_id`.
    ///
    /// This is structural conflict adjacency only. It does not say that a peer is
    /// currently available, selected, or feasible under other rows/bounds.
    pub fn conflicting_variables(&self, variable_id: u64) -> Vec<u64> {
        let mut peers = Vec::new();
        for group in self.conflict_groups_for_variable(variable_id) {
            peers.extend(
                group
                    .variable_ids
                    .iter()
                    .copied()
                    .filter(|&id| id != variable_id),
            );
        }
        peers.sort_unstable();
        peers.dedup();
        peers
    }

    /// Number of distinct structural conflict peers of this variable.
    pub fn conflict_degree(&self, variable_id: u64) -> usize {
        self.conflicting_variables(variable_id).len()
    }

    pub fn jobs(&self) -> &BTreeMap<i64, JobChoice> {
        &self.jobs
    }

    pub fn job(&self, job: i64) -> Option<&JobChoice> {
        self.jobs.get(&job)
    }

    pub fn job_domains(&self) -> &BTreeMap<i64, JobDomain> {
        &self.job_domains
    }

    pub fn job_domain(&self, job: i64) -> Option<&JobDomain> {
        self.job_domains.get(&job)
    }

    /// Preferred domain for new job heuristics. Some(empty) reports a domain
    /// contradiction; None means the job was not lifted. Do not conflate them.
    pub fn effective_candidates(&self, job: i64) -> Option<&[StartCandidate]> {
        self.job_domain(job)
            .map(|domain| domain.effective_available.as_slice())
    }

    pub fn empty_job_domains(&self) -> impl Iterator<Item = &JobDomain> {
        self.job_domains.values().filter(|domain| domain.is_empty())
    }

    /// Conflict-group IDs for a bounds-available job/start (possibly row-forbidden).
    pub fn conflict_group_ids_for_candidate(
        &self,
        job: i64,
        time: i64,
    ) -> Option<&[ConflictGroupId]> {
        let variable_id = self.job(job)?.candidate(time)?.variable_id;
        Some(self.conflict_group_ids_for_variable(variable_id))
    }

    /// Structural peers for a bounds-available job/start (possibly row-forbidden).
    pub fn conflicting_variables_for_candidate(&self, job: i64, time: i64) -> Option<Vec<u64>> {
        let variable_id = self.job(job)?.candidate(time)?.variable_id;
        Some(self.conflicting_variables(variable_id))
    }

    /// All represented row-derived forbidden job/start annotations.
    pub fn forbidden_starts(&self) -> &[ForbiddenStart] {
        &self.forbidden_starts
    }

    /// Forbidden-start annotation for an original variable, if any.
    pub fn forbidden_start(&self, variable_id: u64) -> Option<&ForbiddenStart> {
        let index = *self.forbidden_start_by_variable.get(&variable_id)?;
        self.forbidden_starts.get(index)
    }

    /// Forbidden-start annotation for semantic (job, time), if any.
    pub fn forbidden_start_for_job_time(&self, job: i64, time: i64) -> Option<&ForbiddenStart> {
        let index = *self.forbidden_start_by_job_time.get(&(job, time))?;
        self.forbidden_starts.get(index)
    }

    pub fn is_forbidden_start(&self, variable_id: u64) -> bool {
        self.forbidden_start_by_variable.contains_key(&variable_id)
    }

    /// Generic owning exactly-one group underlying this JobChoice.
    pub fn choice_group_for_job(&self, job: i64) -> Option<&ChoiceGroup> {
        let group_id = self.job(job)?.choice_group_id();
        self.choice_group(group_id)
    }

    pub fn skipped_groups(&self) -> &[SkippedGroup] {
        &self.skipped_groups
    }

    /// Variables outside job-enriched ChoiceGroups. This intentionally keeps
    /// the pre-ChoiceGroup meaning used by the existing constructive heuristic.
    pub fn unlifted_variables(&self) -> &[u64] {
        &self.unlifted_variables
    }

    /// Variables with no accepted generic exactly-one owner.
    pub fn unowned_variables(&self) -> &[u64] {
        &self.unowned_variables
    }

    /// Incidence for a bounds-available job candidate, including forbidden starts.
    /// This is structural information, NOT an effective-domain availability test.
    /// Includes assignment, resource and generic/unknown rows alike.
    pub fn affected_rows(&self, job: i64, time: i64) -> Option<&'a [usize]> {
        let candidate = self.job(job)?.candidate(time)?;
        self.structure
            .variable_rows
            .get(&candidate.variable_id)
            .map(Vec::as_slice)
    }

    /// Direct borrow of Structure.variable_rows for any original variable.
    /// This is the generic counterpart of affected_rows(job, time).
    pub fn affected_rows_for_variable(&self, variable_id: u64) -> Option<&'a [usize]> {
        self.structure
            .variable_rows
            .get(&variable_id)
            .map(Vec::as_slice)
    }

    /// Sorted, deduplicated union of the two incidence lists: O(deg(old)+deg(new)).
    /// A conservative set to revisit, not necessarily nonzero activity deltas:
    /// equal coefficients can cancel (e.g. the owning assignment row).
    /// None means a job/start is absent from the bounds-only domain; a valid
    /// no-op returns an empty list. Check JobDomain separately for admissibility.
    pub fn affected_rows_for_move(
        &self,
        job: i64,
        from_time: i64,
        to_time: i64,
    ) -> Option<Vec<usize>> {
        let old = self.affected_rows(job, from_time)?;
        let new = self.affected_rows(job, to_time)?;
        if from_time == to_time {
            return Some(Vec::new());
        }

        let mut rows = Vec::with_capacity(old.len() + new.len());
        let (mut i, mut j) = (0, 0);
        while i < old.len() || j < new.len() {
            if j == new.len() || (i < old.len() && old[i] < new[j]) {
                rows.push(old[i]);
                i += 1;
            } else if i == old.len() || new[j] < old[i] {
                rows.push(new[j]);
                j += 1;
            } else {
                rows.push(old[i]);
                i += 1;
                j += 1;
            }
        }
        Some(rows)
    }
}

/// Build effective job domains without mutating JobChoice. Row-derived fixed-zero
/// restrictions are layered on top of the bounds snapshot explicitly.
fn build_job_domains(
    structure: &Structure,
    jobs: &BTreeMap<i64, JobChoice>,
    forbidden_by_variable: &HashMap<u64, usize>,
) -> BTreeMap<i64, JobDomain> {
    let mut domains = BTreeMap::new();

    for (&job_id, job) in jobs {
        let mut forbidden_by_rows = Vec::new();
        for &variable_id in &job.variable_ids {
            if !forbidden_by_variable.contains_key(&variable_id) {
                continue;
            }
            let start = structure
                .job_starts
                .get(&variable_id)
                .expect("accepted JobChoice variables have validated job/start metadata");
            forbidden_by_rows.push(StartCandidate {
                time: start.time,
                variable_id,
            });
        }
        forbidden_by_rows.sort_unstable_by_key(|candidate| (candidate.time, candidate.variable_id));

        let bounds_available = job.candidates.clone();
        let effective_available: Vec<_> = bounds_available
            .iter()
            .copied()
            .filter(|candidate| !forbidden_by_variable.contains_key(&candidate.variable_id))
            .collect();

        domains.insert(
            job_id,
            JobDomain {
                job: job_id,
                choice_group: job.choice_group_id(),
                bounds_available,
                forbidden_by_rows,
                effective_available,
            },
        );
    }

    domains
}

/// Cache normalized Structure coefficients for every original variable, including
/// isolated ones. One ordered row pass costs O(variables + nonzeros), without a
/// binary search per incidence or reinterpreting raw constraint expressions.
fn build_candidate_effects(structure: &Structure) -> HashMap<u64, CandidateEffects> {
    let mut effects: HashMap<_, _> = structure
        .variable_rows
        .iter()
        .map(|(&variable_id, rows)| {
            (
                variable_id,
                CandidateEffects {
                    variable_id,
                    row_effects: Vec::with_capacity(rows.len()),
                },
            )
        })
        .collect();

    for (row_index, row) in structure.rows.iter().enumerate() {
        for &(variable_id, coefficient) in &row.terms {
            effects
                .get_mut(&variable_id)
                .expect("classified row variables must have incidence entries")
                .row_effects
                .push(RowEffect {
                    row_index,
                    coefficient,
                });
        }
    }
    effects
}

/// Build generic positive packing/capacity views from exact WeightedCapacity tags.
/// Keep FixedZero and AtMostOne overlaps. In particular, dropping a singleton
/// zero-capacity row would break the reverse index used by ResourceSlot and
/// CumulativeCheckpoint. Heuristics may choose how to score a row, but an index
/// must not discard its other roles. Count each canonical row only once.
fn build_capacity_views(
    structure: &Structure,
) -> (
    BTreeMap<CapacityViewId, CapacityView>,
    HashMap<u64, Vec<CapacityViewId>>,
) {
    let mut views = BTreeMap::new();
    let mut by_variable = HashMap::<u64, Vec<CapacityViewId>>::new();

    for (row_index, row) in structure.rows.iter().enumerate() {
        if !row.has(ConstraintTag::WeightedCapacity) || row.terms.is_empty() {
            continue;
        }

        views.insert(row_index, CapacityView { row_index });
        for &(variable_id, _) in &row.terms {
            by_variable.entry(variable_id).or_default().push(row_index);
        }
    }

    for rows in by_variable.values_mut() {
        rows.sort_unstable();
        rows.dedup();
    }

    (views, by_variable)
}

/// Add validated business resource/time labels to named capacity rows. Names are
/// never trusted alone: NamedStructure means the classifier already checked the
/// supplied name/subscripts against the actual algebra/variable metadata.
fn build_resource_slots(
    structure: &Structure,
    capacities: &BTreeMap<CapacityViewId, CapacityView>,
) -> BTreeMap<usize, ResourceSlot> {
    let mut slots = BTreeMap::new();

    // Resource annotations enrich an existing CapacityView, guaranteeing that
    // direct lookup and variable -> capacity -> resource lookup agree.
    for &row_index in capacities.keys() {
        let row = &structure.rows[row_index];
        if row.classification.evidence != Evidence::NamedStructure {
            continue;
        }

        // The classifier owns the schema adapter. Consume its typed result;
        // never add a second name/subscript parser in the heuristic layer.
        let slot = match row.classification.kind {
            ConstraintKind::LineCapacity { line, time } => ResourceSlot {
                row_index,
                kind: ResourceKind::Line,
                resource_ids: vec![line],
                time,
            },
            ConstraintKind::CrewCapacity { crew, time } => ResourceSlot {
                row_index,
                kind: ResourceKind::Crew,
                resource_ids: vec![crew],
                time,
            },
            ConstraintKind::RegionalOutage { region, time } => ResourceSlot {
                row_index,
                kind: ResourceKind::RegionalOutage,
                resource_ids: vec![region],
                time,
            },
            ConstraintKind::DelayedReview {
                region,
                review_time,
            } => ResourceSlot {
                row_index,
                kind: ResourceKind::DelayedReview,
                resource_ids: vec![region],
                time: review_time,
            },
            ConstraintKind::ContractorEntry {
                region,
                contractor,
                time,
            } => ResourceSlot {
                row_index,
                kind: ResourceKind::ContractorEntry,
                resource_ids: vec![region, contractor],
                time,
            },
            _ => continue,
        };

        slots.insert(row_index, slot);
    }

    slots
}

/// Build named cumulative-parts checkpoints and group them by part. Structural
/// fallback cumulative rows remain available through CapacityView, but are not
/// grouped under an invented part ID because the classifier explicitly declines
/// to invent missing business identifiers.
fn build_cumulative_resources(
    structure: &Structure,
    capacities: &BTreeMap<CapacityViewId, CapacityView>,
) -> (
    BTreeMap<usize, CumulativeCheckpoint>,
    BTreeMap<i64, CumulativeResource>,
) {
    let mut checkpoints = BTreeMap::new();
    let mut rows_by_part = BTreeMap::<i64, Vec<(i64, usize)>>::new();

    for &row_index in capacities.keys() {
        let row = &structure.rows[row_index];
        if row.classification.evidence != Evidence::NamedStructure {
            continue;
        }

        let ConstraintKind::CumulativeStock { part, through_time } = row.classification.kind else {
            continue;
        };

        let checkpoint = CumulativeCheckpoint {
            row_index,
            part,
            through_time,
        };
        checkpoints.insert(row_index, checkpoint);
        rows_by_part
            .entry(part)
            .or_default()
            .push((through_time, row_index));
    }

    let mut resources = BTreeMap::new();
    for (part, mut timed_rows) in rows_by_part {
        timed_rows.sort_unstable();
        let checkpoint_rows = timed_rows.into_iter().map(|(_, row)| row).collect();
        resources.insert(
            part,
            CumulativeResource {
                part,
                checkpoint_rows,
            },
        );
    }

    (checkpoints, resources)
}

/// Build non-owning ConflictGroup views from exact algebraic AtMostOne tags.
///
/// The classifier has already verified binary variables and the exact scaled
/// at-most-one identity. This layer therefore stores only canonical row/variable
/// references plus the reverse variable -> groups incidence needed by heuristics.
///
/// Unlike ChoiceGroups, overlapping memberships are valid and preserved.
fn build_conflict_groups(
    structure: &Structure,
) -> (
    BTreeMap<ConflictGroupId, ConflictGroup>,
    HashMap<u64, Vec<ConflictGroupId>>,
) {
    let mut groups = BTreeMap::<ConflictGroupId, ConflictGroup>::new();
    let mut by_variable = HashMap::<u64, Vec<ConflictGroupId>>::new();

    for (row_index, row) in structure.rows.iter().enumerate() {
        if !row.has(ConstraintTag::AtMostOne) || row.terms.is_empty() {
            continue;
        }

        // ClassifiedRow terms are sorted by original variable ID.
        let variable_ids: Vec<u64> = row.terms.iter().map(|(id, _)| *id).collect();
        debug_assert!(variable_ids.windows(2).all(|w| w[0] < w[1]));

        for &variable_id in &variable_ids {
            by_variable.entry(variable_id).or_default().push(row_index);
        }

        let previous = groups.insert(
            row_index,
            ConflictGroup {
                row_index,
                variable_ids,
            },
        );
        debug_assert!(previous.is_none());
    }

    // Rows were visited in ascending order, so each incidence vector is already
    // sorted. Dedup defensively in case Structure construction changes later.
    for group_ids in by_variable.values_mut() {
        group_ids.sort_unstable();
        group_ids.dedup();
    }

    (groups, by_variable)
}

/// Build non-owning ForbiddenStart annotations from verified FixedZero rows.
///
/// Only variables with validated x[j,t] metadata become ForbiddenStart objects.
/// Other fixed-zero variables remain represented by their original rows but are
/// not mislabeled as job starts. The FixedZero algebraic tag is authoritative;
/// source names/classification can be inspected through `source_rows` for richer
/// diagnostics without being trusted to create an exclusion on their own.
fn build_forbidden_starts(
    structure: &Structure,
) -> (
    Vec<ForbiddenStart>,
    HashMap<u64, usize>,
    HashMap<(i64, i64), usize>,
) {
    let mut rows_by_variable = BTreeMap::<u64, Vec<usize>>::new();

    for (row_index, row) in structure.rows.iter().enumerate() {
        if !row.has(ConstraintTag::FixedZero) {
            continue;
        }

        // The classifier's FixedZero algebraic tag is defined only for singleton
        // rows. Stay defensive here because Structure is an external dependency
        // of the lifted view and should remain authoritative.
        let Some(&(variable_id, _)) = row.terms.first() else {
            continue;
        };
        if row.terms.len() != 1 || !structure.job_starts.contains_key(&variable_id) {
            continue;
        }

        rows_by_variable
            .entry(variable_id)
            .or_default()
            .push(row_index);
    }

    let mut forbidden_starts = Vec::with_capacity(rows_by_variable.len());
    for (variable_id, mut source_rows) in rows_by_variable {
        source_rows.sort_unstable();
        source_rows.dedup();

        let start = structure
            .job_starts
            .get(&variable_id)
            .expect("rows_by_variable contains only validated job/start variables");
        forbidden_starts.push(ForbiddenStart {
            job: start.job,
            time: start.time,
            variable_id,
            source_rows,
        });
    }

    // Human-facing/domain traversal is more useful in job/time order than raw ID
    // order, while the cross-indexes below keep O(1) variable and (job,time) lookup.
    forbidden_starts.sort_unstable_by_key(|start| (start.job, start.time, start.variable_id));

    let mut by_variable = HashMap::with_capacity(forbidden_starts.len());
    let mut by_job_time = HashMap::with_capacity(forbidden_starts.len());
    for (index, start) in forbidden_starts.iter().enumerate() {
        let old_variable = by_variable.insert(start.variable_id, index);
        debug_assert!(old_variable.is_none());
        let old_start = by_job_time.insert((start.job, start.time), index);
        debug_assert!(
            old_start.is_none(),
            "job_starts metadata should uniquely identify each (job, time)"
        );
    }

    (forbidden_starts, by_variable, by_job_time)
}

/// Build the generic owning decision for one exactly-one row.
///
/// This deliberately depends only on exact algebraic classification, domains,
/// bounds and unique ownership. It does NOT require job/start semantics. Thus an
/// anonymous `Assignment { job: None }` can still be a useful ChoiceGroup.
fn lift_choice_group(
    instance: &Instance,
    structure: &Structure,
    current_bounds: Option<&Bounds>,
    row_index: ChoiceGroupId,
    memberships: &HashMap<u64, usize>,
) -> Result<ChoiceGroup, SkipReason> {
    let row = &structure.rows[row_index];

    if !row.has(ConstraintTag::ExactlyOne) || row.terms.is_empty() {
        return Err(SkipReason::NoValidatedJobAssignment);
    }

    if row.terms.iter().any(|(id, _)| memberships[id] != 1) {
        return Err(SkipReason::OverlappingOwnership);
    }

    let variable_ids: Vec<u64> = row.terms.iter().map(|(id, _)| *id).collect();
    let mut available_variable_ids = Vec::new();
    let mut forced_id = None;

    for &id in &variable_ids {
        let variable = instance
            .decision_variables()
            .get(&VariableID::from(id))
            .ok_or(SkipReason::NonBinaryVariable)?;
        if variable.kind() != Kind::Binary {
            return Err(SkipReason::NonBinaryVariable);
        }

        let (zero, one) = binary_domain(
            variable.bound().lower(),
            variable.bound().upper(),
            id,
            current_bounds,
        )?;
        if one {
            available_variable_ids.push(id);
            if !zero && forced_id.replace(id).is_some() {
                return Err(SkipReason::MultipleForcedCandidates);
            }
        }
    }

    if let Some(id) = forced_id {
        // The exactly-one row then forces every peer to zero in this domain view.
        available_variable_ids.retain(|candidate| *candidate == id);
    }

    if available_variable_ids.is_empty() {
        return Err(SkipReason::NoAvailableCandidate);
    }

    // Structure.rows stores sorted variable IDs; filtering preserves that order.
    debug_assert!(variable_ids.windows(2).all(|w| w[0] < w[1]));
    debug_assert!(available_variable_ids.windows(2).all(|w| w[0] < w[1]));

    Ok(ChoiceGroup {
        row_index,
        variable_ids,
        available_variable_ids,
    })
}

/// Enrich an accepted generic ChoiceGroup with validated job/start semantics.
fn lift_job_choice(
    structure: &Structure,
    group: &ChoiceGroup,
    job_sizes: &HashMap<i64, usize>,
) -> Result<JobChoice, SkipReason> {
    let row = &structure.rows[group.row_index];
    let ConstraintKind::Assignment { job: Some(job) } = row.classification.kind else {
        return Err(SkipReason::NoValidatedJobAssignment);
    };

    if row.classification.evidence == Evidence::Unknown {
        return Err(SkipReason::NoValidatedJobAssignment);
    }

    if job_sizes.get(&job).copied() != Some(group.variable_ids.len()) {
        return Err(SkipReason::IncompleteJob);
    }

    // Validate semantic membership for the complete owning group, including
    // choices excluded by bounds. Bounds must not hide malformed job metadata.
    let mut times = HashSet::new();
    for &id in &group.variable_ids {
        let start = structure
            .job_starts
            .get(&id)
            .ok_or(SkipReason::InvalidJobStarts)?;
        if start.job != job || !times.insert(start.time) {
            return Err(SkipReason::InvalidJobStarts);
        }
    }

    let mut candidates = Vec::with_capacity(group.available_variable_ids.len());
    for &id in &group.available_variable_ids {
        let start = structure
            .job_starts
            .get(&id)
            .ok_or(SkipReason::InvalidJobStarts)?;
        candidates.push(StartCandidate {
            time: start.time,
            variable_id: id,
        });
    }
    candidates.sort_unstable_by_key(|candidate| candidate.time);

    debug_assert!(!candidates.is_empty());

    Ok(JobChoice {
        job,
        assignment_row: group.row_index,
        variable_ids: group.variable_ids.clone(),
        candidates,
    })
}

/// Intersect original and optional current bounds and report whether 0 and 1
/// remain legal values of a binary variable. No tolerance snapping is used.
fn binary_domain(
    original_lower: f64,
    original_upper: f64,
    variable_id: u64,
    current_bounds: Option<&Bounds>,
) -> Result<(bool, bool), SkipReason> {
    let (mut lower, mut upper) = (original_lower, original_upper);
    if lower.is_nan() || upper.is_nan() || lower > upper {
        return Err(SkipReason::InvalidBounds);
    }

    if let Some(&(lo, hi)) = current_bounds.and_then(|bounds| bounds.get(&variable_id)) {
        if lo.is_nan() || hi.is_nan() || lo > hi {
            return Err(SkipReason::InvalidBounds);
        }
        lower = lower.max(lo);
        upper = upper.min(hi);
    }

    let zero = lower <= 0.0 && 0.0 <= upper;
    let one = lower <= 1.0 && 1.0 <= upper;
    if !zero && !one {
        return Err(SkipReason::EmptyBinaryDomain);
    }

    Ok((zero, one))
}

#[cfg(test)]
#[path = "solver_tests/lifted_test.rs"]
mod tests;
