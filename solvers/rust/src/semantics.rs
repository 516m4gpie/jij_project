//! Small adapter for the names actually emitted by maintenance_test/model.py.
//! Name recognition, expression validation and structural fallback are separate.
//! A named family means the label is consistent with observable algebra/indices;
//! it does NOT certify external business facts (see extra_data_needed()).
use crate::classify::{ClassifiedRow, ConstraintTag, Structure};
use ommx::{Equality, Instance, Kind};
use std::collections::{BTreeMap, BTreeSet, HashMap};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JobStart {
    pub job: i64,
    pub time: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ConstraintKind {
    Assignment {
        job: Option<i64>,
    },
    FixedZero,
    AtMostOne,
    Packing,
    /// A complete weighted time prefix, without claiming a business resource ID.
    CumulativeCapacity {
        through_time: i64,
    },
    ReleaseDate {
        job: i64,
        time: i64,
    },
    CompletionDeadline {
        job: i64,
        time: i64,
    },
    StartBlackout {
        job: i64,
        time: i64,
    },
    LineCapacity {
        line: i64,
        time: i64,
    },
    CrewCapacity {
        crew: i64,
        time: i64,
    },
    RegionalOutage {
        region: i64,
        time: i64,
    },
    DelayedReview {
        region: i64,
        review_time: i64,
    },
    ContractorEntry {
        region: i64,
        contractor: i64,
        time: i64,
    },
    CumulativeStock {
        part: i64,
        through_time: i64,
    },
    #[default]
    Unknown,
}

impl ConstraintKind {
    pub fn family(self) -> &'static str {
        match self {
            Self::Assignment { .. } => "assignment",
            Self::FixedZero => "fixed_zero",
            Self::AtMostOne => "at_most_one",
            Self::Packing => "packing",
            Self::CumulativeCapacity { .. } => "cumulative_capacity",
            Self::ReleaseDate { .. } => "release_date",
            Self::CompletionDeadline { .. } => "completion_deadline",
            Self::StartBlackout { .. } => "start_blackout",
            Self::LineCapacity { .. } => "line_capacity",
            Self::CrewCapacity { .. } => "crew_capacity",
            Self::RegionalOutage { .. } => "regional_outage",
            Self::DelayedReview { .. } => "delayed_acceptance_review",
            Self::ContractorEntry { .. } => "contractor_site_entry",
            Self::CumulativeStock { .. } => "cumulative_parts_stock",
            Self::Unknown => "unknown",
        }
    }

    /// Extension point for a possible explicit business-data adapter. Instance
    /// contains the actual rows, but not the Artifact's business_parameters JSON.
    /// These data would certify the intended memberships/amounts, not add rows.
    pub fn extra_data_needed(self) -> Option<&'static str> {
        match self {
            Self::ReleaseDate { .. } => Some("release[j]"),
            Self::CompletionDeadline { .. } => Some("deadline[j], review_lag[j]"),
            Self::StartBlackout { .. } => Some("blackout[j,t]"),
            Self::LineCapacity { .. } => Some("line_jobs[line]"),
            Self::CrewCapacity { .. } => Some("crew_jobs[crew]"),
            Self::RegionalOutage { .. } => Some("zone_jobs, outage_units, outage_capacity"),
            Self::DelayedReview { .. } => {
                Some("zone_jobs, review_lag, review_units, review_capacity")
            }
            Self::ContractorEntry { .. } => Some("zone_jobs, vendor, entry_capacity"),
            Self::CumulativeStock { .. } => Some("part_jobs, part_units, stock_available"),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Evidence {
    /// Known row name + checked algebra and observable indices, not external data.
    NamedStructure,
    /// No known row-name assumption. May use unique x[j,t] variable metadata.
    StructuralFallback,
    #[default]
    Unknown,
}

#[derive(Debug, Default)]
pub struct Classification {
    pub kind: ConstraintKind,
    pub evidence: Evidence,
    /// A failed known name never prevents a weaker, valid algebraic fallback.
    pub metadata_rejection: Option<&'static str>,
}

/// Exactly the ten names and index arities inspected in generated Instances.
#[derive(Clone, Copy)]
enum NamedFamily {
    Assignment,
    Release,
    Deadline,
    Blackout,
    Line,
    Crew,
    Outage,
    Review,
    Entry,
    Stock,
}

fn recognize_name(name: &str) -> Option<(NamedFamily, usize)> {
    use NamedFamily::*;
    Some(match name {
        "one_start_per_order" => (Assignment, 1),
        "release_date" => (Release, 2),
        "completion_deadline" => (Deadline, 2),
        "start_blackout" => (Blackout, 2),
        "line_capacity" => (Line, 2),
        "crew_capacity" => (Crew, 2),
        "regional_outage" => (Outage, 2),
        "delayed_acceptance_review" => (Review, 2),
        "contractor_site_entry" => (Entry, 3),
        "cumulative_parts_stock" => (Stock, 2),
        _ => return None,
    })
}

struct MetadataIndex {
    starts: HashMap<u64, JobStart>,
    jobs: BTreeMap<i64, BTreeMap<i64, u64>>,
}

impl MetadataIndex {
    fn new(instance: &Instance) -> Self {
        let mut index = Self {
            starts: HashMap::new(),
            jobs: BTreeMap::new(),
        };
        let mut ambiguous_jobs = BTreeSet::new();
        for (id, variable) in instance.decision_variables() {
            if variable.kind() != Kind::Binary || variable.metadata.name.as_deref() != Some("x") {
                continue;
            }
            let [job, time] = variable.metadata.subscripts.as_slice() else {
                continue;
            };
            if *job < 0 || *time < 0 {
                continue;
            }
            let id = id.into_inner();
            if index
                .jobs
                .entry(*job)
                .or_default()
                .insert(*time, id)
                .is_some()
            {
                ambiguous_jobs.insert(*job);
            }
            index.starts.insert(
                id,
                JobStart {
                    job: *job,
                    time: *time,
                },
            );
        }
        // Aliased x[j,t] labels cannot define a unique job/time mapping.
        index
            .starts
            .retain(|_, start| !ambiguous_jobs.contains(&start.job));
        for job in ambiguous_jobs {
            index.jobs.remove(&job);
        }
        index
    }

    fn row_starts(&self, row: &ClassifiedRow) -> Option<Vec<JobStart>> {
        row.terms
            .iter()
            .map(|(id, _)| self.starts.get(id).copied())
            .collect()
    }

    fn complete_job(&self, row: &ClassifiedRow) -> Option<i64> {
        let job = self.starts.get(&row.terms.first()?.0)?.job;
        (self.jobs.get(&job)?.len() == row.terms.len()
            && row
                .terms
                .iter()
                .all(|(id, _)| self.starts.get(id).is_some_and(|x| x.job == job)))
        .then_some(job)
    }

    /// For each included job, ALL of its model options at t <= cutoff must
    /// occur with the same positive weight. This is stronger than t <= cutoff.
    fn is_prefix(&self, row: &ClassifiedRow, cutoff: i64) -> bool {
        let mut jobs = HashMap::<i64, (usize, f64)>::new();
        for &(id, weight) in &row.terms {
            let Some(start) = self.starts.get(&id) else {
                return false;
            };
            if start.time > cutoff {
                return false;
            }
            let entry = jobs.entry(start.job).or_insert((0, weight));
            if entry.1 != weight {
                return false;
            }
            entry.0 += 1;
        }
        !jobs.is_empty()
            && jobs
                .iter()
                .all(|(job, (count, _))| self.jobs[job].range(..=cutoff).count() == *count)
    }
}

fn validate_named(
    family: NamedFamily,
    row: &ClassifiedRow,
    index: &MetadataIndex,
) -> Result<ConstraintKind, &'static str> {
    use ConstraintKind as K;
    use NamedFamily as N;
    if row.terms.is_empty() {
        return Err("empty row has no variable evidence");
    }
    let starts = index
        .row_starts(row)
        .ok_or("expected unique binary x[j,t] variables")?;
    let a = row.subscripts[0];
    if let N::Assignment = family {
        return if row.has(ConstraintTag::ExactlyOne) && index.complete_job(row) == Some(a) {
            Ok(K::Assignment { job: Some(a) })
        } else {
            Err("expected exactly one start over all model options of the indexed job")
        };
    }
    let b = row.subscripts[1];
    if matches!(family, N::Release | N::Deadline | N::Blackout) {
        if !row.has(ConstraintTag::FixedZero)
            || row.equality != Equality::EqualToZero
            || starts != [JobStart { job: a, time: b }]
        {
            return Err("expected x[indexed job,indexed time] = 0");
        }
        return Ok(match family {
            N::Release => K::ReleaseDate { job: a, time: b },
            N::Deadline => K::CompletionDeadline { job: a, time: b },
            _ => K::StartBlackout { job: a, time: b },
        });
    }
    if !row.has(ConstraintTag::WeightedCapacity) || row.rhs < 0.0 {
        return Err("expected nonnegative binary packing with a nonnegative capacity");
    }
    match family {
        N::Line | N::Crew => {
            if !row.has(ConstraintTag::AtMostOne) || starts.iter().any(|x| x.time != b) {
                return Err("expected at-most-one starts at the indexed time");
            }
            Ok(if matches!(family, N::Line) {
                K::LineCapacity { line: a, time: b }
            } else {
                K::CrewCapacity { crew: a, time: b }
            })
        }
        N::Outage => {
            if starts.iter().any(|x| x.time != b) {
                return Err("start times disagree with row time");
            }
            Ok(K::RegionalOutage { region: a, time: b })
        }
        N::Entry => {
            let time = row.subscripts[2];
            if starts.iter().any(|x| x.time != time) || row.terms.iter().any(|(_, w)| *w != 1.0) {
                return Err("expected unit entry weights at the indexed time");
            }
            Ok(K::ContractorEntry {
                region: a,
                contractor: b,
                time,
            })
        }
        N::Review => {
            let jobs: BTreeSet<_> = starts.iter().map(|x| x.job).collect();
            if starts.iter().any(|x| x.time > b) || jobs.len() != starts.len() {
                return Err("review needs at most one start per job, no later than review time");
            }
            // Actual review_lag and region membership need business_parameters.
            Ok(K::DelayedReview {
                region: a,
                review_time: b,
            })
        }
        N::Stock => {
            if !index.is_prefix(row, b) {
                return Err("expected complete time prefixes with constant per-job weights");
            }
            Ok(K::CumulativeStock {
                part: a,
                through_time: b,
            })
        }
        N::Assignment | N::Release | N::Deadline | N::Blackout => {
            unreachable!("assignment and calendar rows were handled above")
        }
    }
}

fn infer_structure(row: &ClassifiedRow, index: &MetadataIndex) -> ConstraintKind {
    use ConstraintKind as K;
    if row.has(ConstraintTag::FixedZero) {
        return K::FixedZero;
    }
    if row.has(ConstraintTag::ExactlyOne) {
        return K::Assignment {
            job: index.complete_job(row),
        };
    }
    if row.has(ConstraintTag::AtMostOne) {
        return K::AtMostOne;
    }
    if row.has(ConstraintTag::WeightedCapacity) {
        if let Some(starts) = index.row_starts(row) {
            let cutoff = starts.iter().map(|x| x.time).max().unwrap();
            // Multiple time slots provide actual cumulative evidence; a
            // single-slot resource row stays ordinary packing without a name.
            if row.rhs >= 0.0
                && starts.iter().any(|x| x.time != cutoff)
                && index.is_prefix(row, cutoff)
            {
                return K::CumulativeCapacity {
                    through_time: cutoff,
                };
            }
        }
        return K::Packing;
    }
    K::Unknown
}

pub(crate) fn annotate(instance: &Instance, structure: &mut Structure) {
    let index = MetadataIndex::new(instance);
    for row in &mut structure.rows {
        let mut rejection = None;
        if let Some((family, arity)) = row.name.as_deref().and_then(recognize_name) {
            let checked = if row.subscripts.len() != arity || row.subscripts.iter().any(|i| *i < 0)
            {
                Err("wrong number of indices or negative business index")
            } else {
                validate_named(family, row, &index)
            };
            match checked {
                Ok(kind) => {
                    row.classification = Classification {
                        kind,
                        evidence: Evidence::NamedStructure,
                        metadata_rejection: None,
                    };
                    continue;
                }
                Err(reason) => rejection = Some(reason),
            }
        }
        let kind = infer_structure(row, &index);
        let evidence = if kind == ConstraintKind::Unknown {
            Evidence::Unknown
        } else {
            Evidence::StructuralFallback
        };
        row.classification = Classification {
            kind,
            evidence,
            metadata_rejection: rejection,
        };
    }
    structure.job_starts = index.starts;
}
