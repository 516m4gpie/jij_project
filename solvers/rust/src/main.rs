//! Provided OMMX workflow. Edit solver.rs::solve() for your optimization algorithm.
mod support;
use anyhow::{Context, Result, bail, ensure};
use maintenance::solve;
use ommx::{
    ATol, Evaluate, Instance,
    artifact::{Artifact, Builder, SolutionAnnotations, media_types},
};
use prost::Message;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{env, fs, path::PathBuf, time::Instant};
use support::{print_model, print_result, validate_state};

struct Arguments {
    input: PathBuf,
    output: PathBuf,
    seconds: f64,
    seed: u64,
}
fn arguments() -> Result<Option<Arguments>> {
    let mut args = env::args().skip(1);
    let input = args.next().context(
        "Usage: maintenance-starter INPUT.ommx --output RESULT.ommx [--time-limit 10] [--seed 42]",
    )?;
    if input == "--help" || input == "-h" {
        println!(
            "maintenance-starter INPUT.ommx --output RESULT.ommx [--time-limit 10] [--seed 42]"
        );
        return Ok(None);
    }
    let mut output = None;
    let mut seconds: f64 = 10.0;
    let mut seed = 42;
    while let Some(flag) = args.next() {
        let value = args.next().context("Missing option value")?;
        match flag.as_str() {
            "--output" => output = Some(PathBuf::from(value)),
            "--time-limit" => seconds = value.parse()?,
            "--seed" => seed = value.parse()?,
            _ => bail!("Unknown option: {flag}"),
        }
    }
    ensure!(
        seconds.is_finite() && seconds > 0.0,
        "Time limit must be finite and positive"
    );
    let input = PathBuf::from(input)
        .canonicalize()
        .context("Locate input Artifact")?;
    let output = output.context("--output is required")?;
    ensure!(
        output.extension().is_some_and(|x| x == "ommx"),
        "Output must be an .ommx file"
    );
    if output.exists() {
        ensure!(
            output.canonicalize()? != input,
            "Output must differ from input"
        );
    }
    Ok(Some(Arguments {
        input,
        output,
        seconds,
        seed,
    }))
}

fn peak_rss_mib() -> Option<f64> {
    // SAFETY: getrusage initializes a valid writable rusage structure on success.
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) } != 0 {
        return None;
    }
    let usage = unsafe { usage.assume_init() };
    let divisor = if cfg!(target_os = "macos") {
        1024.0 * 1024.0
    } else {
        1024.0
    };
    Some(usage.ru_maxrss as f64 / divisor)
}

fn main() -> Result<()> {
    let Some(args) = arguments()? else {
        return Ok(());
    };
    let start = Instant::now();
    // STEP 1: Load the OMMX Artifact and extract its original optimization Instance.
    let mut artifact = Artifact::from_oci_archive(&args.input).context("Read OMMX Artifact")?;
    let layers = artifact.get_layer_descriptors(&media_types::v1_instance())?;
    ensure!(
        layers.len() == 1,
        "Expected exactly one OMMX Instance layer"
    );
    let (raw_instance, annotations) = artifact.get_instance(layers[0].digest())?;
    let instance_bytes = raw_instance.encode_to_vec();
    let instance: Instance = raw_instance.try_into().context("Decode OMMX Instance")?;
    drop(artifact);
    print_model(
        &instance,
        &args.input.file_name().unwrap().to_string_lossy(),
    );

    // STEP 2: Run YOUR algorithm in solver.rs::solve().
    // That function puts your assignment into an OMMX State (variable ID -> value).
    let search_start = Instant::now();
    let state = solve(&instance, args.seconds, args.seed)?;
    let search_seconds = search_start.elapsed().as_secs_f64();
    validate_state(&instance, &state)?;
    // STEP 3: Evaluate your State to create an OMMX Solution.
    // OMMX computes the objective and checks bounds/integrality and every constraint.
    let solution = instance.evaluate(&state, ATol::new(1e-6)?)?;

    // STEP 4: Save the Instance + evaluated Solution, and the State separately.
    let parent = args
        .output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(std::path::Path::new("."));
    fs::create_dir_all(parent)?;
    let temporary = tempfile::tempdir_in(parent)?;
    let temporary_artifact = temporary.path().join("result.ommx");
    let mut builder = Builder::new_archive_unnamed(temporary_artifact.clone())?;
    let instance_layer = builder.add_layer(
        media_types::v1_instance(),
        &instance_bytes,
        annotations.into_inner(),
    )?;
    let mut solution_annotations = SolutionAnnotations::default();
    solution_annotations.set_instance(instance_layer.digest().clone());
    solution_annotations.set_other(
        "org.ommx.v1.solution.solver".into(),
        "maintenance-template/rust".into(),
    );
    // In SDK 2.6.1, Builder::add_solution has a State-typed argument. Use the SDK's
    // general layer API with the actual Solution protobuf, never a mislabeled State.
    builder.add_layer(
        media_types::v1_solution(),
        &solution.to_bytes(),
        solution_annotations.into_inner(),
    )?;
    builder.build()?;
    fs::rename(&temporary_artifact, &args.output)?;
    fs::write(
        args.output.with_extension("state.pb"),
        state.encode_to_vec(),
    )?;

    let failed: Vec<_> = solution
        .evaluated_constraints()
        .values()
        .filter(|c| !*c.feasible())
        .collect();
    let examples: Vec<_> = failed.iter().take(5).map(|c| json!({
        "id": c.id().into_inner(), "name": c.metadata.name, "subscripts": c.metadata.subscripts,
        "value": c.evaluated_value(),
    })).collect();
    let summary = json!({
        "input_artifact": args.input.file_name().context("Missing filename")?.to_string_lossy(),
        "input_sha256": format!("{:x}", Sha256::digest(fs::read(&args.input)?)),
        "solver": "maintenance-template/rust", "ommx_sdk": "rust 2.6.1",
        "status": if solution.feasible() { "feasible" } else { "no_feasible_solution" },
        "feasible": solution.feasible(), "objective": solution.objective(),
        "violated_constraints": failed.len(), "violation_examples": examples,
        "seed": args.seed, "time_limit_seconds": args.seconds,
        "search_seconds": search_seconds, "end_to_end_seconds": start.elapsed().as_secs_f64(),
        "process_peak_rss_mib": peak_rss_mib(),
        "result_artifact": args.output.file_name().context("Missing output filename")?.to_string_lossy(),
        "state_file": args.output.with_extension("state.pb").file_name().context("Missing state filename")?.to_string_lossy(),
    });
    let text = serde_json::to_string_pretty(&summary)? + "\n";
    fs::write(args.output.with_extension("json"), &text)?;
    // STEP 5: Print the evaluated result; stdout also provides the machine-readable summary.
    print_result(&summary);
    print!("{text}");
    Ok(())
}
