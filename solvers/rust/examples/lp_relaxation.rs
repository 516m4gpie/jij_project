//! Load an Artifact and solve its root LP only; no branch-and-bound is implemented.
use anyhow::{Context, Result, ensure};
use maintenance::lp::{Bounds, LpRelaxation, LpStatus};
use ommx::{
    Instance,
    artifact::{Artifact, media_types},
};

fn main() -> Result<()> {
    let input = std::env::args()
        .nth(1)
        .context("Usage: lp_relaxation INPUT.ommx")?;
    // Load the original OMMX Instance. The helper relaxes only integrality.
    let mut artifact = Artifact::from_oci_archive(std::path::Path::new(&input))?;
    let layers = artifact.get_layer_descriptors(&media_types::v1_instance())?;
    ensure!(layers.len() == 1, "Expected one Instance layer");
    let (raw, _) = artifact.get_instance(layers[0].digest())?;
    let instance: Instance = raw.try_into()?;
    let result = LpRelaxation::new(&instance)?.solve(&Bounds::new(), 5.0)?;
    println!(
        "LP status: {:?}; objective: {:?}",
        result.status, result.objective
    );
    if result.status == LpStatus::Optimal {
        println!(
            "Fractional variables: {}",
            result
                .values
                .values()
                .filter(|v| (**v - v.round()).abs() > 1e-6)
                .count()
        );
    }
    println!("This is an LP result, not a MIP-optimality or integer-feasibility claim.");
    Ok(())
}
