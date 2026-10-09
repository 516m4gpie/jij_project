# Maintenance Scheduling Solver (JIJ Technical Assignment)

A Rust solver for the supplied maintenance-scheduling OMMX instances. It combines structure-aware job-choice construction and feasibility repair (including ejection chains), feasible local search and destroy-and-repair, and a LP-based branch-and-bound search. The original OMMX model is used to validate feasibility and objective values. HiGHS solves LP relaxations; its built-in MIP solver is not used.

## Requirements

- Linux or WSL2 (benchmarked on Ubuntu 26.04.1 LTS under WSL2).
- Rust and Cargo supporting edition 2024 (benchmarked with Rust 1.99.0).
- CMake 3.24+, a C++20-capable compiler, and libclang for the Rust/HiGHS build.
- For regenerating the supplied OMMX instances: `uv`, Python 3.14, and the Python dependencies from the supplied `uv.lock`.

Commands below are run **from the repository root** (`maintenance_candidate/`). Use the supplied lockfiles.

## Build the solver

```bash
cargo build --locked --release \
  --manifest-path solvers/rust/Cargo.toml --jobs 4
```

The executable is `solvers/rust/target/release/maintenance-starter`. Cargo's `--jobs 4` permits parallel **compilation**, not parallel solver execution. The solver's search stages run sequentially, and HiGHS is configured for one computational thread with the simplex LP algorithm.

## Input instances

The solver reads an OMMX artifact (`.ommx`). If the provided artifacts are already present under `artifacts/`, skip regeneration. Otherwise, with the supplied notebook and Python lockfile:

```bash
uv python install 3.14
uv sync --locked --python 3.14
uv run --locked python -m ipykernel install --sys-prefix \
  --name maintenance-test --display-name "Python (maintenance test)"
uv run --locked jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.kernel_name=maintenance-test \
  --ExecutePreprocessor.timeout=900 notebooks/maintenance_model.ipynb
```

The notebook produces the benchmark artifacts (`artifacts/*.ommx`) and `dataset_manifest.json`. Inputs with identical names are not necessarily identical if regenerated with different model-generation settings; consult the benchmark input hashes when reproducing reported results.

## Run

```bash
mkdir -p runs
solvers/rust/target/release/maintenance-starter \
  artifacts/small_01.ommx \
  --time-limit 60 \
  --seed 23 \
  --output runs/example.ommx
```

`--time-limit` specifies the solver's cooperative wall-clock search budget in seconds. It is **not** a hard limit on total process duration including input/output. `--seed` controls seeded decisions in ejection-chain repair and destroy-and-repair; the same seed does not guarantee identical output when wall-clock cutoffs change the amount of work completed. The run writes a result OMMX artifact, an associated State file, and a JSON summary; it also emits diagnostics to standard error. A solver error may prevent final solution files from being written.

The returned solution is evaluated against the **original** OMMX instance. Compare objective values only after checking the reported feasibility status and constraint violations. An incumbent may be feasible without being certified optimal.

You can also use benchmark_seed23.txt to run a set of benchmark instances with seed 23 (replace all instances of "23" to use a different seed). 

## Tests

```bash
cargo test --locked --release \
  --manifest-path solvers/rust/Cargo.toml --jobs 4
uv run --locked pytest tests
```

## Reproduce benchmarks

The `benchmark_seed23.txt` shell/Python block builds the release binary once and then runs the six supplied instances sequentially at solver limits of **60, 180, and 600 seconds** with seed **23**. It records run summaries, phase diagnostics, resource usage (when GNU `time` is available), Git/build provenance, and input/executable hashes under a timestamped `runs/benchmark_seed23_*` directory. Run it from the repository root after generating the input artifacts.

The experimental report documents the tested platform, timing boundaries, objective values, bounds, feasibility, and observed limitations. To independently validate a saved output, reload its State and OMMX result, re-evaluate the original input model, and compare feasibility and objective to the recorded summary.

## Limitations

The implementation targets binary linear models, with maintenance-specific heuristics activated when supported structure is recognized. Larger cases can reach feasible solutions without an optimality certificate: a time-limited root LP may remain unresolved. See the technical report for algorithms, experimental results, and planned improvements.
