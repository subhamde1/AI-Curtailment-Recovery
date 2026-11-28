# Recompute and validate Paper 3

## Runtime

Use Python 3.12 and install `requirements.txt`. The tested versions are Python
3.12.14, NumPy 2.3.5, SciPy 1.17.0 with HiGHS, pandas 2.2.3,
Matplotlib 3.10.8, Pillow 13.0.0, PyArrow 25.0.1, and PyMuPDF 1.26.6. The actual audit environment is recorded
in `../verification/current_release/runtime.json`. PyArrow is needed for
Parquet reconstruction, the extended holdout replay and optional retrieval.

## Offline verification

From this directory:

```bash
python3 run_replay.py
```

The default command runs the independent mathematics, channel and
decomposition audits; structural checks; hourly and inherited-debt policy
replays; multistage corridor, selected-subtree, reserve-endpoint, and saved-policy checks; the
connected 100-job exact rational certificate; 1,600 independent service-range
routing LPs; the depth-two witness check; the adaptive-certificate examples;
the publication-snapshot guard and the extended-release guard. The
publication-snapshot guard verifies the PNG containers, fully decodes all
31 print figures, matches them to the images embedded in the supplied PDF,
and checks dimensions and effective print resolution. The supplied files
are sufficient for the offline checks.

## Recompute the extended studies

```bash
python3 run_replay.py --extended-studies
```

This runs the independent exchangeable and weighted-corridor LP checks,
the arbitrary-depth reserve witness checks in Theorem 4A, the original-law
full-tree comparisons and rational certificates, and the complete
chronological holdout sweep and plot. The witness script assembles
cumulative-service LPs at depths one through five and checks every
critical-leaf deletion at those depths. See
[extended_studies/README.md](extended_studies/README.md) for the mapping
to manuscript results. Recompute in a copy to preserve the supplied
certificates, publication assets and package checksums.

Fresh LP solves can produce slightly different exact cost bounds. The
recomputation check requires each resulting window interval to lie within
its published interval. The default verification checks that the supplied
archived intervals match the manuscript exactly.

## Recompute the earlier experiments

```bash
python3 run_replay.py --new-studies --multistage-studies
```

This recomputes the hourly designs and plots, boundary-debt diagnostic,
two-class conflict benchmark, matched multistage designs, controls and connected
100-job study, then runs the independent checks. It writes mutable numerical
outputs and does not overwrite the frozen scaling publication record.

To reconstruct the panel independently from all distributed Parquet extracts:

```bash
python3 calibrate_hourly.py hourly_trace/source_partitions
```

The no-argument calibration reads the saved CSV. `retrieve_hourly.py download`
is an optional network retrieval from the official source; default replay
requires neither the full public archive nor a network connection.

From `structural_studies/`, recompute the dynamic, grouped and execution-template
studies with:

```bash
python3 studies.py
python3 group_study.py
python3 trace_study.py
python3 verify_new.py
python3 audit_mathematics.py
python3 write_results.py
```

## Recompute the studies in Sections 6–12

From `earlier_studies/`:

```bash
python3 run_all.py
```

This includes the 20/50/100-job catalogues, nine scaling catalogues and twelve
matched lookahead profiles. It can take substantially longer than default
validation. `python3 run_all.py --quick` is explicitly partial: it omits the
large-catalogue/scaling runs and matched lookahead profiling.

From the package root, run `latexmk -pdf Manuscript.tex` or use repeated
`pdflatex` passes on `Manuscript.tex`.
The embedded bibliography does not require a BibTeX run.

## Validate the publication snapshot

```bash
python3 verify_publication_snapshot.py
python3 render_publication_scaling.py --output /tmp/paper3_figure17.png
python3 verify_adaptive_certificate.py
```

The scaling table and printed Figure 17 use the same immutable
`publication_snapshot/scaling.json`. The manifest identifies the plot and
data hashes; environment metadata identify the recorded execution. Later
hardware-dependent timings can differ. The snapshot guard reports whether
the mutable scaling output still matches, but validates the printed master
against the frozen record independently of later timings.

Table 11 reports certificate widths from the archived
`earlier_studies/results.json` runs. Each width is the difference between
the feasible objective and the lower bound in equation (131). A fresh solver
run can give a different width at the same displayed objective. Verify the
reported values against the archived output and evaluate a fresh solve by
its feasible objective and its own lower bound.

The price argument in equation (132) is the observed binary grid state. The
common-tree experiment in Section 12.16 uses zero-based base-job deadlines
1 and 2, as recorded in `earlier_studies/final_data/joint_inputs.json`.
The small benchmark in Section 12.6 uses deadlines 1 and 3.

Table 15 reports the archived mean calendar LP times from the
`large` records in `earlier_studies/extension_results.json`. The
`mean_lp_ms` field is already in milliseconds. Table 18 reports the
archived MILP times from `earlier_studies/revision_data/accreditation.json`,
with `seconds` converted to milliseconds for the displayed horizon and
tolerance pairs. Both columns are rounded to two decimal places.

For Table 19, `earlier_studies/revision_data/frontier_surface.json` records
the nominal and guarded frontiers at the displayed protected rate. Its
`zero_atom` field records the ordinary-only blackout probability at
zero protected rate for each horizon, deadline, and initial state.

The adaptive test uses exact rational arithmetic on 128 finite causal trees
and 1,408 nodes, with zero and positive allowances. It also checks 24
combinations of terminal failure probability, failure fee, and current
processing charge. This includes Proposition 5's example of a fee revealed
after the final allocation. The manuscript gives the general proof.

## Regenerate the manuscript figures

From this directory, with the pinned Python dependencies installed:

```bash
python3 render_manuscript_figures.py --output-dir /tmp/paper3-print-figures
python3 render_figure_sources.py --output-dir /tmp/paper3-redrawn-vectors
```

The first command verifies the checksums of the 31 source drawings in
`figure_sources/` and produces the publication PNGs and their manifest in
a new or empty directory. The PNGs are at least 7680 × 4320 pixels with
nominal 1200 dpi metadata. The publication check also verifies at least
1200 dpi at the actual PDF placement size. The second command redraws the
plots from the study programs and saved numerical inputs. Figure 17 uses the
frozen timing snapshot for both workflows. Run the second command in a copy,
because some study programs also write intermediate files.

## Audit evidence

The current release's compilation, figure, and replay checks are recorded in
`../verification/current_release/` and `../VERIFICATION_REPORT.md`.
The study directories contain the full-precision inputs and outputs.

Reported costs, reserves and feasibility findings reproduced. Alternative
optimal allocations can differ under degeneracy; objective values and physical
constraints are checked separately. Floating-point comparisons use their
stated tolerances; the connected 100-job arithmetic certificate and explicit
witness policies are also checked with exact rational arithmetic.

The four-leaf certificate concerns the two-observation model. The separate
original-law certificate encloses the 100-base-job Markov optimum in
[18.77934618, 18.81152705]. The trace-informed results describe model outcomes
conditional on the supplied workload panel and the declared operating
assumptions. The proofs establish the general mathematical results.
