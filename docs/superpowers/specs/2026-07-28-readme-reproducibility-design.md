# README Reproducibility Design

## Objective

Revise the repository landing page so that it accurately describes the code
used for the publication without presenting the repository as a turnkey,
platform-independent software package.

The README will help a reader answer four questions:

1. Which publication does this repository support?
2. Which stages of the analysis are represented?
3. What inputs, computing environments, and external tools are required?
4. What must a user change before adapting the scripts?

## Positioning

The repository will be described as an archival release of the research
scripts used for the study. It is provided for methodological transparency and
adaptation.

The README will explicitly state that:

- most computational analyses were performed on a Linux-based institutional
  cluster;
- portions of the segmentation workflow were performed on a Windows
  workstation in the laboratory;
- scripts retain hardcoded paths and directory assumptions from those
  environments;
- users must update paths and provide appropriately structured inputs;
- some scripts begin with precomputed two-dimensional or three-dimensional
  segmentations; and
- the repository has not been validated as a single end-to-end workflow on an
  independent system.

The README will not claim that every analysis can be reproduced directly from
raw microscopy data using this repository alone.

## Publication Reference

The README will link to the version 1 bioRxiv preprint:

Qionghua Shen et al. "Deciphering the Multiscale Morphology of Somatic
Oncogenic Alterations in Hepatocellular Carcinoma." bioRxiv (2026).
<https://doi.org/10.64898/2026.07.15.738764>

The citation will use the DOI as the stable target and may additionally link
to the bioRxiv landing page.

## README Structure

The revised README will use this order:

1. Project title and concise scientific purpose
2. Publication and citation
3. Repository status and reproducibility boundary
4. Workflow overview
5. Repository directory map
6. Computing environments
7. External dependencies
8. Input data and precomputed-segmentation requirements
9. Path and parameter configuration
10. Installation guidance
11. Data availability
12. License
13. Contact or issue reporting

## Workflow and Directory Map

The README will map each directory to its role, expected starting input, and
principal manuscript outputs. At minimum, the map will cover:

- `Cell_Segmentation`
- `Global_Cell_Morphology`
- `Curvature_Analysis`
- `Mitochondria_Segmentation`
- `Mitochondria_Analysis`
- `Visualization`
- `Classification`

The existing misspelled directory `Mitochondira_Analysis` will be intentionally
renamed to `Mitochondria_Analysis`. Any tracked references to the old spelling
will be updated in the same change.

## Segmentation Boundary

The README will distinguish among:

- raw microscopy volumes;
- externally or interactively generated two-dimensional masks;
- orthogonal-view masks used for u-Segment3D fusion;
- completed three-dimensional label images; and
- tabular features derived from completed segmentations.

It will state that the repository includes selected preprocessing,
segmentation-fusion, postprocessing, quality-control, feature-extraction, and
visualization scripts, but does not reproduce every interactive or
model-inference step. Each directory description will identify whether its
scripts require precomputed masks or label volumes.

## Computing Environments and Dependencies

The README will describe the mixed Linux and Windows execution history without
claiming that every script was tested on both platforms.

The dependency section will distinguish:

- Python 3.10 and the packages in `requirements.txt` or `environment.yml`;
- MATLAB R2023b for the relevant global morphology analysis;
- micro-SAM for model-assisted or interactive two-dimensional segmentation;
- u-Segment3D for multiview fusion, refinement, and guided filtering; and
- u-Unwrap3D for surface-mesh and membrane-curvature analysis.

The README will link external projects to their authoritative repositories.
GPU acceleration will be described as recommended for model-assisted
segmentation of large volumes, but not generally required for downstream
feature extraction, statistics, or plotting.

## User Configuration

The README will instruct users to inspect each script's configuration section
and replace or verify:

- absolute Linux and Windows paths;
- input and output directories;
- spreadsheet filenames and worksheet names;
- voxel dimensions and expansion factors;
- channel assignments;
- sample identifiers; and
- segmentation, filtering, and statistical parameters.

It will warn that acquisition- and sampling-dependent parameters should not be
transferred unchanged to unrelated datasets.

## Data Availability

The README will state that the full volumetric source datasets are not stored
in the Git repository because of their size. It will align with the
manuscript's data-availability statement and avoid promising an example
dataset or external archive until a stable public link exists.

## License

The repository will add `LICENSE.md` using the same academic-research-use terms
as TheDeanLab/navigate. The copyright line will be:

> Copyright (c) 2026 The University of Texas Southwestern Medical Center.

The remainder of the Navigate license text will be copied without
modification. The README will characterize it as an academic-research-use
license, state that commercial use is prohibited, and link to `LICENSE.md`. It
will not label the license as MIT, BSD, or another standard open-source
license.

## Validation

Before proposing the repository changes for publication:

- confirm every README path and relative link resolves;
- confirm the preprint DOI and bioRxiv link are correct;
- confirm every directory listed in the workflow map exists after the rename;
- search the repository for the old `Mitochondira` spelling;
- confirm `LICENSE.md` matches Navigate's license except for the approved
  copyright year;
- confirm the README does not promise unavailable documentation or example
  data; and
- inspect the rendered README on GitHub or an equivalent Markdown renderer.

## Out of Scope

This README update will not:

- refactor scripts into a portable package;
- remove all hardcoded paths;
- recreate missing model-inference steps;
- add or publish microscopy datasets;
- claim independent end-to-end reproduction; or
- alter scientific parameters without a separate manuscript-to-code audit.
