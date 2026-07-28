# README Reproducibility Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Publish an accurate repository landing page, correct the mitochondria-analysis directory spelling, and add the same academic-research-use license terms used by TheDeanLab/navigate.

**Architecture:** Keep the analysis scripts unchanged. Make one tracked directory rename, add one license file, and replace the README with an archival-research-code description that maps workflows to required inputs and manuscript outputs. Validate names, links, license text, and rendered Markdown without claiming that the data-dependent workflows execute end to end.

**Tech Stack:** Git, GitHub-flavored Markdown, GitHub CLI, shell validation, existing Python 3.10/MATLAB R2023b analysis environment.

## Global Constraints

- Treat `TheDeanLab/Multiscale_Morphology_Analysis` as the authoritative repository.
- Describe the repository as an archival release for methodological transparency and adaptation, not as a turnkey software package.
- State that most computational analyses ran on a Linux institutional cluster and portions of segmentation ran on a Windows laboratory workstation.
- Disclose that scripts contain hardcoded Linux and Windows paths that users must replace.
- State that some workflows consume precomputed two-dimensional masks, three-dimensional label volumes, or tabular features.
- Do not claim that every interactive or model-inference step is reproduced from raw microscopy data.
- Use `Mitochondria_Analysis` as the corrected directory name everywhere except historical design and plan text explaining the rename.
- Link the version 1 preprint through DOI `10.64898/2026.07.15.738764`.
- Link micro-SAM, u-Segment3D, and u-Unwrap3D to their authoritative GitHub repositories.
- Use Navigate's academic-research-use license text with the approved 2026 copyright line.
- Do not change scientific parameters, script behavior, dependency versions, or analysis results.
- Do not promise example data, detailed documentation, or an archive link that does not yet exist.

---

### Task 1: Correct the Mitochondria Analysis Directory Name

**Files:**
- Rename: `Mitochondira_Analysis/` to `Mitochondria_Analysis/`
- Verify unchanged contents:
  - `Mitochondria_Analysis/Mito_feature_correlation.py`
  - `Mitochondria_Analysis/mito_median_plot_percell.py`
  - `Mitochondria_Analysis/mito_median_plot_total.py`
  - `Mitochondria_Analysis/mito_quantification.py`
  - `Mitochondria_Analysis/mito_skeleton.py`
  - `Mitochondria_Analysis/mito_skeleton_voluem_his_total.py`
  - `Mitochondria_Analysis/quantify the slice to slice accuracy.py`

**Interfaces:**
- Consumes: The seven tracked files currently under `Mitochondira_Analysis/`.
- Produces: The same seven files, byte-for-byte unchanged, under `Mitochondria_Analysis/`.

- [ ] **Step 1: Record the source-directory file hashes**

Run:

```bash
find Mitochondira_Analysis -type f -print0 |
  sort -z |
  xargs -0 shasum -a 256 > /tmp/mitochondria-before.sha256
```

Expected: `/tmp/mitochondria-before.sha256` contains seven entries.

- [ ] **Step 2: Rename the directory with Git**

Run:

```bash
git mv Mitochondira_Analysis Mitochondria_Analysis
```

Expected: `git status --short` reports seven renames and no content modifications.

- [ ] **Step 3: Verify the renamed files are byte-for-byte unchanged**

Run:

```bash
sed 's#Mitochondira_Analysis/#Mitochondria_Analysis/#' \
  /tmp/mitochondria-before.sha256 > /tmp/mitochondria-expected.sha256
shasum -a 256 -c /tmp/mitochondria-expected.sha256
```

Expected: all seven files report `OK`.

- [ ] **Step 4: Verify no tracked operational file uses the old spelling**

Run:

```bash
git grep -n 'Mitochondira' -- \
  ':!docs/superpowers/specs/**' \
  ':!docs/superpowers/plans/**'
```

Expected: exit status 1 and no matches.

- [ ] **Step 5: Commit the directory correction**

Run:

```bash
git add Mitochondria_Analysis
git commit -m "refactor: correct mitochondria analysis directory name"
```

Expected: one commit containing only path renames.

---

### Task 2: Add the Academic Research License

**Files:**
- Create: `LICENSE.md`

**Interfaces:**
- Consumes: `TheDeanLab/navigate` `develop` branch `LICENSE.md`.
- Produces: A repository-root `LICENSE.md` with the approved 2026 copyright line and otherwise identical terms.

- [ ] **Step 1: Add the exact approved license**

Create `LICENSE.md` with:

```text
Copyright (c) 2026 The University of Texas Southwestern Medical Center.

All rights reserved.

Redistribution and use in source and binary forms, with or without modification, are
permitted for academic research use only (subject to the limitations in the
disclaimer below) provided that the following conditions are met:

    * Redistributions of source code must retain the above copyright notice, this
    list of conditions and the following disclaimer.

    * Redistributions in binary form must reproduce the above copyright notice, this
    list of conditions and the following disclaimer in the documentation and/or other
    materials provided with the distribution.

    * Neither the name of the copyright holders nor the names of its contributors may
    be used to endorse or promote products derived from this software without
    specific prior written permission.

ANY USE OR REDISTRIBUTION OF THIS SOFTWARE FOR COMMERCIAL PURPOSES, WHETHER IN SOURCE
OR BINARY FORM, WITH OR WITHOUT MODIFICATION, IS EXPRESSLY PROHIBITED; ANY USE OR
REDISTRIBUTION BY A FOR-PROFIT ENTITY SHALL COMPRISE USE OR REDISTRIBUTION FOR
COMMERCIAL PURPOSES.

NO EXPRESS OR IMPLIED LICENSES TO ANY PARTY'S PATENT RIGHTS ARE GRANTED BY THIS
LICENSE. THIS SOFTWARE, AND ANY ACCOMPANYING DOCUMENTATION, IS PROVIDED BY THE
COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES,
INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR
CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS
OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED
AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE OR ANY OF ITS ACCOMPANYING DOCUMENTATION, EVEN IF ADVISED OF THE POSSIBILITY
OF SUCH DAMAGE.
```

- [ ] **Step 2: Retrieve Navigate's authoritative license for comparison**

Run:

```bash
gh api 'repos/TheDeanLab/navigate/contents/LICENSE.md?ref=develop' \
  --jq '.content' |
  base64 --decode > /tmp/navigate-license.md
```

Expected: `/tmp/navigate-license.md` begins with Navigate's copyright line and contains the academic-use terms.

- [ ] **Step 3: Verify that only the copyright line differs**

Run:

```bash
test "$(head -n 1 LICENSE.md)" = \
  "Copyright (c) 2026 The University of Texas Southwestern Medical Center."
diff -u <(tail -n +2 /tmp/navigate-license.md) <(tail -n +2 LICENSE.md)
```

Expected: `test` and `diff` both exit 0 with no diff output.

- [ ] **Step 4: Check formatting**

Run:

```bash
git diff --check -- LICENSE.md
```

Expected: exit 0 with no output.

- [ ] **Step 5: Commit the license**

Run:

```bash
git add LICENSE.md
git commit -m "docs: add academic research license"
```

Expected: one commit adding only `LICENSE.md`.

---

### Task 3: Replace the README with Publication-Facing Reproducibility Documentation

**Files:**
- Modify: `README.md`

**Interfaces:**
- Consumes:
  - Preprint DOI `https://doi.org/10.64898/2026.07.15.738764`
  - `requirements.txt`
  - `environment.yml`
  - The seven analysis directories after Task 1
  - `LICENSE.md` from Task 2
- Produces: A self-contained repository landing page with publication, status, workflow, environment, dependency, input, data, license, and contact sections.

- [ ] **Step 1: Replace the README content**

Replace `README.md` with the following Markdown:

````markdown
# Multiscale Morphology Analysis of Oncogenic Alterations

This repository contains research scripts used for quantitative multiscale
structural phenotyping of hepatocytes in three-dimensional expansion microscopy
datasets. The analyses include cell and mitochondrial segmentation, global cell
morphology, membrane curvature, mitochondrial morphology and skeleton analysis,
dimensionality reduction, and multiscale classification of oncogenic phenotypes.

## Associated publication

Qionghua Shen et al. **Deciphering the Multiscale Morphology of Somatic
Oncogenic Alterations in Hepatocellular Carcinoma.** bioRxiv (2026).
[https://doi.org/10.64898/2026.07.15.738764](https://doi.org/10.64898/2026.07.15.738764)
([bioRxiv version 1](https://www.biorxiv.org/content/10.64898/2026.07.15.738764v1))

Please cite the preprint when using or adapting these scripts.

## Repository status

This repository is an archival release of the research scripts used to perform
the quantitative analyses described in the preprint. It is provided primarily
for methodological transparency and to facilitate adaptation of the analysis
workflows.

The analyses were performed in a mixed computing environment. Most
computational analyses were run on a Linux-based institutional cluster, while
portions of the image-segmentation workflow were performed on a Windows
workstation in the laboratory. Consequently, some scripts retain hardcoded
input and output paths and directory conventions from the original computing
environments. Users must update these paths and provide appropriately
structured input data before running the scripts.

This repository is not currently distributed or validated as a turnkey,
platform-independent, end-to-end software package.

## Analysis workflow

The repository contains selected scripts for:

1. preprocessing volumetric fluorescence images;
2. refining cell segmentations;
3. fusing precomputed orthogonal-view mitochondrial masks into 3D labels;
4. extracting global cell morphology and membrane-curvature features;
5. quantifying mitochondrial morphology and skeleton organization;
6. assessing segmentation quality;
7. visualizing mitochondrial feature relationships; and
8. integrating multiscale features for oncogenic-state classification.

Some workflows begin with precomputed two-dimensional segmentation masks,
completed three-dimensional label volumes, or previously extracted feature
tables. The repository does not reproduce every interactive segmentation or
model-inference step from raw microscopy data.

## Repository organization

| Directory | Purpose | Typical starting input | Principal manuscript outputs |
| --- | --- | --- | --- |
| [`Cell_Segmentation`](Cell_Segmentation) | Rescale and refine cell labels with raw-image-guided filtering | Precomputed 3D cell labels and corresponding raw volumes | Figure 2 and Figure S2 workflows |
| [`Global_Cell_Morphology`](Global_Cell_Morphology) | Extract global geometric features and perform PCA, correlation, and permutation analyses | 3D cell masks or extracted feature tables | Figure 2E-G and Figure S3 |
| [`Curvature_Analysis`](Curvature_Analysis) | Generate surface meshes and quantify membrane-curvature distributions | 3D cell masks | Figure 2H-K and Figure S4 |
| [`Mitochondria_Segmentation`](Mitochondria_Segmentation) | Preprocess mitochondrial images and fuse orthogonal 2D masks into 3D labels | Raw volumes and precomputed XY, XZ, and YZ masks | Figure 3 and Figure S5 workflows |
| [`Mitochondria_Analysis`](Mitochondria_Analysis) | Quantify mitochondrial size, shape, skeletons, and segmentation quality | 3D mitochondrial label volumes | Figure 3D-K and Figure S5-S6 |
| [`Visualization`](Visualization) | Generate UMAP embeddings and group-distance summaries | Extracted mitochondrial feature tables | Figure 3L-M |
| [`Classification`](Classification) | Construct pseudo-bulk samples and evaluate multiscale classifiers | Cell, curvature, and mitochondrial feature tables with sample identifiers | Figure 4B-E |

## Computing environments

The scripts reflect the environments in which the study was analyzed:

- Linux-based institutional compute cluster for most computational analyses;
- Windows laboratory workstation for portions of the segmentation workflow;
- Python 3.10 for Python-based processing, analysis, and visualization; and
- MATLAB R2023b for the included global cell morphology workflow.

Not every script has been independently tested on both Linux and Windows.
Absolute paths use syntax from the environment in which an individual script
was run.

## Dependencies

Python package requirements are listed in
[`requirements.txt`](requirements.txt) and [`environment.yml`](environment.yml).
The Conda environment can be created with:

```bash
conda env create -f environment.yml
conda activate multiscale-morphology
```

Several workflows also depend on external research software:

- [micro-SAM](https://github.com/computational-cell-analytics/micro-sam) for
  model-assisted or interactive 2D segmentation;
- [u-Segment3D](https://github.com/DanuserLab/u-segment3D) for multiview
  segmentation fusion, refinement, and guided filtering; and
- [u-Unwrap3D](https://github.com/DanuserLab/u-unwrap3D) for cell-surface mesh
  generation and membrane-curvature analysis.

Install these packages according to their authoritative project
documentation. GPU acceleration is recommended for model-assisted segmentation
of large image volumes, but is not generally required for downstream feature
extraction, statistics, or plotting.

## Required inputs and precomputed segmentations

Input requirements differ across directories. Depending on the analysis stage,
a script may require:

- a raw 3D fluorescence image;
- precomputed XY, XZ, and YZ 2D segmentation masks;
- a fused or postprocessed 3D label volume;
- an Excel workbook containing image or sample paths;
- a table of per-cell or per-mitochondrion features; or
- biological sample identifiers used to define grouped cross-validation.

Review the configuration section near the beginning of each script before
running it. In particular, replace or verify:

- absolute Linux or Windows paths;
- input and output directories;
- spreadsheet filenames, worksheet names, and column names;
- voxel dimensions and expansion factors;
- fluorescence-channel assignments;
- sample identifiers; and
- segmentation, filtering, and statistical parameters.

Parameters that depend on image sampling, expansion, labeling, or
signal-to-noise ratio should not be transferred unchanged to unrelated
datasets.

## Data availability

The full volumetric microscopy datasets are not stored in this Git repository
because of their size. As described in the preprint, a representative subset
of the data will be archived upon publication; remaining imaging data are
available from the corresponding author upon reasonable request.

## Reproducibility boundary

These scripts document the analyses performed for the study, but the repository
has not yet been validated as a single end-to-end workflow on an independent
computing system. Exact reproduction additionally requires the source images,
intermediate segmentations, sample metadata, and software versions used in the
study.

## License

This software is available for academic research use under the terms described
in [`LICENSE.md`](LICENSE.md). Commercial use and redistribution for commercial
purposes are prohibited.

## Questions

Questions about the scripts or requests for clarification can be submitted
through the repository's
[GitHub Issues](https://github.com/TheDeanLab/Multiscale_Morphology_Analysis/issues).
````

- [ ] **Step 2: Confirm that the README no longer makes unsupported promises**

Run:

```bash
rg -n -i \
  'detailed documentation|example datasets are available|tested on Linux and Windows|turnkey software package' \
  README.md
```

Expected: exit status 1 and no matches. The qualified phrase
`not currently distributed or validated as a turnkey` is intentionally
different from the prohibited affirmative claim.

- [ ] **Step 3: Confirm required disclosure language is present**

Run:

```bash
rg -n \
  'archival release|Linux-based institutional cluster|Windows workstation|hardcoded|precomputed|not currently distributed or validated|academic research use|commercial' \
  README.md
```

Expected: matches for all eight concepts.

- [ ] **Step 4: Confirm the repository map resolves locally**

Run:

```bash
for path in \
  Cell_Segmentation \
  Global_Cell_Morphology \
  Curvature_Analysis \
  Mitochondria_Segmentation \
  Mitochondria_Analysis \
  Visualization \
  Classification \
  requirements.txt \
  environment.yml \
  LICENSE.md
do
  test -e "$path" || {
    echo "Missing README target: $path" >&2
    exit 1
  }
done
```

Expected: exit 0 with no output.

- [ ] **Step 5: Validate external targets**

Run:

```bash
for url in \
  'https://doi.org/10.64898/2026.07.15.738764' \
  'https://github.com/computational-cell-analytics/micro-sam' \
  'https://github.com/DanuserLab/u-segment3D' \
  'https://github.com/DanuserLab/u-unwrap3D' \
  'https://github.com/TheDeanLab/Multiscale_Morphology_Analysis/issues'
do
  curl --fail --silent --show-error --location \
    --output /dev/null "$url" ||
    {
      echo "Unreachable URL: $url" >&2
      exit 1
    }
done
```

Expected: exit 0. The bioRxiv landing page may reject automated requests, so
the DOI is the required machine-validated publication link.

- [ ] **Step 6: Render the README through GitHub's Markdown API**

Run:

```bash
jq -Rs \
  '{text: ., mode: "gfm", context: "TheDeanLab/Multiscale_Morphology_Analysis"}' \
  README.md |
  gh api --method POST markdown --input - > /tmp/readme-rendered.html
test -s /tmp/readme-rendered.html
rg -n \
  'Associated publication|Repository organization|Mitochondria_Analysis|LICENSE.md' \
  /tmp/readme-rendered.html
```

Expected: the rendered HTML is nonempty and contains all four expected labels.
Open `/tmp/readme-rendered.html` in a browser for a final visual check of
headings, the workflow table, code blocks, and links.

- [ ] **Step 7: Check formatting and commit**

Run:

```bash
git diff --check -- README.md
git add README.md
git commit -m "docs: document analysis reproducibility requirements"
```

Expected: formatting passes and one commit modifies only `README.md`.

---

### Task 4: Run Final Repository Validation

**Files:**
- Verify: `README.md`
- Verify: `LICENSE.md`
- Verify: `Mitochondria_Analysis/`

**Interfaces:**
- Consumes: The completed changes from Tasks 1-3.
- Produces: Evidence that naming, documentation, license, and repository state satisfy the approved design.

- [ ] **Step 1: Verify branch scope**

Run:

```bash
git status --short
git diff --stat main...HEAD
git diff --name-status main...HEAD
```

Expected: a clean working tree. The branch contains:

- seven `R100` renames from `Mitochondira_Analysis/` to
  `Mitochondria_Analysis/`;
- one added `LICENSE.md`;
- one modified `README.md`; and
- the approved specification and implementation-plan documents.

- [ ] **Step 2: Verify the old spelling is absent from operational repository content**

Run:

```bash
git grep -n 'Mitochondira' -- \
  ':!docs/superpowers/specs/**' \
  ':!docs/superpowers/plans/**'
```

Expected: exit status 1 and no matches.

- [ ] **Step 3: Reverify the license against Navigate**

Run:

```bash
gh api 'repos/TheDeanLab/navigate/contents/LICENSE.md?ref=develop' \
  --jq '.content' |
  base64 --decode > /tmp/navigate-license.md
test "$(head -n 1 LICENSE.md)" = \
  "Copyright (c) 2026 The University of Texas Southwestern Medical Center."
diff -u <(tail -n +2 /tmp/navigate-license.md) <(tail -n +2 LICENSE.md)
```

Expected: all commands exit 0 and `diff` has no output.

- [ ] **Step 4: Run final text and whitespace checks**

Run:

```bash
git diff --check main...HEAD
rg -n \
  '10\\.64898/2026\\.07\\.15\\.738764|Mitochondria_Analysis|micro-SAM|u-Segment3D|u-Unwrap3D|LICENSE\\.md' \
  README.md
```

Expected: no whitespace errors; matches confirm the publication, corrected
directory, external dependencies, and license are documented.

- [ ] **Step 5: Review commits**

Run:

```bash
git log --oneline --decorate main..HEAD
```

Expected: focused commits for the design, plan, directory rename, license, and
README documentation. Do not push or open a pull request unless the user
explicitly authorizes publication.
