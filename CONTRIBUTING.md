# Contributing to GraspPanda

Contributions are made through GitHub pull requests against the `main` branch. Bug reports,
feature requests and reproduction results are filed with the
[issue forms](https://github.com/Daeda1used/GraspPanda/issues/new/choose). Contributions are
licensed under the Apache License, Version 2.0, as stated in Section 5 of the
[license](LICENSE).

## Setup

GraspPanda requires Linux, Python 3.10 or later and PyTorch 2.1 or later.

```bash
git clone https://github.com/Daeda1used/GraspPanda.git
cd GraspPanda
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,spconv-cpu]"
pre-commit install
```

These commands install a CPU build, which runs the unit tests. On a machine with a GPU, install
a CUDA build of PyTorch and the matching `spconv-cu*` extra as described in
[Installation](docs/get_started/installation.md). Building the documentation requires
`pip install -e ".[docs]"`.

## Checks

Run the checks from the repository root before opening a pull request. Continuous integration
runs them on every pull request.

| Check | Command | Required for |
|---|---|---|
| Lint, format, spelling | `pre-commit run --all-files` | every change |
| Unit tests on CPU | `pytest tests/unit` | every change |
| Documentation build | `mkdocs build --strict` | changes under `docs/` or to `mkdocs.yml` |

- Tests in `tests/integration/` need a dataset, a GPU or recorded reference values. They are
  skipped when the resource is absent.
- New code has a unit test. A bug fix has a test that fails without the fix.
- An operator is tested against a brute-force implementation written in the test.
- Generated files and generated blocks are never edited by hand. Each carries a comment that
  names its tool, for example `tools/make_method_pages.py`, which runs as
  `python -m tools.make_method_pages`. The unit tests fail when generated content is stale.
- A command that a user of the wheel runs is added to the `package` job of
  `.github/workflows/test.yml`.

## Adding a component

A component is an encoder, a detector stage, a head, a loss, a post-processor, a transform, a
hook or an evaluator. [Custom components](docs/advanced_guides/add_component.md) describes the
steps. The rules for a component of the `grasppanda` package:

1. Subclass the base class of the slot and register the class.
2. Annotate every constructor parameter. Do not accept `**kwargs`.
3. Set `source`, `status` and `extras` on the class.
4. Import an optional dependency inside the component that needs it, and declare it as an
   extra in `pyproject.toml`.
5. Raise an error on a mismatch between components. Do not interpolate, project or reshape
   silently.
6. Declare a refusal rule with `@rule(kind=...)` and one of the kinds in
   `grasppanda.config.errors.REFUSAL_KINDS`.
7. Add a unit test, including a test for a configuration that the component rejects.
8. Add one configuration to `tests/unit/test_swap_matrix.py` for a stage of the seed-based
   detector.
9. Run `python -m tools.make_component_docs`.

## Adding a method to the library

A method of the library is a detector with configs under `configs/<method>/` and an entry in
the model zoo.

1. Implement the stages of the method as registered components under `grasppanda/models/`,
   following the rules for components.
2. Create `configs/<method>/` with the files below. [configs/README.md](configs/README.md)
   gives the naming scheme.

   | File | Content |
   |---|---|
   | `<method>_<backbone>_<dataset>-<camera>_<schedule>.yaml` | Runnable configs |
   | `metafile.yaml` | Paper, official implementation with commit and license, weights with SHA-256, reported and measured numbers |
   | `README.md` | Description, results, commands, citation |
   | `records/` | Result records of the measured numbers |

3. Add a source format to `tools/convert_checkpoint.py` so that the released weights of the
   method load.
4. Add `tests/integration/test_<method>_parity.py`. The test compares each stage with
   reference values recorded from the official implementation, using the released weights.
5. Evaluate on the whole test split and record the result:

   ```bash
   grasppanda test <config> --weights <checkpoint> --opts runtime.work_dir=<work directory>
   python -m tools.record_result <work directory> --method <method>
   ```

6. State for every number in `metafile.yaml` its provenance and whether the collision filter
   was applied.
7. Run `python -m tools.make_method_pages`, `python -m tools.make_benchmark_pages` and
   `python -m tools.make_readme`, and add the method page to the navigation in `mkdocs.yml`.

Work that does not meet these requirements belongs in `projects/` with a support level stated
in its README ([projects/README.md](projects/README.md)).

## Adding a reproduction

A reproduction runs the official implementation of a published method at a pinned commit.
[reproductions/README.md](reproductions/README.md) describes the layout, the stages and the
environment variables.

1. Create `reproductions/<family>/<method>/` with the files below.

   | File | Content |
   |---|---|
   | `run.sh` | Sources `../../common.sh`. The header comment is the text of `bash run.sh help`. |
   | `results.json` | Paper, code repository with commit and license, entries with reported and measured values, differences from the paper |
   | `README.md` | Sections Results, Usage, Differences from the paper, Notes and Citation. The results table is generated between `<!-- results:start -->` and `<!-- results:end -->`. |
   | `code.patch` | Changes to the official implementation, when it needs any |

2. Pin the commit of every cloned repository and the SHA-256 of every downloaded file.
3. Read and write only below `$DATA_ROOT` and `$WORK`, which `repro_init` derives from
   `GRASPPANDA_DATA` and `GRASPPANDA_REPRO`. Name conda environments with `repro_env`.
   `bash run.sh check` writes nothing.
4. Set `status` to `measured`, `pending` or `unavailable` and `weights` to `released`,
   `retrained` or `none` in each entry of `results.json`.
5. List each setting that differs from the paper under `deviations`, one line per setting.
6. Add the cloned repository with its commit and license to
   [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
7. Validate the folder, regenerate the tables and the figure, and run the tests:

   ```bash
   python -m tools.make_reproduction_pages --validate reproductions/<family>/<method>
   python -m tools.make_reproduction_pages
   python -m tools.make_benchmark_pages
   python -m tools.make_readme
   python -m tools.render_reproduction_figure
   pytest tests/unit/test_reproductions.py tests/unit/test_benchmark_pages.py
   ```

## Third-party code

| Origin of the code | Rule |
|---|---|
| Written from a paper and the observed behavior of an implementation | No upstream source text is copied. The `source` attribute names the paper. |
| Bridge to a library installed as an optional extra | The component contains no code of the library. Its `status` is `bridge`. |
| Adapted from a repository under the MIT, BSD or Apache-2.0 license | The file keeps the upstream copyright notice and names the repository, the commit and the license. `THIRD_PARTY_NOTICES.md` lists it. |

- Do not copy code from a repository that has no license file or that allows non-commercial
  or research use only.
- A file that follows the module structure and parameter names of an upstream project, so
  that its weights load, keeps the upstream copyright line and states this at its top.
- Do not commit weights or datasets. State the license of released weights where the weights
  are documented.
- An e-mail address appears only inside an upstream copyright line that a license requires to
  be kept.

## Commit messages

- One logical change per commit.
- Subject line of at most 72 characters that states the change, without a trailing period.
- Optional body after a blank line, wrapped at 72 characters.
- English in code, comments, documentation and commit messages.
- No personal data: no local paths, machine names or e-mail addresses.

## Pull requests

- One logical change per pull request, opened against `main`.
- Fill in the pull-request template, including the commands that were run.
- Add a line to the Unreleased section of `CHANGELOG.md` for a user-visible change.
- Update `README_zh-CN.md` in the same pull request as `README.md`.
- All CI jobs pass before review.
- A maintainer reviews every pull request. Address review comments with additional commits
  on the same branch.
- A maintainer merges the pull request after approval.

## Security

Report vulnerabilities as described in [SECURITY.md](SECURITY.md). Do not open a public issue
for a vulnerability.
