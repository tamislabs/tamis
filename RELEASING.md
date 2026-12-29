# Releasing

Releases go to PyPI from GitHub Actions (`.github/workflows/release.yml`) with trusted publishing: no API token is
stored anywhere, and every upload waits for a maintainer's approval in the `pypi` environment.

## Every release

1. Bump the version in **both** `pyproject.toml` and `src/tamis/__init__.py` (a test checks they match).
2. Add the release to `CHANGELOG.md` with today's date.
3. Run the tests:
   ```bash
   pytest tests -q
   TAMIS_TEST_MODEL=tamislabs/tamis pytest tests/test_real_model.py -q
   ```
   The second line downloads the published weights once and checks their hash, their scores on a fixed example and
   one real compression. It must pass before you tag.
4. Commit and push, then push a tag named after the version (`v0.1.1` for `0.1.1`):
   ```bash
   git tag v0.1.1 && git push origin v0.1.1
   ```
   The tag starts the test workflow (`tests.yml`: Linux and Windows on Python 3.10 to 3.13, macOS, both adapters).
   Pushes to `main` don't run it; to test `main` without a tag, use Actions → tests → Run workflow.
5. When the tag's test run is green, publish a GitHub release from that tag. The release workflow checks that the tag
   matches the version, builds, tests the built wheel, runs the slow test with the published weights, and waits for
   your approval before uploading.
6. After the upload, install from PyPI in a fresh environment and run `examples/quickstart.py`.

## A same-day fix (0.1.x)

When a release breaks installs or a common call:

1. Reproduce it with a test in `tests/` first.
2. Fix on `main`, bump the patch number (`0.1.0` → `0.1.1`), add a CHANGELOG line that names the problem, and release
   as above. Patch releases never change defaults, outputs or the weights.
3. If the broken release can harm users (wrong output, not just an install error), **yank** it on PyPI (Manage →
   Releases → Yank) with a reason that names the fixed version. Yanking keeps pinned installs working; never delete a
   release.
4. Say what happened in the GitHub release notes and in the issue that reported it.

## New weights

The package loads the default weights at a pinned Hugging Face commit (`DEFAULT_REVISION` in `src/tamis/core.py`), so
uploading new weights changes nothing for installed versions.

1. Upload the new weights to `tamislabs/tamis` and copy the new commit hash.
2. Set `DEFAULT_REVISION` to the full 40-character hash (a test fails on anything else once `DEFAULT_MODEL` is set).
3. Update the expected hash and reference scores in `tests/test_real_model.py`.
4. Release as a minor version (`0.2.0`): outputs change, so say how in the CHANGELOG.

## Adapters

`langchain-tamis` and `llama-index-postprocessor-tamis` are separate packages with their own versions. They have no
release workflow yet: copy this one into their repos (or folders) before their first upload. Release them after
`tamis` when they need a newer `tamis`, and raise their `tamis>=` lower bound then.
