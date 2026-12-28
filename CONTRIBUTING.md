# Contributing

Thanks for helping. Bug reports with a reproducible example are the most useful contribution.

## Reporting a bad compression

If Tamis dropped something your question needed, open an issue with the **Compression dropped my answer** template:
the question, the passages (or a shareable equivalent), the ratio or token budget, and what was kept. Please remove
anything private first.

## Development

```bash
git clone https://github.com/tamislabs/tamis
cd tamis
pip install -e ".[test,langchain,llama-index]"
pytest tests/test_basic.py      # fast tests with a stand-in scorer, no model download
TAMIS_TEST_MODEL=tamislabs/tamis pytest tests/test_real_model.py   # slow: the real weights (CPU)
```

Pull requests:

- Keep the fail-open guarantee: on any error, `compress` returns the input unchanged unless `fail_open=False`.
- Keep kept text verbatim. Tamis never rewrites the user's text.
- Add a test for every bug fix. Tests must not need the model weights (use the stand-in encoder in
  `tests/test_basic.py`).
- Changes that affect what is kept need a before/after comparison on a public benchmark, run on the whole set.
  We don't accept changes tuned to a test set.

By contributing you agree that your contribution is licensed under the MIT License.
