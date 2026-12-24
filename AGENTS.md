# AGENTS.md

MLX port of CogVideoX-Fun (video generation and inpainting on Apple Silicon), in a fork of
[aigc-apps/VideoX-Fun](https://github.com/aigc-apps/VideoX-Fun).

## Layout

| Path | Content |
|---|---|
| `videox_fun_mlx/` | The MLX port: transformer, VAE, T5 encoder, pipeline, scheduler. Work here. |
| `tests/` | Tests of the MLX port. |
| `scripts/quick_infer.py`, `scripts/test_with_real_weights.py` | MLX scripts; both need model weights. |
| `videox_fun/` | Vendored upstream PyTorch code, unmodified. Reference only: do not edit, lint or format it. |
| `comfyui/`, `examples/`, `config/`, other `scripts/` | Upstream code, not part of the port. |

## Setup

Requires an Apple Silicon Mac and [uv](https://docs.astral.sh/uv/). Install only what the port needs:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python mlx mlx-arsenal numpy pytest
```

Do not use `uv sync` on a Mac: `pyproject.toml` carries the upstream dependencies, and `decord` has
no macOS arm64 wheel.

## Gate

Run all three before pushing; CI runs the same checks (`.github/workflows/ci.yml`):

```bash
uvx ruff@0.17.8 check videox_fun_mlx tests
uvx ruff@0.17.8 format --check videox_fun_mlx tests
.venv/bin/python -m pytest tests/ -v
```

- ruff is pinned because its default rules change between releases. To bump it, change the version in
  `ci.yml`, in the `dev` extra and in `required-version` (`pyproject.toml`), and in this file.
- The `ty check` step of the CI `type` job is informative and does not block.
- macOS test jobs are skipped on draft PRs, docs-only PRs and pushes to `main`, so run the tests locally.
- The repository owner can replace the macOS job of a PR by a local run: when the head commit carries a
  successful `local/macos (default)` status from the owner's account, the plan job skips it. The status
  comes from [mac-gate](https://github.com/dgrauet/mac-gate), run before pushing, and is tied to the
  commit: each new push needs a new run. Contributors have nothing to do: without the status, the macOS
  job runs as usual. The weekly run always uses GitHub's runners.

## Tests

- They use small random tensors: no weights, no download, a few seconds.
- They do not cover the T5 encoder, the tokenizer, the full VAE or a pipeline run. Check changes
  there with `scripts/quick_infer.py` and real weights.
- Keep `--confcutdir=tests` in the pytest options: without it, pytest imports the root `__init__.py`
  (the ComfyUI entry point) and every test errors.

## Fork rules

- Branch from `origin/main` and open PRs against `dgrauet/VideoX-Fun-mlx`, never against upstream.
  With `gh`, pass `-R dgrauet/VideoX-Fun-mlx`: in a fork it can resolve to the upstream repo.
- Commits follow Conventional Commits; CI runs commitlint.

## Pitfalls

- **Tensor layout differs by module.** The VAE is channels-last `(B, F, H, W, C)`; the transformer
  takes and returns `(B, F, C, H, W)`. The pipeline transposes between them.
- **Keep the bf16 dtype flow.** `apply_rotary_emb` computes in float32 and casts back to the input
  dtype, `t_emb` is cast to the latents dtype, and `add_noise` casts the alphas first. Dropping a cast
  lets float32 spread through the forward pass. `tests/test_dtype_flow.py` guards this.
- **Quantized weights:** call `quantize_model_from_weights` before `load_weights`, so that the
  `QuantizedLinear` layers exist when the weights arrive.
- **`.gitignore` hides new files starting with `_`**, including `__init__.py`. Add them with
  `git add -f` and check `git status`.
- **`scripts/quick_infer.py` defaults to a path on the maintainer's machine**: always pass
  `--model-path`.
