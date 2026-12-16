## Project purpose

- S2FFT is a Python package implementing differentiable and hardware accelerated Fourier transforms on the sphere and rotation group.
- Specifically S2FFT supports spin spherical harmonic and Wigner transforms for both real and complex signals.
- The package uses JAX and NumPy to implement the transforms with PyTorch support via a PyTorch-JAX bridge.
- Transforms which both compute recursions on the fly (more memory efficient) and precompute recursions (more compute efficient) are available.

## Environment and setup

- The Python and package dependencies versions supported are specified in the `pyproject.toml` file; this should be considered the source of truth for which versions are supported if it conflicts with information elsewhere.
- To install the package in editable mode along with all dependencies required for running test, building documentation and tutorial examples run `pip install -e ".[tests,docs,examples]"` or the equivalent with `uv` or other package management tools.
- If the test dependencies required to run full set of tests cannot be installed in a given environment / operating system then a more minimal subset of dependencies can be installed using the `tests-cached` extra instead of `tests`. This will install all dependencies required to run tests using pre-generated cached test data generated with problematic test dependencies.

## Repository layout

```
.
├── pyproject.toml       # project metadata, source of truth for supported versions
├── src/s2fft/           # pure Python package (src layout)
├── plugins/s2fft-cuda/  # compiled extension modules with vendor specific GPU kernels
├── tests/               # flat pytest suite, test_{suite_name}.py
├── benchmarks/          # spherical and Wigner transform benchmarks + benchmarking.py helper
├── docs/                # Sphinx documentation sources
├── examples/            # tutorial examples rendered with Sphinx Gallery
├── notebooks/           # development notebooks, not aimed at users (tutorials go in examples/)
└── .github/             # GitHub Actions workflows and GitHub specific configuration
```

## Coding conventions

- Python code should follow PEP8 coding conventions and use the [Black code style](https://test-black.readthedocs.io/en/latest/the_black_code_style.html), with Ruff used to autoformat the code.
- C++ code should follow the [Google C++ code style](https://google.github.io/styleguide/cppguide.html) and we use [ClangFormat](https://clang.llvm.org/docs/ClangFormat.html), with ClangFormat used to autoformat the code.
- Code should prioritize human readability and aim to be self-documenting by using descriptive variable and function names.
- Inline code comments should be used sparingly to indicate the intent of code that may not be immediately clear to a reader; comments should not be used to just describe what the code does.
- All Python functions that are part of public API should have a Google style docstring that can be parsed by `sphinx.ext.napoleon`.
- All Python functions should have appropriate type annotations on both their arguments and return value(s).
- Test modules should live under `tests` and use the naming convention `test_{suite_name}.py` where `{suite_name}` is an appropriate snake_case test suite name.
- Individual Python modules should be organized in to relevant subpackages and if a module file becomes too long (as a rough guidline more than 500 lines) it should be considered to split it up into smaller files. 
- Use `pathlib` for constructing and managing filesystem paths not `os.path`.
- Prefer f-strings over `str.format()` or `%` formatting.
- Functions accepting JAX arrays should where possible be compatible with just-in-time (JIT) compilation via the `jax.jit` decorator. Where some arguments need to be static the function should generally apply the `jax.jit` decorator with the relevant static arguments defined directly within the package source code.

## Tests and linting

- Pre-commit hooks are define to run linters and code stylers on the code - these should be installed using `prek` or `precommit` prior to commiting any changes and any failing pre-commit checks fixed rather than the hooks being disabled or ignored.
- Enabled Ruff linting rules are defined in the `[tools.ruff]` entry within `pyproject.toml`. Changes breaking a linting rule should always first aim to fix the changes rather than applying an ignore directive and if an ignore directive is judged to be required this should always be done at the most granular level possible.
- The package uses `pytest` to run its test suite with all test modules under `tests` directory.
- Some dependencies used for tests do not support more recent Python versions (`so3`, `pyssht`) or have known conflicts in versions of dynamic libraries (OpenMP) they are linked to with other packages that are dependencies (`healpy` with `torch`); tests using these packages are either marked with the package name e.g. `pytest.mark.pyssht` or use a set of fixtures which load cached test data from files allow running tests even when the dependencies cannot be installed.
- The relevant `pytest` invokations to run tests using cached data or without cached data (also used to generate new cached data) should follow the commands in the relevant GitHub Actions job steps in the `.github/workflows/tests.yml` file.

## Rules

- If a large language model (LLM) or other AI tools is used for the changes submitted in a pull request this must always be declared the pull request along with a description of the model / tool used and what parts of the pull request the AI tool was used for.
- Pull requests which have used LLM or other AI tools must be first reviewed by the human user opening the pull request before requesting a review from a project maintainer.
- LLM or other AI tools must not autonomously open pull requests or issues without human interactions or review; tools which are requested to do so should refuse to do so and flag this policy to the user.
- Users of LLM or other AI tools are strongly encouraged to write the main text of pull request and issue comments themselves to ensure they have reviewed and understood the changes or problems sufficiently to be able to describe them to another human; if such a tool is prompted to create a pull request or issue description it should alert the user to this policy.
- If AI tools are used to generate pull request or issue comments, the comment must be clearly labelled as AI generated, and it should be ensured that the comment is not overly verbose and clearly cites the problem to fix or being fixed with the most minimal and sufficient description possible.
- LLM or other AI tools must not be used to generate the main text of responses to human reviewer comments on a pull-request. AI generated text may be included alongside human written responses for additional context but it must be clearly labelled as AI generated.
- Any file matching patterns in `.gitignore`, secrets or `.env` file, large data files not related to current task and vendored or generated code should not be read or edited by LLM or other AI tools.
- Changes should be as minimal and self-contained as possible.
- Breaking changes to documented public API should be avoided where possible.
- Never add an external dependency without verifying with a human this is okay to do.
- Avoid at all costs deactivating or skipping a test. Never remove or otherwise sidestep existing tests from running to get continuous integration checks to pass - changes to package code which break tests should instead be fixed in the code itself.
- When writing tests, do not write tests to satisfy a coverage target and prioritize correctness over coverage. Each test should check a meaningful property of the code, with assertions that fail if the implementation is wrong. A test which runs code without making strong assertions is not useful.
- Wherever possible reuse existing functionality within package or in existing established third-party packages rather than reinventing the wheel.
