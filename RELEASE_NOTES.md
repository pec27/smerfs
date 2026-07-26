# smerfs release notes

## 0.2.0

This release brings smerfs up to date with current versions of SciPy. The
version jumps to 0.2.0 because the minimum supported Python and SciPy versions
have gone up, so environments that worked with 0.1.x may no longer install it.

- **Python 3.10 or newer is now required** (was 3.8).
- **SciPy 1.15 or newer is now required** (previously no minimum). smerfs now
  uses the Legendre function API that SciPy introduced in 1.15, so it will fail
  to import on older SciPy.

## 0.1.1

- Packaging moved to `pyproject.toml`; install with `pip install .`
- Tests moved from nose to pytest (`pip install -e ".[test]"`, then `pytest`).
- Added a GitHub Actions workflow that builds and tests on every push.
- Fixed compiler and deprecation warnings; loosened a test threshold for
  Apple silicon.
