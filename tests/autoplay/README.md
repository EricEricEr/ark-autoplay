# tests/autoplay

Regression tests for the 11-14 to 11-20 video/pixel-route experiment rounds. The route was frozen on 2026-11-20; these files are kept as an archive only.

Run them from the repository root with the shared environment. `uv sync --all-packages --all-groups` installs all three packages plus torch and OpenCV, so you don't need to set PYTHONPATH:

```
set TEMP=<a temp directory not on the C drive>
set TMP=%TEMP%
.venv\Scripts\python.exe -B -m unittest discover -s tests/autoplay -t tests/autoplay
```

- The code refuses to store project data on the C drive. The tests create their databases in the temp directory, so TEMP/TMP must point somewhere other than C before running.
- The two tests in `test_session.py` that use `launch.py` are skipped by default (the script stays in the experiment archive).

- `ExistingFrameContract` in `test_evidence_chain.py` needs live-game screenshots, which are game assets and are not committed. It is skipped by default. To run it, set `ARK_AUTOPLAY_ROUND_DIR` to the matching round directory in your local experiment archive.
- `test_deployment_hud.py` and `test_entrypoints.py` depend on that archive's calibration data and per-round scripts, so they stay in the archive and are not committed.
