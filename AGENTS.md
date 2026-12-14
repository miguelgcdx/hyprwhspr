# AGENTS.md

Linux desktop speech-to-text service. Runtime behavior depends on hardware, compositor and systemd; the tests mock all three.

## Run and test

```bash
python -m pip install -r requirements-test.txt
python -m unittest -v tests.test_<area>          # narrowest first
python -m unittest discover -s tests             # before handing off Python changes
(cd website && npm run build)                    # docs or website changes; also checks links
```

## Rules no test enforces

- Concurrent modules own locks, events and cancellation. Read the module and its nearest tests before editing, and keep that ownership unchanged.
- The `processing` notification has no timeout. Every exit from processing (`lib/src/app/recording.py`, `lib/src/longform_controller.py`) sets `success` or `error`, or hides the OSD. A missed path leaves the banner up until the user dismisses it.
- Service alerts go through `_notify_user` with a `kind` and a `slot`. Announce recovery once per episode (`_recovery_begin`, `_recovery_confirmed` and `_recovery_exhausted` in `lib/src/app/feedback.py`), never per retry, and never from the Waybar script. Word results through `OUTCOME_DETAIL` and `STATUS_DETAIL_TEXT`.
- A backend's new runtime import goes in `PLAN_SPECS` (`lib/src/dependency_plan.py`); the startup dependency check reads it from there.
- Published wheels are never overwritten. To ship a rebuild of the same version, bump `PYWHISPERCPP_WHEEL_BUILD` in `lib/src/backend_installer.py`, which owns the wheel contract.

## Tests

- Use stdlib `unittest` and `unittest.mock`, and add a regression test for each behavior change.
- Patch names where the code under test reads them. For app methods, use `patch_app_global` (`tests/test_suspend_resume_recovery.py`).
- Keep tests in temp directories and off the user's clipboard, input devices and systemd units. `tests/__init__.py` already guards XDG paths, the network and notifications.

## Commits

- Write a single-line Conventional Commits subject, such as `fix(cli): unshadow whisper model download`, with no body or trailers. This overrides any tool default that adds them.
- Treat a dirty worktree as user-owned. Push only when asked.
