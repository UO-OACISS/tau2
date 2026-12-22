# Development, debugging, and verification

## Fast orientation and targeted rebuilds

Before building or editing, inspect the active checkout state:

```sh
git status --short
cat .last_config      # exact flags of the most recent ./configure
cat .active_stub      # most recently configured Makefile.tau<options>
```

Choose the narrowest build command for your change (assuming the tree is already configured):

| Scope | Command | Notes |
|---|---|---|
| Core C/C++ runtime (`src/Profile/`) | `make -C src/Profile install` | Fast incremental rebuild + install of `libtau*` / `libTAUsh*` |
| Native utilities (`utils/`) | `make -C utils install` | Rebuilds configured CLI tools/instrumentors |
| Runtime wrappers (`src/wrappers/`) | `make -C src/wrappers install` | Rebuilds configured link/preload wrappers |
| Runtime plugins (`plugins/`) | `make -C plugins install` | Builds `testplugins/` + `examples/`; use `make -C plugins llvm` for LLVM pass plugin |
| Core exports only (`utils`, `src/Profile`) | `make exports` | Skips optional subdirectories |
| Java analysis module (`tools/src/`) | `make -C tools/src <target>` | E.g., `vis JAVA_RELEASE=8`, `paraprof`; invoke `perfexplorer` only when needed |
| Full configured tree | `make install` | Note `install: .clean` runs `clean` first if `.clean` is absent (e.g., right after `configure`) |
| After editing `configure`, `FixMakefile`, or `*.skel` | `./configure $(cat .last_config)` | Regenerates Makefiles/headers before building |
| Root example subset / stub validation | `make tests` / `./tau_validate --html --timeout 180 <arch>` | `make tests` ≠ `tests/programs/`; `tau_validate` needs installed stubs |

## Debug controls

- **Compile-time diagnostics (`DEBUG_PROF`)**: `./configure -DEBUGPROF` enables `PROFILEOPT6 = -DDEBUG_PROF` in `include/Makefile.skel` (verbose timer and sampling diagnostics). Adds heavy overhead—never use for performance measurements or as a pattern for production signal paths.
- **Compile-time invariant assertions (`DEBUG_ASSERT`)**: `./configure -useropt=-DDEBUG_ASSERT ...` enables `TAU_ASSERT(...)` in `include/tau_internal.h` (compiles out completely when unset). Checks `insideTAU` invariants with zero non-debug overhead: underflow (`< 0` in `Tau_global_decr_insideTAU`), missing guards before `RtsLayer::LockDB`/`LockEnv` (`> 0`), leaked `insideTAU > 0` at `Tau_destructor_trigger` and around wrapped pthread `start_routine` execution, and unbalanced `insideTAU` across plugin callbacks (`Tau_util_do_invoke_callbacks`). Abrupt exits that intentionally keep `insideTAU > 0` (such as `Tau_backtrace_exit_with_backtrace`) set `Tau_global_setLightsOut()` before calling `exit()`.
- **Runtime verbosity**:
  - `TAU_VERBOSE=1`: runtime diagnostic logs (`TAU_VERBOSE()` in `src/Profile/TauEnv.cpp`).
  - `TAU_VERBOSE_FILE`: redirect verbose logs to a file; `TAU_VERBOSE_RANK`: filter by MPI rank.
  - `tau_exec -vv` sets `TAU_VERBOSE=1`, whereas `tau_exec -v` only increases `tau_exec` launcher verbosity.
- **Compiler-wrapper diagnostics**:
  - `TAU_OPTIONS="-optVerbose -optNoRevert"` prints compiler-instrumentation steps and prevents interactive `Press Enter to continue` hangs on failure in scripts/CI.
  - Wrapper query flags: `-tau:show`, `-tau:showcompiler`, `-tau:showlibs`, `-tau:showsharedlibs`.

## Destructive commands and areas to avoid

| Command / path | Risk |
|---|---|
| `make cleangood` (`cleandist`, `cleaninstall`) | Deletes all `*.o`/`*.a`/`*.sl` and removes `<arch>/{bin,lib}` |
| `make clean` | Recurses through all configured `SUBDIR` and `EXAMPLES` |
| `configure default` | Resets generated Makefiles/headers to defaults (not read-only) |
| `tests/bin/doall.sh` | Deletes in-tree `x86_64` directory before multi-config runs |
| `make -C tools/src perfexplorer` / `make java` | May download/extract external JARs and rewrite `perfexplorer/Makefile` |
| `tools/src/contrib/`, `utils/opari2/_build/`, root downloaded tool trees | Vendored/generated artifacts—do not edit unless explicitly requested |

## Verification checklist

1. Confirm authoritative inputs/templates (`*.skel`, `*.default`, `configure`, `FixMakefile`, source) and all direct callers were updated—not generated outputs.
2. Rebuild the narrowest target with the intended compiler/configuration.
3. Run a focused test (example dir, `plugins/testplugins/`, `tests/programs/<prog>`, or module test); run `tau_validate` or `buildbot.sh` only when integration coverage is needed.
4. For optional or version-gated features, verify both enabled and disabled paths (and existing version branches where applicable).
5. Check `git status --short` and `git diff` to ensure no incidental generated files or unrelated dirty edits were touched.
