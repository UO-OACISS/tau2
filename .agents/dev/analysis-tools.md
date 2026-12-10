# Analysis and data tools (`tools/src/`)

`tools/src/` houses Java analysis applications, database APIs, and launch scripts with module-local Makefiles and output paths (distinct from native utilities in `utils/`).

## Java analysis build graph

`tools/src/Makefile` supports standalone builds and configured TAU builds. Dependency order:

```text
common ──┬── vis ─────┬── paraprof
         ├── perfdmf ─┘
         └── perfexplorer (also depends on perfdmf + vis + external JARs)
```

- `common/`: shared Java library (`tau-common.jar`).
- `vis/`: 3D/visualization library (`vis.jar`); owns JOGL2 integration (JOGL1 was removed; JOGL lives in `vis/`, not `paraprof/`). Defaults `JAVA_RELEASE ?= 8` and installs `vis.jar` to `<TAUROOT>/<CONFIG_ARCH>/lib`.
- `perfdmf/`: Java Performance Data Management Framework; database schemas and migrations live in `tools/src/perfdmf/etc/`.
- `paraprof/`: profile visualization UI; depends on `perfdmf` and `vis`.
- `perfexplorer/`: Java analysis/scripting tool; depends on `perfdmf`, `vis`, and JBoss Rules/Weka archives. `tools/src/Makefile` generates `perfexplorer/Makefile` from `tools/src/perfexplorer/bin/Makefile.skel` via `sed` and may download/extract external dependencies.

### Building narrowly

- Prefer targeted builds, e.g., `make -C tools/src vis JAVA_RELEASE=8` or `make -C tools/src paraprof`.
- Standalone `tools/src/Makefile` falls back to `/dev/null` and a local staging path if root `include/Makefile` is absent—verify output paths against a configured install.
- Root `make java` builds `common`, `vis`, `perfdmf` (`override`), `paraprof` (`override`), and runs `./configure; make` in `perfexplorer/`.
- Run `make -C tools/src perfexplorer` or root `make java` only when targeting PerfExplorer: `perfexplorer` can fetch/extract archives and rewrite `Makefile`/`bin/lib`.

## Database and other `tools/src/` areas

- `taudb_c_api/`: standalone C database interface with its own sub-Makefiles and tests; its README documents PostgreSQL support—verify actual implementation before generalizing.
- `TauIL/`: TAU instrumentation language/rule analysis (`tau_analyze` launcher), bridging analysis rules to native instrumentors.
- `tau2slog2/`, `tau_multimerge/`, `jtau_tf/`: Java trace conversion, merge, and trace-framework tools.
- `pycoolr/`: Python visualization UI (distinct from `src/python/` runtime bindings).
- `tools/src/tau-config.in`, `tools/src/tau.conf`, and shell/Python scripts (`tau_diff.py`, `tau_prof2json.py`, `tau_trace_inspector.py`, etc.): runtime/analysis glue and converters.
- `android/`, `windows/`, `apple/`, `eclipse/`, `taucdt/`, `tauptp/`, `ToM/`, `TAUg/`, `tau_portal/`, `tauconf/`: platform/IDE/portal tools—check each directory's local Makefile/README before editing.
- `tools/src/contrib/`: third-party JARs and archives; prefer editing TAU integration code over extracted/vendored deps.

## Rules

- Grep across `vis/`, `perfdmf/`, `paraprof/`, and `perfexplorer/` before changing any public API in `common/` or `perfdmf/`.
- Preserve `JAVA_RELEASE` overrides and the Java 8-compatible default in `common`/`vis`; do not bump the minimum JDK without checking downstream modules.
- Inspect module `clean` targets before running them; they can remove generated JARs, classes, and PerfExplorer build state.
