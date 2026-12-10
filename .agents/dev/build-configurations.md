# Build and multi-configuration pipeline

## Configure and `FixMakefile` flow

1. `configure` is a POSIX `/bin/sh` script maintained directly (~15k lines; not autoconf-generated, no `configure.ac`). It probes compilers/platforms/dependencies, records the invocation in `.last_config` and `.all_configs`, and accumulates `fixmakeargs`.
2. Near the end of `configure`, `fixmakeargs` is saved to `utils/FixMakefile.info`, then `utils/FixMakefile $fixmakeargs` generates `utils/FixMakefile.sed`.
3. **How `*.skel` substitution works**:
   - Conditional lines use `#TOKEN#...#ENDIF#` and stay commented out by default. When `FixMakefile` receives a matching token, it emits a sed rule moving `#TOKEN#` to the end of the line (uncommenting it).
   - `key=value` arguments emit `s,^VAR=.*$,VAR=value,g` rewrites.
   - Adding a new build option typically requires wiring three places: `configure` (parse + append to `fixmakeargs`), `utils/FixMakefile` (emit sed rule), and the target `*.skel` file(s).
4. `configure` applies `utils/FixMakefile.sed` to the skeleton Makefiles listed below, then separately rewrites `examples/Makefile.skel` → `examples/Makefile` so example `TAU_MAKEFILE_*` paths point to the chosen stub. It copies the configured `include/Makefile` to `<arch>/lib/Makefile.tau<options>`, updates `include/TAU.h`, and records the stub in `.active_stub` / `.active_stubs`.
5. `configure` does not build the runtime; root `make install` builds and installs into `<prefix>/<arch>/{bin,lib}`. Note that `Makefile.skel` has `install: .clean`, so a root `make install` after re-configuring cleans configured subdirs/examples first.

## Authoritative inputs vs. generated outputs

Edit the left column and re-configure; never rely on hand-editing the right column:

| Authoritative input | Generated output |
|---|---|
| `Makefile.skel` | `Makefile` |
| `include/Makefile.skel` | `include/Makefile`, copied stub `<arch>/lib/Makefile.tau<options>` |
| `src/Profile/Makefile.skel` | `src/Profile/Makefile` |
| `src/TraceInput/Makefile.skel` | `src/TraceInput/Makefile` |
| `src/wrappers/Makefile.skel` (+ conditional e.g. `src/wrappers/armci/Makefile.skel`) | `src/wrappers/Makefile` (+ conditional sub-Makefiles) |
| `utils/include/Makefile.skel` | `utils/include/Makefile` |
| `plugins/examples/Makefile.skel` | `plugins/examples/Makefile` |
| `examples/Makefile.skel` | `examples/Makefile` |
| `utils/FixMakefile.sed.default`, `utils/FixMakefile.info.default` | `utils/FixMakefile.sed`, `utils/FixMakefile.info` |
| `include/TAU.h.default`, `include/tauarch.h.default`, `include/tau_config.h.default`, `include/tauroot.h.default` | `include/TAU.h`, `include/tauarch.h`, `include/tau_config.h`, `include/tauroot.h` |

## Coexisting configurations and stubs

- Architecture and feature options are orthogonal: `<arch>/lib/Makefile.tau<options>` pairs with `<arch>/lib/shared<options>` and/or `static<options>`. The `<options>` suffix (`TAU_CONFIG`) must match across stub, libraries, wrappers, and plugins.
- Re-running `configure` with different flags adds another configuration alongside existing ones rather than wiping prior stubs.
  - `.last_config`: exact arguments of the most recent `configure` run (useful for inspecting or re-running `./configure $(cat .last_config)`).
  - `.active_stub`: most recently configured stub (does not imply it is the only one).
  - `.active_stubs` / `.all_configs`: cumulative history of stubs and configure lines.
- `include/Makefile` reflects only the *currently* configured build; `<arch>/lib/Makefile.tau<options>` is the durable application-facing stub. Clients should select a config via `TAU_MAKEFILE` or `-tau_makefile=...`.
- `configure -prefix=<dir>` installs into `<dir>/<arch>/{bin,lib}` and copies `include/`, `man/`, `examples/`, and config markers there; do not assume in-tree paths when `-prefix` is used.
- Download options (e.g., `-bfd=download`, `-unwind=download`, `-otf=download`, `-ompt=download-tr7`) fetch and build third-party archives inside the source tree.

## Diagnosis and caution

- When diagnosing flag or link mismatches, inspect `cat .last_config`, `utils/FixMakefile.info`, `include/Makefile`, the target `Makefile.tau<options>`, and `<arch>/lib` together.
- `configure default` resets generated Makefiles/headers to defaults—it is destructive, not a read-only query.
- `make cleangood` wipes objects, libraries, and `<arch>/{bin,lib}`. For targeted rebuild commands, see `development-debugging.md`.
