# Runtime plugin development

## Runtime contract

- **Headers**: Event enum, payload structs, and callback typedefs live in `include/Profile/TauPluginTypes.h`; registration/init macros live in `include/Profile/TauPlugin.h` and `include/Profile/TauUtil.h`.
- **Initialization**: `Tau_initialize_plugin_system()` (called from `src/Profile/TauInit.cpp`, implemented in `src/Profile/TauUtil.cpp`) gates loading on runtime plugin settings. `Tau_util_load_and_register_plugins()` reads `TAU_PLUGINS_PATH` and `TAU_PLUGINS`, `dlopen`s each DSO, resolves `Tau_plugin_init_func`, and registers callbacks.
- **Entry point**: Every runtime plugin exports:
  ```cpp
  extern "C" int Tau_plugin_init_func(int argc, char **argv, int id);
  ```
  It initializes `Tau_plugin_callbacks` via `TAU_UTIL_INIT_TAU_PLUGIN_CALLBACKS(cb)`, assigns needed handlers, and registers them with `TAU_UTIL_PLUGIN_REGISTER_CALLBACKS(cb, id)`.
- **Call sites**: Runtime hooks check `Tau_plugins_enabled.<event>` before constructing payload structs or dispatching (e.g., `Profiler.cpp`, `FunctionInfo.cpp`, `TauCAPI.cpp`, `TauHandler.cpp`, `TauMetaData.cpp`, `TauOMPT.cpp`, `CuptiActivity.cpp`).

## Locations and build targets

- Start from `plugins/examples/Tau_plugin_skel.cpp` or a neighboring example. Existing examples cover function registration, snapshots, load balancing, triggers, async analysis, GPU events, monitoring, ADIOS2, and thread summaries—search `plugins/examples/` and `plugins/testplugins/` before adding a new pattern.
- `plugins/Makefile`:
  - `make -C plugins install` builds `testplugins/` and `examples/`. Example DSOs install to `<prefix>/<arch>/lib/shared<TAU_CONFIG>`; test plugins install under `<prefix>/<arch>/lib/shared<TAU_CONFIG>/test_plugins`.
  - `make -C plugins llvm` builds `plugins/llvm/` separately (CMake/Make build gated by `TAU_BUILD_LLVM_PLUGIN`; installs `TAU_Profiling*.so` under `<arch>/lib/shared<config>/plugins/lib/`).
- Remember `plugins/examples/Makefile` is generated from `plugins/examples/Makefile.skel`.

## ABI, overhead, and concurrency rules

- **ABI stability**: Treat callback structs and event payload types as ABI. Append new fields/events with safe zero/default initialization; never reorder fields or silently break existing callback signatures.
- **Minimal overhead**: Register only the events needed; preserve `Tau_plugins_enabled.<event>` fast-path guards in the runtime.
- **Hot & interrupt contexts**: Function entry/exit and interrupt/trigger callbacks run at high frequency or in signal-sensitive contexts. Do not block, allocate heavily, do I/O, or take contended locks unless the event's threading contract explicitly allows it.
- **Async workers**: Plugins spawning background threads must synchronize shared state and cleanly stop/join threads at finalization (see `plugins/examples/Tau_plugin_example_memory_usage_async.cpp` and `Tau_plugin_example_analyze_node_profile_snapshots_async.cpp`).
- **Lifetimes & config matching**: Do not retain borrowed pointers from event payloads past the callback unless ownership is explicit. Always build plugins against the exact `TAU_CONFIG` / stub of the target runtime.

## Focused validation

- Add lifecycle/registration tests under `plugins/testplugins/` when changing plugin loading or event dispatch.
- Verify both plugin-disabled/absent and plugin-loaded paths, checking that unregistered hot events are not dispatched and load/symbol errors surface clearly in `src/Profile/TauUtil.cpp`.
