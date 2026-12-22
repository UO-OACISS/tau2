
#pragma once

#include <stdlib.h> 
#include <string.h> 
#include <Profile/Profiler.h>
#include <Profile/TauAPI.h>

namespace tau {

    namespace plugins {

        // RAII timer guard: must be bound to a named local variable (not a temporary)
        // so Tau_pure_stop runs at scope exit rather than immediately.
        class ScopedTimer {
            public:
                explicit ScopedTimer(const char * name) {
                    _name = strdup(name);
                    Tau_pure_start(_name);
                }
                ~ScopedTimer() {
                    Tau_pure_stop(_name);
                    free(_name);
                }
                char * _name;
            private:
                // Non-copyable: owns _name and pairs start/stop on destruction.
                ScopedTimer(const ScopedTimer&);
                ScopedTimer& operator=(const ScopedTimer&);
        };
    }
}

