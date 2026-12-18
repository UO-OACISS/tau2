/****************************************************************************
**			TAU Portable Profiling Package			   **
**			http://www.cs.uoregon.edu/research/tau	           **
*****************************************************************************
**    Copyright 2010  						   	   **
**    Department of Computer and Information Science, University of Oregon **
**    Advanced Computing Laboratory, Los Alamos National Laboratory        **
****************************************************************************/
/****************************************************************************
**	File 		      : memory_wrapper.cpp
**	Description 	: TAU Profiling Package
**	Contact		    : tau-bugs@cs.uoregon.edu
**	Documentation	: See http://www.cs.uoregon.edu/research/tau
**
**  Description   : TAU memory profiler and debugger
**
****************************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>
#include <errno.h>

#include <memory.h>
#if (defined(__APPLE_CC__) || defined(TAU_APPLE_XLC) || defined(TAU_APPLE_PGI))
#include <malloc/malloc.h>
#elif defined(TAU_FREEBSD)
#include <stdlib.h>
#else
#include <malloc.h>
#endif

#include <TAU.h>
#include <Profile/Profiler.h>
#include <Profile/TauMemory.h>
#include "memory_wrapper.h"
#include "Profile/TauInit.h"

#ifndef TAU_MULTITHREAD
#if defined(TAU_OPENMP) || defined(PTHREADS)
#define TAU_MULTITHREAD
#endif
#endif

#ifdef TAU_MULTITHREAD
#include <pthread.h>

// Thread-specific function handles
pthread_once_t multithread_init_once = PTHREAD_ONCE_INIT;
pthread_key_t flag_key;
/* Serializes one-time dlsym() resolution and wrapper registration across
 * threads, while resolve_owner allows same-thread recursive allocations from
 * inside dlsym() to fall back to bootstrap_alloc() without deadlocking. */
static pthread_mutex_t resolve_mutex = PTHREAD_MUTEX_INITIALIZER;
static uintptr_t resolve_owner = 0;
#else
static int resolve_in_progress = 0;
#endif

#if defined(__GNUC__) || defined(__clang__)
#define TAU_MEMWRAP_LOAD_ACQ(p)      __atomic_load_n((p), __ATOMIC_ACQUIRE)
#define TAU_MEMWRAP_STORE_REL(p, v)  __atomic_store_n((p), (v), __ATOMIC_RELEASE)
#define TAU_MEMWRAP_CAS(p, exp, des) __atomic_compare_exchange_n((p), (exp), (des), 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)
#else
#define TAU_MEMWRAP_LOAD_ACQ(p)      (*(p))
#define TAU_MEMWRAP_STORE_REL(p, v)  (*(p) = (v))
#define TAU_MEMWRAP_CAS(p, exp, des) ((*(p) == *(exp)) ? (*(p) = (des), 1) : (*(exp) = *(p), 0))
#endif

#ifdef TAU_MULTITHREAD
static inline uintptr_t memory_wrapper_self_id(void)
{
  uintptr_t id = (uintptr_t)pthread_self();
  return id ? id : (uintptr_t)1;
}

#define TAU_RESOLVE_SYSTEM_FN(fn_type, target_var, getter_fn)                 \
  do {                                                                        \
    if (!TAU_MEMWRAP_LOAD_ACQ(&(target_var))) {                               \
      uintptr_t _self = memory_wrapper_self_id();                             \
      if (TAU_MEMWRAP_LOAD_ACQ(&resolve_owner) != _self) {                    \
        pthread_mutex_lock(&resolve_mutex);                                   \
        if (!TAU_MEMWRAP_LOAD_ACQ(&(target_var))) {                           \
          fn_type _resolved;                                                  \
          TAU_MEMWRAP_STORE_REL(&resolve_owner, _self);                       \
          _resolved = (getter_fn)();                                          \
          TAU_MEMWRAP_STORE_REL(&resolve_owner, (uintptr_t)0);                \
          TAU_MEMWRAP_STORE_REL(&(target_var), _resolved);                    \
        }                                                                     \
        pthread_mutex_unlock(&resolve_mutex);                                 \
      }                                                                       \
    }                                                                         \
  } while (0)
#else
#define TAU_RESOLVE_SYSTEM_FN(fn_type, target_var, getter_fn)                 \
  do {                                                                        \
    if (!TAU_MEMWRAP_LOAD_ACQ(&(target_var)) && !resolve_in_progress) {       \
      fn_type _resolved;                                                      \
      resolve_in_progress = 1;                                                \
      _resolved = (getter_fn)();                                              \
      resolve_in_progress = 0;                                                \
      TAU_MEMWRAP_STORE_REL(&(target_var), _resolved);                        \
    }                                                                         \
  } while (0)
#endif

// Handles to the system implementation of the function
malloc_t malloc_system;
calloc_t calloc_system;
realloc_t realloc_system;
free_t free_system;
memalign_t memalign_system;
posix_memalign_t posix_memalign_system;
valloc_t valloc_system;
pvalloc_t pvalloc_system;
puts_t puts_system;

// Memory for bootstrapping.  Must not be static.
char bootstrap_heap[BOOTSTRAP_HEAP_SIZE];
char * bootstrap_base = bootstrap_heap;


static inline
int is_bootstrap(void * ptr)
{
  char const * const p = (char*)ptr;
  return (p >= bootstrap_heap) && (p < bootstrap_heap + BOOTSTRAP_HEAP_SIZE);
}

static
void * bootstrap_alloc(size_t align, size_t size)
{
  char * old_base;
  char * ptr;
  char * new_base;

  // Check alignment.  Default alignment is sizeof(long)
  if(!align) {
    align = sizeof(long);

    if (size < align) {
      // Align to the next lower power of two
      align = size;
      while (align & (align-1)) {
        align &= align-1;
      }
      if (!align) {
        align = 1;
      }
    }
  }

  /* Lock-free bump allocation so concurrent or recursive bootstrap calls
   * (including inside dlsym()) cannot corrupt bootstrap_base or deadlock. */
  do {
    old_base = TAU_MEMWRAP_LOAD_ACQ(&bootstrap_base);
    ptr = (char*)(((size_t)old_base + (align-1)) & ~(align-1));
    new_base = ptr + size;

    // Check for overflow
    if (new_base >= (bootstrap_heap + BOOTSTRAP_HEAP_SIZE)) {
      // These calls are unsafe, but we're about to die anyway.
      printf("TAU bootstrap heap exceeded.  Increase BOOTSTRAP_HEAP_SIZE in " __FILE__ " and try again.\n");
      fflush(stdout);
      exit(1);
    }
  } while (!TAU_MEMWRAP_CAS(&bootstrap_base, &old_base, new_base));

  return (void*)ptr;
}

static inline
void bootstrap_free(void * ptr)
{
//  if (is_bootstrap(ptr)) {
//    // Do nothing: bootstrap memory is deallocated on program exit
//  }
}

/*********************************************************************
 * Wrapper enable/disable
 ********************************************************************/

typedef struct {
  int disabled;
  void * active_free_check;
} memory_wrapper_tls_t;

#ifdef TAU_MULTITHREAD
void multithread_init(void)
{
  pthread_key_create(&flag_key, NULL);
}

static inline memory_wrapper_tls_t * memory_wrapper_tls_state(void)
{
  memory_wrapper_tls_t * state;

  pthread_once(&multithread_init_once, multithread_init);

  state = (memory_wrapper_tls_t*)pthread_getspecific(flag_key);
  if (!state) {
    /* bootstrap_alloc() is lock-free (CAS), so allocating the per-thread
     * state without a mutex is both thread-safe and async-signal-safe when
     * an EBS sample arrives during thread startup. */
    state = (memory_wrapper_tls_t*)bootstrap_alloc(64, sizeof(memory_wrapper_tls_t));
    // Start disabled. TauInit will enable the wrapper when TAU initializes
    state->disabled = 1;
    state->active_free_check = NULL;
    // Update thread specific data
    pthread_setspecific(flag_key, (void*)state);
  }

  return state;
}

int * memory_wrapper_disabled_flag(void)
{
  return &memory_wrapper_tls_state()->disabled;
}
#else

static memory_wrapper_tls_t memory_wrapper_process_state = { 1, NULL };
static inline memory_wrapper_tls_t * memory_wrapper_tls_state(void)
{
  return &memory_wrapper_process_state;
}

int * memory_wrapper_disabled_flag(void)
{
  return &memory_wrapper_process_state.disabled;
}
#endif

void memory_wrapper_enable(void)
{
  *memory_wrapper_disabled_flag() = 0;
}

void memory_wrapper_disable(void)
{
  *memory_wrapper_disabled_flag() = 1;
}

int memory_wrapper_init(void)
{
  static int init = 0;
  if (TAU_MEMWRAP_LOAD_ACQ(&init)) return 0;

#ifdef TAU_MULTITHREAD
  pthread_once(&multithread_init_once, multithread_init);
#endif

#ifdef TAU_MEMORY_WRAPPER_DYNAMIC
  if (!Tau_init_check_dl_initialized()) {
    return 1;
  }
#endif

#ifdef TAU_MULTITHREAD
  pthread_mutex_lock(&resolve_mutex);
  if (!TAU_MEMWRAP_LOAD_ACQ(&init)) {
    Tau_memory_wrapper_register(memory_wrapper_enable, memory_wrapper_disable);
    TAU_MEMWRAP_STORE_REL(&init, 1);
  }
  pthread_mutex_unlock(&resolve_mutex);
#else
  Tau_memory_wrapper_register(memory_wrapper_enable, memory_wrapper_disable);
  TAU_MEMWRAP_STORE_REL(&init, 1);
#endif
  return 0;
}

/*********************************************************************
 * malloc
 ********************************************************************/

void * malloc_wrapper(size_t size)
{
  static int bootstrapped = 0;

  if (!TAU_MEMWRAP_LOAD_ACQ(&bootstrapped)) {
    TAU_RESOLVE_SYSTEM_FN(malloc_t, malloc_system, get_system_malloc);

    if (!TAU_MEMWRAP_LOAD_ACQ(&malloc_system)) {
      return bootstrap_alloc(0, size);
    }

    if (memory_wrapper_init()) {
      return malloc_system(size);
    }

    TAU_MEMWRAP_STORE_REL(&bootstrapped, 1);
  }

  if (*memory_wrapper_disabled_flag()) {
    return malloc_system(size);
  } else {
    return Tau_malloc(size, TAU_MEMORY_UNKNOWN_FILE, TAU_MEMORY_UNKNOWN_LINE);
  }
}


/*********************************************************************
 * calloc
 ********************************************************************/

void * calloc_wrapper(size_t count, size_t size)
{
  static int bootstrapped = 0;

  if (!TAU_MEMWRAP_LOAD_ACQ(&bootstrapped)) {
    TAU_RESOLVE_SYSTEM_FN(calloc_t, calloc_system, get_system_calloc);

    if (!TAU_MEMWRAP_LOAD_ACQ(&calloc_system)) {
      char * ptr = (char*)bootstrap_alloc(0, size*count);
      char const * const end = ptr + size*count;
      char * p = ptr;
      while (p < end) {
        *p = (char)0;
        ++p;
      }
      return (void *)ptr;
    }

    if (memory_wrapper_init()) {
      return calloc_system(count, size);
    }

    TAU_MEMWRAP_STORE_REL(&bootstrapped, 1);
  }

  if (*memory_wrapper_disabled_flag()) {
    return calloc_system(count, size);
  } else {
    return Tau_calloc(count, size, TAU_MEMORY_UNKNOWN_FILE, TAU_MEMORY_UNKNOWN_LINE);
  }
}

/*********************************************************************
 * realloc
 ********************************************************************/

void * realloc_wrapper(void * ptr, size_t size)
{
  static int bootstrapped = 0;

  if (!TAU_MEMWRAP_LOAD_ACQ(&bootstrapped)) {
    TAU_RESOLVE_SYSTEM_FN(realloc_t, realloc_system, get_system_realloc);

    if (!TAU_MEMWRAP_LOAD_ACQ(&realloc_system)) {
      return bootstrap_alloc(0, size);
    }

    if (memory_wrapper_init()) {
      return realloc_system(ptr, size);
    }

    TAU_MEMWRAP_STORE_REL(&bootstrapped, 1);
  }

  if (*memory_wrapper_disabled_flag()) {
    if (ptr && TAU_MEMWRAP_LOAD_ACQ(&tau_memory_has_guarded_allocs) &&
        !Tau_global_getLightsOut()) {
      void * res = NULL;
      if (Tau_memory_realloc_if_guarded(ptr, size, &res)) {
        return res;
      }
    }
    return realloc_system(ptr, size);
  } else {
    return Tau_realloc(ptr, size, TAU_MEMORY_UNKNOWN_FILE, TAU_MEMORY_UNKNOWN_LINE);
  }
}

void * reallocarray_wrapper(void * ptr, size_t nmemb, size_t size)
{
  if (nmemb != 0 && size > ((size_t)-1) / nmemb) {
    errno = ENOMEM;
    return NULL;
  }
  return realloc_wrapper(ptr, nmemb * size);
}

#if defined(TAU_MEMORY_WRAPPER_DYNAMIC) && defined(__GLIBC__)
static malloc_usable_size_t malloc_usable_size_system = NULL;

size_t malloc_usable_size_wrapper(void * ptr)
{
  if (!ptr || is_bootstrap(ptr)) {
    return 0;
  }

  if (TAU_MEMWRAP_LOAD_ACQ(&tau_memory_has_guarded_allocs)) {
    size_t usable = 0;
    if (Tau_memory_usable_size_if_guarded(ptr, &usable)) {
      return usable;
    }
  }

  TAU_RESOLVE_SYSTEM_FN(malloc_usable_size_t, malloc_usable_size_system, get_system_malloc_usable_size);
  if (!TAU_MEMWRAP_LOAD_ACQ(&malloc_usable_size_system)) {
    return 0;
  }
  return malloc_usable_size_system(ptr);
}
#endif

/*********************************************************************
 * free
 ********************************************************************/

void free_wrapper(void * ptr)
{
  static int bootstrapped = 0;

  if (!ptr) {
    return;
  }

  if (!TAU_MEMWRAP_LOAD_ACQ(&bootstrapped)) {
    TAU_RESOLVE_SYSTEM_FN(free_t, free_system, get_system_free);

    if (!TAU_MEMWRAP_LOAD_ACQ(&free_system)) {
      bootstrap_free(ptr);
      return;
    }

    if (memory_wrapper_init()) {
      if (is_bootstrap(ptr)) {
        bootstrap_free(ptr);
      } else {
        free_system(ptr);
      }
      return;
    }

    TAU_MEMWRAP_STORE_REL(&bootstrapped, 1);
  }

  {
    memory_wrapper_tls_t * tls = memory_wrapper_tls_state();
    if (tls->disabled) {
      if (is_bootstrap(ptr)) {
        bootstrap_free(ptr);
      } else if (ptr == tls->active_free_check) {
        /* Re-entrant free(ptr) from glibc's _dl_update_slotinfo() while the
         * outer free_wrapper(ptr) is querying Tau_memory_is_tau_allocation();
         * the outer frame still owns freeing ptr. */
        return;
      } else if (!Tau_global_getLightsOut()) {
        if (!TAU_MEMWRAP_LOAD_ACQ(&tau_memory_has_guarded_allocs) ||
            !Tau_memory_free_if_guarded(ptr)) {
          free_system(ptr);
        }
      }
    } else {
      int is_tau;
      tls->active_free_check = ptr;
      is_tau = Tau_memory_is_tau_allocation(ptr);
      tls->active_free_check = NULL;
      if (is_tau) {
        Tau_free(ptr, TAU_MEMORY_UNKNOWN_FILE, TAU_MEMORY_UNKNOWN_LINE);
      } else if (is_bootstrap(ptr)) {
        bootstrap_free(ptr);
      } else {
        free_system(ptr);
      }
    }
  }
}


/*********************************************************************
 * memalign
 ********************************************************************/

void * memalign_wrapper(size_t alignment, size_t size)
{
  static int bootstrapped = 0;

  if (!TAU_MEMWRAP_LOAD_ACQ(&bootstrapped)) {
    TAU_RESOLVE_SYSTEM_FN(memalign_t, memalign_system, get_system_memalign);

    if (!TAU_MEMWRAP_LOAD_ACQ(&memalign_system)) {
      return bootstrap_alloc(0, size);
    }

    if (memory_wrapper_init()) {
      return memalign_system(alignment, size);
    }

    TAU_MEMWRAP_STORE_REL(&bootstrapped, 1);
  }

  if (*memory_wrapper_disabled_flag()) {
    return memalign_system(alignment, size);
  } else {
    return Tau_memalign(alignment, size, TAU_MEMORY_UNKNOWN_FILE, TAU_MEMORY_UNKNOWN_LINE);
  }
}

/*********************************************************************
 * posix_memalign
 ********************************************************************/

int posix_memalign_wrapper(void ** ptr, size_t alignment, size_t size)
{
  static int bootstrapped = 0;

  if (!TAU_MEMWRAP_LOAD_ACQ(&bootstrapped)) {
    TAU_RESOLVE_SYSTEM_FN(posix_memalign_t, posix_memalign_system, get_system_posix_memalign);

    if (!TAU_MEMWRAP_LOAD_ACQ(&posix_memalign_system)) {
      *ptr = bootstrap_alloc(0, size);
      return 0;
    }

    if (memory_wrapper_init()) {
      return posix_memalign_system(ptr, alignment, size);
    }

    TAU_MEMWRAP_STORE_REL(&bootstrapped, 1);
  }

  if (*memory_wrapper_disabled_flag()) {
    return posix_memalign_system(ptr, alignment, size);
  } else {
    return Tau_posix_memalign(ptr, alignment, size, TAU_MEMORY_UNKNOWN_FILE, TAU_MEMORY_UNKNOWN_LINE);
  }
}

/*********************************************************************
 * valloc
 ********************************************************************/

void * valloc_wrapper(size_t size)
{
  static int bootstrapped = 0;

  if (!TAU_MEMWRAP_LOAD_ACQ(&bootstrapped)) {
    TAU_RESOLVE_SYSTEM_FN(valloc_t, valloc_system, get_system_valloc);

    if (!TAU_MEMWRAP_LOAD_ACQ(&valloc_system)) {
      return bootstrap_alloc(PAGE_SIZE, size);
    }

    if (memory_wrapper_init()) {
      return valloc_system(size);
    }

    TAU_MEMWRAP_STORE_REL(&bootstrapped, 1);
  }

  if (*memory_wrapper_disabled_flag()) {
    return valloc_system(size);
  } else {
    return Tau_valloc(size, TAU_MEMORY_UNKNOWN_FILE, TAU_MEMORY_UNKNOWN_LINE);
  }
}

/*********************************************************************
 * pvalloc
 ********************************************************************/

void * pvalloc_wrapper(size_t size)
{
  static int bootstrapped = 0;

  if (!TAU_MEMWRAP_LOAD_ACQ(&bootstrapped)) {
    TAU_RESOLVE_SYSTEM_FN(pvalloc_t, pvalloc_system, get_system_pvalloc);

    if (!TAU_MEMWRAP_LOAD_ACQ(&pvalloc_system)) {
      size = (size + PAGE_SIZE-1) & ~(PAGE_SIZE-1);
      return bootstrap_alloc(PAGE_SIZE, size);
    }

    if (memory_wrapper_init()) {
      return pvalloc_system(size);
    }

    TAU_MEMWRAP_STORE_REL(&bootstrapped, 1);
  }

  if (*memory_wrapper_disabled_flag()) {
    return pvalloc_system(size);
  } else {
    return Tau_pvalloc(size, TAU_MEMORY_UNKNOWN_FILE, TAU_MEMORY_UNKNOWN_LINE);
  }
}

/*********************************************************************
 * puts
 * We need to wrap puts simply so we don't generate a false positive
 * on printf() statememts.  puts will allocate some memory to buffer
 * output, and TAU will report it as a leak otherwise.
 ********************************************************************/

int puts_wrapper(const char *s)
{
  static int bootstrapped = 0;

  if (!TAU_MEMWRAP_LOAD_ACQ(&bootstrapped)) {
    TAU_RESOLVE_SYSTEM_FN(puts_t, puts_system, get_system_puts);

    if (!TAU_MEMWRAP_LOAD_ACQ(&puts_system)) {
      return 0;
    }

    if (memory_wrapper_init()) {
      return puts_system(s);
    }

    TAU_MEMWRAP_STORE_REL(&bootstrapped, 1);
  }

  if (*memory_wrapper_disabled_flag()) {
    return puts_system(s);
  } else {
    int ret;
    memory_wrapper_disable();
    ret = puts_system(s);
    memory_wrapper_enable();
    return ret;
  }
}

/*********************************************************************
 * EOF
 ********************************************************************/
