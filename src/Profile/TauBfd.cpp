#ifdef TAU_BFD

#if (defined(TAU_BGP) || defined(TAU_BGQ)) && defined(TAU_XLC)
// *CWL* - This is required to handle the different prototype for
//         asprintf and vasprintf between gnu and xlc compilers
//         on the BGP.
#define HAVE_DECL_VASPRINTF 1
#define HAVE_DECL_ASPRINTF 1
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <atomic>
#include <vector>
#include <set>
#include <mutex>
#include <utility>

#include <TAU.h>
#include <Profile/TauBfd.h>
// Add these definitions because the Binutils comedians think all the world uses autotools
#ifndef PACKAGE
#define PACKAGE TAU
#endif
#ifndef PACKAGE_VERSION
#define PACKAGE_VERSION 2.25
#endif
#include <bfd.h>
#ifdef TAU_ELF_BFD
#include <elf-bfd.h>
#endif
#include <dirent.h>
#if defined(__linux__)
#include <link.h>
#include <sys/auxv.h>
#endif
#include <stdint.h>

#if defined(HAVE_GNU_DEMANGLE)
#define HAVE_DECL_BASENAME 1
#include <demangle.h>
#define DEFAULT_DEMANGLE_FLAGS DMGL_PARAMS | DMGL_ANSI | DMGL_VERBOSE | DMGL_TYPES
#if defined(__PGI) && defined(DMGL_ARM)
#define DEMANGLE_FLAGS DEFAULT_DEMANGLE_FLAGS | DMGL_ARM
#else
#define DEMANGLE_FLAGS DEFAULT_DEMANGLE_FLAGS
#endif // __PGI
#endif // HAVE_GNU_DEMANGLE

#if (defined(TAU_BGP) || defined(TAU_BGQ))
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif /* _GNU_SOURCE */
#include <link.h>
#endif /* TAU_BGP || TAU_BGQ */

#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

#if defined(TAU_WINDOWS) && defined(TAU_MINGW)
#include <windows.h>
#include <psapi.h>
#endif

#ifdef TAU_ELF_BFD
#include <elf-bfd.h>
#endif

#ifdef TAU_DWARF
#include <sys/types.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#include <limits.h>
#include <dwarf.h>
#include <libdwarf.h>
#ifdef DW_LIBDWARF_VERSION
#define TAU_USE_NEW_LIBDWARF
#endif
#endif

/* When BFD 2.34 was released, some API calls were replaced. */
#if !defined(bfd_get_section)
#define TAU_BFD_GET_SECTION_FLAGS(_abfd, _section) bfd_section_flags(_section)
#define TAU_BFD_GET_SECTION_VMA(_abfd, _section) bfd_section_vma(_section)
#define TAU_BFD_GET_SECTION_SIZE(_section) bfd_section_size(_section)
#define TAU_BFD_GET_SECTION(_symbol) bfd_asymbol_section(_symbol)
#else
#define TAU_BFD_GET_SECTION_FLAGS(_abfd, _section) bfd_get_section_flags(_abfd, _section)
#define TAU_BFD_GET_SECTION_VMA(_abfd, _section) bfd_get_section_vma(_abfd, _section)
#define TAU_BFD_GET_SECTION_SIZE(_section) bfd_get_section_size(_section)
#define TAU_BFD_GET_SECTION(_symbol) bfd_get_section(_symbol)
#endif

using namespace std;

// Lock ordering invariant:
//   dynamic loader lock < memory/IO wrappers < LockDB / LockEnv < tau_bfd_unit_mutex
//
// tau_bfd_unit_mutex is a leaf mutex protecting ThebfdUnits(), default-unit
// initialization, per-unit address maps/modules, and non-thread-safe libbfd
// calls. Code holding this mutex must NOT acquire LockDB/LockEnv, invoke
// dynamic-loader APIs (such as dl_iterate_phdr on Linux), invoke external
// callbacks, or re-enter TAU's memory/IO wrappers (public entry points guard
// with TauInternalFunctionGuard before locking).
static std::mutex tau_bfd_unit_mutex;
static std::atomic<tau_bfd_handle_t> defaultBfdHandle(TAU_BFD_NULL_HANDLE);

static char const * Tau_bfd_internal_getExecutablePath();

struct TauBfdModule
{
  TauBfdModule(const std::string & n = "") :
      bfdImage(NULL), syms(NULL), nr_all_syms(0), dynamic(false), bfdOpen(false),
      loadAttempted(false), lastResolveFailed(false), processCode(TAU_BFD_SYMTAB_NOT_LOADED), textOffset(0),
      functionLinesLoaded(false), name(n)
  { }

  ~TauBfdModule() {
    if (bfdImage && bfdOpen)
      bfd_close(bfdImage);
    free(syms);
	syms = NULL;
  }

#ifdef TAU_INTEL12
  // Meant for consumption by the Intel12 workaround only.
  void markLastResult(bool success) {
    lastResolveFailed = !success;
  }
#endif

  bool loadSymbolTable(char const * path)
  {
#ifdef TAU_INTEL12
    // Nasty hack because Intel 12 is broken with Bfd 2.2x and
    //   requires a complete reset of BFD. The latter's internals
    //   becomes corrupted on a bad address from Intel 12 binaries.
    if (lastResolveFailed) {
      bfd_init();
      bfdOpen = false;
      loadAttempted = false;
    }
#endif /* TAU_INTEL12 */

    // The symbol table is already loaded, or loading it already failed.
    if (loadAttempted) return bfdOpen;
    loadAttempted = true;

    Tau_bfd_initializeBfd();

    if (!(bfdImage = bfd_openr(path, 0))) {
      TAU_VERBOSE("loadSymbolTable: Failed to open [%s]\n", path);
      return loadFailed();
    }

#if defined(BFD_DECOMPRESS)
    // Decompress sections
    bfdImage->flags |= BFD_DECOMPRESS;
#endif

    if (!bfd_check_format(bfdImage, bfd_object)) {
      TAU_VERBOSE("loadSymbolTable: bfd format check failed [%s]\n", path);
      return loadFailed();
    }

    char **matching;
    if (!bfd_check_format_matches(bfdImage, bfd_object, &matching)) {
      TAU_VERBOSE("loadSymbolTable: bfd format mismatch [%s]\n", path);
      if (bfd_get_error() == bfd_error_file_ambiguously_recognized) {
        TAU_VERBOSE("loadSymbolTable: Matching formats:");
        for (char ** p = matching; *p; ++p) {
          TAU_VERBOSE(" %s", *p);
        }
        TAU_VERBOSE("\n");
      }
      free(matching);
    }

    if (!(bfd_get_file_flags(bfdImage) & HAS_SYMS)) {
      TAU_VERBOSE("loadSymbolTable: bfd has no symbols [%s]\n", path);
      return loadFailed();
    }

    // Prefer the full symbol table. A stripped library doesn't have one, but 
    // bfd_get_symtab_upper_bound still reports room for NULL, so just testing
    // the size doesn't work. Instead, check symbol count.
    // With dynamic symbols, bfd_find_nearest_line finds the library's separate debug
    // file through its build ID.
    long count = 0;
    long size = bfd_get_symtab_upper_bound(bfdImage);
    if (size > 0) {
      syms = (asymbol **)malloc(size);
      count = bfd_canonicalize_symtab(bfdImage, syms);
    }
    if (count <= 0) {
      TAU_VERBOSE("loadSymbolTable: No symbol table; retrying with dynamic symbols [%s]\n", path);
      free(syms);
      syms = NULL;
      dynamic = true;
      size = bfd_get_dynamic_symtab_upper_bound(bfdImage);
      if (size > 0) {
        syms = (asymbol **)malloc(size);
        count = bfd_canonicalize_dynamic_symtab(bfdImage, syms);
      }
    }
    if (count <= 0) {
      TAU_VERBOSE("loadSymbolTable: Cannot read any symbols [%s]\n", path);
      return loadFailed();
    }
    nr_all_syms = count;
    bfdOpen = true;

    TAU_VERBOSE("loadSymbolTable: %s contains %ld canonical %ssymbols\n", path, count,
        dynamic ? "dynamic " : "");

#ifdef TAU_ELF_BFD
    // Get text offset
    if (bfd_get_flavour(bfdImage) == bfd_target_elf_flavour) {
      Elf_Internal_Phdr * elf_pheader = elf_tdata(bfdImage)->phdr;
      if(elf_pheader != NULL) {
        unsigned int num_segments = elf_elfheader(bfdImage)->e_phnum;
        for(unsigned int i = 0; i < num_segments; i++, elf_pheader++) {
          if(elf_pheader->p_type != PT_LOAD) {
            // Only care about LOAD segments
            continue;
          }
          if((elf_pheader->p_flags & PF_R) == 0) {
            // Only care about executable segments
            continue;
          }
          if((elf_pheader->p_flags & PF_X) == 0) {
            // Only care about executable segments
            continue;
          }
          textOffset = elf_pheader->p_vaddr - elf_pheader->p_offset;
          break;
        }
      }
    }
#endif

    return bfdOpen;
  }

  // Release whatever a failed load acquired.
  bool loadFailed()
  {
    if (bfdImage) {
      bfd_close(bfdImage);
      bfdImage = NULL;
    }
    free(syms);
    syms = NULL;
    nr_all_syms = 0;
    return (bfdOpen = false);
  }

  bfd *bfdImage;
  asymbol **syms;
  size_t nr_all_syms;
  bool dynamic;

  // For EBS book-keeping
  bool bfdOpen;    // once open, symtabs are loaded and never released
  bool loadAttempted;
  bool lastResolveFailed;

  // Remember the result of the last process to avoid reprocessing
  int processCode;

  // The virtual offset at which the text segment is loaded
  bfd_vma textOffset;

  // Declaration line of each function defined in this modul.,
  bool functionLinesLoaded;
  std::map<std::string, int> functionLines;

  std::string name;
};

struct TauBfdUnit
{
  TauBfdUnit() : objopen_counter(-1), executableLoadBias(0), executableLoadBiasKnown(false) {
    executablePath = Tau_bfd_internal_getExecutablePath();
    executableModule = new TauBfdModule;
    executableModule->name = std::string(Tau_bfd_internal_getExecutablePath());
  }

  void ClearMaps() {
    for (size_t i = 0; i < addressMaps.size(); ++i) {
      if (addressMaps[i]) {
        delete addressMaps[i];
      }
    }
    addressMaps.clear();
    for (size_t i = 0; i < retiredAddressMaps.size(); ++i) {
      if (retiredAddressMaps[i]) {
        delete retiredAddressMaps[i];
      }
    }
    retiredAddressMaps.clear();
  }

  void ClearModules() {
    for (size_t i = 0; i < modules.size(); ++i) {
      delete modules[i];
    }
    modules.clear();
    for (size_t i = 0; i < retiredModules.size(); ++i) {
      delete retiredModules[i];
    }
    retiredModules.clear();
  }

  int objopen_counter;
  char const * executablePath;
  TauBfdModule * executableModule;

  // Runtime load address minus link-time address of the main executable.
  // Zero for a non-PIE executable. See Tau_bfd_internal_getExecutableLoadBias()
  unsigned long executableLoadBias;
  bool executableLoadBiasKnown;

  vector<TauBfdAddrMap*> addressMaps;
  vector<TauBfdModule*> modules;
  // Replaced maps/modules are retained until teardown so TauBfdInfo and
  // TauBfdAddrMap pointers returned to callers remain valid across refreshes.
  vector<TauBfdAddrMap*> retiredAddressMaps;
  vector<TauBfdModule*> retiredModules;
};

struct LocateAddressData
{
  LocateAddressData(TauBfdModule * _module, TauBfdInfo & _info) :
      found(false), module(_module), info(_info)
  { }

  bool found;
  TauBfdModule * module;
  TauBfdInfo & info;
};

// Internal function prototypes
static bool Tau_bfd_checkHandleLocked(tau_bfd_handle_t handle);
static tau_bfd_handle_t Tau_bfd_registerUnitLocked();
static void Tau_bfd_updateAddressMapsLocked(TauBfdUnit *unit);
static bool Tau_bfd_internal_loadSymTab(TauBfdUnit *unit, int moduleIndex);
static bool Tau_bfd_internal_loadExecSymTab(TauBfdUnit *unit);
static int Tau_bfd_internal_getModuleIndex(TauBfdUnit *unit, unsigned long probe_addr);
static TauBfdModule * Tau_bfd_internal_getModuleFromIdx(TauBfdUnit *unit, int moduleIndex);
static void Tau_bfd_internal_locateAddress(bfd *bfdptr, asection *section, void *data ATTRIBUTE_UNUSED);
static void Tau_bfd_internal_updateProcSelfMaps(vector<TauBfdAddrMap*> & maps);

#if (defined(TAU_BGP) || defined(TAU_BGQ))
static void Tau_bfd_internal_updateBGPMaps(vector<TauBfdAddrMap*> & maps);
#endif /* TAU_BGP || TAU_BGQ */

//////////////////////////////////////////////////////////////////////
// Instead of using a global var., use static inside a function  to
// ensure that non-local static variables are initialised before being
// used (Ref: Scott Meyers, Item 47 Eff. C++).
//////////////////////////////////////////////////////////////////////
struct bfd_unit_vector_t : public std::vector<TauBfdUnit*>
{
  bfd_unit_vector_t() {}
  virtual ~bfd_unit_vector_t() {
  //Wait! We might not be done! Unbelieveable as it may seem, this object
  //could (and does sometimes) get destroyed BEFORE we have resolved the addresses. Bummer.
  Tau_destructor_trigger();
  }
};

static bfd_unit_vector_t & ThebfdUnits(void)
{
  // BFD units (e.g. executables and their dynamic libraries)
  static bfd_unit_vector_t internal_bfd_units;
  return internal_bfd_units;
}

extern "C" void Tau_profile_exit_all_threads(void);

void Tau_delete_bfd_units() {
  // Finalize all threads before acquiring tau_bfd_unit_mutex; thread exit
  // may acquire LockDB and resolve symbols.
  Tau_profile_exit_all_threads();

  TauInternalFunctionGuard protects_this_function;
  std::lock_guard<std::mutex> lck(tau_bfd_unit_mutex);
  static bool deleted = false;
  if (!deleted) {
    deleted = true;
    defaultBfdHandle.store(TAU_BFD_NULL_HANDLE, std::memory_order_release);
    bfd_unit_vector_t & units = ThebfdUnits();
    for (std::vector<TauBfdUnit*>::iterator it = units.begin();
         it != units.end(); ++it) {
      TauBfdUnit * unit = *it;
      if (unit) {
        unit->ClearMaps();
        unit->ClearModules();
        delete unit->executableModule;
        delete unit;
      }
    }
    units.clear();
  }
}

typedef int * (*objopen_counter_t)(void);
static std::atomic<objopen_counter_t> objopen_counter(NULL);

int get_objopen_counter(void)
{
  objopen_counter_t counter_fn = objopen_counter.load(std::memory_order_acquire);
  if (counter_fn) {
    return *(counter_fn());
  }
  return 0;
}

void set_objopen_counter(int value)
{
  objopen_counter_t counter_fn = objopen_counter.load(std::memory_order_acquire);
  if (counter_fn) {
    *(counter_fn()) = value;
  }
}

extern "C"
void Tau_bfd_register_objopen_counter(objopen_counter_t handle)
{
  objopen_counter.store(handle, std::memory_order_release);
}

#if defined(__linux__) && !defined(TAU_BGP) && !defined(TAU_BGQ)
static bool Tau_bfd_internal_exec_bias_from_auxv(unsigned long & bias)
{
  const ElfW(Phdr) * phdr = (const ElfW(Phdr) *)getauxval(AT_PHDR);
  unsigned long phnum = getauxval(AT_PHNUM);
  if (!phdr || !phnum) {
    return false;
  }
  for (unsigned long i = 0; i < phnum; ++i) {
    if (phdr[i].p_type == PT_PHDR) {
      bias = (unsigned long)phdr - (unsigned long)phdr[i].p_vaddr;
      return true;
    }
  }
  return false;
}
#endif

// Returns the executable's load bias, computing it on the first call.
// Uses the auxiliary vector rather than dl_iterate_phdr so callers holding
// LockDB/tau_bfd_unit_mutex never acquire glibc's dynamic loader lock.
static unsigned long Tau_bfd_internal_getExecutableLoadBias(TauBfdUnit * unit)
{
  if (unit->executableLoadBiasKnown) {
    return unit->executableLoadBias;
  }
  unsigned long bias = 0;
#if defined(__linux__) && !defined(TAU_BGP) && !defined(TAU_BGQ)
  if (!Tau_bfd_internal_exec_bias_from_auxv(bias)) {
    bias = 0;
    TAU_VERBOSE("TAU_BFD: could not determine executable load bias; assuming 0\n");
  }
  TAU_VERBOSE("TAU_BFD: executable load bias is 0x%lx\n", bias);
#endif
  unit->executableLoadBias = bias;
  unit->executableLoadBiasKnown = true;
  return bias;
}

//
// Main interface functions
//


void Tau_bfd_initializeBfd()
{
  static std::once_flag bfdInitOnce;
  std::call_once(bfdInitOnce, []() {
    bfd_init();
  });
}

static tau_bfd_handle_t Tau_bfd_registerUnitLocked()
{
  tau_bfd_handle_t ret = ThebfdUnits().size();
  TauBfdUnit * unit = new TauBfdUnit;
  ThebfdUnits().push_back(unit);

  TAU_VERBOSE("Tau_bfd_registerUnit: Unit %d registered and initialized\n", ret);

  // Initialize the first address maps for the unit.
  Tau_bfd_updateAddressMapsLocked(unit);

  return ret;
}

tau_bfd_handle_t Tau_bfd_registerUnit()
{
  TauInternalFunctionGuard protects_this_function;
  // Serialise with Tau_bfd_resolveBfdInfo: push_back may reallocate the vector
  // buffer, which races with concurrent reads of ThebfdUnits()[handle] there.
  std::lock_guard<std::mutex> lck(tau_bfd_unit_mutex);
  return Tau_bfd_registerUnitLocked();
}

// Returns the process-wide default BFD unit handle, initialising it on the
// first call.  All TAU subsystems should use this instead of calling
// Tau_bfd_registerUnit() directly, to avoid creating redundant units.
tau_bfd_handle_t Tau_bfd_getDefaultUnit()
{
  tau_bfd_handle_t handle = defaultBfdHandle.load(std::memory_order_acquire);
  if (handle == TAU_BFD_NULL_HANDLE) {
    TauInternalFunctionGuard protects_this_function;
    std::lock_guard<std::mutex> lck(tau_bfd_unit_mutex);
    handle = defaultBfdHandle.load(std::memory_order_relaxed);
    if (handle == TAU_BFD_NULL_HANDLE) {
      handle = Tau_bfd_registerUnitLocked();
      defaultBfdHandle.store(handle, std::memory_order_release);
    }
  }
  return handle;
}

static bool Tau_bfd_checkHandleLocked(tau_bfd_handle_t handle)
{
  if (handle == TAU_BFD_NULL_HANDLE) {
    TAU_VERBOSE("TauBfd: Warning - attempt to use uninitialized BFD handle\n");
    return false;
  }
  // cast to unsigned to prevent compiler warnings
  if (handle < 0 || (unsigned int)(handle) >= ThebfdUnits().size()) {
    TAU_VERBOSE("TauBfd: Warning - invalid BFD unit handle %d, max value %d\n", handle, ThebfdUnits().size());
    return false;
  }
  return true;
}

bool Tau_bfd_checkHandle(tau_bfd_handle_t handle)
{
  std::lock_guard<std::mutex> lck(tau_bfd_unit_mutex);
  return Tau_bfd_checkHandleLocked(handle);
}

static void Tau_bfd_internal_updateProcSelfMaps(vector<TauBfdAddrMap*> & maps)
{
  // *CWL* - This is important! We DO NOT want to use /proc/self/maps on
  //         the BGP because the information acquired comes from the I/O nodes
  //         and not the compute nodes. You could end up with an overlapping
  //         range for address resolution if used!
#if (defined (TAU_BGP) || defined(TAU_BGQ) || (TAU_WINDOWS))
  (void)maps;
  /* do nothing */
  // *JCL* - Windows has no /proc filesystem, so don't try to use it
#else

  // Note: Linux systems only.
  FILE * mapsfile = fopen("/proc/self/maps", "r");
  if(!mapsfile) {
    TAU_VERBOSE("Tau_bfd_internal_updateProcSelfMaps: Warning - /proc/self/maps could not be opened.\n");
    return;
  }

  char line[4096];
  // count is used for TAU_VERBOSE only
  int count = 0;
  while (fgets(line, sizeof(line), mapsfile) != NULL) {
    unsigned long start, end, offset;
    char module[4096];
    char perms[5];
    module[0] = 0;

    if (sscanf(line, "%lx-%lx %4s %lx %*s %*u %4095[^\n]",
        &start, &end, perms, &offset, module) >= 5) {
      if (*module && ((strcmp(perms, "r-xp") == 0) ||
              (strcmp(perms, "rwxp") == 0)))
      {
        TAU_VERBOSE("[%d] Module: %s, %p-%p (%d)\n",
            count++, module, start, end, offset);
        maps.push_back(new TauBfdAddrMap(start, end, offset, module));
      }
    }
  }
  fclose(mapsfile);

#endif /* TAU_BGP || TAU_BGQ || TAU_WINDOWS */
}

#if (defined(TAU_BGP) || defined(TAU_BGQ))
static int Tau_bfd_internal_BGP_dl_iter_callback(struct dl_phdr_info * info, size_t size, void * data)
{
  if (strlen(info->dlpi_name) == 0) {
    TAU_VERBOSE("Tau_bfd_internal_BGP_dl_iter_callback: Nameless module. Ignored.\n");
    return 0;
  }
  TAU_VERBOSE("Tau_bfd_internal_BGP_dl_iter_callback: Processing module [%s]\n", info->dlpi_name);

  vector<TauBfdAddrMap*> * maps = (vector<TauBfdAddrMap*> *)data;

  // assuming the max of the physical addresses of each segment added to the
  // memory size yields the end of the address range.
  unsigned long max_addr = 0;
  for (int j = 0; j < info->dlpi_phnum; j++) {
    unsigned long local_max = (unsigned long)info->dlpi_phdr[j].p_paddr + (unsigned long)info->dlpi_phdr[j].p_memsz;
    if (local_max > max_addr) {
      max_addr = local_max;
    }
  }
  unsigned long start = (unsigned long)info->dlpi_addr;
  TauBfdAddrMap * map = new TauBfdAddrMap(start, start + max_addr, 0, info->dlpi_name);
  TAU_VERBOSE("BG Module: %s, %p-%p (%d)\n", map->name, map->start, map->end, map->offset);
  maps->push_back(map);
  return 0;
}

static void Tau_bfd_internal_updateBGPMaps(vector<TauBfdAddrMap*> & maps)
{
  dl_iterate_phdr(Tau_bfd_internal_BGP_dl_iter_callback, (void *)&maps);
}
#endif /* TAU_BGP || TAU_BGQ */

#if defined(TAU_WINDOWS) && defined(TAU_MINGW)
// Executables compiled by MinGW are strange beasts in that
// they use GNU debugger symbols, but are Windows executables.
// BFD support for windows is incomplete (e.g. dl_iterate_phdr
// is not implemented and probably never will be), so we must
// use the Windows API to walk through the PE imports directory
// to discover our external modules (e.g. DLLs).  However, we
// still need BFD to parse the GNU debugger symbols.  In fact,
// the DEBUG PE header of an executable produced by MinGW is
// just an empty table.
static void Tau_bfd_internal_updateWindowsMaps(vector<TauBfdAddrMap*> & maps)
{

  // Use Windows Process API to find modules
  // This is preferable to walking the PE file headers with
  // Windows API calls because it provides a more complete
  // and accurate picture of the process memory layout, and
  // memory addresses aren't truncated on 64-bit Windows.

  HMODULE hMod[1024];// Handles for each module
  HANDLE hProc;// A handle on the current process
  DWORD cbNeeded;// Bytes needed to store all handles
  MODULEINFO modInfo;// Information about a module
  int count = 0;// for TAU_VERBOSE only

  // Get the process handle
  hProc = OpenProcess(PROCESS_QUERY_INFORMATION | PROCESS_VM_READ,
      FALSE, GetCurrentProcessId());
  if (hProc == NULL) {
    TAU_VERBOSE("Tau_bfd_internal_updateWindowsMaps: Cannot get process handle.\n");
    return;
  }

  // Get handles on all modules in this process
  if (EnumProcessModules(hProc, hMod, sizeof(hMod), &cbNeeded) == 0) {
    TAU_VERBOSE("Tau_bfd_internal_updateWindowsMaps: Cannot enumerate process modules.\n");
    CloseHandle(hProc);
    return;
  }

  // Calculate number of handles enumerated
  size_t const nModHandle = cbNeeded / sizeof(HMODULE);

  // Iterate over module handles
  for(size_t i=0; i<nModHandle; ++i) {

    // Get the module information structure
    if(GetModuleInformation(hProc, hMod[i], &modInfo, sizeof(modInfo)) == 0) {
      TAU_VERBOSE("Tau_bfd_internal_updateWindowsMaps: Cannot get module info (handle 0x%x).\n", hMod[i]);
      continue;
    }

    // Create a new BFD map for this module
    TauBfdAddrMap * map = new TauBfdAddrMap;
    map->start = Tau_convert_ptr_to_unsigned_long(modInfo.lpBaseOfDll);
    map->end = map->start + modInfo.SizeOfImage;
    map->offset = 0;

    // Get the full module path name for the map
    if(GetModuleFileNameEx(hProc, hMod[i], map->name, sizeof(map->name)) == 0) {
      TAU_VERBOSE("Tau_bfd_internal_updateWindowsMaps: Cannot get absolute path to module (handle 0x%x).\n", hMod[i]);
      delete map;
      continue;
    }

    TAU_VERBOSE("[%d] Module: %s, %p-%p (%d)\n", count++, map->name, map->start, map->end, map->offset);

    maps.push_back(map);
  }

  // Release the process handle
  CloseHandle(hProc);
}
#endif /* TAU_WINDOWS && TAU_MINGW */

// Refresh addressMaps/modules while preserving unchanged entries and retiring
// removed ones so pointers previously returned in TauBfdInfo/TauBfdAddrMap
// remain valid until Tau_delete_bfd_units().
static void Tau_bfd_updateAddressMapsLocked(TauBfdUnit * unit)
{
  vector<TauBfdAddrMap*> scannedMaps;

#if defined(TAU_BGP) || defined(TAU_BGQ)
  Tau_bfd_internal_updateBGPMaps(scannedMaps);
#elif defined(TAU_WINDOWS) && defined(TAU_MINGW)
  Tau_bfd_internal_updateWindowsMaps(scannedMaps);
#else
  Tau_bfd_internal_updateProcSelfMaps(scannedMaps);
#endif

  vector<bool> reused(unit->addressMaps.size(), false);
  vector<TauBfdAddrMap*> nextMaps;
  vector<TauBfdModule*> nextModules;
  nextMaps.reserve(scannedMaps.size());
  nextModules.reserve(scannedMaps.size());

  for (size_t i = 0; i < scannedMaps.size(); ++i) {
    TauBfdAddrMap * cand = scannedMaps[i];
    size_t matchIdx = unit->addressMaps.size();
    for (size_t j = 0; j < unit->addressMaps.size(); ++j) {
      if (reused[j]) continue;
      TauBfdAddrMap * old = unit->addressMaps[j];
      if (old && old->start == cand->start && old->end == cand->end &&
          old->offset == cand->offset && strcmp(old->name, cand->name) == 0) {
        matchIdx = j;
        break;
      }
    }
    if (matchIdx < unit->addressMaps.size()) {
      reused[matchIdx] = true;
      nextMaps.push_back(unit->addressMaps[matchIdx]);
      nextModules.push_back(unit->modules[matchIdx]);
      delete cand;
    } else {
      nextMaps.push_back(cand);
      nextModules.push_back(new TauBfdModule(std::string(cand->name)));
    }
  }

  for (size_t j = 0; j < unit->addressMaps.size(); ++j) {
    if (!reused[j]) {
      unit->retiredAddressMaps.push_back(unit->addressMaps[j]);
      unit->retiredModules.push_back(unit->modules[j]);
    }
  }

  unit->addressMaps.swap(nextMaps);
  unit->modules.swap(nextModules);
  unit->objopen_counter = get_objopen_counter();

  TAU_VERBOSE("Tau_bfd_updateAddressMaps: %d modules discovered\n", unit->modules.size());
}

void Tau_bfd_updateAddressMaps(tau_bfd_handle_t handle)
{
  TauInternalFunctionGuard protects_this_function;
  std::lock_guard<std::mutex> lck(tau_bfd_unit_mutex);
  if (!Tau_bfd_checkHandleLocked(handle)) return;
  Tau_bfd_updateAddressMapsLocked(ThebfdUnits()[handle]);
}

vector<TauBfdAddrMap*> const & Tau_bfd_getAddressMaps(tau_bfd_handle_t handle)
{
  static vector<TauBfdAddrMap*> emptyMaps;
  std::lock_guard<std::mutex> lck(tau_bfd_unit_mutex);
  if (!Tau_bfd_checkHandleLocked(handle)) {
    return emptyMaps;
  }
  return ThebfdUnits()[handle]->addressMaps;
}

tau_bfd_module_handle_t Tau_bfd_getModuleHandle(tau_bfd_handle_t handle, unsigned long probeAddr)
{
  TauInternalFunctionGuard protects_this_function;
  std::lock_guard<std::mutex> lck(tau_bfd_unit_mutex);
  if (!Tau_bfd_checkHandleLocked(handle)) {
    return TAU_BFD_INVALID_MODULE;
  }
  TauBfdUnit *unit = ThebfdUnits()[handle];

  int matchingIdx = Tau_bfd_internal_getModuleIndex(unit, probeAddr);
  if (matchingIdx == -1 && objopen_counter.load(std::memory_order_acquire) == NULL) {
    Tau_bfd_updateAddressMapsLocked(unit);
    matchingIdx = Tau_bfd_internal_getModuleIndex(unit, probeAddr);
  }
  if (matchingIdx != -1) {
    return (tau_bfd_module_handle_t)matchingIdx;
  }
  return TAU_BFD_NULL_MODULE_HANDLE;
}

TauBfdAddrMap const * Tau_bfd_getAddressMap(tau_bfd_handle_t handle, unsigned long probe_addr)
{
  TauInternalFunctionGuard protects_this_function;
  std::lock_guard<std::mutex> lck(tau_bfd_unit_mutex);
  if (!Tau_bfd_checkHandleLocked(handle)) {
    return NULL;
  }

  TauBfdUnit *unit = ThebfdUnits()[handle];
  int matchingIdx = Tau_bfd_internal_getModuleIndex(unit, probe_addr);
  if (matchingIdx == -1 && objopen_counter.load(std::memory_order_acquire) == NULL) {
    Tau_bfd_updateAddressMapsLocked(unit);
    matchingIdx = Tau_bfd_internal_getModuleIndex(unit, probe_addr);
  }
  if (matchingIdx == -1) {
    return NULL;
  }

  return unit->addressMaps[matchingIdx];
}

static char const * Tau_bfd_internal_tryDemangle(bfd * bfdImage, char const * funcname)
{
  char const * demangled = NULL;
#if defined(HAVE_GNU_DEMANGLE)
  if (funcname && bfdImage) {
    // Some compilers prepend .text. to the symbol name
    if (strncmp(funcname, ".text.", 6) == 0) {
      funcname += 6;
    }

    // Sampling sometimes gives the names as a long branch offset
    char const * substr = strstr(funcname, ".long_branch_r2off.");
    if (substr) {
      char * tmp = strdup(substr+19);
      // Trim offset address from end of name
      char * p = tmp + strlen(tmp) - 1;
      while (p != tmp && isdigit(*p)) --p;
      if (*p == '+') *p = '\0';
      demangled = bfd_demangle(bfdImage, tmp, DEMANGLE_FLAGS);
      free(tmp);
    } else {
      demangled = bfd_demangle(bfdImage, funcname, DEMANGLE_FLAGS);
    }
  }
#endif
  if (demangled) return demangled;
  return funcname;
}

static unsigned long getProbeAddr(bfd * bfdImage, unsigned long pc) {
#if TAU_BFD >= 022300
  if (bfd_get_flavour(bfdImage) == bfd_target_elf_flavour) {
    const struct elf_backend_data * bed = get_elf_backend_data(bfdImage);
    bfd_vma sign = (bfd_vma) 1 << (bed->s->arch_size - 1);
    pc &= (sign << 1) - 1;
    if (bed->sign_extend_vma) {
      pc = (pc ^ sign) - sign;
    }
  }
#endif
  return pc;
}

#ifdef TAU_ELF_BFD
static bool Tau_bfd_internal_dynamicNameContains(TauBfdModule * module, char const * funcname,
    unsigned long addr)
{
  if (!module->dynamic || bfd_get_flavour(module->bfdImage) != bfd_target_elf_flavour) {
    return true;
  }
  size_t len = strlen(funcname);
  bool exported = false;
  for (asymbol ** s = module->syms; *s; s++) {
    asymbol * sym = *s;
    // Exported functions, including IFUNC resolvers such as libc's strcmp and memcpy.
    if (!(sym->flags & (BSF_FUNCTION | BSF_GNU_INDIRECT_FUNCTION))) continue;
    // Dynamic symbol names may carry a version suffix (name@VERSION or name@@VERSION).
    char const * name = bfd_asymbol_name(sym);
    if (strncmp(name, funcname, len) != 0 || (name[len] != '\0' && name[len] != '@')) continue;
    exported = true;
    bfd_vma start = bfd_asymbol_value(sym);
    bfd_vma size = ((elf_symbol_type *)sym)->internal_elf_sym.st_size;
    if (addr >= start && addr < start + size) {
      return true;
    }
  }
  return !exported;
}
#endif /* TAU_ELF_BFD */

// Probe for BFD information given a single address.
bool Tau_bfd_resolveBfdInfo(tau_bfd_handle_t handle, unsigned long probeAddr, TauBfdInfo & info)
{
  // Suppress memory/IO interposition before taking tau_bfd_unit_mutex so
  // libbfd and /proc/self/maps operations never re-enter TAU wrappers.
  TauInternalFunctionGuard protects_this_function;

  // BFD is not thread safe, and we call this function from lots of places.
  // tau_bfd_unit_mutex is a leaf mutex that serialises unit registration,
  // map refreshes, and symbol lookups without acquiring LockDB or loader locks.
  std::lock_guard<std::mutex> lck (tau_bfd_unit_mutex);

  if (!TauEnv_get_bfd_lookup() || !Tau_bfd_checkHandleLocked(handle)) {
    info.secure(probeAddr);
    return false;
  }

  TauBfdUnit * unit = ThebfdUnits()[handle];
  if (unit == NULL) {
      return false;
  }

  bool hasExternalCounter = (objopen_counter.load(std::memory_order_acquire) != NULL);
  bool refreshedThisCall = false;
  if (hasExternalCounter && unit->objopen_counter != get_objopen_counter()) {
    Tau_bfd_updateAddressMapsLocked(unit);
    refreshedThisCall = true;
  }

  // Discover if we are searching in the executable or a module.
  // Without dl_auditor, refresh /proc/self/maps lazily on a miss so newly
  // dlopen'd libraries are found without calling dl_iterate_phdr.
  int matchingIdx = Tau_bfd_internal_getModuleIndex(unit, probeAddr);
  if (matchingIdx == -1 && !hasExternalCounter && !refreshedThisCall) {
    Tau_bfd_updateAddressMapsLocked(unit);
    refreshedThisCall = true;
    matchingIdx = Tau_bfd_internal_getModuleIndex(unit, probeAddr);
  }

  for (int attempt = 0; attempt < 2; ++attempt) {
    TauBfdModule * module;
    unsigned long addr0;
    unsigned long addr1;
    unsigned long addr2;

    // initialize this so we can check it later
    info.lineno = 0;

    if (matchingIdx != -1) {
      if (!Tau_bfd_internal_loadSymTab(unit, matchingIdx)) {
        info.secure(probeAddr);
        return false;
      }
      module = Tau_bfd_internal_getModuleFromIdx(unit, matchingIdx);

      // Calculate search addresses for module search
#if (defined(TAU_WINDOWS) && defined(TAU_MINGW)) || defined(TAU_BGP) || defined(TAU_BGQ)
      addr0 = probeAddr;
      addr1 = probeAddr - unit->addressMaps[matchingIdx]->start;
      addr2 = addr1 + module->textOffset;
#else
      addr0 = probeAddr;
      // Compute the link-time VMA from /proc/self/maps. A PT_LOAD segment maps
      // file offset p_offset at load_bias + p_vaddr, so:
      //   start - offset = load_bias + (p_vaddr - p_offset) = load_bias + textOffset.
      // Try the textOffset-adjusted VMA first; when p_vaddr != p_offset (e.g.,
      // lld / amdclang++ shared libraries), trying the unadjusted address first
      // matches an earlier instruction in .text and masks the true symbol.
      unsigned long fileRelAddr =
          probeAddr - (unit->addressMaps[matchingIdx]->start - unit->addressMaps[matchingIdx]->offset);
      addr1 = fileRelAddr + module->textOffset;
      addr2 = fileRelAddr;
#endif
    } else {
      if (!Tau_bfd_internal_loadExecSymTab(unit)) {
        info.secure(probeAddr);
        return false;
      }
      module = unit->executableModule;

      // No mapping contains the address; assume it is in the executable. 
      // Try the address as-is, then rebased by the load bias (PIE).
      unsigned long bias = Tau_bfd_internal_getExecutableLoadBias(unit);
      addr0 = probeAddr;
      addr1 = bias ? probeAddr - bias : 0;
      addr2 = 0;
    }

    // Search BFD sections for address
    bool searchedExecutable = false;
    info.probeAddr = getProbeAddr(module->bfdImage, addr0);
    LocateAddressData data(module, info);
    bfd_map_over_sections(module->bfdImage, Tau_bfd_internal_locateAddress, &data);

    // If the data wasn't found where we expected, try a few more addresses
    if (!data.found) {
      // Try the second address
      if (addr1 && addr0 != addr1) {
        info.probeAddr = getProbeAddr(module->bfdImage, addr1);
        bfd_map_over_sections(module->bfdImage, Tau_bfd_internal_locateAddress, &data);
      }
      // Try the offset address
      if (!data.found && addr2 && addr2 != addr1) {
        info.probeAddr = getProbeAddr(module->bfdImage, addr2);
        bfd_map_over_sections(module->bfdImage, Tau_bfd_internal_locateAddress, &data);
      }
      // If we were searching a module, try the executable
      if (!data.found && (module != unit->executableModule) && Tau_bfd_internal_loadExecSymTab(unit)) {
        searchedExecutable = true;
        info.probeAddr = getProbeAddr(module->bfdImage, probeAddr);
        bfd_map_over_sections(unit->executableModule->bfdImage, Tau_bfd_internal_locateAddress, &data);
      }
    }

    // We may have the function name but not the file name
    if (info.funcname && !info.filename) {
      if (matchingIdx != -1) {
        info.filename = unit->addressMaps[matchingIdx]->name;
      } else {
        info.filename = unit->executablePath;
      }
    }

#ifdef TAU_ELF_BFD
    // A result without a line number did not come from DWARF; check that a name taken from
    // the dynamic symbol table really covers the address.
    if (data.found && info.funcname && info.lineno == 0 && !searchedExecutable &&
        !Tau_bfd_internal_dynamicNameContains(module, info.funcname, info.probeAddr)) {
      TAU_VERBOSE("TAU_BFD: Rejecting %s for address %p: outside that function in %s\n",
          info.funcname, (void*)probeAddr, module->name.c_str());
      data.found = false;
      info.funcname = NULL;
    }
#endif /* TAU_ELF_BFD */

    if (data.found && info.funcname) {
#ifdef TAU_INTEL12
      // For Intel 12 workaround. Inform the module that the previous resolve was successful.
      module->markLastResult(true);
#endif /* TAU_INTEL12 */
      info.funcname = Tau_bfd_internal_tryDemangle(module->bfdImage, info.funcname);
      return true;
    }

    // Data wasn't found, so check every symbol's address directly to see if it matches.
    // If so, try to get the function name from the symbol name.
    for (asymbol ** s = module->syms; *s; s++) {
      asymbol const & asym = **s;
       // Skip useless symbols (e.g. line numbers)
      if (asym.name && asym.section->size) {
        // See if the addresses match
        unsigned long addr = asym.section->vma + asym.value;
        if (addr == probeAddr) {
          // Get symbol name and massage it
          char const * name = asym.name;
          if (name[0] == '.') {
            char const * mark = strchr((char*)name, '$');
            if (mark) name = mark + 1;
          }
          info.funcname = Tau_bfd_internal_tryDemangle(module->bfdImage, name);
#ifdef TAU_INTEL12
          // For Intel 12 workaround. Inform the module that the previous resolve was successful.
          module->markLastResult(true);
#endif /* TAU_INTEL12 */
          return true;
        }
      }
    }

    // If a cached module failed to resolve and we have not refreshed maps yet,
    // check whether dlclose+dlopen mapped a different library into the same range.
    if (!hasExternalCounter && !refreshedThisCall) {
      Tau_bfd_updateAddressMapsLocked(unit);
      refreshedThisCall = true;
      int newIdx = Tau_bfd_internal_getModuleIndex(unit, probeAddr);
      TauBfdModule * newModule = (newIdx != -1)
          ? Tau_bfd_internal_getModuleFromIdx(unit, newIdx)
          : unit->executableModule;
      if (newModule != module) {
        matchingIdx = newIdx;
        info = TauBfdInfo();
        continue;
      }
    }

    // At this point we were unable to resolve the symbol.

#ifdef TAU_INTEL12
    // For Intel 12 workaround. Inform the module that the previous resolve failed.
    module->markLastResult(false);
#endif /* TAU_INTEL12 */

    TAU_VERBOSE("result: %p, %s, %s, %d\n", probeAddr, info.funcname, info.filename, info.lineno);

    // we might have partial information, like filename and line number.
    // MOST LIKELY this is an outlined region or some other code that the compiler
    // generated.
    if ((info.funcname == NULL) && (info.filename != NULL) && (info.lineno > 0)) {
      info.probeAddr = probeAddr;
      info.funcname = (char*)malloc(32);
      snprintf((char*)info.funcname, 32,  "anonymous");
      return true;
    }

    // Couldn't resolve the address so fill in fields as best we can.
    if (info.funcname == NULL) {
      info.funcname = (char*)malloc(128);
      snprintf((char*)info.funcname, 128,  "addr=<%lx>", probeAddr);
    }
    if (info.filename == NULL) {
      if (matchingIdx != -1) {
        info.filename = unit->addressMaps[matchingIdx]->name;
      } else {
        info.filename = unit->executablePath;
      }
    }
    info.probeAddr = probeAddr;
    info.lineno = 0;

    return false;
  }

  return false;
}

static void Tau_bfd_internal_collectSymtab(TauBfdModule * module, unsigned long offset,
    vector<pair<unsigned long, char const *> > & entries)
{
  // Snapshot symbol addresses and names while holding tau_bfd_unit_mutex so
  // caller callbacks (which may take other TAU locks) run after unlock.
  for (asymbol ** s = module->syms; *s; s++) {
    asymbol const & asym = **s;

    // Skip useless symbols (e.g. line numbers)
    // It would be easier to use BFD_FLAGS, but those aren't reliable
    // since the debug symbol format is unpredictable
    if (!asym.name || !asym.section->size) {
      continue;
    }

    // Calculate symbol address
    unsigned long addr = asym.section->vma + asym.value;

    // Get approximate symbol name
    char const * name = asym.name;
    if (name[0] == '.') {
      char const * mark = strchr((char*)name, '$');
      if (mark) name = mark + 1;
    }

    entries.push_back(std::make_pair(addr + offset, name));
  }
}

int Tau_bfd_processBfdExecInfo(tau_bfd_handle_t handle, TauBfdIterFn fn)
{
  TauInternalFunctionGuard protects_this_function;
  vector<pair<unsigned long, char const *> > entries;
  int result = TAU_BFD_SYMTAB_LOAD_FAILED;

  {
    std::lock_guard<std::mutex> lck(tau_bfd_unit_mutex);
    if (!Tau_bfd_checkHandleLocked(handle)) {
      return TAU_BFD_SYMTAB_LOAD_FAILED;
    }
    TauBfdUnit * unit = ThebfdUnits()[handle];

    char const * execName = unit->executablePath;
    TauBfdModule * module = unit->executableModule;

    // Only process the executable once.
    if (module->processCode != TAU_BFD_SYMTAB_NOT_LOADED) {
      TAU_VERBOSE("Tau_bfd_processBfdExecInfo: "
          "%s already processed (code %d).  Will not reprocess.\n", execName, module->processCode);
      return module->processCode;
    }
    TAU_VERBOSE("Tau_bfd_processBfdExecInfo: processing executable %s\n", execName);

    // Make sure executable symbol table is loaded
    if (!Tau_bfd_internal_loadExecSymTab(unit)) {
      module->processCode = TAU_BFD_SYMTAB_LOAD_FAILED;
      return module->processCode;
    }

    Tau_bfd_internal_collectSymtab(module, Tau_bfd_internal_getExecutableLoadBias(unit), entries);

    module->processCode = TAU_BFD_SYMTAB_LOAD_SUCCESS;
    result = module->processCode;
  }

  for (size_t i = 0; i < entries.size(); ++i) {
    fn(entries[i].first, entries[i].second);
  }
  return result;
}

int Tau_bfd_processBfdModuleInfo(tau_bfd_handle_t handle, tau_bfd_module_handle_t moduleHandle, TauBfdIterFn fn)
{
  TauInternalFunctionGuard protects_this_function;
  vector<pair<unsigned long, char const *> > entries;
  int result = TAU_BFD_SYMTAB_LOAD_FAILED;

  {
    std::lock_guard<std::mutex> lck(tau_bfd_unit_mutex);
    if (!Tau_bfd_checkHandleLocked(handle)) {
      return TAU_BFD_SYMTAB_LOAD_FAILED;
    }
    TauBfdUnit * unit = ThebfdUnits()[handle];

    if (moduleHandle < 0 || (unsigned int)moduleHandle >= unit->addressMaps.size()) {
      return TAU_BFD_SYMTAB_LOAD_FAILED;
    }

    unsigned int moduleIdx = (unsigned int)moduleHandle;
    TauBfdModule * module = Tau_bfd_internal_getModuleFromIdx(unit, moduleIdx);
    char const * name = unit->addressMaps[moduleIdx]->name;

    // Only process the module once.
    if (module->processCode != TAU_BFD_SYMTAB_NOT_LOADED) {
      TAU_VERBOSE("Tau_bfd_processBfdModuleInfo: "
          "%s already processed (code %d).  Will not reprocess.\n", name, module->processCode);
      return module->processCode;
    }
    TAU_VERBOSE("Tau_bfd_processBfdModuleInfo: processing module %s\n", name);

    // Make sure symbol table is loaded
    if (!Tau_bfd_internal_loadSymTab(unit, moduleHandle)) {
      module->processCode = TAU_BFD_SYMTAB_LOAD_FAILED;
      return module->processCode;
    }

    unsigned long offset;
#if defined(TAU_WINDOWS) && defined(TAU_MINGW)
    offset = 0;
#else
    offset = unit->addressMaps[moduleIdx]->start;
#endif

    // Collect the symbol table under the lock, then invoke fn unlocked.
    Tau_bfd_internal_collectSymtab(module, offset, entries);

    module->processCode = TAU_BFD_SYMTAB_LOAD_SUCCESS;
    result = module->processCode;
  }

  for (size_t i = 0; i < entries.size(); ++i) {
    fn(entries[i].first, entries[i].second);
  }
  return result;
}

static bool Tau_bfd_internal_loadSymTab(TauBfdUnit *unit, int moduleIndex)
{
  if ((moduleIndex == TAU_BFD_NULL_MODULE_HANDLE) || (moduleIndex == TAU_BFD_INVALID_MODULE)) {
    return false;
  }

  char const * name = unit->addressMaps[moduleIndex]->name;
  TauBfdModule * module = Tau_bfd_internal_getModuleFromIdx(unit, moduleIndex);

  TAU_VERBOSE("TAU_BFD: Tau_bfd_internal_loadSymTab: name=%s, moduleIndex=%d\n", name, moduleIndex);
  return module->loadSymbolTable(name);
}

static bool Tau_bfd_internal_loadExecSymTab(TauBfdUnit *unit)
{
  char const * name = unit->executablePath;
  TauBfdModule * module = unit->executableModule;

  return module->loadSymbolTable(name);
}

// Internal BFD helper functions
static int Tau_bfd_internal_getModuleIndex(TauBfdUnit *unit, unsigned long probe_addr)
{
  if (!unit)
    return -1;
  vector<TauBfdAddrMap*> const & addressMaps = unit->addressMaps;
  for (unsigned int i = 0; i < addressMaps.size(); i++) {
    if (probe_addr >= addressMaps[i]->start && probe_addr <= addressMaps[i]->end) return i;
  }
  return -1;
}

static TauBfdModule *
Tau_bfd_internal_getModuleFromIdx(TauBfdUnit * unit, int moduleIndex)
{
  if (moduleIndex == -1) {
    return unit->executableModule;
  }
  return unit->modules[moduleIndex];
}

#if defined(TAU_BGP)
static int Tau_bfd_internal_getBGPExePath(char * path)
{
  DIR * pdir = opendir("/jobs");
  if (!pdir) {
    TAU_VERBOSE("TAU: ERROR - Failed to open /jobs\n");
    return -1;
  }

  struct dirent * pent;
  for (int i = 0; i < 3; ++i) {
    pent = readdir(pdir);
    if (!pent) {
      TAU_VERBOSE("TAU: ERROR - readdir failed on /jobs (i=%d)\n", i);
      return -1;
    }
  }
  sprintf(path, "/jobs/%s/exe", pent->d_name);
  closedir(pdir);

  TAU_VERBOSE("Tau_bfd_internal_getBGPExePath: [%s]\n", path);
  return 0;
}
#endif

static char const * Tau_bfd_internal_getExecutablePath()
{
  static char path[4096];
  static std::once_flag initOnce;

  // Use std::call_once instead of RtsLayer::LockEnv() so initializing the
  // executable path under tau_bfd_unit_mutex never acquires LockDB.
  std::call_once(initOnce, []() {
#if defined(TAU_AIX)
    snprintf(path, sizeof(path),  "/proc/%d/object/a.out", RtsLayer::getPid());
#elif defined(TAU_BGP)
    if (Tau_bfd_internal_getBGPExePath(path) != 0) {
      fprintf(stderr, "Tau_bfd_internal_getExecutablePath: "
          "Warning! Cannot find BG/P executable path [%s], "
          "symbols will not be resolved\n", path);
    }
#elif defined(TAU_BGQ)
    snprintf(path, sizeof(path),  "%s", "/proc/self/exe");
#elif defined(__APPLE__)
    uint32_t size = sizeof(path);
    _NSGetExecutablePath(path, &size);
#elif defined(TAU_WINDOWS) && defined(TAU_MINGW)
    GetModuleFileName(NULL, path, sizeof(path));
#else
    // Default: Linux systems
    snprintf(path, sizeof(path),  "%s", "/proc/self/exe");
#endif
  });

  return path;
}

static void Tau_bfd_internal_locateAddress(bfd * bfdptr, asection * section, void * dataPtr)
{
  // Assume dataPtr != NULL because if that parameter is
  // NULL then we've got bigger problems elsewhere in the code
  LocateAddressData & data = *(LocateAddressData*)dataPtr;


  // Skip this section if we've already resolved the address data
  if (data.found) {
    return;
  }

  // Skip this section if it isn't a debug info section
  if ((TAU_BFD_GET_SECTION_FLAGS(bfdptr, section) & SEC_ALLOC) == 0) {
    return;
  }


  // Skip this section if the address is before the section start
  bfd_vma vma = TAU_BFD_GET_SECTION_VMA(bfdptr, section);
  if (data.info.probeAddr < vma) {
      return;
  }

  // Skip this section if the address is after the section end
  bfd_size_type size = TAU_BFD_GET_SECTION_SIZE(section);
  if (data.info.probeAddr >= vma + size) {
    return;
  }

  // The section contains this address, so try to resolve info
  // Note that data.info is a reference, so this call sets the
  // TauBfdInfo fields without an extra copy.  This also means
  // that the pointers in TauBfdInfo must never be deleted
  // since they point directly into the module's BFD.
#if defined(bfd_find_nearest_line_discriminator)
  data.found = bfd_find_nearest_line_discriminator(bfdptr, section,
      data.module->syms, (data.info.probeAddr - vma),
      &data.info.filename, &data.info.funcname,
      (unsigned int*)&data.info.lineno, &data.info.discriminator);
#else
  data.found = bfd_find_nearest_line(bfdptr, section,
      data.module->syms, (data.info.probeAddr - vma),
      &data.info.filename, &data.info.funcname,
      (unsigned int*)&data.info.lineno);
#endif
  return;
}

#ifdef TAU_DWARF

static void
simple_error_handler(Dwarf_Error error, Dwarf_Ptr errarg)
{
    (void)errarg; // intentionally unused
#ifdef TAU_USE_NEW_LIBDWARF
    printf("\nTAU: libdwarf error detected: 0x%lx %s\n",
        (unsigned long) dwarf_errno(error),dwarf_errmsg(error));
#else
    printf("\nTAU: libdwarf error detected: 0x%" DW_PR_DUx " %s\n",
            dwarf_errno(error),dwarf_errmsg(error));
#endif
    return;
}


static void Tau_get_dwarf_line_number(Dwarf_Debug dbg, Dwarf_Die die, int is_info, TauBfdModule * module) {
    // This retrieves the line numbers for each DIE that represents a subprogram (function/routine).
    char * name = NULL;
    Dwarf_Half tag = 0;
    const char * tagname = NULL;
    int noname = 0;
    int res = 0;
    Dwarf_Error * errp = NULL;

    res = dwarf_tag(die, &tag, errp);
    if(res != DW_DLV_OK) {
        printf("TAU: Error in dwarf_tag\n");
        return;
    }
    if(tag != DW_TAG_subprogram) {
        return; // Only care about subprograms
    }

    // Skip non-defining declarations.
    Dwarf_Bool is_declaration = 0;
    if(dwarf_hasattr(die, DW_AT_declaration, &is_declaration, errp) == DW_DLV_OK && is_declaration) {
        return;
    }

    // There are two ways that the name can be stored. One is directly as the name of the DIE,
    // which is retrieved using a dedicated function dwarf_diename
    // This should be a "human readable" name
    res = dwarf_diename(die, &name,errp);
    if(res == DW_DLV_ERROR) {
        printf("TAU: Error in dwarf_diename\n");
        return;
    }
    if(res == DW_DLV_NO_ENTRY) {
        name = NULL;
        noname = 1;
    }
    res = dwarf_get_TAG_name(tag, &tagname);
    if(res != DW_DLV_OK) {
        printf("TAU: Error in dwarf_get_TAG_name\n");
        return;
    }

    // The other is the linkage name. This should be the mangled name used by the linker.
    Dwarf_Attribute linkage_name;
    res = dwarf_attr(die, DW_AT_linkage_name, &linkage_name, errp);
    char * linkage_name_str = NULL;
    if(res == DW_DLV_OK) {
        res = dwarf_formstring(linkage_name, &linkage_name_str, errp);
        if( res != DW_DLV_OK) {
            fprintf(stderr, "TAU: Error getting linkage name string\n");
        }
    }

    // An out-of-line definition of a C++ member refers to the in-class 
    // declaration through DW_AT_specification; take the names from there.
    Dwarf_Unsigned spec_line_number_u = 0;
    if(noname && linkage_name_str == NULL) {
        Dwarf_Attribute spec_attr;
        Dwarf_Off spec_offset = 0;
        Dwarf_Die spec_die = 0;
        if(dwarf_attr(die, DW_AT_specification, &spec_attr, errp) == DW_DLV_OK &&
           dwarf_global_formref(spec_attr, &spec_offset, errp) == DW_DLV_OK &&
           dwarf_offdie_b(dbg, spec_offset, is_info, &spec_die, errp) == DW_DLV_OK) {
            if(dwarf_diename(spec_die, &name, errp) == DW_DLV_OK) {
                noname = 0;
            }
            Dwarf_Attribute spec_linkage_name;
            if(dwarf_attr(spec_die, DW_AT_linkage_name, &spec_linkage_name, errp) == DW_DLV_OK) {
                if(dwarf_formstring(spec_linkage_name, &linkage_name_str, errp) != DW_DLV_OK) {
                    linkage_name_str = NULL;
                }
            }
            Dwarf_Attribute spec_line_number;
            if(dwarf_attr(spec_die, DW_AT_decl_line, &spec_line_number, errp) == DW_DLV_OK) {
                if(dwarf_formudata(spec_line_number, &spec_line_number_u, errp) != DW_DLV_OK) {
                    spec_line_number_u = 0;
                }
            }
            dwarf_dealloc(dbg, spec_die, DW_DLA_DIE);
        }
    }

    // The line number corresponding to the function declaration is stored in the DW_AT_decl_line field
    Dwarf_Attribute line_number;
    res = dwarf_attr(die, DW_AT_decl_line, &line_number, errp);
    Dwarf_Unsigned line_number_u = 0;
    if(res == DW_DLV_OK) {
        res = dwarf_formudata(line_number, &line_number_u, errp);
        if(res != DW_DLV_OK) {
            line_number_u = 0;
        }
    }
    if(line_number_u == 0) {
        line_number_u = spec_line_number_u;
    }

    // If there isn't a DW_AT_decl_line field, try looking up the function line number by address.
    // This will help get a source line for compiler-generated ("artificial") functions.
    if((linkage_name_str || !noname) && (line_number_u == 0)) {
        Dwarf_Addr low_pc_addr = 0;
        res = dwarf_lowpc(die, &low_pc_addr, errp);
        if(res == DW_DLV_OK) {
            // low_pc is a link-time address in this module, so look it up in the module's
            // own BFD rather than as a process address.
            TauBfdInfo bfd_info;
            bfd_info.probeAddr = getProbeAddr(module->bfdImage, low_pc_addr);
            LocateAddressData data(module, bfd_info);
            bfd_map_over_sections(module->bfdImage, Tau_bfd_internal_locateAddress, &data);
            if(data.found && bfd_info.lineno > 0) {
                line_number_u = bfd_info.lineno;
            }
        }
    }

#ifdef DEBUG_PROF
    //fprintf(stderr, "Name: %s, Linkage name: %s, line = %" DW_PR_DUu "\n", name, linkage_name_str, line_number_u);
#endif

    // Add linkage name to the map, if it exists.
    if(linkage_name_str) {
        module->functionLines[std::string(linkage_name_str)] = line_number_u;
        const char * demangled_name_str = Tau_bfd_internal_tryDemangle(module->bfdImage, linkage_name_str);
        if(demangled_name_str != NULL) {
            module->functionLines[std::string(demangled_name_str)] = line_number_u;
        }
    }

    // Add regular name to the map, if it exists.
    if(!noname) {
        module->functionLines[std::string(name)] = line_number_u;
    }

    if(!noname) {
        dwarf_dealloc(dbg, name, DW_DLA_STRING);
    }
}

static void Tau_process_debug_symbols(Dwarf_Debug dbg, Dwarf_Die in_die, int is_info, TauBfdModule * module) {
    int res = DW_DLV_ERROR;
    Dwarf_Die cur_die=in_die;
    Dwarf_Die child = 0;
    Dwarf_Error *errp = 0;

    // Get any line numbers from the current DIE
    Tau_get_dwarf_line_number(dbg, in_die, is_info, module);

    // This loop recursively processes all the children of this DIE, then the next sibling of this DIE
    for(;;) {
        Dwarf_Die sib_die = 0;
        res = dwarf_child(cur_die, &child, errp);
        if(res == DW_DLV_ERROR) {
            printf("Error in dwarf_child\n");
            return;
        }
        if(res == DW_DLV_OK) {
            // Get line numbers from the child and its siblings
            Tau_process_debug_symbols(dbg, child, is_info, module);
            dwarf_dealloc(dbg, child, DW_DLA_DIE);
            child = 0;
        }
        res = dwarf_siblingof_b(dbg, cur_die, is_info, &sib_die, errp);
        if(res == DW_DLV_ERROR) {
            printf("Error in dwarf_siblingof_b\n");
            return;
        }
        if(res == DW_DLV_NO_ENTRY) {
            break;
        }
        if(cur_die != in_die) {
            dwarf_dealloc(dbg, cur_die, DW_DLA_DIE);
            cur_die = 0;
        }
        cur_die = sib_die;
        // Get line numbers from the sibling DIE
        Tau_get_dwarf_line_number(dbg, cur_die, is_info, module);
    }
    return;
}

// Record the declaration line of every function in module's DWARF in module->functionLines.
static void Tau_get_dwarf_symbols(TauBfdModule * module) {

    Dwarf_Debug dbg = 0;
    int fd = -1;
    const char * filepath = module->name.c_str();
    int res = DW_DLV_ERROR;

    Dwarf_Handler errhand = simple_error_handler;
    Dwarf_Ptr errarg = (Dwarf_Ptr)1;
    Dwarf_Error * errp = 0;

#ifndef TAU_USE_NEW_LIBDWARF
    fd = open(filepath, O_RDONLY);
    if(fd < 0) {
        TAU_VERBOSE("TAU_BFD: Unable to open file %s\n", filepath);
        return;
    }
#endif

#ifdef TAU_USE_NEW_LIBDWARF
    TAU_VERBOSE("TAU_DWARF: Initializing libdwarf using the new API version (DWARF v5) for %s\n", filepath);
    // Passing a buffer for the path actually read enables libdwarf's separate debug file lookup
    char true_path[PATH_MAX];
    true_path[0] = '\0';
    res = dwarf_init_path(filepath, true_path, sizeof(true_path), DW_GROUPNUMBER_ANY, errhand, errarg, &dbg, errp);
    if(res == DW_DLV_OK && true_path[0] != '\0' && strcmp(true_path, filepath) != 0) {
        TAU_VERBOSE("TAU_DWARF: Reading DWARF for %s from %s\n", filepath, true_path);
    }
#else
    TAU_VERBOSE("TAU_DWARF: Initializing libdwarf using the old API version (DWARF v4) for %s\n", filepath);
    res = dwarf_init(fd, DW_DLC_READ, errhand, errarg, &dbg, errp);
#endif

    if(res != DW_DLV_OK) {
        fprintf(stderr, "Error opening DWARF session: %d\n", res);
        return;
    }

    Dwarf_Unsigned cu_header_length = 0;
    Dwarf_Unsigned abbrev_offset = 0;
    Dwarf_Half     address_size = 0;
    Dwarf_Half     version_stamp = 0;
    Dwarf_Half     offset_size = 0;
    Dwarf_Half     extension_size = 0;
    Dwarf_Sig8     signature;
    Dwarf_Unsigned typeoffset = 0;
    Dwarf_Unsigned next_cu_header = 0;
    Dwarf_Half     header_cu_type = DW_UT_compile;
    Dwarf_Bool     is_info = 1;
    int cu_number = 0;

    // This loop iterates over all the Compilation Units
    for(;;++cu_number) {
        Dwarf_Die no_die = 0;
        Dwarf_Die cu_die = 0;
        memset(&signature,0, sizeof(signature));

        res = dwarf_next_cu_header_d(dbg, is_info, &cu_header_length, &version_stamp, &abbrev_offset,
                &address_size, &offset_size, &extension_size, &signature, &typeoffset, &next_cu_header,
                &header_cu_type, errp);
        if(res == DW_DLV_ERROR) {
            fprintf(stderr, "TAU: Error in dwarf_next_cu_header: %d\n", res);
            return;
        }
        if(res == DW_DLV_NO_ENTRY) {
            /* Done. */
            break;
        }
        // Each CU has one sibling, a CU_DIE (Debugging Information Entity)
        res = dwarf_siblingof_b(dbg, no_die, is_info, &cu_die, errp);
        if(res == DW_DLV_ERROR) {
            fprintf(stderr, "TAU: Error in dwarf_siblingof_b on CU die: %d\n", res);
            return;
        }

        // Process the DIE of the CU
        Tau_process_debug_symbols(dbg, cu_die, is_info, module);

        dwarf_dealloc(dbg, cu_die, DW_DLA_DIE);
    }


#ifdef TAU_USE_NEW_LIBDWARF
    res = dwarf_finish(dbg);
#else
    res = dwarf_finish(dbg, errp);
#endif
    if(res != DW_DLV_OK) {
        fprintf(stderr, "TAU: Error closing DWARF session: %d\n", res);
        return;
    }

#ifndef TAU_USE_NEW_LIBDWARF
    res = close(fd);
    if(res != 0) {
        fprintf(stderr, "TAU: Error closing dwarf file\n");
    }
#endif
}

#endif // TAU_DWARF

// Fill module->functionLines with the declaration line of each function in the module.
static void Tau_bfd_internal_loadFunctionLines(TauBfdModule * module)
{
  module->functionLinesLoaded = true;
  if (module->bfdImage == NULL) {
    TAU_VERBOSE("TAU_BFD: Skipping %s because its symbol table couldn't be loaded.\n", module->name.c_str());
    return;
  }
#ifdef TAU_DWARF
  // If we have libdwarf, use it; it is much faster than libbfd
  TAU_VERBOSE("TAU_BFD: Will process symbols in %s using libdwarf\n", module->name.c_str());
  Tau_get_dwarf_symbols(module);
#else // we don't have TAU_DWARF; do it the slow way with libbfd
  // Use the symbol table that loadSymbolTable read
  asymbol **syms = module->syms;
  size_t nr_all_syms = module->nr_all_syms;
  if (syms == NULL || nr_all_syms == 0) {
    TAU_VERBOSE("TAU_BFD: Skipping %s because it has no symbols\n", module->name.c_str());
    return;
  }
  for (size_t i = 0; i < nr_all_syms; i++) {
    const char *filename = NULL;
    const char *func = NULL;
    // A failed lookup leaves lineno untouched
    unsigned int lineno = 0;
    bfd_find_nearest_line(module->bfdImage, TAU_BFD_GET_SECTION(syms[i]), syms,
        syms[i]->value, &filename, &func, &lineno);
    if (lineno > 0) { // We only store non-zero entries
      module->functionLines[syms[i]->name] = lineno;
    }
  }
#endif // TAU_DWARF
  TAU_VERBOSE("TAU_BFD: %s: declaration lines for %zu function names\n", module->name.c_str(),
      module->functionLines.size());
}

// Return the declaration line of the function funcname in the module that contains
// probeAddr, or 0 if unknown.
static int Tau_internal_get_lineno_for_function(tau_bfd_handle_t bfd_handle, unsigned long probeAddr,
    char const * funcname)
{
  if (TauEnv_get_lite_enabled()) return 0;

  TauInternalFunctionGuard protects_this_function;
  std::lock_guard<std::mutex> lck(tau_bfd_unit_mutex);
  if (!Tau_bfd_checkHandleLocked(bfd_handle)) return 0;
  TauBfdUnit * unit = ThebfdUnits()[bfd_handle];
  bool hasExternalCounter = (objopen_counter.load(std::memory_order_acquire) != NULL);
  if (hasExternalCounter && unit->objopen_counter != get_objopen_counter()) {
    Tau_bfd_updateAddressMapsLocked(unit);
  }

  // Addresses outside any file-backed mapping have no module (e.g., JITed code).
  int moduleIndex = Tau_bfd_internal_getModuleIndex(unit, probeAddr);
  if (moduleIndex == -1 && !hasExternalCounter) {
    Tau_bfd_updateAddressMapsLocked(unit);
    moduleIndex = Tau_bfd_internal_getModuleIndex(unit, probeAddr);
  }
  if (moduleIndex == -1 || !Tau_bfd_internal_loadSymTab(unit, moduleIndex)) {
    return 0;
  }
  TauBfdModule * module = Tau_bfd_internal_getModuleFromIdx(unit, moduleIndex);
  if (!module->functionLinesLoaded) {
    Tau_bfd_internal_loadFunctionLines(module);
  }

  map<string, int>::const_iterator it = module->functionLines.find(funcname);
  if (it == module->functionLines.end()) {
    TAU_VERBOSE("TAU_BFD: No declaration line for %s in %s\n", funcname, module->name.c_str());
    return 0;
  }
  return it->second;
}

int Tau_get_lineno_for_function(tau_bfd_handle_t bfd_handle, unsigned long probeAddr, char const * funcname) {
    int line_number = Tau_internal_get_lineno_for_function(bfd_handle, probeAddr, funcname);
    // To fix a mismatch between the regular symbol table and the debug symbol table, if we didn't find
    // the name from the regular symbol table, and it ends with an underscore, also try the lookup
    // without the underscore. Intel compilers on Cray seem to use e.g. "foo_" in the regular table but
    // "foo" in the debug table.
    if(line_number == 0) {
        std::string underscore_name_str = std::string(funcname);
        if((*underscore_name_str.rbegin()) == '_') {
            underscore_name_str.erase(underscore_name_str.end() - 1);
            line_number = Tau_internal_get_lineno_for_function(bfd_handle, probeAddr, underscore_name_str.c_str());
        }
    }
    return line_number;
}

/* If we have the demangler support from demangle.h, use it */
#if defined(HAVE_GNU_DEMANGLE)
char * Tau_demangle_name(const char * name) {
    char * dem_name = cplus_demangle(name, DMGL_PARAMS | DMGL_ANSI | DMGL_VERBOSE | DMGL_TYPES);
    if (dem_name == NULL) {
        dem_name = strdup(name);
    }
    //TAU_VERBOSE("Demangled: '%s'\n", dem_name);
    return dem_name;
}
/* If no bfd + demangle, and we have C++ support, use it */
#elif defined(__GNUC__)
#include <cxxabi.h>
char * Tau_demangle_name(const char * name) {
    int status;
    char * dem_name = abi::__cxa_demangle(name, 0, 0, &status);
    if (status != 0 || dem_name == nullptr) {
        switch (status) {
            case 0:
                TAU_VERBOSE("The demangling operation succeeded, but realname is NULL\n");
                break;
            case -1:
                TAU_VERBOSE("The demangling operation failed:");
                TAU_VERBOSE(" A memory allocation failiure occurred.\n");
                break;
            case -2:
                /* This happens when the name isn't mangled, so no reason to pollute the output... */
                /*
                TAU_VERBOSE("The demangling operation failed:");
                TAU_VERBOSE(" '%s' is not a valid", name);
                TAU_VERBOSE(" name under the C++ ABI mangling rules.\n");
                */
                break;
            case -3:
                TAU_VERBOSE("The demangling operation failed: One of the");
                TAU_VERBOSE(" arguments is invalid.\n");
                break;
            default:
                TAU_VERBOSE("The demangling operation failed: Unknown error.\n");
                break;
        }
		dem_name = strdup(name);
    }
    //TAU_VERBOSE("Demangled: '%s'\n", dem_name);
    return dem_name;
}
/* No support for either, just return the name */
#else
char * Tau_demangle_name(const char * name) {
    TAU_VERBOSE("Warning: No demangling support provided...\n");
    char * dem_name = strdup(name);
    return dem_name;
}
#endif // #if defined(HAVE_GNU_DEMANGLE)
#endif /* TAU_BFD */


