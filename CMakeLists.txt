cmake_minimum_required(VERSION 3.31)

# ----------------------------------------------------------
# User options
# ----------------------------------------------------------
include(CMakeDependentOption)

option(KRR_BUILD_TESTS "Build tests" ON)
cmake_dependent_option(
    KRR_BUILD_COMPTIME_TESTS
    "Build compile-time tests, this requires new versions of compiler"
    OFF
    "KRR_BUILD_TESTS"
    OFF)
option(KRR_BUILD_FOR_NATIVE "Build with -march=native -mtune=native" OFF)

option(KRR_USE_MOLD "Use mold as the linker" OFF)

option(KRR_ENABLE_LSAN "Enable LSAN (leak sanitizer)" OFF)
option(KRR_ENABLE_ASAN "Enable ASAN (address sanitizer)" OFF)
option(KRR_ENABLE_UBSAN "Enable UBSAN (undefined behavior sanitizer)" OFF)

option(KRR_ENABLE_CLANG_TIDY "Enable clang-tidy for analysis" OFF)

# Optional modules
option(KRR_BUILD_KIRARA_DANCE "Build the KiraraDance application" OFF)
option(KRR_BUILD_FLUX "Build the FLux renderer" OFF)
cmake_dependent_option(
    KRR_BUILD_FLUX_HYDRA
    "Build hdFLux, the Hydra render delegate of FLux"
    OFF
    "KRR_BUILD_FLUX"
    OFF)

# ----------------------------------------------------------
# vcpkg setup
# ----------------------------------------------------------
if(NOT DEFINED CMAKE_TOOLCHAIN_FILE)
    if(DEFINED ENV{VCPKG_ROOT} AND EXISTS "$ENV{VCPKG_ROOT}/scripts/buildsystems/vcpkg.cmake")
        set(CMAKE_TOOLCHAIN_FILE
            "$ENV{VCPKG_ROOT}/scripts/buildsystems/vcpkg.cmake"
            CACHE STRING "vcpkg toolchain file")
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/external/vcpkg/scripts/buildsystems/vcpkg.cmake")
        set(CMAKE_TOOLCHAIN_FILE
            "${CMAKE_CURRENT_SOURCE_DIR}/external/vcpkg/scripts/buildsystems/vcpkg.cmake"
            CACHE STRING "vcpkg toolchain file")
    endif()
endif()

if(KRR_BUILD_FLUX)
    list(APPEND VCPKG_MANIFEST_FEATURES flux)
endif()

if(KRR_BUILD_KIRARA_DANCE)
    list(APPEND VCPKG_MANIFEST_FEATURES kirara-dance)
endif()

# ----------------------------------------------------------
# Compiler
# ----------------------------------------------------------
if(KRR_BUILD_FLUX
   AND NOT KRR_BUILD_FLUX_HYDRA
   AND CMAKE_HOST_SYSTEM_NAME STREQUAL "Linux"
   AND NOT DEFINED CMAKE_C_COMPILER
   AND NOT DEFINED CMAKE_CXX_COMPILER
   AND NOT DEFINED ENV{CC}
   AND NOT DEFINED ENV{CXX})
    set(CMAKE_C_COMPILER
        clang
        CACHE STRING "C compiler")
    set(CMAKE_CXX_COMPILER
        clang++
        CACHE STRING "C++ compiler")
endif()

# ----------------------------------------------------------
# project begin
# ----------------------------------------------------------
project(kirara LANGUAGES C CXX)

set(CMAKE_COLOR_DIAGNOSTICS ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_PCH_WARN_INVALID ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_DISABLE_FIND_PACKAGE_Tiff ON)
if(NOT DEFINED CMAKE_MSVC_DEBUG_INFORMATION_FORMAT)
    set(CMAKE_MSVC_DEBUG_INFORMATION_FORMAT "$<$<CONFIG:Debug,RelWithDebInfo>:Embedded>")
endif()

set(KRR_ROOT_DIR ${CMAKE_CURRENT_SOURCE_DIR})

add_compile_options($<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/Zc:preprocessor>)

execute_process(
    WORKING_DIRECTORY ${KRR_ROOT_DIR}
    COMMAND git rev-parse --short HEAD
    RESULT_VARIABLE SHORT_HASH_RESULT
    OUTPUT_VARIABLE KRR_COMMIT_SHORT_HASH)
execute_process(
    WORKING_DIRECTORY ${KRR_ROOT_DIR}
    COMMAND git rev-parse HEAD
    RESULT_VARIABLE SHORT_HASH_RESULT
    OUTPUT_VARIABLE KRR_COMMIT_HASH)
string(STRIP "${KRR_COMMIT_HASH}" KRR_COMMIT_HASH)
string(STRIP "${KRR_COMMIT_SHORT_HASH}" KRR_COMMIT_SHORT_HASH)

set(KRR_VERSION_MAJOR 0)
set(KRR_VERSION_MINOR 0)
set(KRR_VERSION_PATCH 1)
set(KRR_VERSION "${KRR_VERSION_MAJOR}.${KRR_VERSION_MINOR}.${KRR_VERSION_PATCH}")

message("╔════════════════════════════════════════════════════════════════════════════╗")
message("║                               Kirara Project                               ║")
message("╚════════════════════════════════════════════════════════════════════════════╝")
message("Version:     ${KRR_VERSION}")
message("Commit Hash: ${KRR_COMMIT_HASH}")

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE
        "Release"
        CACHE STRING "Choose the type of the CMake build" FORCE)
endif()

list(APPEND CMAKE_MODULE_PATH "${KRR_ROOT_DIR}/cmake" "${CMAKE_BINARY_DIR}")

# ----------------------------------------------------------
# Platform detection
# ----------------------------------------------------------
include(KRR_Embed)
include(KRR_Message)
include(KRR_Packaging)

if(WIN32)
    set(KRR_BUILD_FOR_WINDOWS ON)
    krr_message(INFO "Configured to build for Windows")
else()
    set(KRR_BUILD_FOR_WINDOWS OFF)
endif()

if(UNIX AND NOT APPLE)
    set(KRR_BUILD_FOR_LINUX ON)
    krr_message(INFO "Configured to build for Linux")
else()
    set(KRR_BUILD_FOR_LINUX OFF)
endif()

if(APPLE)
    set(KRR_BUILD_FOR_MACOS ON)
    krr_message(INFO "Configured to build for MacOS")
else()
    set(KRR_BUILD_FOR_MACOS OFF)
endif()

# ----------------------------------------------------------
# Dependencies
# ----------------------------------------------------------

# Using local packages is not recommended
set(CPM_USE_LOCAL_PACKAGES OFF)
include(GetCPM)
include(SetupDeps)

# ----------------------------------------------------------
# Responses for the user options
# ----------------------------------------------------------
if(KRR_BUILD_TESTS)
    enable_testing()
endif()

if(KRR_BUILD_FOR_NATIVE)
    include(EnableNative)
endif()

if(KRR_USE_MOLD)
    include(EnableMoldLinker)
endif()

include(sanitizers)

if(KRR_ENABLE_LSAN)
    krr_message(INFO "LeakSanitizer is enabled")
    add_sanitizer_support(leak)
endif()

if(KRR_ENABLE_ASAN)
    krr_message(
        WARN
        "AddressSanitizer is enabled.
  It intends to detect common issues like out of bounds/use after free/use after
  return/use after scope, etc. It will also utilize LeakSanitizer to check
  memory leak. Sometimes AddressSanitizer is aggressive that the program can fail
  mysteriously, one might consider enabling UBSAN or LSAN only")
    add_sanitizer_support(address)
endif()

if(KRR_ENABLE_UBSAN)
    krr_message(INFO "UndefinedBehaviourSanitizer is enabled")
    add_sanitizer_support(undefined)
endif()

# ----------------------------------------------------------
# Setup projects
# ----------------------------------------------------------
add_subdirectory(kira)

if(KRR_BUILD_FLUX)
    add_subdirectory(flux)
endif()

if(KRR_BUILD_KIRARA_DANCE)
    add_subdirectory(kirara-dance2)
endif()

krr_configure_packages()
