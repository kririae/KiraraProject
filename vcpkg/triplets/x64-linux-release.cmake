include("${CMAKE_CURRENT_LIST_DIR}/x64-linux.cmake")

set(VCPKG_BUILD_TYPE release)
set(VCPKG_HASH_ADDITIONAL_FILES "${CMAKE_CURRENT_LIST_DIR}/x64-linux.cmake")

# Embree's SSE4.2 kernels need a compiler that does not enable AVX by default. Embree reads these
# flags only when the option below is off.
if(PORT STREQUAL "embree")
    set(VCPKG_C_FLAGS "-march=x86-64")
    set(VCPKG_CXX_FLAGS "-march=x86-64")
    list(APPEND VCPKG_CMAKE_CONFIGURE_OPTIONS -DEMBREE_IGNORE_CMAKE_CXX_FLAGS=OFF)
endif()
