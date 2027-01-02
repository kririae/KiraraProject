# ----------------------------------------------------------
# Houdini
# ----------------------------------------------------------
if((NOT WIN32 AND NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
   OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64)$")
    message(FATAL_ERROR "The Hydra delegate requires x64 Windows or Linux")
endif()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    message(FATAL_ERROR "The Hydra delegate requires GCC on Linux, not ${CMAKE_CXX_COMPILER_ID}")
endif()

set(KRR_HFS
    ""
    CACHE PATH "The Houdini installation whose USD hdFLux builds against")
if(NOT KRR_HFS)
    message(FATAL_ERROR "KRR_BUILD_FLUX_HYDRA needs KRR_HFS")
endif()
set(Houdini_DIR "${KRR_HFS}/toolkit/cmake")
find_package(Houdini CONFIG REQUIRED)
if(NOT DEFINED _houdini_python_version)
    message(FATAL_ERROR "The Houdini CMake package of ${KRR_HFS} names no Python version")
endif()

if(WIN32)
    cmake_path(GET nvrtcDll FILENAME nvrtcName)
    find_file(houdiniNvrtc "${nvrtcName}" PATHS "${KRR_HFS}/bin" NO_DEFAULT_PATH NO_CACHE)
endif()

foreach(library MaterialXCore MaterialXFormat pxr_hdMtlx)
    find_library(houdini_${library}
                 NAMES ${library} lib${library}
                 PATHS "${KRR_HFS}/custom/houdini/dsolib" "${KRR_HFS}/dsolib"
                 NO_DEFAULT_PATH NO_CACHE REQUIRED)
    add_library(Houdini::Dep::${library} UNKNOWN IMPORTED)
    set_target_properties(Houdini::Dep::${library} PROPERTIES IMPORTED_LOCATION
                                                              "${houdini_${library}}")
endforeach()

# ----------------------------------------------------------
# Library
# ----------------------------------------------------------
add_library(
    flux_hydra STATIC
    AovMapping.cpp
    ArFileSystem.cpp
    ResolvedPath.cpp
    AreaLight.cpp
    Camera.cpp
    DistantLight.cpp
    DomeLight.cpp
    Instancer.cpp
    Material.cpp
    MaterialXXml.cpp
    Mesh.cpp
    LightEmission.cpp
    RayVisibility.cpp
    RenderBuffer.cpp
    RenderDelegate.cpp
    RenderParam.cpp
    RenderPass.cpp
    Renderer.cpp
    SampleSchedule.cpp
    Transform.cpp)

# Houdini ships a subset of NanoVDB headers that can shadow the version used by FLux.
set(hydraIncludeDirs "${nanovdb_SOURCE_DIR}/nanovdb"
                     "$<TARGET_PROPERTY:Houdini,INTERFACE_INCLUDE_DIRECTORIES>")
target_include_directories(flux_hydra SYSTEM PUBLIC ${hydraIncludeDirs})

target_link_libraries(
    flux_hydra
    PUBLIC flux
           flux_mtlx
           Houdini::Dep::MaterialXCore
           Houdini::Dep::MaterialXFormat
           Houdini::Dep::pxr_ar
           Houdini::Dep::pxr_arch
           Houdini::Dep::pxr_gf
           Houdini::Dep::pxr_hd
           Houdini::Dep::pxr_hdMtlx
           Houdini::Dep::pxr_hf
           Houdini::Dep::pxr_plug
           Houdini::Dep::pxr_pxOsd
           Houdini::Dep::pxr_python
           Houdini::Dep::pxr_sdf
           Houdini::Dep::pxr_tf
           Houdini::Dep::pxr_vt
           Houdini::Dep::pxr_work
           Houdini::Dep::python${_houdini_python_version}
    PRIVATE Eigen3::Eigen flux_warnings)

# tf/hashset.h includes libstdc++'s deprecated <ext/hash_set>.
target_compile_definitions(flux_hydra PUBLIC _GLIBCXX_PERMIT_BACKWARD_HASH)

if(WIN32)
    target_compile_definitions(
        flux_hydra PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN HBOOST_ALL_NO_LIB
                          _SILENCE_CXX20_OLD_SHARED_PTR_ATOMIC_SUPPORT_DEPRECATION_WARNING)
endif()
target_compile_options(flux_hydra PRIVATE $<$<CXX_COMPILER_FRONTEND_VARIANT:MSVC>:/bigobj>)

set_target_properties(flux_hydra PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden
                                            VISIBILITY_INLINES_HIDDEN ON)

# ----------------------------------------------------------
# Plugin
# ----------------------------------------------------------
add_library(hdFLux SHARED RendererPlugin.cpp)
target_link_libraries(hdFLux PRIVATE flux_hydra)

# TF_REGISTRY_FUNCTION registers under the package name.
target_compile_definitions(hdFLux PRIVATE MFB_PACKAGE_NAME=hdFLux MFB_ALT_PACKAGE_NAME=hdFLux)

# The plugin exports no symbol.
set_target_properties(hdFLux PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set_target_properties(hdFLux PROPERTIES INSTALL_RPATH "$ORIGIN")
    set(exportMap "${CMAKE_CURRENT_SOURCE_DIR}/exports.map")
    target_link_options(hdFLux PRIVATE "LINKER:--version-script=${exportMap}")
    set_property(TARGET hdFLux APPEND PROPERTY LINK_DEPENDS "${exportMap}")
    target_link_options(hdFLux PRIVATE "LINKER:--no-undefined")
endif()

# ----------------------------------------------------------
# Layout
# ----------------------------------------------------------
# houdiniDir holds the folder of the Houdini package as it is installed: Houdini loads the plugin
# from dso/usd and finds its Plug resources under dso/usd_plugins.
set(houdiniDir "${CMAKE_CURRENT_BINARY_DIR}/houdini")
set(resourceDir "${houdiniDir}/dso/usd_plugins/hdFLux/resources")

set_target_properties(
    hdFLux
    PROPERTIES PREFIX ""
               LIBRARY_OUTPUT_DIRECTORY "$<1:${houdiniDir}/dso/usd>"
               RUNTIME_OUTPUT_DIRECTORY "$<1:${houdiniDir}/dso/usd>")

file(GENERATE OUTPUT "${resourceDir}/plugInfo.json" INPUT plugInfo.json.in)
file(WRITE "${houdiniDir}/dso/usd_plugins/plugInfo.json" "{ \"Includes\": [ \"*/resources/\" ] }\n")
flux_copy_materialx_libraries(hdFLux "${resourceDir}/libraries")
configure_file(UsdRenderers.json "${houdiniDir}/UsdRenderers.json" COPYONLY)
configure_file(HdFLuxRendererPlugin_Viewport.ds
               "${houdiniDir}/soho/parameters/HdFLuxRendererPlugin_Viewport.ds" COPYONLY)

string(TOLOWER "${CMAKE_SYSTEM_NAME}" houdiniOs)
configure_file(flux.json.in "${CMAKE_CURRENT_BINARY_DIR}/packages/flux.json" @ONLY)
configure_file(INSTALL.txt.in "${CMAKE_CURRENT_BINARY_DIR}/INSTALL.txt" @ONLY)

# ----------------------------------------------------------
# Package
# ----------------------------------------------------------
krr_add_package(
    hdFLux
    FILE_NAME
        "hdFLux-${KRR_VERSION}-houdini-${Houdini_VERSION}-python-${_houdini_python_version}-${CMAKE_SYSTEM_NAME}-${CMAKE_SYSTEM_PROCESSOR}")
flux_install_licenses(hdFLux)

install(TARGETS hdFLux
        LIBRARY DESTINATION houdini/dso/usd COMPONENT hdFLux
        RUNTIME DESTINATION houdini/dso/usd COMPONENT hdFLux)
install(IMPORTED_RUNTIME_ARTIFACTS slang::slang
        LIBRARY DESTINATION houdini/dso/usd COMPONENT hdFLux
        RUNTIME DESTINATION houdini/dso/usd COMPONENT hdFLux)
# hdFLux uses the NVRTC that Houdini ships, and carries its own where Houdini ships none of its
# major version.
if(WIN32 AND NOT houdiniNvrtc)
    install(FILES ${nvrtcRuntime} DESTINATION houdini/dso/usd COMPONENT hdFLux)
endif()
install(FILES "${houdiniDir}/dso/usd_plugins/plugInfo.json"
        DESTINATION houdini/dso/usd_plugins COMPONENT hdFLux)
install(FILES "${resourceDir}/plugInfo.json"
        DESTINATION houdini/dso/usd_plugins/hdFLux/resources COMPONENT hdFLux)
install(DIRECTORY "${MATERIALX_STDLIB_DIR}/"
        DESTINATION houdini/dso/usd_plugins/hdFLux/resources/libraries COMPONENT hdFLux)
install(DIRECTORY "${houdiniDir}/soho/" DESTINATION houdini/soho COMPONENT hdFLux)
install(FILES "${houdiniDir}/UsdRenderers.json" DESTINATION houdini COMPONENT hdFLux)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/packages/flux.json"
        DESTINATION packages COMPONENT hdFLux)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/INSTALL.txt" DESTINATION . COMPONENT hdFLux)

# ----------------------------------------------------------
# Subdirectories
# ----------------------------------------------------------
if(KRR_BUILD_TESTS)
    add_subdirectory(Tests)
endif()
