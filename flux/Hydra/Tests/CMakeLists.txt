include(KRR_AddTest)

# Adds the test flux.Hydra.<name> from <name>.cpp.
function(add_hydra_test name)
    krr_add_test(
        flux Hydra ${name}
        SOURCES ${name}.cpp
        HARD_DEPENDENCIES flux_hydra)

    # The test builds against Houdini's USD.
    target_include_directories(flux.Hydra.${name} SYSTEM
                               PRIVATE "$<TARGET_PROPERTY:Houdini,INTERFACE_INCLUDE_DIRECTORIES>")

    if(WIN32)
        set_tests_properties(flux.Hydra.${name} PROPERTIES
                             ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${KRR_HFS}/bin")
    endif()
endfunction()

add_hydra_test(AovMappingTests)
add_hydra_test(ArFileSystemTests)
add_hydra_test(CameraTests)
add_hydra_test(MaterialXXmlTests)
add_hydra_test(RenderBufferTests)
add_hydra_test(RenderTests)
add_hydra_test(SampleScheduleTests)

# RenderTests loads the plugin through Plug, so the plugin must be built first.
add_dependencies(flux.Hydra.RenderTests hdFLux)

target_link_libraries(flux.Hydra.RenderTests PRIVATE Houdini::Dep::pxr_cameraUtil)

target_compile_definitions(
    flux.Hydra.ArFileSystemTests
    PRIVATE HDFLUX_TEST_OUTPUT_DIR="${CMAKE_CURRENT_BINARY_DIR}/ArFileSystemTests")

target_compile_definitions(
    flux.Hydra.MaterialXXmlTests
    PRIVATE FLUX_MATERIALX_DIR="${flux_materialx_root}")

set_tests_properties(
    flux.Hydra.MaterialXXmlTests
    PROPERTIES ENVIRONMENT "PXR_MTLX_STDLIB_SEARCH_PATHS=${MATERIALX_STDLIB_DIR}")

target_compile_definitions(
    flux.Hydra.RenderTests
    PRIVATE HDFLUX_PLUGIN_PATH="$<TARGET_FILE_DIR:hdFLux>/../usd_plugins"
            HDFLUX_TEST_OUTPUT_DIR="${CMAKE_CURRENT_BINARY_DIR}/RenderTests")

set_tests_properties(flux.Hydra.RenderTests PROPERTIES LABELS integration TIMEOUT 120
                                                       RESOURCE_LOCK flux_render)

set_tests_properties(
    flux.Hydra.RenderTests
    PROPERTIES ENVIRONMENT "PXR_MTLX_STDLIB_SEARCH_PATHS=${KRR_HFS}/houdini/materialx/libraries")
