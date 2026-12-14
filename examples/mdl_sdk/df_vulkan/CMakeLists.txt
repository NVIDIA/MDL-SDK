#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting example
set(PROJECT_NAME examples-mdl_sdk-df_vulkan)

# collect resources
set(PROJECT_RESOURCES
    "mdl_runtime.glsl"
    "mdl_target_code_types.glsl"
    "path_trace.comp"
    "display.vert"
    "display.frag"
    )

# collect sources
set(PROJECT_SOURCES
    "example_df_vulkan.cpp"
    )

# create target from template
create_from_base_preset(
    TARGET ${PROJECT_NAME}
    TYPE EXECUTABLE
    OUTPUT_NAME "df_vulkan"
    SOURCES ${PROJECT_SOURCES}
    EXAMPLE
)

# add dependencies
target_add_dependencies(TARGET ${PROJECT_NAME}
    DEPENDS
        vulkan
        glfw
        imgui
        mdl::mdl_sdk
        mdl_sdk::shared
    )

# add material support
if(MDL_ENABLE_MATERIALX)
    target_add_dependencies(TARGET ${PROJECT_NAME}
        DEPENDS
            materialx
        )
    gather_materialx_content()
    target_add_content(TARGET ${PROJECT_NAME}
        FILE_BASE "${MDL_DEPENDENCY_MATERIALX_BASE_DIR}/"
        TARGET_BASE "materialx/"
        DEP_NAME "content_mtlx"
        FILES ${_MATERIALX_MTLX_FILENAMES}
        )
    target_add_content(TARGET ${PROJECT_NAME}
        FILE_BASE "${MDL_DEPENDENCY_MATERIALX_BASE_DIR}/libraries/mdl/materialx/"
        TARGET_BASE "materialx/mdl/materialx/"
        DEP_NAME "content_mdl"
        FILES ${_MATERIALX_MDL_MODULE_FILENAMES}
        )
endif()

# copy additional resources
target_add_content(TARGET ${PROJECT_NAME}
    FILES ${PROJECT_RESOURCES}
    )

# organize IDE folder
source_group("glsl" FILES ${PROJECT_RESOURCES})

# creates a user settings file to setup the debugger (visual studio only, otherwise this is a no-op)
target_create_vs_user_settings(TARGET ${PROJECT_NAME})

# create installation rules
add_target_install(
    TARGET ${PROJECT_NAME}
    DESTINATION "examples/mdl_sdk/df_vulkan"
    INCLUDE
        "${PROJECT_RESOURCES}"
        "*.mdl"
        "*.mtlx"
    )
