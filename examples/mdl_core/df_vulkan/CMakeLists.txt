#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting example
set(PROJECT_NAME examples-mdl_core-df_vulkan)

# -------------------------------------------------------------------------------------------------
# Main Target
# -------------------------------------------------------------------------------------------------

# collect resources
set(PROJECT_RESOURCES
    "mdl_target_code_types.glsl"
    "mdl_runtime.glsl"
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
        mdl::mdl_core
        mdl_core::shared
        vulkan
        glfw
        imgui
        openimageio
    )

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
    DESTINATION "examples/mdl_core/df_vulkan"
    INCLUDE ${PROJECT_RESOURCES}
    )
