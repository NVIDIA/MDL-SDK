#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

set(PROJECT_NAME imgui)

set(PROJECT_VERSION 1.90.9) # cb16be3a3fc1f9cd146ae24d52b615f8a05fa93d

# collect sources
set(PROJECT_SOURCES
    "imconfig.h"
    "imgui.h"
    "imgui_internal.h"
    "imstb_rectpack.h"
    "imstb_textedit.h"
    "imstb_truetype.h"
    "imgui.cpp"
    "imgui_demo.cpp"
    "imgui_draw.cpp"
    "imgui_widgets.cpp"
    "imgui_tables.cpp"
    )

if(WINDOWS)
    list(APPEND PROJECT_SOURCES
        "imgui_impl_win32.h"
        "imgui_impl_win32.cpp"
        )

    if(MDL_ENABLE_D3D11_EXAMPLES)
        list(APPEND PROJECT_SOURCES
            "imgui_impl_dx11.cpp"
            "imgui_impl_dx11.h"
        )
    endif()

    if(MDL_ENABLE_D3D12_EXAMPLES)
        list(APPEND PROJECT_SOURCES
            "imgui_impl_dx12.cpp"
            "imgui_impl_dx12.h"
        )
        include_directories(
            AFTER ${MDL_DEPENDENCY_D3D12_INCLUDE} ${MDL_DEPENDENCY_DXGI_INCLUDE}
        )
    endif()
endif()

if(MACOSX)
    list(APPEND PROJECT_SOURCES
        "imgui_impl_osx.h"
        "imgui_impl_osx.mm"
        )
endif()

if(MDL_ENABLE_OPENGL_EXAMPLES OR MDL_ENABLE_VULKAN_EXAMPLES)
    list(APPEND PROJECT_SOURCES
        "imgui_impl_glfw.cpp"
        "imgui_impl_glfw.h"
    )
endif()

if(MDL_ENABLE_OPENGL_EXAMPLES)
    list(APPEND PROJECT_SOURCES
        "imgui_impl_opengl3.cpp"
        "imgui_impl_opengl3.h"
        "imgui_impl_opengl3_loader.h"
    )
endif()

if(MDL_ENABLE_VULKAN_EXAMPLES)
    list(APPEND PROJECT_SOURCES
        "imgui_impl_vulkan.cpp"
        "imgui_impl_vulkan.h"
    )
endif()

# create target from template
create_from_base_preset(
    TARGET ${PROJECT_NAME}
    VERSION ${PROJECT_VERSION}
    SOURCES ${PROJECT_SOURCES}
    EXAMPLE
    # Exclude third-party sources from standalone header checks.
    NO_HEADER_CHECK
)

# add include directories
target_include_directories(${PROJECT_NAME}
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    )

# suppress MacOS/clang specific warning
if(MACOSX)
    target_compile_options(${PROJECT_NAME}
        PRIVATE
            "-Wno-arc-bridge-casts-disallowed-in-nonarc"
        )
endif()

# add dependencies
if(MDL_ENABLE_OPENGL_EXAMPLES OR MDL_ENABLE_VULKAN_EXAMPLES)
    target_add_dependencies(TARGET ${PROJECT_NAME}
        DEPENDS
            glfw
        )
endif()

if(MDL_ENABLE_OPENGL_EXAMPLES)
    target_add_dependencies(TARGET ${PROJECT_NAME}
        DEPENDS
            opengl
        )
endif()

if(MDL_ENABLE_VULKAN_EXAMPLES)
    target_add_dependencies(TARGET ${PROJECT_NAME}
        DEPENDS
            vulkan
        )

    target_compile_definitions(${PROJECT_NAME}
        PRIVATE
            "IMGUI_IMPL_VULKAN_USE_VOLK"
        )
endif()
