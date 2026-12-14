#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

set(PROJECT_NAME base-lib-nvcuda)

create_from_base_preset(
    TARGET ${PROJECT_NAME}
    SOURCES "nvcuda.cpp" "nvcuda.h"
    )

target_compile_definitions(${PROJECT_NAME} PRIVATE HAS_CUDA)

# The driver is loaded at runtime; only CUDA headers are needed to build this target.
target_add_dependencies(TARGET ${PROJECT_NAME}
    DEPENDS cuda
    NO_LINKING
    )
target_add_dependencies(TARGET ${PROJECT_NAME}
    DEPENDS system
    )
