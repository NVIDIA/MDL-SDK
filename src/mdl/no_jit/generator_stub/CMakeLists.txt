#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting library
set(PROJECT_NAME mdl-no_jit-generator_stub)

# collect sources
set(PROJECT_SOURCES 
    "generator_stub.cpp"
    "libbsdf_general_tables_stub.cpp"
    "libbsdf_multiscatter_tables_stub.cpp"
    )

# create target from template
create_from_base_preset(
    TARGET ${PROJECT_NAME}
    SOURCES ${PROJECT_SOURCES}
)

# add dependencies
target_add_dependencies(TARGET ${PROJECT_NAME} 
    DEPENDS 
        boost
    )
