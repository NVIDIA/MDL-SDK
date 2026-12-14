#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting library
set(PROJECT_NAME mdl-codegenerators-generator_code)

# collect sources
set(PROJECT_HEADERS 
    "generator_code.h"
	"generator_code_executable_base.h"
	"generator_code_resource_manager.h"
	"generator_code_source_cache.h"
	"generator_code_thread_context.h"
	"generator_code_tools.h"
    )

set(PROJECT_SOURCES 
    "generator_code.cpp"
	"generator_code_executable_base.cpp"
	"generator_code_resource_manager.cpp"
	"generator_code_source_cache.cpp"
	"generator_code_thread_context.cpp"
    ${PROJECT_HEADERS}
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
