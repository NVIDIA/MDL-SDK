#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting library
set(PROJECT_NAME mdl-compiler-compiler_glsl)

# -------------------------------------------------------------------------------------------------
# Main Target
# -------------------------------------------------------------------------------------------------

# collect sources
set(PROJECT_HEADERS
    "compiler_glsl_analysis.h"
    "compiler_glsl_assert.h"
    "compiler_glsl_builtins.h"
    "compiler_glsl_builtin_types.h"
    "compiler_glsl_cc_conf.h"
    "compiler_glsl_compilation_unit.h"
    "compiler_glsl_compiler.h"
    "compiler_glsl_declarations.h"
    "compiler_glsl_definitions.h"
    "compiler_glsl_errors.h"
    "compiler_glsl_exprs.h"
    "compiler_glsl_keywords.h"
    "compiler_glsl_locations.h"
    "compiler_glsl_messages.h"
    "compiler_glsl_optimizer.h"
    "compiler_glsl_predefined_symbols.h"
    "compiler_glsl_printers.h"
    "compiler_glsl_runtime.h"
    "compiler_glsl_stmts.h"
    "compiler_glsl_symbols.h"
    "compiler_glsl_tools.h"
    "compiler_glsl_types.h"
    "compiler_glsl_type_cache.h"
    "compiler_glsl_values.h"
    "compiler_glsl_version.h"
    "compiler_glsl_visitor.h"
    )

set(PROJECT_SOURCES
    "compiler_glsl_analysis.cpp"
    "compiler_glsl_builtins.cpp"
    "compiler_glsl_compilation_unit.cpp"
    "compiler_glsl_compiler.cpp"
    "compiler_glsl_declarations.cpp"
    "compiler_glsl_definitions.cpp"
    "compiler_glsl_errors.cpp"
    "compiler_glsl_exprs.cpp"
    "compiler_glsl_keywords.cpp"
    "compiler_glsl_messages.cpp"
    "compiler_glsl_optimizer.cpp"
    "compiler_glsl_printers.cpp"
    "compiler_glsl_stmts.cpp"
    "compiler_glsl_symbols.cpp"
    "compiler_glsl_types.cpp"
    "compiler_glsl_values.cpp"
    "compiler_glsl_version.cpp"
    "compiler_glsl_visitor.cpp"
    ${PROJECT_HEADERS}
    )


# add the generator files to the solution
set_source_files_properties(${_GENERATED_SOURCES} PROPERTIES HEADER_FILE_ONLY TRUE)
source_group("generator" FILES ${_GENERATED_SOURCES})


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


