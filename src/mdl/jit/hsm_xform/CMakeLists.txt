#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting library
set(PROJECT_NAME mdl-jit-hsm_xform)

# collect sources
set(PROJECT_HEADERS
    "hsm_adapt.h"
    )

set(PROJECT_SOURCES
    "hsm_adapt.cpp"
    "hsm_type_remap.cpp"
    ${PROJECT_HEADERS}
    )

# create target from template
create_from_base_preset(
    TARGET ${PROJECT_NAME}
    SOURCES ${PROJECT_SOURCES}
    # hsm_adapt.h depends on generated LLVM headers
    NO_HEADER_CHECK
    )

# additional definitions
target_compile_definitions(${PROJECT_NAME}
    PRIVATE
        # LLVM include files require this
        "__STDC_CONSTANT_MACROS"
        "__STDC_FORMAT_MACROS"
        "__STDC_LIMIT_MACROS"
    )

if(NOT MSVC)
    # LLVM does not use RTTI
    target_compile_options(${PROJECT_NAME}
        PRIVATE
            "$<$<COMPILE_LANGUAGE:CXX>:-fno-rtti>"
        )
    target_compile_definitions(${PROJECT_NAME}
        PRIVATE
            "$<$<COMPILE_LANGUAGE:CXX>:NO_RTTI>"
        )
endif()

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    # GCC's -Wmismatched-new-delete fires on new llvm::GlobalVariable: LLVM's
    # co-allocating User::operator new is paired with a plain operator delete,
    # which GCC flags on the constructor's exception-cleanup path. Same
    # suppression as generator_jit, which builds the same construct.
    target_compile_options(${PROJECT_NAME}
        PRIVATE
            "-Wno-mismatched-new-delete"
        )
endif()

# LLVM headers only: this static lib compiles against LLVM but does not link it;
# the final product (SDK library or the adapt_hsm tool) provides the LLVM libs.
target_add_dependencies(TARGET ${PROJECT_NAME}
    DEPENDS
        llvm
    NO_LINKING
    NO_RUNTIME_COPY
    )
