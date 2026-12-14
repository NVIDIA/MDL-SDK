#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# -------------------------------------------------------------------------------------------------
# script expects the following variables:
# - __TARGET_ADD_DEPENDENCY_TARGET
# - __TARGET_ADD_DEPENDENCY_DEPENDS
# - __TARGET_ADD_DEPENDENCY_COMPONENTS
# - __TARGET_ADD_DEPENDENCY_NO_RUNTIME_COPY
# - __TARGET_ADD_DEPENDENCY_NO_LINKING
# -------------------------------------------------------------------------------------------------

# assuming the find_python_dev_ext script was successful
# if not, this is an error case. The corresponding project should not have been selected for build.
if(NOT MDL_PYTHON_DEV_FOUND)
    message(FATAL_ERROR "The dependency \"${__TARGET_ADD_DEPENDENCY_DEPENDS}\" for target \"${__TARGET_ADD_DEPENDENCY_TARGET}\" could not be resolved.")
else()

    # add the include directory
    target_include_directories(${__TARGET_ADD_DEPENDENCY_TARGET} 
        PRIVATE
            ${MDL_DEPENDENCY_PYTHON_DEV_INCLUDE}
        )

    if(MACOSX)
        # Resolve Python symbols from the interpreter that imports the module. Linking
        # libpython binds them to a second runtime (two-level namespace), which crashes
        # on import when the interpreter has Python linked in statically.
        target_link_options(${__TARGET_ADD_DEPENDENCY_TARGET} PRIVATE "LINKER:-undefined,dynamic_lookup")
    else()
    # static library
    target_link_libraries(${__TARGET_ADD_DEPENDENCY_TARGET} 
        PRIVATE
            # ${LINKER_WHOLE_ARCHIVE}
            ${MDL_DEPENDENCY_PYTHON_DEV_LIBS}
            # ${LINKER_NO_WHOLE_ARCHIVE}
        )
    endif()

endif()
