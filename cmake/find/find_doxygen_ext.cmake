#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

function(FIND_DOXYGEN_EXT)

    if(NOT DOXYGEN_DIR)
        set(DOXYGEN_DIR "NOT-SPECIFIED" CACHE PATH "Directory that contains the Doxygen 'bin' "
            "directory.")
    endif()
    if(NOT GRAPHVIZ_DIR)
        set(GRAPHVIZ_DIR "NOT-SPECIFIED" CACHE PATH "Directory that contains the Graphviz include "
            "dir, libs, and binaries.")
    endif()

    find_program(_DOXYGEN_PATH doxygen HINTS ${DOXYGEN_DIR}/bin ${DOXYGEN_DIR})

    if(NOT _DOXYGEN_PATH)
        message(FATAL_ERROR "Doxygen was not found. Please specify 'DOXYGEN_DIR' or disable "
            "'MDL_BUILD_DOCUMENTATION'.")
        return()
    endif()

    # call --version
    execute_process(COMMAND "${_DOXYGEN_PATH}" "--version"
        OUTPUT_VARIABLE _DOXYGEN_VERSION_STRING
        ERROR_VARIABLE _DOXYGEN_VERSION_STRING
    )
    if(NOT _DOXYGEN_VERSION_STRING)
        message(STATUS "_DOXYGEN_PATH: ${_DOXYGEN_PATH}")
        message(FATAL_ERROR "Doxygen version could not be determined.")
        return()
    endif()

    # check version
    STRING(REGEX MATCH "[0-9]+\\.[0-9]+\\.[0-9]+" _DOXYGEN_VERSION_STRING ${_DOXYGEN_VERSION_STRING})
    if(NOT ${_DOXYGEN_VERSION_STRING} STREQUAL "1.17.0")
        message(WARNING "Doxygen version ${_DOXYGEN_VERSION_STRING} is different from recommended"
            " version 1.17.0.")
    endif()

    find_program(_DOT_PATH NAMES dot HINTS ${GRAPHVIZ_DIR}/bin)

    set(MDL_DEPENDENCY_DOXYGEN_PATH ${_DOXYGEN_PATH} CACHE INTERNAL "doxygen binary")
    set(MDL_DEPENDENCY_DOT_PATH ${_DOT_PATH} CACHE INTERNAL "dot binary")
    if(EXISTS ${_DOT_PATH})
        set(MDL_DEPENDENCY_DOT_FOUND ON CACHE INTERNAL "")
    else()
        # No warning/error message if not found.
        set(MDL_DEPENDENCY_DOT_FOUND OFF CACHE INTERNAL "")
    endif()

    if(MDL_LOG_DEPENDENCIES)
        message(STATUS "[INFO] MDL_DEPENDENCY_DOXYGEN_PATH:              ${MDL_DEPENDENCY_DOXYGEN_PATH}")
        message(STATUS "[INFO] MDL_DEPENDENCY_DOT_PATH:                  ${MDL_DEPENDENCY_DOT_PATH}")
    endif()

endfunction()
