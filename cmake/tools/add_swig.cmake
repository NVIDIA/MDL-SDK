#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# -------------------------------------------------------------------------------------------------
# script expects the following variables:
    # - TARGET_ADD_TOOL_DEPENDENCY_TARGET
    # - TARGET_ADD_TOOL_DEPENDENCY_TOOL
# -------------------------------------------------------------------------------------------------

# use a default fallback
find_program(swig_PATH swig)
if(NOT swig_PATH)
    MESSAGE(FATAL_ERROR "The tool dependency \"${TARGET_ADD_TOOL_DEPENDENCY_TOOL}\" for target \"${TARGET_ADD_TOOL_DEPENDENCY_TARGET}\" could not be resolved.")
endif()

# call --version
get_filename_component(swig_PATH_ABS ${swig_PATH} REALPATH)
set(swig_PATH ${swig_PATH_ABS} CACHE FILEPATH "Path of the SWIG binary." FORCE)
execute_process(COMMAND "${swig_PATH}" "-version" 
    OUTPUT_VARIABLE 
        _SWIG_VERSION_STRING 
    ERROR_VARIABLE 
        _SWIG_VERSION_STRING
    )

# check version
if(NOT _SWIG_VERSION_STRING)
    message(STATUS "swig_PATH: ${swig_PATH}")
    message(FATAL_ERROR "SWIG version could not be determined.")
else()
    # parse version number
    STRING(REGEX MATCH "[0-9]+\\.[0-9]+\\.[0-9]+" _SWIG_VERSION_STRING ${_SWIG_VERSION_STRING})
    if(${_SWIG_VERSION_STRING} VERSION_LESS "4.2.1")
        message(FATAL_ERROR "SWIG 4.2.1 is required but SWIG ${_SWIG_VERSION_STRING} was found instead. Please set the CMake option 'swig_PATH' that needs to point to a more recent version.")
    endif()
endif()
