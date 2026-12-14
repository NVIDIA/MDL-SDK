#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

function(get_python_config_variable PYTHON_EXECUTABLE VARIABLE_NAME RESULT_VARIABLE)
    execute_process(
        COMMAND "${PYTHON_EXECUTABLE}"
        "-c" "import sysconfig;print(sysconfig.get_config_var('${VARIABLE_NAME}'))"
        OUTPUT_VARIABLE _CONFIG_VARIABLE
        ERROR_VARIABLE _CONFIG_VARIABLE
    )

    if(NOT _CONFIG_VARIABLE)
        message(STATUS "_CONFIG_VARIABLE: ${_CONFIG_VARIABLE}")
        message(FATAL_ERROR "Python config variable ${_CONFIG_VARIABLE} could not be determined.")
        return()
    endif()

    string(STRIP ${_CONFIG_VARIABLE} _CONFIG_VARIABLE_STRIPPED)
    set(${RESULT_VARIABLE} "${_CONFIG_VARIABLE_STRIPPED}" PARENT_SCOPE)
endfunction()

function(FIND_PYTHON_DEV_EXT)
    if(NOT PYTHON_DIR)
        set(PYTHON_DIR "PYTHON_DIR-NOTFOUND" CACHE PATH "Directory that contains the python dev library and the corresponding headers.")
    endif()
    #-----------------------------------------------------------------------------------------------

    # use the cmake built-in find script (requires 3.12)
    if(EXISTS ${PYTHON_DIR})
        # message(STATUS " Try forcing PYTHON_DIR: ${PYTHON_DIR}")
        set(Python3_ROOT_DIR ${PYTHON_DIR})
        set(Python3_FIND_STRATEGY LOCATION)
    else()
        message(WARNING "Specified \"PYTHON_DIR=${PYTHON_DIR}\" does not exist. Trying to find a system installation.")
    endif()
    find_package (Python3 COMPONENTS Interpreter Development)

    # use the found interpreter as the default python interpreter tool
    if(TARGET Python3::Interpreter)
        # message(STATUS " Found Python3::Interpreter")
        # message(STATUS " Python_EXECUTABLE: ${Python3_EXECUTABLE}")
        # message(STATUS " Python_VERSION: ${Python3_VERSION}")
        if (NOT python_PATH)
            set(python_PATH ${Python3_EXECUTABLE} CACHE FILEPATH "Path of the Python 3.8+ binary." FORCE)
        endif()
    else()
        message(WARNING " Failed to find Python3::Interpreter")
    endif()

    # python dev
    if(TARGET Python3::Python)
        # message(STATUS " Found Python3::Python")
        # message(STATUS " Python3_INCLUDE_DIRS: ${Python3_INCLUDE_DIRS}")
        # message(STATUS " Python3_LIBRARY_DIRS: ${Python3_LIBRARY_DIRS}")
        # message(STATUS " Python3_LIBRARIES: ${Python3_LIBRARIES}")
        # message(STATUS " Python3_LIBRARY_RELEASE: ${Python3_LIBRARY_RELEASE}")
        # message(STATUS " Python3_RUNTIME_LIBRARY_DIRS: ${Python3_RUNTIME_LIBRARY_DIRS}")
        if(NOT PYTHON_DIR)
            get_filename_component(_PYTHON_DIR ${Python3_LIBRARY_DIRS} DIRECTORY)
            set(PYTHON_DIR ${_PYTHON_DIR} CACHE PATH "Directory that contains the python dev library and the corresponding headers." FORCE)
        endif()
    else()
        if(LINUX OR MACOSX)
            set(_OS_MESSAGE " install the 'python3-dev' package or")
        endif()
        message(FATAL_ERROR "The dependency \"python\" could not be resolved. Please${_OS_MESSAGE} specify 'PYTHON_DIR', or disable 'MDL_ENABLE_PYTHON_BINDINGS'.")
    endif()

    get_python_config_variable(${Python3_EXECUTABLE} "EXT_SUFFIX" _PYTHON_EXT_SUFFIX)

    # store paths that are later used in the add_python.cmake
    set(MDL_DEPENDENCY_PYTHON_DEV_INCLUDE ${Python3_INCLUDE_DIRS} CACHE INTERNAL "python headers")
    set(MDL_DEPENDENCY_PYTHON_DEV_LIBS ${Python3_LIBRARY_RELEASE} CACHE INTERNAL "python libs")
    set(MDL_DEPENDENCY_PYTHON_DEV_EXE ${Python3_EXECUTABLE} CACHE INTERNAL "python interpreter")
    set(MDL_DEPENDENCY_PYTHON_DEV_EXT_SUFFIX ${_PYTHON_EXT_SUFFIX} CACHE INTERNAL "python EXT_SUFFIX")
    set(MDL_PYTHON_DEV_FOUND ON CACHE INTERNAL "")

    if(MDL_LOG_DEPENDENCIES)
        message(STATUS "[INFO] MDL_DEPENDENCY_PYTHON_DEV_INCLUDE:        ${MDL_DEPENDENCY_PYTHON_DEV_INCLUDE}")
        message(STATUS "[INFO] MDL_DEPENDENCY_PYTHON_DEV_LIBS:           ${MDL_DEPENDENCY_PYTHON_DEV_LIBS}")
        message(STATUS "[INFO] MDL_DEPENDENCY_PYTHON_DEV_EXE:            ${MDL_DEPENDENCY_PYTHON_DEV_EXE}")
        message(STATUS "[INFO] MDL_DEPENDENCY_PYTHON_DEV_EXT_SUFFIX:     ${MDL_DEPENDENCY_PYTHON_DEV_EXT_SUFFIX}")
    endif()
endfunction()
