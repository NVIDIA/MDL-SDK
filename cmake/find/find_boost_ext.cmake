#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

function(FIND_BOOST_EXT)

    if(NOT CMAKE_TOOLCHAIN_FILE)
        set(Boost_NO_SYSTEM_PATHS OFF CACHE INTERNAL "")
    else()
        set(Boost_NO_SYSTEM_PATHS ON CACHE INTERNAL "")
    endif()

    #set(Boost_DEBUG ON)

    find_package(Boost)

    set(Boost_FOUND ${Boost_FOUND} CACHE INTERNAL "Dependency boost has been resolved.")

    if(NOT Boost_FOUND)
        message(FATAL_ERROR "The dependency \"boost\" could not be resolved. "
            "Please specify 'CMAKE_TOOLCHAIN_FILE'.")
    else()
        set(MDL_DEPENDENCY_BOOST_INCLUDE ${Boost_INCLUDE_DIRS} CACHE INTERNAL
            "Boost header directory")
        set(MDL_BOOST_FOUND ON CACHE INTERNAL "")

        if(MDL_LOG_DEPENDENCIES)
            message(STATUS "[INFO] MDL_DEPENDENCY_BOOST_INCLUDE:             ${MDL_DEPENDENCY_BOOST_INCLUDE}")
        endif()
    endif()

endfunction()
