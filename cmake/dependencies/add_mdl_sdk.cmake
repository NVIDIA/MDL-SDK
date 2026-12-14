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

# add include directories, wo do not link in general as the shared libraries are loaded manually
target_include_directories(${__TARGET_ADD_DEPENDENCY_TARGET} 
    PRIVATE
        $<TARGET_PROPERTY:mdl::mdl_sdk,INTERFACE_INCLUDE_DIRECTORIES>
    )

# add build dependency
if(MDL_TREAT_RUNTIME_DEPS_AS_BUILD_DEPS)
    add_dependencies(${__TARGET_ADD_DEPENDENCY_TARGET}
        mdl::mdl_sdk
        mdl::mdl_distiller
    )
    if(TARGET mdl::dds)
        add_dependencies(${__TARGET_ADD_DEPENDENCY_TARGET}
            mdl::dds
        )
    endif()
    if(TARGET mdl::openimageio)
        add_dependencies(${__TARGET_ADD_DEPENDENCY_TARGET}
            mdl::openimageio
        )
    endif()
endif()

# runtime dependencies
if(NOT __TARGET_ADD_DEPENDENCY_NO_RUNTIME_COPY)

    if(WINDOWS)

            # instead of copying, we add the library paths the debugger environment
            target_add_vs_debugger_env_path(TARGET ${__TARGET_ADD_DEPENDENCY_TARGET}
                PATHS 
                    ${CMAKE_BINARY_DIR}/src/prod/lib/mdl_sdk/$(Configuration)
                    ${CMAKE_BINARY_DIR}/src/shaders/plugin/dds/$(Configuration)
                    ${CMAKE_BINARY_DIR}/src/shaders/plugin/openimageio/$(Configuration)
                    ${CMAKE_BINARY_DIR}/src/shaders/plugin/mdl_distiller/$(Configuration)
                )

    else()

            # instead of copying, we set the rpath for the MDL SDK in the executables
            # the rpath for plugins is set in the MDL SDK library itself
            target_add_rpath(TARGET ${__TARGET_ADD_DEPENDENCY_TARGET}
                BUILD_RPATHS
                    ${CMAKE_BINARY_DIR}/src/prod/lib/mdl_sdk/${CMAKE_BUILD_TYPE}
                INSTALL_RPATHS
                    "../${CMAKE_INSTALL_LIBDIR}"       # tools
                    "../../../${CMAKE_INSTALL_LIBDIR}" # examples
                )

    endif()

endif()
