#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# names of the targets and resulting binaries
set(PROJECT_LIB_NAME prod-bin-mdl_distiller_clilib)
set(PROJECT_BIN_NAME prod-bin-mdl_distiller_cli)

# collect sources
set(PROJECT_HEADERS
    "condition_checker.h"
    "framework.h"
    "logger.h"
    "mdl_assert.h"
    "mdl_distiller_utils.h"
    "mdl_printer.h"
    "neuray_factory.h"
    "options.h"
    "user_timer.h"
    )

set(PROJECT_LIB_SOURCES
    "framework.cpp"
    "condition_checker.cpp"
    "logger.cpp"
    "mdl_assert.cpp"
    "mdl_distiller_utils.cpp"
    "mdl_printer.cpp"
    "user_timer.cpp"
    ${PROJECT_HEADERS}
    )

# Keep the printer and its support code in a library so unit tests exercise the
# same implementation as the command-line executable.
create_from_base_preset(
    TARGET ${PROJECT_LIB_NAME}
    TYPE STATIC
    OUTPUT_NAME "libmdl_distiller_cli"
    SOURCES ${PROJECT_LIB_SOURCES}
)

create_from_base_preset(
    TARGET ${PROJECT_BIN_NAME}
    TYPE EXECUTABLE
    OUTPUT_NAME "mdl_distiller_cli"
    EMBED_RC "../../../base/system/main/mdl_core_sdk.rc"
    SOURCES "mdl_distiller_cli.cpp"
    WINDOWS_UNICODE
)

# add mdl and other dependencies
target_add_dependencies(TARGET ${PROJECT_LIB_NAME}
    DEPENDS
        ${LINKER_START_GROUP}
        mdl::mdl_sdk
        ${LINKER_END_GROUP}
    )
# Attach SDK runtime paths to the executable as well as the static library.
target_add_dependencies(TARGET ${PROJECT_BIN_NAME}
    DEPENDS
        ${PROJECT_LIB_NAME}
        mdl::mdl_sdk
    )

# create installation rules
add_target_install(
    TARGET ${PROJECT_BIN_NAME}
    )

# add unit tests
add_unit_tests(POST)
