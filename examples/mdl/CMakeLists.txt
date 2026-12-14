#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/nvidia
    DESTINATION "examples/mdl"
    USE_SOURCE_PERMISSIONS
    FILES_MATCHING
    PATTERN "*"
    )
