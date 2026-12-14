#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting library
set(PROJECT_NAME io-scene-scene)

# collect sources
set(PROJECT_HEADERS
    "i_scene_attr_resv_id.h"
    "i_scene_journal_types.h"
    "i_scene_mdl_sdk.h"
    "i_scene_scene_element.h"
    "i_scene_scene_element_base.h"
    "scene_scene_element_inline.h"
    )

set(PROJECT_SOURCES
    scene_mdl_sdk.cpp
    ${PROJECT_HEADERS}
    )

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
