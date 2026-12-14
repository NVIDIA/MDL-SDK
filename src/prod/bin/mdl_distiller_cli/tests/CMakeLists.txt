#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

set(PROJECT_NAME prod-bin-mdl_distiller_cli)

create_unit_test(
    NAME
        test_mdl_printer
    SOURCES
        ../test_mdl_printer.cpp
    DEPENDS
        prod-bin-mdl_distiller_clilib
    )
