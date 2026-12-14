#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

set(PROJECT_NAME examples-mdl_python-tests)

# create target from template
create_from_python_preset(
    TARGET ${PROJECT_NAME}
    MAIN "__init__.py"
    SOURCES
        "__init__.py"
        "setup.py"
        "test_binding.py"
        "test_configuration.py"
        "test_database.py"
        "test_distill_and_bake.py"
        "test_inspection_based.py"
        "test_mi_idata.py"
        "test_mi_neuraylib_ivalue.py"
        "test_module_builder.py"
        "test_modules.py"
        "test_resolve.py"
        "unittest_base.py"
    CREATE_COVERAGE_REPORT
    )
