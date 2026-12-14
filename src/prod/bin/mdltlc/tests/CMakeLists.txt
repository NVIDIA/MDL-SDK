#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting library
set(PROJECT_NAME prod-bin-mdltlc)

create_unit_test(
    NAME
        test_golden
    SOURCES
        ../test_golden.cpp
        ../test_corpus_utils.h
    DEPENDS
        prod-bin-mdltlclib
    )

create_unit_test(
    NAME
        test_corpus
    SOURCES
        ../test_corpus.cpp
        ../test_corpus_utils.h
    DEPENDS
        prod-bin-mdltlclib
    )

create_unit_test(
    NAME
        test_basics
    SOURCES
        ../test_basics.cpp
    DEPENDS
        prod-bin-mdltlclib
    )

create_unit_test(
    NAME
        test_parser
    SOURCES
        ../test_parser.cpp
    DEPENDS
        prod-bin-mdltlclib
    )

