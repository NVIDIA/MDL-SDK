#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting library
set(PROJECT_NAME mdl-compiler-coco)

# collect sources
set(PROJECT_HEADERS 
    "Action.h"
    "BitArray.h"
    "CharClass.h"
    "CharSet.h"
    "Comment.h"
    "DFA.h"
    "Generator.h"
    "Graph.h"
    "HashTable.h"
    "Melted.h"
    "Node.h"
    "Parser.h"
    "ParserGen.h"
    "Position.h"
    "Scanner.h"
    "Sets.h"
    "SortedList.h"
    "State.h"
    "Symbol.h"
    "Tab.h"
    "Target.h"
    )

set(PROJECT_SOURCES
    "Action.cpp"
    "BitArray.cpp"
    "CharSet.cpp"
    "Coco.cpp"
    "DFA.cpp"
    "Generator.cpp"
    "HashTable.cpp"
    "Node.cpp"
    "Parser.cpp"
    "ParserGen.cpp"
    "Scanner.cpp"
    "SortedList.cpp"
    "State.cpp"
    "Symbol.cpp"
    "Tab.cpp"
    ${PROJECT_HEADERS}
    )

# create target from template
create_from_base_preset(
    TARGET ${PROJECT_NAME}
    TYPE EXECUTABLE
    SOURCES ${PROJECT_SOURCES}
    # Exclude third-party sources from standalone header checks.
    NO_HEADER_CHECK
)
