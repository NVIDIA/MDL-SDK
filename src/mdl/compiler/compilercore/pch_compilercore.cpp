/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/
/**
   \file
   \brief        Precompiled header generation file.
*/

#ifdef WIN_NT

#include <mi/base/interface_implement.h>
#include <mi/base/iallocator.h>
#include <mi/base/handle.h>

#include <string>
#include <vector>
#include <boost/unordered_map.hpp>
#include <boost/unordered_set.hpp>
#include <list>
#include <utility>

#include <base/system/stlext/i_stlext_concepts.h>

// mdl_compiler specific:
#include <mi/mdl/mdl_annotations.h>
#include <mi/mdl/mdl_archiver.h>
#include <mi/mdl/mdl_code_generators.h>
#include <mi/mdl/mdl_declarations.h>
#include <mi/mdl/mdl_definitions.h>
#include <mi/mdl/mdl_expressions.h>
#include <mi/mdl/mdl_file_resolver.h>
#include <mi/mdl/mdl_file_utils.h>
#include <mi/mdl/mdl_generated_code.h>
#include <mi/mdl/mdl_generated_dag.h>
#include <mi/mdl/mdl_generated_executable.h>
#include <mi/mdl/mdl_positions.h>
#include <mi/mdl/mdl_manifest.h>
#include <mi/mdl/mdl_messages.h>
#include <mi/mdl/mdl_modules.h>
#include <mi/mdl/mdl_names.h>
#include <mi/mdl/mdl_options.h>
#include <mi/mdl/mdl_printers.h>
#include <mi/mdl/mdl_statements.h>
#include <mi/mdl/mdl_streams.h>
#include <mi/mdl/mdl_symbols.h>
#include <mi/mdl/mdl_types.h>
#include <mi/mdl/mdl_values.h>

#endif // WIN_NT

// Include the general precompiled header file AS LAST FILE:
#include "pch.h"
