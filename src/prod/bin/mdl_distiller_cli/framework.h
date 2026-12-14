/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/
/// \file framework.h
/// \brief Framework to schedule and execute rule sets on MDL expressions

#pragma once

#include <mi/mdl_sdk.h>

// Helper classes
#include "mdl_assert.h"

// MDL projection classes
#include "options.h"

using mi::neuraylib::INeuray;
using mi::neuraylib::IValue;
using mi::neuraylib::IExpression_direct_call;
using mi::neuraylib::ITransaction;
using mi::neuraylib::IMdl_impexp_api;
using mi::neuraylib::ICompiled_material;

/// Main framework that offers high level methods to convert a compiled MDL material to
/// an MDL expression, applies rules sets, and prints the result in MDL syntax.
/// Multiple frameworks can be used at the same time.
/// TODO: more functions to access baked results etc.
///
class Mdl_projection_framework {
    // prevent the copy constructor from working
    Mdl_projection_framework( const Mdl_projection_framework& fw);
    // prevent the assignment operator from working
    Mdl_projection_framework& operator=( const Mdl_projection_framework&);

public:
    /// Constructs internal MDL expression representation from compiled material.
    Mdl_projection_framework();
};

/// Main function to project an MDL material.
/// Uses an instance compiled material in an ICompiled_material as input,
/// converts it to an MDL expression, applies selected rule sets, optionally
/// bakes function call graphs into textures, and returns the result
/// as a new ICompiled_material. Writes the resulting MDL modules to 'out'
/// if non-null and writes generated textures to disc.
/// It also checks whether the generated modules compile.
///
/// May require adaption to particular use cases.
///
/// \return 0 in case of a failure or if options->test_module is set
///           to false. Otherwise it returns the new ICompiled_material with 
///           a reference count of 1.
///
const ICompiled_material* mdl_distill( INeuray* neuray, // only used in printer.cpp:strip_path()
                                       IMdl_impexp_api* mdl_impexp_api,
                                       ITransaction* transaction,
                                       const ICompiled_material* compiled_material,
                                       const char* material_name,
                                       const char* target,
                                       Options* options,
                                       double add_to_total_time = 0,
                                       std::ostream* out = 0);
