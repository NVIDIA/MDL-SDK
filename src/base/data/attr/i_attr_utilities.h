/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/// \file
/// \brief Collection of useful tools.

#ifndef BASE_DATA_ATTR_I_ATTR_UTILITIES_H
#define BASE_DATA_ATTR_I_ATTR_UTILITIES_H

#include "i_attr_type.h"
#include "i_attr_types.h"

#include <string>
#include <cstring>

#include <base/system/stlext/i_stlext_no_unused_variable_warning.h>
#include <base/data/db/i_db_tag.h>

namespace MI {
namespace ATTR {

class Type;

/// Evaluate the given typecode and find out how many fields of which type are available
/// and what is the overall size of the data described by the type. It's important to identify
/// tags (type 't') separately so the serializer stores them as type Tag in .mib files, because
/// impmib for instance remaps tag values.
/// \param the typecode to be evaluated
/// \param[out] type store the type of the primitives here
/// \param[out] count store the count of the primitives here
/// \param[out] size store the overall size here
void eval_typecode(
    Type_code typecode,
    int* type,
    int* count,
    int* size);

//--------------------------------------------------------------------------------------------------

}
}

#endif

