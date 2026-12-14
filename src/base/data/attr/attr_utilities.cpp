/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/// \file
/// \brief Collection of useful tools.

#include "pch.h"

#include "i_attr_utilities.h"
#include "i_attr_type.h"
#include "attr.h"

#include <base/lib/log/i_log_logger.h>

#include <mi/math.h>

#include <sstream>

namespace MI {
namespace ATTR {

using namespace std;
using namespace LOG;

using namespace mi::math;



// evaluate the given typecode and find out how many fields of which type are
// available and what is the overall size of the data described by the type.
// It's important to identify tags (type 't') separately so the serializer
// stores them as type Tag in .mib files, because impmib remaps tag values.
void eval_typecode(
    Type_code typecode,                                 // the typecode to be evaluated
    int* type,                                          // store the type of the primitives here
    int* count,                                         // store the count of the primitives here
    int* size)                                          // store the overall size here
{
    *type = *count = *size = 0;
    switch(typecode) {
      case TYPE_BOOLEAN:                *type = 'c'; *size = 1; *count = 1;     break;
      case TYPE_INT8:                   *type = 'c'; *size = 1; *count = 1;     break;
      case TYPE_INT16:                  *type = 's'; *size = 2; *count = 1;     break;
      case TYPE_INT32:                  *type = 'i'; *size = 4; *count = 1;     break;
      case TYPE_INT64:                  *type = 'q'; *size = 8; *count = 1;     break;
      case TYPE_SCALAR:                 *type = 'f'; *size = 4; *count = 1;     break;
      case TYPE_VECTOR2:                *type = 'f'; *size = 4; *count = 2;     break;
      case TYPE_VECTOR3:                *type = 'f'; *size = 4; *count = 3;     break;
      case TYPE_VECTOR4:                *type = 'f'; *size = 4; *count = 4;     break;
      case TYPE_DSCALAR:                *type = 'd'; *size = 8; *count = 1;     break;
      case TYPE_DVECTOR2:               *type = 'd'; *size = 8; *count = 2;     break;
      case TYPE_DVECTOR3:               *type = 'd'; *size = 8; *count = 3;     break;
      case TYPE_DVECTOR4:               *type = 'd'; *size = 8; *count = 4;     break;
      case TYPE_MATRIX:                 *type = 'f'; *size = 4; *count = 16;    break;
      case TYPE_DMATRIX:                *type = 'd'; *size = 8; *count = 16;    break;
      case TYPE_STRING:                 *type = '*'; *size = sizeof(void*); *count = 1; break;
      case TYPE_COLOR:                  *type = 'f'; *size = 4; *count = 4;     break;
      case TYPE_RGB_FP:                 *type = 'f'; *size = 4; *count = 3;     break;
      case TYPE_TAG:                    *type = 't'; *size = 4; *count = 1;     break;
      case TYPE_ENUM:                   *type = 'i'; *size = 4; *count = 1;     break;
      case TYPE_VECTOR2I:               *type = 'i'; *size = 4; *count = 2;     break;
      case TYPE_VECTOR3I:               *type = 'i'; *size = 4; *count = 3;     break;
      case TYPE_VECTOR4I:               *type = 'i'; *size = 4; *count = 4;     break;
      case TYPE_VECTOR2B:               *type = 'c'; *size = 1; *count = 2;     break;
      case TYPE_VECTOR3B:               *type = 'c'; *size = 1; *count = 3;     break;
      case TYPE_VECTOR4B:               *type = 'c'; *size = 1; *count = 4;     break;
      case TYPE_MATRIX2X2:              *type = 'f'; *size = 4; *count = 4;     break;
      case TYPE_MATRIX2X3:              *type = 'f'; *size = 4; *count = 6;     break;
      case TYPE_MATRIX3X2:              *type = 'f'; *size = 4; *count = 6;     break;
      case TYPE_MATRIX3X3:              *type = 'f'; *size = 4; *count = 9;     break;
      case TYPE_MATRIX4X3:              *type = 'f'; *size = 4; *count = 12;    break;
      case TYPE_MATRIX3X4:              *type = 'f'; *size = 4; *count = 12;    break;
      case TYPE_MATRIX4X2:              *type = 'f'; *size = 4; *count = 8;     break;
      case TYPE_MATRIX2X4:              *type = 'f'; *size = 4; *count = 8;     break;
      case TYPE_SPECTRUM:               *type = 'f'; *size = 4; *count = 3;     break;
      case TYPE_DMATRIX2X2:             *type = 'd'; *size = 8; *count = 4;     break;
      case TYPE_DMATRIX2X3:             *type = 'd'; *size = 8; *count = 6;     break;
      case TYPE_DMATRIX3X2:             *type = 'd'; *size = 8; *count = 6;     break;
      case TYPE_DMATRIX3X3:             *type = 'd'; *size = 8; *count = 9;     break;
      case TYPE_DMATRIX4X3:             *type = 'd'; *size = 8; *count = 12;    break;
      case TYPE_DMATRIX3X4:             *type = 'd'; *size = 8; *count = 12;    break;
      case TYPE_DMATRIX4X2:             *type = 'd'; *size = 8; *count = 8;     break;
      case TYPE_DMATRIX2X4:             *type = 'd'; *size = 8; *count = 8;     break;

      case TYPE_UNDEF:
      case TYPE_STRUCT:
      case TYPE_ARRAY:
      case TYPE_NUM:
          ASSERT(M_ATTR, 0);
    }
}


}
}

