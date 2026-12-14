/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/
/// \file i_serial_classid.h
/// \brief The Classid definition.

#ifndef BASE_DATA_SERIAL_I_CLASSID_H
#define BASE_DATA_SERIAL_I_CLASSID_H

#include <base/system/main/types.h>

namespace MI
{
namespace SERIAL
{
/// Each serializable class needs to have a unique class id so that the can automatically construct
/// an appropriate object for deserialization.
typedef Uint32 Class_id;

/// This is used for cases where the class id is not known.
static const Class_id class_id_unknown = 0;

}
}
#endif
