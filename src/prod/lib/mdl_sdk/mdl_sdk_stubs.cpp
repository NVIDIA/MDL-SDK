/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/// \file
/// \brief Stubs for the MDL SDK library.

#include "pch.h"


#include <string>
#include <mi/math.h>
#include <base/data/db/i_db_tag.h>
#include <base/system/main/i_assert.h>

namespace mi { namespace neuraylib { class IReader; } }

namespace MI {

namespace DB { class Transaction; }
namespace MDL { enum Resource_mode : mi::Uint32; }
namespace TEXTURE { struct Color_space; }

namespace VOLUME {

DB::Tag load_mdl_volume_texture(
    DB::Transaction* transaction,
    mi::neuraylib::IReader* reader,
    const std::string& filename,
    const std::string& container_filename,
    const std::string& container_membername,
    const std::string& mdl_file_path,
    const std::string& selector,
    MDL::Resource_mode mode,
    bool shared_proxy,
    const TEXTURE::Color_space& color_space,
    mi::Sint32& result)
{

    // This stub should never be invoked.
    MI_ASSERT( false);
    result = -3;
    return {};

}

} // namespace VOLUME

} // namespace MI

