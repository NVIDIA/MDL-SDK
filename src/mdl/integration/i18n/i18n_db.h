/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/
 /// \file
 /// \brief Database for translation of MDL strings.
 ///
#pragma once

#include "i_i18n.h"

namespace MI {
namespace MDL {
namespace I18N {

class Database_impl;

/// This class is used for translation of MDL strings.
class Database
{
public:
    Database();
    ~Database();

    /// Translate the source string in the given context (i.e. MDL qualified name)
    ///
    /// \param sentence  The sentence to translate with context information
    ///
    /// \return The translated string or source string if no translation was found
    mi::Sint32 translate(Mdl_translator_module::Translation_unit & sentence) const;

    /// Cleanup the translation database.
    ///
    /// \return
    ///     -  0: Success
    ///     - -1: Unknown error
    ///
    mi::Sint32 cleanup();

private:
    Database_impl * m_translation_db;
};

} // namespace I18N
} // namespace MDL
} // namespace MI
