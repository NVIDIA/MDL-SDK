/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/
/// \file
/// \brief  Utilities for MDL i18n.
///
#pragma once

#include <string>
#include <mi/base/types.h>
#include <base/system/main/i_module.h>
#include <mi/base/interface_declare.h>

namespace MI
{
    namespace SYSTEM
    {
        class Module_registration_entry;
    }
}

namespace MI {
namespace MDL {
namespace I18N {

/// This class is the main interface for translation of MDL strings.
class Mdl_translator_module : public MI::SYSTEM::IModule
{
public:
    static const char* get_name()
    {
        return "I18N";
    }

    static MI::SYSTEM::Module_registration_entry* get_instance();

public:
    /// This class is used as a container for text to be translated and translated text.
    /// See #mi::mdl::i18n::Mdl_translator::translate().
    class Translation_unit
    {
    public:
        /// Specifies optional module name.
        ///
        /// \param module_name
        ///     Module name if available
        ///
        void set_module_name(const char * module_name);
        ///
        /// Gets module name if set.
        ///
        const char * get_module_name() const;
        ///
        /// Specifies optional context information.
        ///
        /// \param context
        ///     Context used for the translation
        ///
        void set_context(const std::string & context);
        ///
        /// Gets context.
        ///
        const std::string & get_context() const;
        ///
        /// Specifies source text to translate.
        ///
        /// \param source
        ///     Source text to translate
        ///
        void set_source(const std::string & source);
        ///
        /// Gets source string.
        ///
        const std::string & get_source() const;
        ///
        /// Stores translated text.
        ///
        /// \param target
        ///     Translated string
        ///
        void set_target(const std::string & target);
        ///
        /// Gets translated text.
        ///
        const std::string & get_target() const;
        ///
        /// Stores target locale.
        ///
        /// \param locale
        ///     Locale
        ///
        void set_locale(const std::string & locale);
        ///
        /// Gets target locale.
        ///
        const std::string & get_locale() const;
    private:
        std::string m_module_name;
        std::string m_context;
        std::string m_source;
        std::string m_target;
        std::string m_locale;
    };

public:
    /// Does the given annotation needs translation.
    ///
    /// \param name Name of the annotation (e.g. "::anno::display_name(string)")
    ///
    /// \return true if this annotation needs to be translated.
    ///
    /// \note   The following annotations are currently translated:
    ///
    ///         "::anno::display_name(string)"
    ///         "::anno::in_group(string,bool)"
    ///         "::anno::in_group(string,string,bool)"
    ///         "::anno::in_group(string,string,string,bool)"
    ///         "::anno::key_words(string[N])"
    ///         "::anno::copyright_notice(string)"
    ///         "::anno::description(string)"
    ///         "::anno::author(string)"
    ///         "::anno::contributor(string)"
    ///         "::anno::unused(string)"
    ///         "::anno::deprecated(string)"
    ///
    virtual bool need_translation(const std::string & name) const = 0;

    /// Translate the source string in the given context (i.e. MDL qualified name)
    ///
    /// \param sentence
    ///     Input/Output translation text.
    ///
    /// \return
    ///     -  0: Text was translated properly.
    ///     - -1: Text was not translated.
    ///     - -2: Translation is disabled.
    ///     - -3: Invalid sentence
    ///
    virtual mi::Sint32 translate(Translation_unit & sentence) const = 0;

    /// Specifies which locale to use to translate annotations.
    ///
    /// \param locale
    ///     The locale to be used.
    ///     Values:
    ///     - a string following ISO 639-1 standard (See https://en.wikipedia.org/wiki/ISO_639-1),
    ///     - empty string will disable any translation
    ///
    /// \return
    ///     -  0: Success
    ///     - -1: Unknown error
    ///
    virtual mi::Sint32 set_locale(const std::string & locale) = 0;

    /// Get the specified locale and test is translation is enabled.
    ///
    /// \param locale
    ///     The locale which is set.
    ///     This parameter is only valid if localization/translation is enabled.
    ///
    /// \return
    ///     - true if localization/translation is enabled.
    ///     - false if localization/translation is disabled.
    ///
    virtual bool is_localization_set(std::string & locale) const = 0;

    /// Cleanup the translation database.
    ///
    /// \return
    ///     -  0: Success
    ///     - -1: Unknown error
    ///
    virtual mi::Sint32 cleanup_database() = 0;
};

} // namespace I18N
} // namespace MDL
} // namespace MI
