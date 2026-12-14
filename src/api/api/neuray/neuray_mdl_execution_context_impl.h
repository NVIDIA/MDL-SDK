/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

#ifndef API_API_NEURAY_NEURAY_MDL_EXECUTION_CONTEXT_IMPL_H
#define API_API_NEURAY_NEURAY_MDL_EXECUTION_CONTEXT_IMPL_H

#include <mi/neuraylib/imdl_execution_context.h>

#include <string>
#include <mi/base/interface_implement.h>

namespace MI {

namespace MDL { class Execution_context; }

namespace NEURAY {

/// The execution context
class Mdl_execution_context_impl
  : public mi::base::Interface_implement<mi::neuraylib::IMdl_execution_context>
{
public:

    /// Constructor
    ///
    /// \param context   Wraps (and takes ownership) of the given context, or \p nulptr.
    Mdl_execution_context_impl( MDL::Execution_context* context);

    virtual ~Mdl_execution_context_impl();

    // public API methods

    mi::Size get_messages_count() const final;

    mi::Size get_error_messages_count() const final;

    const mi::neuraylib::IMessage* get_message(mi::Size index) const final;

    const mi::neuraylib::IMessage* get_error_message(mi::Size index) const final;

    void clear_messages() final;

    void add_message(
        mi::neuraylib::IMessage::Kind kind,
        mi::base::Message_severity severity,
        mi::Sint32 code,
        const char* message) final;

    mi::Size get_option_count() const final;

    const char* get_option_name(mi::Size index) const final;

    const char* get_option_type(const char* name) const final;

    mi::Sint32 get_option(const char* name, const char*& value) const final;

    mi::Sint32 get_option(const char* name, mi::Sint32& value) const final;

    mi::Sint32 get_option(const char* name, mi::Float32& value) const final;

    mi::Sint32 get_option(const char* name, bool& value) const final;

    mi::Sint32 get_option(const char* name, const mi::base::IInterface** value) const final;

    mi::Sint32 set_option(const char* name, const char* value) final;

    mi::Sint32 set_option(const char* name, mi::Sint32 value) final;

    mi::Sint32 set_option(const char* name, mi::Float32 value) final;

    mi::Sint32 set_option(const char* name, bool value) final;

    mi::Sint32 set_option(const char* name, const mi::base::IInterface* value) final;

    // internal methods

    MDL::Execution_context& get_context() const;

private:

    MDL::Execution_context* m_context;
};

/// Unwraps the passed execution context, i.e., casts to the implementation class.
///
/// Returns address of \p default_context if \p context is \c nullptr.
MDL::Execution_context* unwrap_context(
    mi::neuraylib::IMdl_execution_context* context,
    MDL::Execution_context& default_context);

/// Unwraps the passed execution context, i.e., casts to the implementation class.
///
/// Returns address of \p default_context if \p context is \c nullptr.
const MDL::Execution_context* unwrap_context(
    const mi::neuraylib::IMdl_execution_context* context,
    const MDL::Execution_context& default_context);

/// Unwraps the passed execution context, i.e., casts to the implementation class, clears
/// all messages and sets the result to 0.
///
/// Uses \p default_context if \p context is \c nullptr.
MDL::Execution_context* unwrap_and_clear_context(
    mi::neuraylib::IMdl_execution_context* context,
    MDL::Execution_context& default_context);

} // namespace NEURAY

} // namespace MI

#endif // API_API_NEURAY_NEURAY_MDL_EXECUTION_CONTEXT_IMPL_H
