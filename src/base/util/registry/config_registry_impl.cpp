/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/// \file
/// \brief The configuration registry implementation.

#include "pch.h"

#include "config_registry_impl.h"

#include <base/util/string_utils/i_string_lexicographic_cast.h>
#include <algorithm>
#include <cctype>
#include <ostream>
#include <vector>

namespace MI {
namespace CONFIG {

Config_registry_impl::~Config_registry_impl()
{}


// Retrieving a value.
// \param name name of the value
// \return its value or the empty type iff not registered
std::any Config_registry_impl::get_value(
    const std::string& name) const
{
    std::map<std::string, std::any>::const_iterator it = m_values.find(name);

    if (it != m_values.end())
        return it->second;
    else
        return std::any();
}


// Registering a value.
// \param name name of the value
// \param value the value
bool Config_registry_impl::add_value(
    const std::string& name,
    const std::any& value)
{
    std::pair<std::map<std::string, std::any>::iterator, bool> result =
        m_values.insert(std::make_pair(name, value));
/*
    // this would add dependency on base/lib/log!
    if (!result.second)
        LOG::mod_log->debug(M_CONFIG, LOG::Mod_log::C_DISK,
            "insertion of value %s into config registry failed", name.c_str());
 */
    return result.second;
}


// Registering a value into a list of values of the same type.
// \param name name of the value
// \param value the value
// \return success of registration
bool Config_registry_impl::add_value_multiple(
    const std::string& name,
    const std::any& value)
{
    typedef std::vector<std::any> Many;

    if (!value.has_value()) {
        // we do not support containers of void type
        return false;
    }

    bool result = false;

    std::map<std::string, std::any>::iterator it = m_values.find(name);
    if (it != m_values.end()) {
        Many* val = std::any_cast<Many>(&it->second);
        if (!val)
            // we do have a problem!
            result = false;
        else {
            val->push_back(value);
            result = true;
        }
    }
    else {
        Many val;
        val.push_back(value);
        result = add_value(name, std::any(val));
    }
    return result;
}


// Update, ie overwrite the existing value with the given one.
// \param name name of the value
// \param value the value
void Config_registry_impl::overwrite_value(
    const std::string& name,
    const std::any& value)
{
    std::map<std::string, std::any>::iterator it = m_values.find(name);
    if (it != m_values.end())
        m_values.erase(it);
    add_value(name, value);
}


void stream_any(std::ostream& os, const std::any& any)
{
    if (any.type() == typeid(int)) {
        const int* v = std::any_cast<int>(&any);
        if (v)
            os << *v;
    }
    else if (any.type() == typeid(float)) {
        const float* v = std::any_cast<float>(&any);
        if (v)
            os << *v;
    }
    else if (any.type() == typeid(bool)) {
        const bool* v = std::any_cast<bool>(&any);
        if (v)
            os << std::boolalpha << *v;
    }
    else if (any.type() == typeid(std::string)) {
        const std::string* v = std::any_cast<std::string>(&any);
        if (v)
            os << v->c_str();
    }
    else if (any.type() == typeid(std::vector<std::any>)) {
        os << '[';
        const std::vector<std::any>* v =
            std::any_cast<std::vector<std::any> >(&any);
        if (v) {
            for (size_t i=0; i<v->size(); ++i) {
                if (i)
                    os << ", ";
                stream_any(os, (*v)[i]);
            }
        }
        os << ']';
    }
}

/// Writing out the current values.
std::ostream& operator<<(std::ostream& os, const Config_registry& configuration)
{
    const Config_registry_impl& config = static_cast<const Config_registry_impl&>(configuration);
    std::map<std::string, std::any>::const_iterator it, end=config.end();
    for (it=config.begin(); it != end; ++it) {
        os << "Value \"" << it->first.c_str() << "\" ";
        stream_any(os, it->second);
        os << std::endl;
    }
    return os;
}

bool as_bool(const std::string& str)
{
    // try interpreting the string as a number
    const std::optional<double> num(STRING::lexicographic_cast_s<double>(str));
    if (num.has_value()) // valid conversion
        return static_cast<bool>(static_cast<double>(num.value()) != 0);

    // it's not a number, check strings
    std::string lower(str);
    std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
    return lower == "true" || lower == "on" || lower == "yes";
}

}
}
