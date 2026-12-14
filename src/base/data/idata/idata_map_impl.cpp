/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/** \file
 ** \brief Source for the IMap implementations.
 **/

#include "pch.h"

#include "idata_map_impl.h"

#include <mi/neuraylib/ifactory.h>
#include <mi/neuraylib/istring.h>

#include <base/system/main/i_assert.h>

#include "i_idata_factory.h"

namespace MI {

namespace IDATA {

mi::base::IInterface* Map_impl::create_instance(
    const Factory* factory,
    DB::Transaction* transaction,
    mi::Uint32 argc,
    const mi::base::IInterface* argv[])
{
    if( argc != 1)
        return nullptr;

    mi::base::Handle string( argv[0]->get_interface<mi::IString>());
    if( !string)
        return nullptr;

    const char* value_type_name = string->get_c_str();
    mi::base::Handle map( new Map_impl( factory, transaction, value_type_name));
    return map->successfully_constructed() ? map.extract() : nullptr;
}

Map_impl::Map_impl(
    const Factory* factory, DB::Transaction* transaction, const char* value_type_name)
  : m_transaction( transaction),
    m_value_type_name( value_type_name),
    m_type_name( "Map<" + m_value_type_name + '>')
{
    MI_ASSERT( value_type_name);

    std::string mangled_value_type_name
        = (m_value_type_name == "Interface") ? "Void" : m_value_type_name;
    mi::base::Handle<mi::base::IInterface> element( factory->create(
        transaction, mangled_value_type_name.c_str()));
    m_successfully_constructed = !!element;
}

Map_impl::~Map_impl()
{
    clear();
}

const char* Map_impl::get_key( mi::Size index) const
{
    std::string key;
    if( !index_to_key( index, key))
        return nullptr;

    return m_string_cache.add( key);
}

bool Map_impl::has_key( const char* key) const
{
    if( !key)
        return false;

    auto it = m_map.find( key);
    return it != m_map.end();
}

const mi::base::IInterface* Map_impl::get_value( const char* key) const
{
    if( !key)
        return nullptr;

    auto it = m_map.find( key);
    if( it == m_map.end())
        return nullptr;

    it->second->retain();
    return it->second.get();
}

mi::base::IInterface* Map_impl::get_value( const char* key)
{
    if( !key)
        return nullptr;

    auto it = m_map.find( key);
    if( it == m_map.end())
        return nullptr;

    it->second->retain();
    return it->second.get();
}

const mi::base::IInterface* Map_impl::get_value( mi::Size index) const
{
   std::string key;
    if( !index_to_key( index, key))
        return nullptr;

    return get_value( key.c_str());
}

mi::base::IInterface* Map_impl::get_value( mi::Size index)
{
   std::string key;
    if( !index_to_key( index, key))
        return nullptr;

    return get_value( key.c_str());
}

mi::Sint32 Map_impl::set_value( const char* key, mi::base::IInterface* value)
{
    if( !key || !value)
        return -1;

    auto it = m_map.find( key);
    if( it == m_map.end())
        return -2;

    if( !has_correct_value_type( value))
        return -3;

    it->second = make_handle_dup( value);
    return 0;
}

mi::Sint32 Map_impl::set_value( mi::Size index, mi::base::IInterface* value)
{
    std::string key;
    if( !index_to_key( index, key))
        return -2;

    return set_value( key.c_str(), value);
}

void Map_impl::clear()
{
    {
        std::lock_guard lock( m_cache_lock);
        m_cache_valid = false;
    }
    m_map.clear();
}

mi::Sint32 Map_impl::insert( const char* key, mi::base::IInterface* value)
{
    if( !key || !value)
        return -1;

    auto it = m_map.find( key);
    if( it != m_map.end())
        return -2;

    if( !has_correct_value_type( value))
        return -3;

    {
        std::lock_guard lock( m_cache_lock);
        m_cache_valid = false;
    }

    m_map[key] = make_handle_dup( value);
    return 0;
}

mi::Sint32 Map_impl::erase( const char* key)
{
    if( !key)
        return -1;

    auto it = m_map.find( key);
    if( it == m_map.end())
        return -2;

    {
        std::lock_guard lock( m_cache_lock);
        m_cache_valid = false;
    }

    m_map.erase( it);
    return 0;
}

bool Map_impl::has_correct_value_type( const mi::base::IInterface* value) const
{
    if( !value)
        return false;

    if( m_value_type_name == "Interface")
        return true;

    mi::base::Handle data( value->get_interface<mi::IData>());
    if( !data)
        return false;

    const char* type_name = data->get_type_name();
    if( !type_name)
        return false;

    return m_value_type_name == type_name;
}

bool Map_impl::index_to_key( mi::Size index, std::string& key) const
{
    if( index >= m_map.size())
        return false;

    std::lock_guard lock( m_cache_lock);

    Map_type::const_iterator it;
    mi::Size i;
    if( m_cache_valid && index >= m_cached_index) {
        it = m_cached_iterator;
        i  = m_cached_index;
    } else {
        it = m_map.begin();
        i  = 0;
    }
    MI_ASSERT( i <= index);
    MI_ASSERT( it != m_map.end());

    for( ; i < index; ++i, ++it) {
        MI_ASSERT( it != m_map.end());
    }

    m_cache_valid     = true;
    m_cached_iterator = it;
    m_cached_index    = index;

    key = it->first;
    return true;
}

} // namespace IDATA

} // namespace MI
