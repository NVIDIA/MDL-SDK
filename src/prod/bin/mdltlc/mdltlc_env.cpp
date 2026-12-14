/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"

#include "mdltlc_env.h"

bool Environment::bind(
    Symbol const *name, 
    Type const *type, 
    char const *signature) 
{
    Type_map::iterator it = m_type_map.find(name);
    if (it == m_type_map.end()) {
        Type_list types(m_arena.get_allocator());
        types.push_back({ type, signature });
        m_type_map.insert({name, types});
        return true;
    }
    it->second.push_back({ type, signature });
    return false;
}

Environment::Type_list *Environment::find(
    Symbol const *name,
    Environment **binding_env)
{
    Type_map::iterator it = m_type_map.find(name);
    if (it == m_type_map.end()) {
        if (m_enclosing)
            return m_enclosing->find(name, binding_env);
        return nullptr;
    }
    if (binding_env)
        *binding_env = this;
    return &it->second;
}

void Environment::pp(pp::Pretty_print &p) {
    switch (m_kind) {
    case ENV_BUILTIN:
        p.string("-| builtin environment |-");
        break;
    case ENV_ATTRIBUTE:
        p.string("-| attribute environment |-");
        break;
    case ENV_LOCAL:
        p.string("-| local environment |-");
        break;
    }
    p.with_indent([&] (pp::Pretty_print &p) {
            p.nl();
            for (Type_map::iterator it = m_type_map.begin();
                 it != m_type_map.end();
                 ++it) {
                p.string(it->first->get_name());
                p.colon();
                p.space();
                p.with_indent([&] (pp::Pretty_print &p) {
                        bool first = true;
                        for (Type_list::iterator i = it->second.begin();
                             i != it->second.end();
                             ++i) {
                            Type const *t = i->first;
                            if (first) {
                                first = false;
                            } else {
                                p.comma();
                                p.space();
                            }
                            t->pp(p);
                        };
                    });
                p.nl();
            }
        });
}

Environment *Environment::attribute_environment() {
    if (m_kind == Kind::ENV_ATTRIBUTE)
        return this;
    if (m_enclosing)
        return m_enclosing->attribute_environment();
    return nullptr;
}

