/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"

#include "mdltlc_symbols.h"

#undef FMT_SIZE_T
#ifdef MI_PLATFORM_WINDOWS
#  define FMT_SIZE_T        "llu"
#else
#  define FMT_SIZE_T        "zu"
#endif

// ------------------------------- symbols ------------------------------------

// Constructor for a syntax element symbol.
Symbol::Symbol(char const *name)
    : m_name(name)
{
}

// ------------------------------- symbol table -------------------------------

// Constructor.
Symbol_table::Symbol_table(mi::mdl::Memory_arena &arena)
  : m_builder(arena)
  , m_string_arena(arena.get_allocator())
  , m_symbol_map(256, Symbol_map::hasher(), Symbol_map::key_equal(), &arena)
  , m_symbols(256, NULL, &arena)
{
}

// Get or create a new Symbol for the given name.
Symbol *Symbol_table::lookup_symbol(char const *name) const
{
    MDL_ASSERT(name != NULL);
    Symbol_map::const_iterator it = m_symbol_map.find(name);
    if (it == m_symbol_map.end()) {
        return NULL;
    }
    return it->second;
}

// Get or create a new Symbol for the given name.
Symbol *Symbol_table::get_symbol(char const *name)
{
    if (Symbol *ret = lookup_symbol(name))
        return ret;

    name = internalize(name);
    return enter_symbol(name);
}

Symbol *Symbol_table::enter_symbol(char const *ident)
{
    Symbol *res = m_builder.create<Symbol>(ident);
    m_symbol_map[ident] = res;

    return res;
}

// Create a save copy of a string by putting it into the memory arena.
char const *Symbol_table::internalize(char const *s)
{
    size_t l = strlen(s);
    void *p = m_string_arena.allocate(l + 1, 1);

    if (p != NULL) {
        memcpy(p, s, l + 1);
    }
    return reinterpret_cast<const char *>(p);
}
