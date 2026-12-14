/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"

#include <sstream>
#include <cstring>

#include "mdltlc_pprint.h"

namespace pp {

void Pretty_print::set_flags(unsigned flags) {
    m_flags |= flags;
}

void Pretty_print::remove_flags(unsigned flags) {
    m_flags &= ~flags;
}

unsigned Pretty_print::flags() {
    return m_flags;
}

void Pretty_print::string(char const *s) {
    int l = strlen(s);
    clear();
    m_current_col += l;
    m_out << s;
}

void Pretty_print::string_with_nl(char const *s) {
    clear();
    while (*s) {
        if (*s == '\n') {
            nl();
        } else {
            clear();
            m_current_col += 1;
            m_out << *s;
        }
        s++;
    }
}

void Pretty_print::chr(char c) {
    clear();
    m_current_col += 1;
    m_out << c;
}

void Pretty_print::escaped_string(char const *s, bool ascii_only) {
    clear();
    while (*s) {
        unsigned char byte = static_cast<unsigned char>(*s);
        if (ascii_only && byte >= 0x80) {
            // Exactly three octal digits prevent following source characters
            // (including digits) from becoming part of the escape sequence.
            m_out << '\\' << char('0' + (byte >> 6))
                  << char('0' + ((byte >> 3) & 7)) << char('0' + (byte & 7));
            m_current_col += 4;
            ++s;
            continue;
        }
        switch (*s) {
        case '\a': m_out << "\\a"; m_current_col += 2; break;
        case '\b': m_out << "\\b"; m_current_col += 2; break;
        case '\f': m_out << "\\f"; m_current_col += 2; break;
        case '\r': m_out << "\\r"; m_current_col += 2; break;
        case '\n': m_out << "\\n"; m_current_col += 2; break;
        case '\t': m_out << "\\t"; m_current_col += 2; break;
        case '\'':
        case '\"':
        case '\\':
            m_current_col += 2;
            m_out << '\\' << *s;
            break;
        default:
            m_current_col += 1;
            m_out << *s;
            break;
        }
        s++;
    }
}

void Pretty_print::integer(int i) {
    std::stringstream s;
    s << i;
    clear();
    m_current_col += s.str().size();
    m_out << s.str();
}

void Pretty_print::floating_point(double d) {
    std::stringstream s;
    s << d;
    clear();
    m_current_col += s.str().size();
    m_out << s.str();
}

void Pretty_print::nl() {
    m_out << "\n";
    m_pending_whitespace = 0;
    m_current_col = 0;
    indent();
}

void Pretty_print::space() {
    if (m_current_col + m_pending_whitespace >= m_margin) {
        nl();
    } else {
        m_pending_whitespace++;
    }
}

void Pretty_print::softbreak() {
    if (m_current_col + m_pending_whitespace >= m_margin) {
        nl();
    }
}

void Pretty_print::with_parens(std::function< void(Pretty_print &) > wrapped) {
    lparen();
    wrapped(*this);
    rparen();
}

void Pretty_print::with_braces(std::function< void(Pretty_print &) > wrapped) {
    lbrace();
    wrapped(*this);
    rbrace();
}

void Pretty_print::with_brackets(std::function< void(Pretty_print &) > wrapped) {
    lbracket();
    wrapped(*this);
    rbracket();
}

void Pretty_print::with_indent(std::function< void(Pretty_print &) > wrapped) {
    ++(*this);
    wrapped(*this);
    --(*this);
}

void Pretty_print::without_indent(std::function< void(Pretty_print &) > wrapped) {
    int old_indent_level = m_indent_level;
    m_indent_level = 0;
    m_current_col = 0;
    m_pending_whitespace = 0;
    wrapped(*this);
    m_indent_level = old_indent_level;
}

void Pretty_print::indent() {
    m_pending_whitespace += m_indent_level * m_indent_spaces;
}

void Pretty_print::clear() {
    if (m_pending_whitespace > 0) {
        for (int i = 0; i < m_pending_whitespace; i++) {
            m_current_col++;
            m_out << ' ';
        }
        m_pending_whitespace = 0;
    }
}

} // namespace pp
