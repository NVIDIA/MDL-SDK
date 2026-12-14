/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"

#include <algorithm>
#include <string>
#include <cstdio>
#include <cstring>
#include <cinttypes>
#include <vector>

#include "mdl/compiler/compilercore/compilercore_assert.h"

#include <llvm/BinaryFormat/Dwarf.h>
#include <llvm/DebugInfo/DWARF/DWARFContext.h>
#include <llvm/DebugInfo/DWARF/DWARFUnit.h>
#include <llvm/Object/ObjectFile.h>
#include <llvm/Object/SymbolSize.h>
#include <llvm/Support/Debug.h>
#include <llvm/IR/DebugInfo.h>

#include "generator_jit_exceptions.h"

namespace mi {
namespace mdl {

Dwarf_helper *Dwarf_helper::g_dwarf_helper = nullptr;

// Constructor.
Dwarf_helper::Dwarf_helper(bool enable_exceptions)
: m_enable_exceptions(enable_exceptions)
, m_exception_handler_handle(nullptr)
{
}

// Destructor.
Dwarf_helper::~Dwarf_helper()
{
}

// Read a little-endian uint32 from `data + off`, returning false if the
// read would go past the end of the buffer.
static bool read_u32_le(
    llvm::StringRef data,
    size_t          off,
    uint32_t        &out)
{
    if (off + sizeof(uint32_t) > data.size()) {
        return false;
    }
    std::memcpy(&out, data.data() + off, sizeof(out));
    return true;
}

// Walk the MDL_NOTE_SECTION_NAME section (if any) of the given object file
// and OR together all flag-word descriptors from records of type
// MDL_NOTE_TYPE_OPTIONS that carry our "NVIDIA" vendor name.
//
// The note layout matches what the emitter in generator_jit_llvm.cpp
// produces: a sequence of ELF note records, each consisting of a 3-uint32
// header (namesz, descsz, type) followed by the name (padded to 4 bytes)
// and the descriptor (padded to 4 bytes). On non-ELF object formats the
// same byte sequence is parsed; only the section's SHT_NOTE semantic is
// missing there, which the reader does not care about.
//
// Returns true if a section with the expected name was found (even if no
// usable record was parsed); `flags` is left untouched on records we do
// not recognise. Returns false if the section is absent or unreadable.
static bool parse_mdl_marker_note(
    llvm::object::ObjectFile const &obj,
    uint32_t                       &flags)
{
    // Mach-O exposes only the bare section name (the part after the comma) via
    // SectionRef::getName(); ELF/COFF expose the full ".note.*" name.
    llvm::StringRef const want_name =
        obj.isMachO() ? MDL_NOTE_SECTION_MACHO_NAME : MDL_NOTE_SECTION_NAME;

    bool found_section = false;
    for (llvm::object::SectionRef const &sec : obj.sections()) {
        llvm::Expected<llvm::StringRef> name_or_err = sec.getName();
        if (!name_or_err) {
            consumeError(name_or_err.takeError());
            continue;
        }
        if (*name_or_err != want_name) {
            continue;
        }
        found_section = true;

        llvm::Expected<llvm::StringRef> contents_or_err = sec.getContents();
        if (!contents_or_err) {
            consumeError(contents_or_err.takeError());
            return true; // section is there but we could not read it
        }
        llvm::StringRef data = *contents_or_err;

        size_t off = 0;
        while (off + 3u * sizeof(uint32_t) <= data.size()) {
            uint32_t namesz = 0;
            uint32_t descsz = 0;
            uint32_t type   = 0;
            if (!read_u32_le(data, off + 0,                     namesz) ||
                !read_u32_le(data, off + sizeof(uint32_t),      descsz) ||
                !read_u32_le(data, off + 2u * sizeof(uint32_t), type))
            {
                break;
            }

            size_t const header_end  = off + 3u * sizeof(uint32_t);
            size_t const namesz_pad  = (namesz + 3u) & ~size_t(3u);
            size_t const descsz_pad  = (descsz + 3u) & ~size_t(3u);
            size_t const name_off    = header_end;
            size_t const desc_off    = name_off + namesz_pad;
            size_t const record_end  = desc_off + descsz_pad;
            if (record_end > data.size()) {
                break; // truncated record, stop here
            }

            llvm::StringRef rec_name(data.data() + name_off, namesz);
            // Drop a trailing NUL terminator if present so the compare
            // works regardless of whether the emitter included one in
            // namesz (we do; some tools don't).
            if (!rec_name.empty() && rec_name.back() == '\0') {
                rec_name = rec_name.drop_back();
            }

            bool const is_ours = (rec_name == MDL_NOTE_NAME);
            if (is_ours && type == MDL_NOTE_TYPE_OPTIONS && descsz >= sizeof(uint32_t)) {
                uint32_t rec_flags = 0;
                if (read_u32_le(data, desc_off, rec_flags)) {
                    flags |= rec_flags;
                }
            }

            off = record_end;
        }
    }
    return found_section;
}

// Find the function entry E with the greatest E.Address <= address such that
// address < E.Address + E.Size. Returns nullptr if none.
Dwarf_helper::Function_entry const *Dwarf_helper::lookup_function(
    std::vector<Function_entry> const &entries,
    uint64_t                          address)
{
    auto it = std::upper_bound(
        entries.begin(), entries.end(), address,
        [](uint64_t a, Function_entry const &e) { return a < e.Address; });
    if (it == entries.begin()) {
        return nullptr;
    }
    --it;
    if (address >= it->Address + it->Size) {
        return nullptr;
    }
    return &*it;
}

// LEB128 encoding (DWARF spec, Appendix C): each byte holds 7 data bits in
// the low bits; the high bit (0x80) is the continuation bit. When set, more
// bytes follow; when clear, this is the last byte. The previous
// implementations broke on the continuation bit instead of stopping on the
// terminator, so for the common case of a single-byte LEB the loop either
// truncated (multi-byte values) or over-read into the next opcode (single-
// byte values < 128).
static uint64_t read_dwarf_uleb(llvm::ArrayRef<uint8_t> expr, size_t &i)
{
    uint64_t res = 0;
    uint32_t shift = 0;
    while (i < expr.size() && shift < 64) {
        uint8_t b = expr[i++];
        res |= uint64_t(b & 0x7f) << shift;
        if ((b & 0x80) == 0) {
            return res;
        }
        shift += 7;
    }
    return res;
}

static int64_t read_dwarf_sleb(llvm::ArrayRef<uint8_t> expr, size_t &i)
{
    int64_t  res = 0;
    uint32_t shift = 0;
    uint8_t  b = 0;
    while (i < expr.size() && shift < 64) {
        b = expr[i++];
        res |= int64_t(b & 0x7f) << shift;
        shift += 7;
        if ((b & 0x80) == 0) {
            break;
        }
    }
    // Sign-extend if the sign bit of the final byte (bit 6 of the data) is
    // set and we didn't already fill all 64 bits.
    if (shift < 64 && (b & 0x40)) {
        res |= -int64_t(1) << shift;
    }
    return res;
}

// =====================================================================
// DWARF location-expression evaluator.
//
// The evaluator is a small subset of the DWARF stack machine: enough for
// the kinds of location expressions LLVM emits for JIT'd code locals. It
// produces a Dwarf_location describing where (or what) the variable's
// value is, then materialises the raw bytes and formats them according to
// the variable's type DIE.
//
// Caveats: DW_OP_fbreg and DW_OP_call_frame_cfa are approximated using the
// architectural frame pointer (X29 / RBP / EBP), which is correct for code
// that uses standard frame layout but not for shrink-wrapped or
// frame-pointer-omitted functions. A proper implementation would consume
// the subprogram's DW_AT_frame_base expression instead, which in turn
// usually delegates to CFI evaluation.
// =====================================================================

namespace {

/// State produced by evaluating a DWARF location expression.
struct Dwarf_location {
    enum class Kind {
        empty,       // no value materialised
        in_register, // value lives wholly in DWARF register `regid`
        in_memory,   // value is at memory address `address`
        constant,    // value IS `value` (after DW_OP_stack_value)
        implicit,    // value is the byte sequence `bytes`
    };
    Kind                 kind  = Kind::empty;
    int                  regid = -1;
    uint64_t             address = 0;
    uint64_t             value = 0;
    std::vector<uint8_t> bytes;
};

} // namespace

// Strip DW_TAG_typedef / const / volatile / restrict / atomic layers from
// a type DIE to expose the underlying interpretable type (base_type,
// pointer_type, array_type, structure_type, ...).
static llvm::DWARFDie unwrap_type(llvm::DWARFDie t)
{
    while (t) {
        switch (t.getTag()) {
        case llvm::dwarf::DW_TAG_typedef:
        case llvm::dwarf::DW_TAG_const_type:
        case llvm::dwarf::DW_TAG_volatile_type:
        case llvm::dwarf::DW_TAG_restrict_type:
        case llvm::dwarf::DW_TAG_atomic_type:
            t = t.getAttributeValueAsReferencedDie(llvm::dwarf::DW_AT_type);
            continue;
        default:
            return t;
        }
    }
    return llvm::DWARFDie();
}

// Pull an unsigned integer attribute from a DIE if available.
static uint64_t get_uint_attr(llvm::DWARFDie d, llvm::dwarf::Attribute attr, uint64_t def)
{
    if (auto opt = d.find(attr)) {
        if (auto val = opt->getAsUnsignedConstant()) {
            return *val;
        }
    }
    return def;
}

// Hex-dump fallback formatter.
static std::string format_hex(uint8_t const *bytes, size_t size)
{
    char buf[8];
    std::string hex = "0x";
    for (size_t k = size; k > 0; --k) {
        snprintf(buf, sizeof(buf), "%02X", bytes[k - 1]);
        hex += buf;
    }
    return hex;
}

// Format `size` bytes at `bytes` according to the (already unwrapped) type
// DIE `type`. Falls back to a hex dump if the type is unknown or unsupported.
static std::string format_typed_bytes(
    llvm::DWARFDie  type,
    uint8_t const  *bytes,
    size_t          size)
{
    char buf[64];

    if (!type) {
        return format_hex(bytes, size);
    }

    switch (type.getTag()) {
    case llvm::dwarf::DW_TAG_base_type: {
        uint64_t enc = get_uint_attr(type, llvm::dwarf::DW_AT_encoding, 0);
        uint64_t bs  = get_uint_attr(type, llvm::dwarf::DW_AT_byte_size, size);
        if (bs == 0 || bs > size) bs = size;

        switch (enc) {
        case llvm::dwarf::DW_ATE_boolean:
            for (size_t k = 0; k < bs; ++k) {
                if (bytes[k]) return "true";
            }
            return "false";

        case llvm::dwarf::DW_ATE_signed:
        case llvm::dwarf::DW_ATE_signed_char: {
            int64_t v = 0;
            std::memcpy(&v, bytes, std::min<size_t>(bs, sizeof(v)));
            if (bs < sizeof(v)) {
                int shift = int((sizeof(v) - bs) * 8);
                v = (v << shift) >> shift;  // sign-extend from `bs` bytes
            }
            snprintf(buf, sizeof(buf), "%" PRId64, v);
            return buf;
        }

        case llvm::dwarf::DW_ATE_unsigned:
        case llvm::dwarf::DW_ATE_unsigned_char: {
            uint64_t v = 0;
            std::memcpy(&v, bytes, std::min<size_t>(bs, sizeof(v)));
            snprintf(buf, sizeof(buf), "%" PRIu64, v);
            return buf;
        }

        case llvm::dwarf::DW_ATE_float:
            if (bs == 4) {
                float f; std::memcpy(&f, bytes, 4);
                snprintf(buf, sizeof(buf), "%g", f);
                return buf;
            }
            if (bs == 8) {
                double d; std::memcpy(&d, bytes, 8);
                snprintf(buf, sizeof(buf), "%g", d);
                return buf;
            }
            break;

        case llvm::dwarf::DW_ATE_address: {
            uint64_t v = 0;
            std::memcpy(&v, bytes, std::min<size_t>(bs, sizeof(v)));
            snprintf(buf, sizeof(buf), "0x%.16" PRIX64, v);
            return buf;
        }

        default:
            break;
        }
        break;
    }

    case llvm::dwarf::DW_TAG_pointer_type:
    case llvm::dwarf::DW_TAG_reference_type:
    case llvm::dwarf::DW_TAG_rvalue_reference_type: {
        uint64_t v = 0;
        std::memcpy(&v, bytes, std::min<size_t>(size, sizeof(v)));
        snprintf(buf, sizeof(buf), "0x%.16" PRIX64, v);
        return buf;
    }

    case llvm::dwarf::DW_TAG_enumeration_type: {
        uint64_t v = 0;
        std::memcpy(&v, bytes, std::min<size_t>(size, sizeof(v)));
        for (auto child : type) {
            if (child.getTag() != llvm::dwarf::DW_TAG_enumerator) continue;
            if (auto cv_attr = child.find(llvm::dwarf::DW_AT_const_value)) {
                if (auto cv = cv_attr->getAsUnsignedConstant()) {
                    if (*cv == v) {
                        if (auto n = child.find(llvm::dwarf::DW_AT_name)) {
                            if (auto s = n->getAsCString()) return *s;
                        }
                    }
                }
            }
        }
        snprintf(buf, sizeof(buf), "%" PRIu64 " (unknown enumerator)", v);
        return buf;
    }

    case llvm::dwarf::DW_TAG_array_type:
        snprintf(buf, sizeof(buf), "<array, %zu bytes>", size);
        return buf;

    case llvm::dwarf::DW_TAG_structure_type:
    case llvm::dwarf::DW_TAG_class_type:
    case llvm::dwarf::DW_TAG_union_type:
        snprintf(buf, sizeof(buf), "<%s, %zu bytes>",
                 type.getTag() == llvm::dwarf::DW_TAG_union_type
                     ? "union" : "struct",
                 size);
        return buf;

    default:
        break;
    }

    return format_hex(bytes, size);
}

// Format a DW_AT_const_value attribute. The attribute encodes an
// optimizer-folded compile-time value either as an unsigned/signed integer
// constant, a raw block of bytes (used by LLVM for floats and larger
// constants), or a string. We feed each of these back through the same
// typed formatter so the result matches the rest of the interpreter.
static std::string format_const_value(
    llvm::DWARFFormValue const &fv,
    llvm::DWARFDie              type)
{
    llvm::DWARFDie real_type = unwrap_type(type);

    if (auto block = fv.getAsBlock()) {
        return format_typed_bytes(real_type, block->data(), block->size());
    }
    if (auto u = fv.getAsUnsignedConstant()) {
        uint64_t v = *u;
        uint8_t  bytes[sizeof(v)];
        std::memcpy(bytes, &v, sizeof(v));
        return format_typed_bytes(real_type, bytes, sizeof(v));
    }
    if (auto s = fv.getAsSignedConstant()) {
        int64_t v = *s;
        uint8_t bytes[sizeof(v)];
        std::memcpy(bytes, &v, sizeof(v));
        return format_typed_bytes(real_type, bytes, sizeof(v));
    }
    if (auto str = fv.getAsCString()) {
        std::string q = "\"";
        q += *str;
        q += '"';
        return q;
    }
    return "<const value>";
}

// Read `size` bytes from `addr` into `out`. We can't faithfully "try" a read
// in a vectored / signal handler without SEH/sigaltstack tricks, so this is
// just a null guard; a faulting address will itself trigger another
// exception (matching the previous interpreter's behaviour).
static bool read_dwarf_memory(uint64_t addr, void *out, size_t size)
{
    if (addr == 0) return false;
    std::memcpy(out, reinterpret_cast<void const *>(uintptr_t(addr)), size);
    return true;
}

// Append the raw bytes of `loc` (resolving register / memory / constant /
// implicit) to `out`. `wanted` is the number of bytes the caller would like
// (typically the type byte size, or piece size for composites); a value of
// zero means "fill the natural width of the location".
static void materialise_bytes(
    Dwarf_location const &loc,
    size_t                wanted,
    void const           *cpu_context,
    std::vector<uint8_t> &out)
{
    auto push = [&](void const *src, size_t n) {
        out.insert(out.end(),
                   static_cast<uint8_t const *>(src),
                   static_cast<uint8_t const *>(src) + n);
    };

    switch (loc.kind) {
    case Dwarf_location::Kind::empty:
        break;

    case Dwarf_location::Kind::in_register:
        if (is_dwarf_fp_register(loc.regid)) {
            uint32_t r[4] = { 0, 0, 0, 0 };
            get_dwarf_reg_128(r, loc.regid, cpu_context);
            push(r, std::min<size_t>(wanted ? wanted : 16, 16));
        } else {
            uint64_t v = get_dwarf_reg_64(loc.regid, cpu_context);
            push(&v, std::min<size_t>(wanted ? wanted : sizeof(v), sizeof(v)));
        }
        break;

    case Dwarf_location::Kind::in_memory: {
        uint8_t buf[64] = {};
        size_t  n = std::min<size_t>(wanted ? wanted : sizeof(buf), sizeof(buf));
        if (read_dwarf_memory(loc.address, buf, n)) {
            push(buf, n);
        }
        break;
    }

    case Dwarf_location::Kind::constant:
        push(&loc.value,
             std::min<size_t>(wanted ? wanted : sizeof(loc.value),
                              sizeof(loc.value)));
        break;

    case Dwarf_location::Kind::implicit:
        push(loc.bytes.data(),
             std::min<size_t>(wanted ? wanted : loc.bytes.size(),
                              loc.bytes.size()));
        break;
    }
}

// Approximation of DW_OP_call_frame_cfa / frame_base: use the architectural
// frame pointer. Correct for standard-frame code, wrong for shrink-wrapped
// or FP-omitted functions.
static uint64_t approximate_frame_base(void const *cpu_context)
{
    return get_frame_pointer(cpu_context);
}

// Read N little-endian bytes from `expr[i .. i+n]` as an unsigned value.
// Advances `i` and clamps if it would run off the end of the expression.
static uint64_t read_le(llvm::ArrayRef<uint8_t> expr, size_t &i, size_t n)
{
    uint64_t v = 0;
    size_t k = 0;
    while (k < n && i < expr.size()) {
        v |= uint64_t(expr[i++]) << (k * 8);
        ++k;
    }
    return v;
}

// Evaluate one "simple location description" sub-expression (i.e. up to but
// not including a piece terminator). Returns the resolved location; the
// caller is responsible for noticing DW_OP_piece / DW_OP_bit_piece after
// this returns and continuing accordingly.
static Dwarf_location eval_dwarf_expr(
    llvm::ArrayRef<uint8_t> expr,
    size_t                 &i,
    void const             *cpu_context,
    bool                   *unsupported)
{
    Dwarf_location        result;
    std::vector<uint64_t> stack;

    auto pop = [&]() -> uint64_t {
        if (stack.empty()) return 0;
        uint64_t v = stack.back();
        stack.pop_back();
        return v;
    };

    while (i < expr.size()) {
        uint8_t op = expr[i];

        // DW_OP_piece / DW_OP_bit_piece terminate the current sub-expression;
        // leave the opcode in place for the outer driver to consume.
        if (op == llvm::dwarf::DW_OP_piece || op == llvm::dwarf::DW_OP_bit_piece) {
            break;
        }
        ++i;

        // ---- DW_OP_lit0 .. DW_OP_lit31 ----
        if (op >= llvm::dwarf::DW_OP_lit0 && op <= llvm::dwarf::DW_OP_lit31) {
            stack.push_back(uint64_t(op - llvm::dwarf::DW_OP_lit0));
            continue;
        }

        // ---- DW_OP_reg0 .. reg31 (terminator: value lives in this register) ----
        if (op >= llvm::dwarf::DW_OP_reg0 && op <= llvm::dwarf::DW_OP_reg31) {
            result.kind = Dwarf_location::Kind::in_register;
            result.regid = op - llvm::dwarf::DW_OP_reg0;
            return result;
        }

        // ---- DW_OP_breg0 .. breg31 (push reg + SLEB offset) ----
        if (op >= llvm::dwarf::DW_OP_breg0 && op <= llvm::dwarf::DW_OP_breg31) {
            int regid = op - llvm::dwarf::DW_OP_breg0;
            int64_t off = read_dwarf_sleb(expr, i);
            stack.push_back(get_dwarf_reg_64(regid, cpu_context) + uint64_t(off));
            continue;
        }

        switch (op) {
        // ---- constants ----
        case llvm::dwarf::DW_OP_const1u: stack.push_back(read_le(expr, i, 1)); break;
        case llvm::dwarf::DW_OP_const2u: stack.push_back(read_le(expr, i, 2)); break;
        case llvm::dwarf::DW_OP_const4u: stack.push_back(read_le(expr, i, 4)); break;
        case llvm::dwarf::DW_OP_const8u: stack.push_back(read_le(expr, i, 8)); break;
        case llvm::dwarf::DW_OP_const1s:
            stack.push_back(uint64_t(int64_t(int8_t(read_le(expr, i, 1)))));
            break;
        case llvm::dwarf::DW_OP_const2s:
            stack.push_back(uint64_t(int64_t(int16_t(read_le(expr, i, 2)))));
            break;
        case llvm::dwarf::DW_OP_const4s:
            stack.push_back(uint64_t(int64_t(int32_t(read_le(expr, i, 4)))));
            break;
        case llvm::dwarf::DW_OP_const8s:
            stack.push_back(read_le(expr, i, 8));
            break;
        case llvm::dwarf::DW_OP_constu: stack.push_back(read_dwarf_uleb(expr, i)); break;
        case llvm::dwarf::DW_OP_consts:
            stack.push_back(uint64_t(read_dwarf_sleb(expr, i))); break;

        case llvm::dwarf::DW_OP_addr:
            // Target pointer size; we assume host == target inside the JIT.
            stack.push_back(read_le(expr, i, sizeof(void *)));
            break;

        // ---- regx / bregx ----
        case llvm::dwarf::DW_OP_regx:
            result.kind  = Dwarf_location::Kind::in_register;
            result.regid = int(read_dwarf_uleb(expr, i));
            return result;
        case llvm::dwarf::DW_OP_bregx: {
            int regid = int(read_dwarf_uleb(expr, i));
            int64_t off = read_dwarf_sleb(expr, i);
            stack.push_back(get_dwarf_reg_64(regid, cpu_context) + uint64_t(off));
            break;
        }

        // ---- frame-base / CFA (approximations: use FP register) ----
        case llvm::dwarf::DW_OP_fbreg: {
            int64_t off = read_dwarf_sleb(expr, i);
            stack.push_back(approximate_frame_base(cpu_context) + uint64_t(off));
            break;
        }
        case llvm::dwarf::DW_OP_call_frame_cfa:
            stack.push_back(approximate_frame_base(cpu_context));
            break;

        // ---- stack manipulation ----
        case llvm::dwarf::DW_OP_dup:
            if (!stack.empty()) stack.push_back(stack.back());
            break;
        case llvm::dwarf::DW_OP_drop:
            if (!stack.empty()) stack.pop_back();
            break;
        case llvm::dwarf::DW_OP_swap:
            if (stack.size() >= 2) {
                std::swap(stack.back(), stack[stack.size() - 2]);
            }
            break;
        case llvm::dwarf::DW_OP_over:
            if (stack.size() >= 2) stack.push_back(stack[stack.size() - 2]);
            break;
        case llvm::dwarf::DW_OP_rot:
            if (stack.size() >= 3) {
                uint64_t a = stack[stack.size() - 1];
                uint64_t b = stack[stack.size() - 2];
                uint64_t c = stack[stack.size() - 3];
                stack[stack.size() - 1] = b;
                stack[stack.size() - 2] = c;
                stack[stack.size() - 3] = a;
            }
            break;
        case llvm::dwarf::DW_OP_pick: {
            uint8_t n = uint8_t(read_le(expr, i, 1));
            if (n < stack.size()) {
                stack.push_back(stack[stack.size() - 1 - n]);
            }
            break;
        }

        // ---- arithmetic ----
        case llvm::dwarf::DW_OP_plus:        { uint64_t b = pop(), a = pop(); stack.push_back(a + b); break; }
        case llvm::dwarf::DW_OP_minus:       { uint64_t b = pop(), a = pop(); stack.push_back(a - b); break; }
        case llvm::dwarf::DW_OP_mul:         { uint64_t b = pop(), a = pop(); stack.push_back(a * b); break; }
        case llvm::dwarf::DW_OP_div: {
            int64_t b = int64_t(pop()), a = int64_t(pop());
            stack.push_back(uint64_t(b ? a / b : 0)); break;
        }
        case llvm::dwarf::DW_OP_mod: {
            uint64_t b = pop(), a = pop();
            stack.push_back(b ? a % b : 0); break;
        }
        case llvm::dwarf::DW_OP_plus_uconst: {
            uint64_t c = read_dwarf_uleb(expr, i);
            stack.push_back(pop() + c); break;
        }
        case llvm::dwarf::DW_OP_and:  { uint64_t b = pop(), a = pop(); stack.push_back(a & b); break; }
        case llvm::dwarf::DW_OP_or:   { uint64_t b = pop(), a = pop(); stack.push_back(a | b); break; }
        case llvm::dwarf::DW_OP_xor:  { uint64_t b = pop(), a = pop(); stack.push_back(a ^ b); break; }
        case llvm::dwarf::DW_OP_shl: {
            uint64_t b = pop(), a = pop();
            stack.push_back(b < 64 ? (a << b) : 0); break;
        }
        case llvm::dwarf::DW_OP_shr: {
            uint64_t b = pop(), a = pop();
            stack.push_back(b < 64 ? (a >> b) : 0); break;
        }
        case llvm::dwarf::DW_OP_shra: {
            uint64_t b = pop(); int64_t a = int64_t(pop());
            stack.push_back(uint64_t(b < 64 ? (a >> b) : (a < 0 ? -1 : 0))); break;
        }
        case llvm::dwarf::DW_OP_not: { stack.push_back(~pop()); break; }
        case llvm::dwarf::DW_OP_neg: { stack.push_back(uint64_t(-int64_t(pop()))); break; }
        case llvm::dwarf::DW_OP_abs: {
            int64_t a = int64_t(pop());
            stack.push_back(uint64_t(a < 0 ? -a : a)); break;
        }

        // ---- comparison (results 0/1) ----
        case llvm::dwarf::DW_OP_eq: { uint64_t b = pop(), a = pop(); stack.push_back(a == b); break; }
        case llvm::dwarf::DW_OP_ne: { uint64_t b = pop(), a = pop(); stack.push_back(a != b); break; }
        case llvm::dwarf::DW_OP_lt: { int64_t b = int64_t(pop()), a = int64_t(pop()); stack.push_back(uint64_t(a <  b)); break; }
        case llvm::dwarf::DW_OP_le: { int64_t b = int64_t(pop()), a = int64_t(pop()); stack.push_back(uint64_t(a <= b)); break; }
        case llvm::dwarf::DW_OP_gt: { int64_t b = int64_t(pop()), a = int64_t(pop()); stack.push_back(uint64_t(a >  b)); break; }
        case llvm::dwarf::DW_OP_ge: { int64_t b = int64_t(pop()), a = int64_t(pop()); stack.push_back(uint64_t(a >= b)); break; }

        // ---- dereference ----
        case llvm::dwarf::DW_OP_deref: {
            uint64_t addr = pop();
            uint64_t v = 0;
            read_dwarf_memory(addr, &v, sizeof(v));
            stack.push_back(v);
            break;
        }
        case llvm::dwarf::DW_OP_deref_size: {
            uint8_t n = uint8_t(read_le(expr, i, 1));
            if (n > 8) n = 8;
            uint64_t addr = pop();
            uint8_t bytes[8] = {};
            read_dwarf_memory(addr, bytes, n);
            uint64_t v = 0;
            std::memcpy(&v, bytes, n);
            stack.push_back(v);
            break;
        }

        // ---- value / implicit ----
        case llvm::dwarf::DW_OP_stack_value:
            if (!stack.empty()) {
                result.kind  = Dwarf_location::Kind::constant;
                result.value = stack.back();
            }
            return result;
        case llvm::dwarf::DW_OP_implicit_value: {
            uint64_t n = read_dwarf_uleb(expr, i);
            size_t   avail = expr.size() - i;
            size_t   take  = size_t(std::min<uint64_t>(n, uint64_t(avail)));
            result.kind = Dwarf_location::Kind::implicit;
            result.bytes.assign(expr.begin() + i, expr.begin() + i + take);
            i += take;
            return result;
        }

        default:
            if (unsupported) *unsupported = true;
            return result;
        }
    }

    // End of expression (or just before a piece) with no terminator -> the
    // top of stack is a memory address of the value.
    if (!stack.empty()) {
        result.kind    = Dwarf_location::Kind::in_memory;
        result.address = stack.back();
    }
    return result;
}

// Public entry point: interpret a DWARF location expression and format the
// resulting value using the supplied type DIE.
static std::string interpret_dwarf_expression(
    llvm::ArrayRef<uint8_t> expr,
    llvm::DWARFDie          type,
    void const             *cpu_context)
{
    llvm::DWARFDie real_type = unwrap_type(type);
    size_t         type_bytes = 0;
    if (real_type) {
        type_bytes = size_t(get_uint_attr(real_type, llvm::dwarf::DW_AT_byte_size, 0));
    }

    std::vector<uint8_t> bytes;
    bool                 unsupported = false;
    bool                 composite   = false;
    size_t               i = 0;

    while (i < expr.size()) {
        Dwarf_location loc = eval_dwarf_expr(expr, i, cpu_context, &unsupported);
        if (unsupported) break;

        // If the next op is DW_OP_piece / DW_OP_bit_piece, the size of this
        // piece is encoded there; otherwise we want the type's full size.
        size_t piece_size = type_bytes;
        if (i < expr.size()) {
            uint8_t next = expr[i];
            if (next == llvm::dwarf::DW_OP_piece) {
                ++i;
                piece_size = size_t(read_dwarf_uleb(expr, i));
                composite = true;
            } else if (next == llvm::dwarf::DW_OP_bit_piece) {
                ++i;
                uint64_t bsize = read_dwarf_uleb(expr, i);
                (void)read_dwarf_uleb(expr, i); // bit offset within the unit
                piece_size = size_t((bsize + 7) / 8);
                composite = true;
            }
        }

        materialise_bytes(loc, piece_size, cpu_context, bytes);
    }

    if (unsupported) {
        return "<unsupported DWARF expression>";
    }
    if (bytes.empty()) {
        return "<value not available>";
    }

    std::string formatted = format_typed_bytes(real_type, bytes.data(), bytes.size());
    if (composite) {
        formatted = "<composite> " + formatted;
    }
    return formatted;
}

/// Add locals for a given DIE.
///
/// \param cu             the compile unit
/// \param subprogram     the subprogram DIE
/// \param die            the DIE
/// \param cpu_context    the CPU context
/// \param res            the result
///
/// This function is used to add locals for a given DIE.
static void add_locals_for_die(
    llvm::DWARFCompileUnit *cu,
    llvm::DWARFDie         subprogram,
    llvm::DWARFDie         die,
    void const             *cpu_context,
    std::vector<Local>     &res)
{
    if (die.getTag() == llvm::dwarf::DW_TAG_variable ||
        die.getTag() == llvm::dwarf::DW_TAG_formal_parameter)
    {
        Local local;
        llvm::DWARFDie decl_die = die;
        if (llvm::DWARFDie origin = die.getAttributeValueAsReferencedDie(
                llvm::dwarf::DW_AT_abstract_origin)) {
            decl_die = origin;
        }

        if (auto name_attr = decl_die.find(llvm::dwarf::DW_AT_name)) {
            if (llvm::Optional<const char *> name = name_attr->getAsCString()) {
                local.Name = *name;
            }
        }

        llvm::DWARFDie type =
            decl_die.getAttributeValueAsReferencedDie(llvm::dwarf::DW_AT_type);

        if (auto locs = die.getLocations(llvm::dwarf::DW_AT_location)) {
            uint64_t ip = get_instruction_pointer(cpu_context);
            llvm::DWARFAddressRange rip_range(ip, ip + 1);

            // Pass 1: prefer an entry whose explicit [low, high) range covers
            // the crash PC. If several match, the last one wins (matches the
            // previous behaviour).
            bool got_value = false;
            for (auto const &entry : *locs) {
                if (!entry.Range || !entry.Range->valid() ||
                    !entry.Range->intersects(rip_range)) {
                    continue;
                }
                local.Value = interpret_dwarf_expression(entry.Expr, type, cpu_context);
                got_value = true;
            }

            // Pass 2: if no ranged entry covers the crash PC, fall back to a
            // "default" entry that has no Range -- DWARF says such an entry
            // applies to the entire enclosing scope.
            if (!got_value) {
                for (auto const &entry : *locs) {
                    if (entry.Range) {
                        continue;
                    }
                    local.Value = interpret_dwarf_expression(entry.Expr, type, cpu_context);
                    got_value = true;
                }
            }

            if (!got_value) {
                local.Value = "<not live at this PC>";
            }
        } else {
            // No DW_AT_location on the DIE. consume the error and try
            // DW_AT_const_value as a fallback -- LLVM uses it for any local
            // that the optimizer folded to a compile-time constant. If that's
            // also missing, the variable has been optimized out entirely.
            llvm::consumeError(locs.takeError());

            if (auto cv_attr = decl_die.find(llvm::dwarf::DW_AT_const_value)) {
                local.Value = format_const_value(*cv_attr, type);
            } else {
                local.Value = "<optimized out>";
            }
        }

        res.push_back(local);
        return;
    }

    if (die.getTag() == llvm::dwarf::DW_TAG_inlined_subroutine) {
        if (auto origin = die.getAttributeValueAsReferencedDie(
                llvm::dwarf::DW_AT_abstract_origin)) {
            subprogram = origin;
        }
    }

    for (auto child : die) {
        add_locals_for_die(cu, subprogram, child, cpu_context, res);
    }
}

// Returns true if the given address is part of the jitted code.
bool Dwarf_helper::inside_jitted_code(uint64_t address) const
{
    return resolve_address(address).second != nullptr;
}

// Returns the ObjectKey and Function_entry containing `address`, or
// {0, nullptr} if no jitted object contains it.
std::pair<Dwarf_helper::ObjectKey, Dwarf_helper::Function_entry const *>
Dwarf_helper::resolve_address(uint64_t address) const
{
    for (auto const &it : m_function_entries) {
        if (Function_entry const *fe = lookup_function(it.second, address)) {
            return {it.first, fe};
        }
    }
    return {ObjectKey(0), nullptr};
}

// Returns the Function_entry vector for the object containing `address`,
// or nullptr if none.
std::vector<Dwarf_helper::Function_entry> const *Dwarf_helper::get_function_entries(
    uint64_t address) const
{
    auto resolved = resolve_address(address);
    if (resolved.second == nullptr) {
        return nullptr;
    }
    auto it = m_function_entries.find(resolved.first);
    return it == m_function_entries.end() ? nullptr : &it->second;
}

// Returns the DWARFContext for the object containing `address`, or nullptr.
llvm::DWARFContext *Dwarf_helper::get_dwarf_context(uint64_t address) const
{
    auto resolved = resolve_address(address);
    if (resolved.second == nullptr) {
        return nullptr;
    }
    auto it = m_debug_context_map.find(resolved.first);
    return it == m_debug_context_map.end() ? nullptr : it->second.get();
}

// Returns the marker option flags for the object containing `address`, or 0.
uint32_t Dwarf_helper::get_module_option_flags(uint64_t address) const
{
    auto resolved = resolve_address(address);
    if (resolved.second == nullptr) {
        return 0;
    }
    auto it = m_module_option_flags.find(resolved.first);
    return it == m_module_option_flags.end() ? 0u : it->second;
}


// Returns debug info about locals for the given address if it is part of the jitted code.
std::vector<Local> Dwarf_helper::get_locals_for_address(
    uint64_t   address,
    void const *cpu_context)
{
    for (auto const &it : m_function_entries) {
        Function_entry const *fe = lookup_function(it.second, address);
        if (fe == nullptr)
            continue;

        auto ctx_it = m_debug_context_map.find(it.first);
        if (ctx_it == m_debug_context_map.end())
            continue;
        llvm::DWARFContext *ctx = ctx_it->second.get();

        llvm::DWARFCompileUnit *cu = ctx->getCompileUnitForAddress(address);
        if (!cu)
            continue;
        llvm::DWARFDie subprogram = cu->getSubroutineForAddress(address);
        if (!subprogram.isValid())
            continue;

        std::vector<Local> res;
        add_locals_for_die(cu, subprogram, subprogram, cpu_context, res);
        return res;
    }
    return std::vector<Local>();
}
// Returns debug line info for the given address if it is part of the jitted code.
llvm::DILineInfo Dwarf_helper::get_line_info_for_addr(uint64_t address)
{
    for (auto const &it : m_function_entries) {
        Function_entry const *fe = lookup_function(it.second, address);
        if (fe == nullptr) {
            continue;
        }

        auto ctx_it = m_debug_context_map.find(it.first);
        if (ctx_it == m_debug_context_map.end()) {
            continue;
        }

        llvm::DILineInfo line = ctx_it->second->getLineInfoForAddress(
            llvm::object::SectionedAddress{address, fe->SectionIndex},
            llvm::DILineInfoSpecifier(
                llvm::DILineInfoSpecifier::FileLineInfoKind::RawValue,
                llvm::DILineInfoSpecifier::FunctionNameKind::ShortName));
        if (line) {
            return line;
        }
    }
    return llvm::DILineInfo();
}

// Returns debug inlining info for the given address if it is part of the jitted code.
llvm::DIInliningInfo Dwarf_helper::get_inlining_info_for_addr(uint64_t address)
{
    for (auto const &it : m_function_entries) {
        Function_entry const *fe = lookup_function(it.second, address);
        if (fe == nullptr) {
            continue;
        }

        auto ctx_it = m_debug_context_map.find(it.first);
        if (ctx_it == m_debug_context_map.end()) {
            continue;
        }

        llvm::DIInliningInfo info = ctx_it->second->getInliningInfoForAddress(
            llvm::object::SectionedAddress{address, fe->SectionIndex},
            llvm::DILineInfoSpecifier(
                llvm::DILineInfoSpecifier::FileLineInfoKind::RawValue,
                llvm::DILineInfoSpecifier::FunctionNameKind::ShortName));
        if (info.getNumberOfFrames()) {
            return info;
        }
    }
    return llvm::DIInliningInfo();
}

void print_stack_trace(
    uint64_t   exception_addr,
    uint64_t   frame_addr,
    void const *cpu_context)
{
    if (Dwarf_helper::g_dwarf_helper != nullptr) {
        Dwarf_helper::g_dwarf_helper->print_stack_trace(exception_addr, frame_addr, cpu_context);
    }
}

bool inside_jitted_code(uint64_t address)
{
    if (Dwarf_helper::g_dwarf_helper != nullptr) {
        return Dwarf_helper::g_dwarf_helper->inside_jitted_code(address);
    }
    return false;
}

void Dwarf_helper::print_stack_trace(
    uint64_t   exception_addr,
    uint64_t   frame_addr,
    void const *cpu_context)
{
   uint64_t cur_addr  = exception_addr;
   uint64_t cur_frame = frame_addr;

   printf("Stack trace:\n");
   while (llvm::DILineInfo lineinfo = g_dwarf_helper->get_line_info_for_addr(cur_addr)) {
       printf(" - 0x%.8" PRIX64 ": %s, line %s:%u:%u\n",
           cur_addr,
           lineinfo.FunctionName.c_str(),
           lineinfo.FileName.c_str(),
           lineinfo.Line,
           lineinfo.Column);
       /*if (lineinfo.FunctionName == "sqrt") {
           printf(" Ignore sqrt\n");
           return EXCEPTION_CONTINUE_EXECUTION;
       }*/
       uint64_t prev_frame = get_previous_frame(cur_frame);
       cur_addr  = get_return_address(cur_frame);
       cur_frame = prev_frame;
   }
   /*if (lineinfo) {
       printf("Line info: file '%s', function '%s', line %u:%u\n",
           lineinfo.FileName.c_str(),
           lineinfo.FunctionName.c_str(),
           lineinfo.Line,
           lineinfo.Column);
   }*/

   llvm::DIInliningInfo inlininginfo =
       g_dwarf_helper->get_inlining_info_for_addr(exception_addr);
   if (inlininginfo.getNumberOfFrames()) {
       printf("Inlining info:\n");
       for (uint32_t i = 0, n = inlininginfo.getNumberOfFrames(); i < n; ++i) {
           llvm::DILineInfo const &frame = inlininginfo.getFrame(i);
           printf(" - file '%s', function '%s', line %u:%u\n",
               frame.FileName.c_str(),
               frame.FunctionName.c_str(),
               frame.Line,
               frame.Column);
       }
   }

   /*std::vector<llvm::DILocal> locals =
       global_mdl_jit_for_debug->get_locals_for_address(exception_addr);
   if (!locals.empty()) {
       printf("Locals:\n");
       for (llvm::DILocal const &local : locals) {
           printf(" - function '%s', name '%s', declFile '%s', declLine %llu",
               local.FunctionName.c_str(),
               local.Name.c_str(),
               local.DeclFile.c_str(),
               local.DeclLine);
           if (local.FrameOffset)
               printf(", frameOffset 0x%.8llX", *local.FrameOffset);
           if (local.Size)
               printf(", size %llu", *local.Size);
           if (local.TagOffset)
               printf(", tagOffset 0x%.8llX", *local.TagOffset);
           printf("\n");
       }
   }*/
   std::vector<Local> locals = g_dwarf_helper->get_locals_for_address(
           exception_addr, cpu_context);
   if (!locals.empty()) {
       printf("Locals:\n");
       for (Local const &local : locals) {
           printf(" - name '%s', value '%s'",
               local.Name.c_str(),
               local.Value.c_str());
           printf("\n");
       }
   }
}

// notifyObjectLoaded - Called after an object has had its sections allocated
// and addresses assigned to all symbols.
void Dwarf_helper::notifyObjectLoaded(
    ObjectKey                                 K,
    llvm::object::ObjectFile const            &Obj,
    llvm::RuntimeDyld::LoadedObjectInfo const &L)
{
    llvm::object::OwningBinary<llvm::object::ObjectFile> DebugObjOwner = L.getObjectForDebug(Obj);
    llvm::object::ObjectFile const *DebugObj = DebugObjOwner.getBinary();
    if (!DebugObj)
        return;

    std::unique_ptr<llvm::DWARFContext> Context = llvm::DWARFContext::create(*DebugObj);

    // Pick up the MDL marker note (if any). The flags map intentionally
    // only stores an entry when at least one bit is set, so that
    // `count(K) == 0` still means "no marker present".
    uint32_t marker_flags = 0;
    parse_mdl_marker_note(*DebugObj, marker_flags);
    if (marker_flags != 0) {
        m_module_option_flags[K] = marker_flags;
    }

    std::vector<Function_entry> entries;

    // Use symbol info to iterate functions in the object.
    for (const std::pair<llvm::object::SymbolRef, uint64_t> &P : llvm::object::computeSymbolSizes(*DebugObj)) {
        llvm::object::SymbolRef Sym = P.first;
        auto SymType = Sym.getType();
        if (!SymType || *SymType != llvm::object::SymbolRef::ST_Function)
            continue;

        llvm::Expected<llvm::StringRef> NameOrErr = Sym.getName();
        if (!NameOrErr) {
            continue;
        }

        llvm::StringRef Name = *NameOrErr;
        llvm::Expected<uint64_t> AddrOrErr = Sym.getAddress();
        if (!AddrOrErr) {
            continue;
        }

        uint64_t Addr = *AddrOrErr;
        uint64_t Size = P.second;
        uint64_t SectionIndex = ~uint64_t(0);
        llvm::Expected<llvm::object::section_iterator> SectionOrErr = Sym.getSection();
        if (SectionOrErr) {
            llvm::object::section_iterator Section = *SectionOrErr;
            if (Section != DebugObj->section_end()) {
                SectionIndex = Section->getIndex();
            }
        }

        entries.emplace_back(Addr, Size, SectionIndex, marker_flags, Name.str());
    }

    std::sort(entries.begin(), entries.end(),
        [](Function_entry const &a, Function_entry const &b) {
            return a.Address < b.Address;
        });

    m_debug_object_map[K]  = std::move(DebugObjOwner);
    m_debug_context_map[K] = std::move(Context);
    m_function_entries[K]  = std::move(entries);

    // Only install the FP-trap signal handler if (a) the embedder requested
    // exception handling and (b) this specific object opted in via the
    // marker note.
    if (m_enable_exceptions
        && (marker_flags & MDL_NOTE_OPT_FP_TRAP) != 0
        && m_exception_handler_handle == nullptr)
    {
        g_dwarf_helper = this;
        m_exception_handler_handle = enable_exception_handler();
    }
}

// notifyFreeingObject - Called just before the memory associated with
// a previously emitted object is released.
void Dwarf_helper::notifyFreeingObject(ObjectKey K)
{
    m_debug_context_map.erase(K);
    m_debug_object_map.erase(K);
    m_function_entries.erase(K);
    m_module_option_flags.erase(K);

    if (m_debug_context_map.empty()) {
        disable_exception_handler(m_exception_handler_handle);
        m_exception_handler_handle = nullptr;
        g_dwarf_helper = nullptr;
    }
}

// Returns true if the object containing `address` was tagged with the
// MDL_NOTE_OPT_FP_TRAP marker.
bool Dwarf_helper::is_fp_trap_marked(uint64_t address) const
{
    return (get_module_option_flags(address) & MDL_NOTE_OPT_FP_TRAP) != 0u;
}


} // mdl
} // mi
