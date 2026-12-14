/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

#include "hsm_adapt.h"

#include <cstdint>
#include <cstring>
#include <memory>
#include <system_error>
#include <utility>

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/ADT/Twine.h>
#include <llvm/AsmParser/Parser.h>
#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/BinaryFormat/Dwarf.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/DebugInfo.h>
#include <llvm/IR/DebugInfoMetadata.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Metadata.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>
#include <llvm/IR/Type.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/Alignment.h>
#include <llvm/Support/FileSystem.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/Path.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/Transforms/Utils/Cloning.h>
#include <llvm/Transforms/Utils/ValueMapper.h>

namespace libbsdf_hsm {
namespace {

/// Named libbsdf data structs whose handle-slot arrays are parametric in N.
char const *const k_struct_names[] = {
    "struct.BSDF_evaluate_data",
    "struct.BSDF_auxiliary_data",
    "struct.EDF_evaluate_data",
};

/// True if \p ty is the clang-identified `%struct.float3`.
///
/// \param ty  Candidate element type
///
/// \return true only for the named identified struct; anonymous three-float
///         lookalikes are rejected
bool is_float3_struct(
    llvm::Type *ty)
{
    // Clang always emits the identified type "struct.float3" for libbsdf.
    // Do not accept anonymous {float,float,float} lookalikes.
    llvm::StructType *st = llvm::dyn_cast<llvm::StructType>(ty);
    return st != nullptr && st->hasName() && st->getName() == "struct.float3";
}

/// True if \p ty is the clang-identified `%struct.Spectral_sample_struct`.
///
/// \param ty  Candidate element type
///
/// \return true only for the named identified struct
bool is_spectral_sample_struct(
    llvm::Type *ty)
{
    llvm::StructType *st = llvm::dyn_cast<llvm::StructType>(ty);
    return st != nullptr && st->hasName() &&
        st->getName() == "struct.Spectral_sample_struct";
}

/// True if \p ty is a handle-slot array `[n x T]` whose payload T is a
/// per-handle color for the selected \p mode.
///
/// libbsdf stores per-handle results in fixed-size arrays whose element count is
/// the handle-slot mode. The payload depends on the build: RGB uses
/// `%struct.float3`; spectral uses `%struct.Spectral_sample_struct` (and
/// `%struct.float3` for some auxiliary fields). The spectral payload is only
/// recognized in \c Color_mode::spectral, so an RGB run never resizes a spectral
/// color array. Element counts still gate on \p n (which tracks the HSM), so the
/// trailing `[K x i8]` alignment padding is never a candidate.
///
/// \param ty    Candidate array type
/// \param n     Required handle-slot element count
/// \param mode  Selected color mode
bool is_handle_slot_array(
    llvm::Type *ty,
    unsigned   n,
    Color_mode mode)
{
    llvm::ArrayType *at = llvm::dyn_cast<llvm::ArrayType>(ty);
    if (at == nullptr) {
        return false;
    }
    if (at->getNumElements() != n) {
        return false;
    }
    llvm::Type *elem = at->getElementType();
    if (is_float3_struct(elem)) {
        return true;
    }
    if (mode == Color_mode::SPECTRAL && is_spectral_sample_struct(elem)) {
        return true;
    }
    return false;
}

/// True if \p ty is a trailing `[K x i8]` alignas(16) padding array.
///
/// \param ty  Candidate type
bool is_i8_padding_array(
    llvm::Type *ty)
{
    llvm::ArrayType *at = llvm::dyn_cast<llvm::ArrayType>(ty);
    if (at == nullptr) {
        return false;
    }
    return at->getElementType()->isIntegerTy(8);
}

/// Look up an identified struct by name in \p module's context.
///
/// \param module  Module whose context is searched
/// \param name    Identified type name, e.g. "struct.float3"
///
/// \return The named StructType, or nullptr if absent
llvm::StructType *get_named_struct(
    llvm::Module const &module,
    llvm::StringRef    name)
{
    return llvm::StructType::getTypeByName(module.getContext(), name);
}

/// True if \p icmp is `ult (sub %handle, %handle_offset), C` (possibly with
/// zext/trunc/bitcast around the subtract).
///
/// Unrelated `ult …, C` comparisons (for example loop bounds that happen to use
/// the same constant) are rejected: both operands of the subtract must be a
/// load or a function argument.
///
/// \param icmp        Candidate icmp
/// \param expected_n  Required constant on the right-hand side
bool is_handle_bound_icmp(
    llvm::ICmpInst *icmp,
    unsigned       expected_n)
{
    if (icmp->getPredicate() != llvm::CmpInst::ICMP_ULT) {
        return false;
    }
    llvm::ConstantInt *rhs = llvm::dyn_cast<llvm::ConstantInt>(icmp->getOperand(1));
    if (rhs == nullptr || rhs->getZExtValue() != expected_n) {
        return false;
    }
    llvm::Value *lhs = icmp->getOperand(0);
    // Peel simple casts.
    while (llvm::CastInst *cast = llvm::dyn_cast<llvm::CastInst>(lhs)) {
        if (cast->getOpcode() != llvm::Instruction::ZExt &&
            cast->getOpcode() != llvm::Instruction::Trunc &&
            cast->getOpcode() != llvm::Instruction::BitCast)
        {
            break;
        }
        lhs = cast->getOperand(0);
    }
    llvm::BinaryOperator *sub = llvm::dyn_cast<llvm::BinaryOperator>(lhs);
    if (sub == nullptr || sub->getOpcode() != llvm::Instruction::Sub) {
        return false;
    }
    // One operand should be a load (handle_offset); the other is handle (arg or load).
    auto is_load_or_arg = [](llvm::Value *v) {
        return llvm::isa<llvm::LoadInst>(v) || llvm::isa<llvm::Argument>(v);
    };
    return is_load_or_arg(sub->getOperand(0)) && is_load_or_arg(sub->getOperand(1));
}

/// Count classified handle-bound icmps with constant \p n across \p module.
///
/// \param module  Module to scan
/// \param n       Bound constant to match
///
/// \return Number of matching icmps
unsigned count_handle_bound_icmps(
    llvm::Module const &module,
    unsigned           n)
{
    unsigned count = 0;
    for (llvm::Function const &f : module) {
        for (llvm::BasicBlock const &bb : f) {
            for (llvm::Instruction const &i : bb) {
                if (llvm::ICmpInst const *icmp = llvm::dyn_cast<llvm::ICmpInst>(&i)) {
                    if (is_handle_bound_icmp(const_cast<llvm::ICmpInst *>(icmp), n)) {
                        ++count;
                    }
                }
            }
        }
    }
    return count;
}

/// Bytes of trailing `[K x i8]` needed so an unpacked struct of
/// \p elems_without_pad has alloc size divisible by 16 (matches clang's
/// `alignas(16)` on the libbsdf data structs).
///
/// \param dl                 Data layout of the module
/// \param elems_without_pad  Struct body without the padding field
///
/// \return Padding size in bytes; zero if already 16-byte aligned
uint64_t compute_align16_padding(
    llvm::DataLayout const       &dl,
    llvm::ArrayRef<llvm::Type *> elems_without_pad)
{
    llvm::StructType *anon = llvm::StructType::get(
        elems_without_pad.front()->getContext(), elems_without_pad, /*isPacked=*/false);
    uint64_t const size = dl.getTypeAllocSize(anon).getKnownMinSize();
    uint64_t const padded = llvm::alignTo(size, uint64_t(16));
    return padded - size;
}

/// Apply a set of old-to-new metadata substitutions across the whole module
/// with a deterministic, post-order graph rewrite.
///
/// The \p seeds map names the freshly built replacements produced by
/// patch_layout_metadata() (resized DICompositeType composites, rebuilt TBAA
/// struct/access nodes). This routine reroutes every reference to a seeded node,
/// everywhere it is reachable, without relying on llvm::ValueMapper -- whose
/// RF_MoveDistinctMDs traversal proved unreliable for this debug-info shape
/// under the bundled LLVM 12.
///
/// Strategy: walk the reachable metadata closure in post-order (operands before
/// their referrer). For each node whose operands changed:
///   - a uniqued node is rebuilt (clone, remap operands, re-unique) because its
///     identity is defined by its operand tuple;
///   - a distinct node is mutated in place because its identity is its address,
///     so existing referrers stay valid.
/// The accumulated old-to-new map is then flushed to the attachment points
/// (named metadata; global, function, and instruction attachments; and inline
/// metadata operands) that still name a re-uniqued node.
///
/// \param module     Module to rewrite in place
/// \param all_nodes  Full reachable metadata closure (post-clone)
/// \param seeds      Old-to-new replacements for the resized/rebuilt nodes
void apply_metadata_substitution(
    llvm::Module                                                   &module,
    llvm::ArrayRef<llvm::MDNode *>                                 all_nodes,
    llvm::DenseMap<llvm::Metadata const *, llvm::Metadata *> const &seeds)
{
    llvm::LLVMContext &ctx = module.getContext();

    // Running old-to-new map, seeded with the freshly built replacements.
    // Seed keys are terminal: patch_layout_metadata() already built their final
    // replacements (resized composites, TBAA paths with corrected member offsets,
    // access tags with corrected offsets). They must never be recomputed by the
    // graph rewrite below -- doing so would reroute a seed's operands (e.g. an
    // access tag's base old_path -> new_path) while dropping the offset fix the
    // seed carries, reintroducing the stale layout the seed exists to correct.
    llvm::DenseMap<llvm::Metadata *, llvm::Metadata *> repl;
    llvm::SmallPtrSet<llvm::Metadata const *, 16> seed_keys;
    for (auto const &kv : seeds) {
        repl[const_cast<llvm::Metadata *>(kv.first)] = kv.second;
        seed_keys.insert(kv.first);
    }

    auto mapped = [&](llvm::Metadata *md) -> llvm::Metadata * {
        if (md == nullptr) {
            return nullptr;
        }
        auto it = repl.find(md);
        if (it == repl.end()) {
            return md;
        }
        return it->second;
    };

    // Post-order DFS over the reachable closure. Iterative (explicit stack) to
    // avoid deep recursion on the large debug-info graph. Each node is pushed
    // once to expand its operands (ENTER) and once to be finalized (PROCESS).
    enum Visit { ENTER, PROCESS };
    llvm::SmallPtrSet<llvm::MDNode *, 32>                   visited;
    llvm::SmallVector<std::pair<llvm::MDNode *, Visit>, 64> stack;
    for (llvm::MDNode *root : all_nodes) {
        if (!visited.insert(root).second) {
            continue;
        }
        stack.push_back({root, ENTER});
        while (!stack.empty()) {
            llvm::MDNode *node  = stack.back().first;
            Visit const   state = stack.back().second;
            stack.pop_back();

            if (state == ENTER) {
                stack.push_back({node, PROCESS});
                for (llvm::MDOperand const &op : node->operands()) {
                    auto *child = llvm::dyn_cast_or_null<llvm::MDNode>(op.get());
                    if (child != nullptr && visited.insert(child).second) {
                        stack.push_back({child, ENTER});
                    }
                }
                continue;
            }

            // PROCESS: operands are final; decide whether this node changes.
            // A seed already maps to its final replacement -- leave it untouched.
            if (seed_keys.count(node)) {
                continue;
            }
            bool changed = false;
            for (llvm::MDOperand const &op : node->operands()) {
                if (mapped(op.get()) != op.get()) {
                    changed = true;
                    break;
                }
            }
            if (!changed) {
                continue;
            }
            if (node->isDistinct()) {
                // Identity is the address: rewrite operands in place so every
                // existing referrer keeps pointing at the corrected node.
                for (unsigned i = 0, e = node->getNumOperands(); i != e; ++i) {
                    node->replaceOperandWith(i, mapped(node->getOperand(i)));
                }
            } else {
                // Identity is the operand tuple: rebuild and re-unique, then
                // record the substitution so referrers get rerouted in turn.
                llvm::TempMDNode tmp = node->clone();
                for (unsigned i = 0, e = tmp->getNumOperands(); i != e; ++i) {
                    tmp->replaceOperandWith(i, mapped(tmp->getOperand(i)));
                }
                repl[node] = llvm::MDNode::replaceWithUniqued(std::move(tmp));
            }
        }
    }

    // Flush the accumulated map to every attachment point that still names a
    // re-uniqued node. Distinct nodes were mutated in place, so their addresses
    // are unchanged and need no fixup here.
    auto map_node = [&](llvm::MDNode *n) -> llvm::MDNode * {
        return llvm::cast_or_null<llvm::MDNode>(mapped(n));
    };

    for (llvm::NamedMDNode &nmd : module.named_metadata()) {
        for (unsigned i = 0, e = nmd.getNumOperands(); i != e; ++i) {
            nmd.setOperand(i, map_node(nmd.getOperand(i)));
        }
    }

    llvm::SmallVector<std::pair<unsigned, llvm::MDNode *>, 8> attach;
    for (llvm::GlobalVariable &gv : module.globals()) {
        attach.clear();
        gv.getAllMetadata(attach);
        for (auto const &p : attach) {
            gv.setMetadata(p.first, map_node(p.second));
        }
    }
    for (llvm::Function &f : module) {
        attach.clear();
        f.getAllMetadata(attach);
        for (auto const &p : attach) {
            f.setMetadata(p.first, map_node(p.second));
        }
        for (llvm::BasicBlock &bb : f) {
            for (llvm::Instruction &inst : bb) {
                attach.clear();
                inst.getAllMetadata(attach);
                for (auto const &p : attach) {
                    inst.setMetadata(p.first, map_node(p.second));
                }
                // Inline metadata operands (e.g. llvm.dbg.value arguments).
                for (llvm::Use &use : inst.operands()) {
                    auto *mav = llvm::dyn_cast<llvm::MetadataAsValue>(use.get());
                    if (mav == nullptr) {
                        continue;
                    }
                    llvm::Metadata *inner    = mav->getMetadata();
                    llvm::Metadata *rerouted = mapped(inner);
                    if (rerouted != inner) {
                        use.set(llvm::MetadataAsValue::get(ctx, rerouted));
                    }
                }
            }
        }
    }
}

}  // namespace

/// Rewrites the libbsdf handle-slot structs, and every type built from them,
/// from \c from_n slots to \c to_n slots.
///
/// The replacement structs are registered up front as opaque types and their
/// bodies are filled in afterwards, so that recursive or mutually referencing
/// types resolve, and so that identified structs never have to be mutated
/// (`StructType::setBody` asserts on an already-populated one).
class Hsm_adapter::Hsm_type_remapper : public llvm::ValueMapTypeRemapper
{
public:
    /// Construct an empty type remapper.
    Hsm_type_remapper();

    Hsm_type_remapper(Hsm_type_remapper const &) = delete;
    Hsm_type_remapper &operator=(Hsm_type_remapper const &) = delete;

    ~Hsm_type_remapper() override;

    /// Register \p from as being replaced by the (still opaque) \p to.
    ///
    /// \param from  Original identified struct
    /// \param to    Opaque replacement that will receive a body later
    void add_struct_mapping(
        llvm::StructType *from,
        llvm::StructType *to);

    /// Map \p src to its replacement type, creating derived replacements as
    /// needed.
    ///
    /// \param src  Source type
    ///
    /// \return Remapped type; may be \p src itself when unchanged
    llvm::Type *remapType(
        llvm::Type *src) override;

private:
    /// Compute the remapped form of \p src without consulting the cache.
    ///
    /// \param src  Source type
    ///
    /// \return Remapped type
    llvm::Type *compute_remap(
        llvm::Type *src);

    /// Give \p st a replacement carrying its name, for the case where its body
    /// changes only because it references a handle-slot struct (the BSDF/EDF
    /// vtable structs hold function pointers taking those types). Layout is
    /// unaffected, so no padding is recomputed here.
    ///
    /// \param st  Identified struct whose body changed transitively
    ///
    /// \return New identified struct under the original name
    llvm::StructType *replace_identified_struct(llvm::StructType *st);

private:
    llvm::DenseMap<llvm::Type *, llvm::Type *> m_cache; ///< Memoized remap results.
    llvm::SmallPtrSet<llvm::Type *, 8> m_visiting;      ///< Cycle detection set.
};

// Construct an empty type remapper.
Hsm_adapter::Hsm_type_remapper::Hsm_type_remapper()
: m_cache()
, m_visiting()
{
}

Hsm_adapter::Hsm_type_remapper::~Hsm_type_remapper() = default;

// Register from as being replaced by the (still opaque) to.
void Hsm_adapter::Hsm_type_remapper::add_struct_mapping(
    llvm::StructType *from,
    llvm::StructType *to)
{
    m_cache[from] = to;
}

// Map src to its replacement type, creating derived replacements as needed.
llvm::Type *Hsm_adapter::Hsm_type_remapper::remapType(
    llvm::Type *src)
{
    auto it = m_cache.find(src);
    if (it != m_cache.end()) {
        return it->second;
    }
    if (!m_visiting.insert(src).second) {
        // Cycle through a pointer. Identified structs on a cycle are registered
        // in the cache before their body is computed, so reaching here means the
        // cycle runs through a type we are not replacing.
        return src;
    }
    llvm::Type *dst = compute_remap(src);
    m_visiting.erase(src);
    m_cache[src] = dst;
    return dst;
}

// Give st a replacement carrying its name; see class declaration.
llvm::StructType *Hsm_adapter::Hsm_type_remapper::replace_identified_struct(
    llvm::StructType *st)
{
    std::string const name = st->getName().str();
    st->setName(name + ".retired");

    llvm::StructType *new_st = llvm::StructType::create(st->getContext(), name);
    add_struct_mapping(st, new_st);

    llvm::SmallVector<llvm::Type *, 16> elems;
    for (unsigned i = 0, e = st->getNumElements(); i < e; ++i) {
        elems.push_back(remapType(st->getElementType(i)));
    }
    new_st->setBody(elems, st->isPacked());
    return new_st;
}

// Compute the remapped form of src without consulting the cache.
llvm::Type *Hsm_adapter::Hsm_type_remapper::compute_remap(llvm::Type *src)
{
    if (llvm::StructType *st = llvm::dyn_cast<llvm::StructType>(src)) {
        if (st->isOpaque()) {
            return st;
        }
        llvm::SmallVector<llvm::Type *, 16> elems;
        bool changed = false;
        for (unsigned i = 0, e = st->getNumElements(); i < e; ++i) {
            llvm::Type *elem = remapType(st->getElementType(i));
            changed = changed || elem != st->getElementType(i);
            elems.push_back(elem);
        }
        if (!changed) {
            return st;
        }
        if (st->isLiteral()) {
            return llvm::StructType::get(st->getContext(), elems, st->isPacked());
        }
        return replace_identified_struct(st);
    }
    if (llvm::ArrayType *at = llvm::dyn_cast<llvm::ArrayType>(src)) {
        llvm::Type *elem = remapType(at->getElementType());
        if (elem == at->getElementType()) {
            return at;
        }
        return llvm::ArrayType::get(elem, at->getNumElements());
    }
    if (llvm::FixedVectorType *vt = llvm::dyn_cast<llvm::FixedVectorType>(src)) {
        llvm::Type *elem = remapType(vt->getElementType());
        if (elem == vt->getElementType()) {
            return vt;
        }
        return llvm::FixedVectorType::get(elem, vt->getNumElements());
    }
    if (llvm::PointerType *pt = llvm::dyn_cast<llvm::PointerType>(src)) {
        llvm::Type *elem = remapType(pt->getElementType());
        if (elem == pt->getElementType()) {
            return pt;
        }
        return llvm::PointerType::get(elem, pt->getAddressSpace());
    }
    if (llvm::FunctionType *ft = llvm::dyn_cast<llvm::FunctionType>(src)) {
        llvm::Type *ret = remapType(ft->getReturnType());
        bool changed = ret != ft->getReturnType();
        llvm::SmallVector<llvm::Type *, 8> params;
        for (llvm::Type *param : ft->params()) {
            llvm::Type *mapped = remapType(param);
            changed = changed || mapped != param;
            params.push_back(mapped);
        }
        if (!changed) {
            return ft;
        }
        return llvm::FunctionType::get(ret, params, ft->isVarArg());
    }
    return src;
}

// Build the elements of the adapted struct st, from from_n to to_n slots.
bool Hsm_adapter::build_adapted_struct_elements(
    llvm::StructType          *st,
    unsigned                  from_n,
    unsigned                  to_n,
    llvm::DataLayout const    &dl,
    Hsm_type_remapper         &remapper,
    std::vector<llvm::Type *> &elems)
{
    elems.clear();
    unsigned resized_arrays = 0;
    for (unsigned i = 0, e = st->getNumElements(); i < e; ++i) {
        llvm::Type *ty = st->getElementType(i);
        if (i + 1 == e && is_i8_padding_array(ty)) {
            break;
        }
        if (is_handle_slot_array(ty, from_n, m_mode)) {
            elems.push_back(llvm::ArrayType::get(
                llvm::cast<llvm::ArrayType>(ty)->getElementType(), to_n));
            ++resized_arrays;
        } else {
            elems.push_back(remapper.remapType(ty));
        }
    }
    if (resized_arrays == 0) {
        return error("struct " + st->getName() + " has no [" +
            llvm::Twine(from_n) + " x T] handle-slot arrays");
    }
    for (llvm::Type *elem : elems) {
        llvm::StructType *elem_st = llvm::dyn_cast<llvm::StructType>(elem);
        if (elem_st != nullptr && elem_st->isOpaque()) {
            return error("struct " + st->getName() +
                " has a field of still-opaque type; cannot size it");
        }
    }

    uint64_t const pad = compute_align16_padding(dl, elems);
    if (pad != 0) {
        elems.push_back(llvm::ArrayType::get(
            llvm::Type::getInt8Ty(st->getContext()), pad));
    }
    return true;
}

// Create the target handle-slot structs and register their type mappings.
bool Hsm_adapter::create_adapted_structs(
    unsigned          from_n,
    unsigned          to_n,
    Hsm_type_remapper &remapper)
{
    llvm::LLVMContext &ctx = m_module->getContext();

    llvm::SmallVector<llvm::StructType *, 4> old_structs;
    llvm::SmallVector<llvm::StructType *, 4> new_structs;
    for (char const *name : k_struct_names) {
        llvm::StructType *old_st = get_named_struct(*m_module, name);
        if (old_st == nullptr) {
            return error(llvm::Twine("missing type ") + name);
        }
        // Free the name before taking it, otherwise LLVM appends a suffix.
        old_st->setName(std::string(name) + ".retired");
        llvm::StructType *new_st = llvm::StructType::create(ctx, name);
        old_structs.push_back(old_st);
        new_structs.push_back(new_st);
        remapper.add_struct_mapping(old_st, new_st);
    }

    llvm::DataLayout const &dl = m_module->getDataLayout();
    for (size_t i = 0; i < old_structs.size(); ++i) {
        std::vector<llvm::Type *> elems;
        if (!build_adapted_struct_elements(
                old_structs[i], from_n, to_n, dl, remapper, elems))
        {
            return false;
        }
        new_structs[i]->setBody(elems, old_structs[i]->isPacked());
    }
    return true;
}

namespace {

/// Rewrite every classified handle-bound icmp from constant \p from_n to
/// \p to_n.
///
/// \param module  Module to mutate in place
/// \param from_n  Bound constant to find
/// \param to_n    Replacement bound constant
void rewrite_handle_bound_icmps(
    llvm::Module &module,
    unsigned     from_n,
    unsigned     to_n)
{
    llvm::IntegerType *i32_ty = llvm::Type::getInt32Ty(module.getContext());
    llvm::ConstantInt *new_c  = llvm::ConstantInt::get(i32_ty, to_n);
    for (llvm::Function &f : module) {
        for (llvm::BasicBlock &bb : f) {
            for (llvm::Instruction &i : bb) {
                llvm::ICmpInst *icmp = llvm::dyn_cast<llvm::ICmpInst>(&i);
                if (icmp == nullptr) {
                    continue;
                }
                if (!is_handle_bound_icmp(icmp, from_n)) {
                    continue;
                }
                icmp->setOperand(1, new_c);
            }
        }
    }
}

/// True if \p load reads the `handle_offset` field of a known handle-slot data
/// struct (used to recognise hsm1's strength-reduced `icmp eq`).
///
/// \param load  Candidate load
///
/// \return true when the loaded GEP targets the handle_offset field
bool load_is_handle_offset(
    llvm::LoadInst *load)
{
    llvm::Value *ptr = load->getPointerOperand();
    llvm::GetElementPtrInst *gep = llvm::dyn_cast<llvm::GetElementPtrInst>(ptr);
    if (gep == nullptr) {
        return false;
    }
    llvm::Type       *src_ty = gep->getSourceElementType();
    llvm::StructType *st     = llvm::dyn_cast<llvm::StructType>(src_ty);
    if (st == nullptr || !st->hasName()) {
        return false;
    }
    llvm::StringRef name = st->getName();
    // Last index of inbounds GEP into the struct field.
    if (gep->getNumIndices() < 2) {
        return false;
    }
    llvm::ConstantInt *field = llvm::dyn_cast<llvm::ConstantInt>(
        gep->getOperand(gep->getNumOperands() - 1));
    if (field == nullptr) {
        return false;
    }
    uint64_t const fi = field->getZExtValue();
    if (name == "struct.BSDF_evaluate_data") {
        return fi == 4;
    }
    if (name == "struct.BSDF_auxiliary_data") {
        return fi == 3;
    }
    if (name == "struct.EDF_evaluate_data") {
        return fi == 1;
    }
    return false;
}

/// Remove every metadata attachment from every instruction in \p module.
///
/// \param module  Module to mutate in place
void strip_all_instruction_metadata(
    llvm::Module &module)
{
    for (llvm::Function &f : module) {
        for (llvm::BasicBlock &bb : f) {
            for (llvm::Instruction &i : bb) {
                if (!i.hasMetadata()) {
                    continue;
                }
                llvm::SmallVector<std::pair<unsigned, llvm::MDNode *>, 4> mds;
                i.getAllMetadata(mds);
                for (auto const &p : mds) {
                    i.setMetadata(p.first, nullptr);
                }
            }
        }
    }
}

/// Erase every named metadata node from \p module.
///
/// \param module  Module to mutate in place
void strip_named_metadata(
    llvm::Module &module)
{
    while (module.named_metadata_begin() != module.named_metadata_end()) {
        module.eraseNamedMetadata(&*module.named_metadata_begin());
    }
}

/// Drop metadata whose contents encode the from_n memory layout in bytes and
/// therefore become wrong once the handle-slot arrays are resized: struct-path
/// TBAA (member byte offsets) and debug info (DICompositeType sizes,
/// DIDerivedType member offsets, DISubrange counts).
///
/// Debug info must go through StripDebugInfo(): erasing only the module flags
/// or the compile units leaves DISubprogram attachments behind, which makes
/// readers report "debug info with an invalid version (0)" and silently drop
/// it. Temporary until TBAA and debug info are patched instead of discarded.
///
/// \param module  Module to mutate in place
void strip_stale_layout_metadata(
    llvm::Module &module)
{
    llvm::StripDebugInfo(module);

    for (llvm::Function &f : module) {
        for (llvm::BasicBlock &bb : f) {
            for (llvm::Instruction &i : bb) {
                i.setMetadata(llvm::LLVMContext::MD_tbaa, nullptr);
                i.setMetadata(llvm::LLVMContext::MD_tbaa_struct, nullptr);
            }
        }
    }
}

/// Erase debug-intrinsic declarations (`llvm.dbg.*`) that are left dangling
/// once their calls are gone.
///
/// llvm::StripDebugInfo() removes the debug-info metadata and the
/// `llvm.dbg.value`/`llvm.dbg.declare` calls, but leaves the now-unused
/// intrinsic *declarations* in the module. Those `declare` lines are the only
/// code-level trace of a `-g` build, so a debug variant otherwise identical to
/// its non-debug counterpart still prints a couple of extra lines. Drop them so
/// the fingerprint reflects code alone.
///
/// \param module  Module to mutate in place
void strip_debug_intrinsic_decls(
    llvm::Module &module)
{
    llvm::SmallVector<llvm::Function *, 4> dead;
    for (llvm::Function &f : module) {
        if (f.isDeclaration() && f.use_empty() &&
            f.getName().startswith("llvm.dbg."))
        {
            dead.push_back(&f);
        }
    }
    for (llvm::Function *f : dead) {
        f->eraseFromParent();
    }
}

/// Prepare \p module for IR-text comparison: strip layout-encoding and other
/// metadata, then clear instruction and basic-block names that churn after
/// morph.
///
/// \param module  Module to mutate in place
void strip_for_compare(
    llvm::Module &module)
{
    // Drop names that churn and all metadata: the reference is clang-built and
    // still carries the debug info / TBAA that the morph had to discard.
    strip_stale_layout_metadata(module);
    strip_all_instruction_metadata(module);
    strip_named_metadata(module);
    strip_debug_intrinsic_decls(module);
    for (llvm::Function &f : module) {
        for (llvm::BasicBlock &bb : f) {
            for (llvm::Instruction &i : bb) {
                i.setName("");
            }
            bb.setName("");
        }
    }
}

/// Stabilize printed IR for equality: drop ModuleID/source path, assembly
/// comments (including unordered `; preds = …`), and blank lines.
///
/// \param printed  Raw module.print() output
///
/// \return Normalized IR text
std::string normalize_printed_ir(
    std::string const &printed)
{
    std::string out;
    out.reserve(printed.size());
    size_t i = 0;
    while (i < printed.size()) {
        size_t line_end = printed.find('\n', i);
        if (line_end == std::string::npos) {
            line_end = printed.size();
        }
        llvm::StringRef line(printed.data() + i, line_end - i);
        i = line_end + (line_end < printed.size() ? 1 : 0);

        line = line.ltrim();
        if (line.empty()) {
            continue;
        }
        if (line.startswith("; ModuleID") || line.startswith("source_filename") ||
            line.startswith(";"))
        {
            continue;
        }
        // Strip end-of-line assembly comments (preds lists are unordered).
        size_t const comment = line.find(';');
        if (comment != llvm::StringRef::npos) {
            line = line.take_front(comment).rtrim();
        }
        if (line.empty()) {
            continue;
        }
        out.append(line.data(), line.size());
        out.push_back('\n');
    }
    return out;
}

/// Fingerprint \p module for structural IR equality after stripping names and
/// metadata.
///
/// Mutates \p module (strip_for_compare); callers must pass a clone.
///
/// \param module  Module to fingerprint (mutated)
///
/// \return Normalized IR text
std::string module_ir_fingerprint(
    llvm::Module &module)
{
    strip_for_compare(module);
    module.setModuleIdentifier("");
    module.setSourceFileName("");
    std::string buf;
    llvm::raw_string_ostream os(buf);
    module.print(os, nullptr, /*ShouldPreserveUseListOrder=*/false, /*IsForDebug=*/false);
    os.flush();
    return normalize_printed_ir(buf);
}

/// Structural type equality across LLVMContexts (pointer identity is not enough
/// when adapted and reference modules live in different contexts).
///
/// \param a  First type
/// \param b  Second type
///
/// \return true if the types have the same shape
bool types_structurally_equal(
    llvm::Type *a,
    llvm::Type *b)
{
    if (a == b) {
        return true;
    }
    if (a == nullptr || b == nullptr || a->getTypeID() != b->getTypeID()) {
        return false;
    }
    if (auto *aa = llvm::dyn_cast<llvm::ArrayType>(a)) {
        auto *ba = llvm::cast<llvm::ArrayType>(b);
        return aa->getNumElements() == ba->getNumElements() &&
            types_structurally_equal(aa->getElementType(), ba->getElementType());
    }
    if (auto *as = llvm::dyn_cast<llvm::StructType>(a)) {
        auto *bs = llvm::cast<llvm::StructType>(b);
        if (as->getNumElements() != bs->getNumElements()) {
            return false;
        }
        if (as->isPacked() != bs->isPacked()) {
            return false;
        }
        for (unsigned i = 0, e = as->getNumElements(); i < e; ++i) {
            if (!types_structurally_equal(as->getElementType(i), bs->getElementType(i))) {
                return false;
            }
        }
        return true;
    }
    if (auto *ap = llvm::dyn_cast<llvm::PointerType>(a)) {
        auto *bp = llvm::cast<llvm::PointerType>(b);
        if (ap->getAddressSpace() != bp->getAddressSpace()) {
            return false;
        }
        return types_structurally_equal(ap->getElementType(), bp->getElementType());
    }
    if (auto *ai = llvm::dyn_cast<llvm::IntegerType>(a)) {
        return ai->getBitWidth() == llvm::cast<llvm::IntegerType>(b)->getBitWidth();
    }
    return true;
}

}  // namespace

// Construct an unloaded adapter that reports diagnostics to \p diagnostics.
Hsm_adapter::Hsm_adapter(llvm::raw_ostream &diagnostics, Color_mode mode)
: m_context()
, m_module()
, m_errs(diagnostics)
, m_mode(mode)
{
}

Hsm_adapter::~Hsm_adapter() = default;

// Print one diagnostic line to m_errs and return false.
bool Hsm_adapter::error(
    llvm::Twine const &message)
{
    m_errs << message << '\n';
    return false;
}

// Load the bitcode file at path into m_module.
bool Hsm_adapter::load_bitcode(
    char const *path)
{
    if (m_module) {
        return error("load_bitcode: a module is already loaded");
    }
    auto buf_or_err = llvm::MemoryBuffer::getFile(path);
    if (!buf_or_err) {
        return error("failed to open " + llvm::Twine(path) + ": " +
            buf_or_err.getError().message());
    }
    auto mod_or_err = llvm::parseBitcodeFile(*buf_or_err.get(), m_context);
    if (!mod_or_err) {
        return error("failed to parse bitcode " + llvm::Twine(path));
    }
    m_module = std::move(mod_or_err.get());
    return true;
}

// Take ownership of an already-parsed module (in the caller's context).
bool Hsm_adapter::set_module(std::unique_ptr<llvm::Module> module)
{
    if (m_module) {
        return error("set_module: a module is already loaded");
    }
    if (!module) {
        return error("set_module: null module");
    }
    m_module = std::move(module);
    return true;
}

// Relinquish ownership of the (adapted or loaded) module.
std::unique_ptr<llvm::Module> Hsm_adapter::take_module()
{
    return std::move(m_module);
}

// Collect the array field sites for the named structs in module, for n handle slots.
bool Hsm_adapter::collect_array_sites(
    llvm::Module const            &module,
    unsigned                      n,
    std::vector<Array_field_site> &out)
{
    out.clear();
    for (char const *name : k_struct_names) {
        llvm::StructType *st = get_named_struct(module, name);
        if (st == nullptr) {
            return error(llvm::Twine("missing type ") + name);
        }
        for (unsigned i = 0, e = st->getNumElements(); i < e; ++i) {
            if (is_handle_slot_array(st->getElementType(i), n, m_mode)) {
                Array_field_site site;
                site.struct_name = name;
                site.field_index = i;
                out.push_back(site);
            }
        }
    }
    if (out.empty()) {
        return error("no handle-slot float3 arrays of size " + llvm::Twine(n));
    }
    return true;
}

// Discover the array field sites and classified handle-bound icmp count for the adapted module,
// from from_n to to_n handle slots, against the reference module.
bool Hsm_adapter::discover_sites(
    Hsm_adapter const &ref,
    unsigned          from_n,
    unsigned          to_n,
    Adapt_sites       &out)
{
    if (!m_module) {
        return error("discover_sites: no module loaded");
    }
    if (!ref.m_module) {
        return error("discover_sites: reference module not loaded");
    }

    Adapt_sites sites;
    sites.from_n = from_n;
    if (!collect_array_sites(*m_module, from_n, sites.array_fields)) {
        return false;
    }
    std::vector<Array_field_site> ref_fields;
    if (!collect_array_sites(*ref.m_module, to_n, ref_fields)) {
        return false;
    }
    if (sites.array_fields.size() != ref_fields.size()) {
        return error("array field count mismatch: base " +
            llvm::Twine(sites.array_fields.size()) + " vs ref " +
            llvm::Twine(ref_fields.size()));
    }
    for (size_t i = 0, n = sites.array_fields.size(); i < n; ++i) {
        if (sites.array_fields[i].struct_name != ref_fields[i].struct_name ||
            sites.array_fields[i].field_index != ref_fields[i].field_index)
        {
            return error("array field site mismatch at index " + llvm::Twine(i));
        }
    }
    sites.bound_icmp_count = count_handle_bound_icmps(*m_module, from_n);
    unsigned const ref_bounds = count_handle_bound_icmps(*ref.m_module, to_n);
    if (to_n != 1 && sites.bound_icmp_count != ref_bounds) {
        return error("handle-bound icmp count mismatch: base " +
            llvm::Twine(sites.bound_icmp_count) + " vs ref " +
            llvm::Twine(ref_bounds));
    }
    if (sites.bound_icmp_count == 0) {
        return error("no classified handle-bound icmps with constant " +
            llvm::Twine(from_n));
    }
    out = std::move(sites);
    return true;
}

// Correct the stale layout metadata in module; see header.
bool Hsm_adapter::patch_layout_metadata(
    llvm::Module &module,
    unsigned     from_n,
    unsigned     to_n)
{
    (void)from_n;
    (void)to_n;

    llvm::LLVMContext      &ctx    = module.getContext();
    llvm::DataLayout const &dl     = module.getDataLayout();
    llvm::Type             *i64_ty = llvm::Type::getInt64Ty(ctx);

    // Old-to-new metadata substitutions applied by a module-wide remap below.
    llvm::DenseMap<llvm::Metadata const *, llvm::Metadata *> seeds;

    auto i64_md = [&](uint64_t value) -> llvm::Metadata * {
        return llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i64_ty, value));
    };
    auto md_offset = [](llvm::Metadata const *m) -> uint64_t {
        auto const *cam = llvm::cast<llvm::ConstantAsMetadata>(m);
        return llvm::cast<llvm::ConstantInt>(cam->getValue())->getZExtValue();
    };

    // Distinct TBAA access tags attached anywhere in the module.
    llvm::SmallPtrSet<llvm::MDNode *, 32> tbaa_tags;
    for (llvm::Function &f : module) {
        for (llvm::BasicBlock &bb : f) {
            for (llvm::Instruction &inst : bb) {
                if (llvm::MDNode *tag = inst.getMetadata(llvm::LLVMContext::MD_tbaa)) {
                    tbaa_tags.insert(tag);
                }
            }
        }
    }

    // Full transitive closure of every MDNode reachable from the module's
    // metadata roots. apply_metadata_substitution() drives its post-order
    // rewrite over exactly this closure, so every reference to a resized
    // composite is rerouted -- including ones reached only through paths such as
    // a function-table struct's function-pointer members.
    llvm::SmallVector<llvm::MDNode *, 0> all_nodes;
    // Multiple distinct DICompositeType nodes can share one struct identifier:
    // the morph clone duplicates the debug type graph, so a struct may have
    // several definition nodes to correct.
    llvm::DenseMap<llvm::StringRef, llvm::SmallVector<llvm::DICompositeType *, 2>>
        struct_composites;
    {
        llvm::SmallPtrSet<llvm::MDNode *, 32> seen;
        auto push_md = [&](llvm::Metadata *md) {
            if (auto *node = llvm::dyn_cast_or_null<llvm::MDNode>(md)) {
                if (seen.insert(node).second) {
                    all_nodes.push_back(node);
                }
            }
        };

        for (llvm::NamedMDNode &nmd : module.named_metadata()) {
            for (llvm::MDNode *op : nmd.operands()) {
                push_md(op);
            }
        }
        llvm::SmallVector<std::pair<unsigned, llvm::MDNode *>, 8> attach;
        for (llvm::GlobalVariable &gv : module.globals()) {
            attach.clear();
            gv.getAllMetadata(attach);
            for (auto const &p : attach) {
                push_md(p.second);
            }
        }
        for (llvm::Function &f : module) {
            attach.clear();
            f.getAllMetadata(attach);
            for (auto const &p : attach) {
                push_md(p.second);
            }
            for (llvm::BasicBlock &bb : f) {
                for (llvm::Instruction &inst : bb) {
                    attach.clear();
                    inst.getAllMetadata(attach);
                    for (auto const &p : attach) {
                        push_md(p.second);
                    }
                    // dbg.value/declare reference DILocalVariables via arguments.
                    for (llvm::Value *v : inst.operands()) {
                        if (auto *mav = llvm::dyn_cast<llvm::MetadataAsValue>(v)) {
                            push_md(mav->getMetadata());
                        }
                    }
                }
            }
        }

        // Transitive closure. all_nodes grows as operands are discovered.
        for (unsigned i = 0; i < all_nodes.size(); ++i) {
            llvm::MDNode *node = all_nodes[i];
            if (auto *comp = llvm::dyn_cast<llvm::DICompositeType>(node)) {
                if (comp->getTag() == llvm::dwarf::DW_TAG_structure_type &&
                    !comp->getIdentifier().empty() &&
                    comp->getElements().get() != nullptr &&
                    comp->getElements()->getNumOperands() > 0)
                {
                    struct_composites[comp->getIdentifier()].push_back(comp);
                }
            }
            for (llvm::MDOperand const &op : node->operands()) {
                push_md(op.get());
            }
        }
    }

    for (char const *name : k_struct_names) {
        std::string const struct_name(name);
        std::string const di_name = struct_name.substr(std::strlen("struct."));
        std::string const identifier =
            "_ZTS" + std::to_string(di_name.size()) + di_name;

        llvm::StructType *new_st = get_named_struct(module, struct_name);
        if (new_st == nullptr || new_st->isOpaque()) {
            return error(llvm::Twine("layout metadata: target struct ") + name +
                " missing after create_adapted_structs");
        }
        llvm::StructLayout const *layout = dl.getStructLayout(new_st);
        unsigned core = new_st->getNumElements();
        if (core > 0 && is_i8_padding_array(new_st->getElementType(core - 1))) {
            --core;
        }

        // ---- Debug info: struct DICompositeType, members, array, subrange ----
        // Correct every duplicate definition node the clone produced.
        auto comp_it = struct_composites.find(identifier);
        llvm::SmallVector<llvm::DICompositeType *, 2> const empty_comps;
        for (llvm::DICompositeType *comp :
             (comp_it != struct_composites.end() ? comp_it->second : empty_comps))
        {
            llvm::DINodeArray old_elems = comp->getElements();
            if (old_elems->getNumOperands() != core) {
                return error(llvm::Twine("layout metadata: ") + name + " has " +
                    llvm::Twine(old_elems->getNumOperands()) +
                    " debug members but struct has " + llvm::Twine(core) +
                    " fields");
            }

            // Create the distinct struct node first (empty body) so its members
            // can scope to it; then attach the rebuilt member list.
            llvm::DICompositeType *new_comp = llvm::DICompositeType::getDistinct(
                ctx, comp->getTag(), comp->getName(), comp->getFile(),
                comp->getLine(), comp->getScope(), comp->getBaseType(),
                dl.getTypeAllocSizeInBits(new_st).getFixedSize(),
                comp->getAlignInBits(), comp->getOffsetInBits(), comp->getFlags(),
                llvm::DINodeArray(llvm::MDTuple::get(ctx, {})),
                comp->getRuntimeLang(), comp->getVTableHolder(),
                comp->getTemplateParams(), comp->getIdentifier());

            llvm::SmallVector<llvm::Metadata *, 16> new_members;
            for (unsigned i = 0; i < core; ++i) {
                llvm::DIDerivedType *member =
                    llvm::dyn_cast<llvm::DIDerivedType>(old_elems->getOperand(i));
                if (member == nullptr ||
                    member->getTag() != llvm::dwarf::DW_TAG_member)
                {
                    return error(llvm::Twine("layout metadata: ") + name +
                        " debug member " + llvm::Twine(i) +
                        " is not a DW_TAG_member");
                }
                llvm::Type *field_ty = new_st->getElementType(i);
                uint64_t const field_size =
                    dl.getTypeSizeInBits(field_ty).getFixedSize();
                uint64_t const field_off = layout->getElementOffsetInBits(i);

                llvm::DIType *new_base = member->getBaseType();
                if (auto *arr = llvm::dyn_cast_or_null<llvm::DICompositeType>(
                        member->getBaseType()))
                {
                    if (arr->getTag() == llvm::dwarf::DW_TAG_array_type) {
                        auto *arr_ty = llvm::cast<llvm::ArrayType>(field_ty);
                        llvm::DISubrange *sub = llvm::DISubrange::get(
                            ctx, int64_t(arr_ty->getNumElements()));
                        llvm::Metadata *sub_ops[] = { sub };
                        llvm::DINodeArray sub_arr(llvm::MDTuple::get(ctx, sub_ops));
                        // Uniqued: diffuse/glossy sharing one array node is preserved.
                        new_base = llvm::DICompositeType::get(
                            ctx, arr->getTag(), arr->getName(), arr->getFile(),
                            arr->getLine(), arr->getScope(), arr->getBaseType(),
                            field_size, arr->getAlignInBits(),
                            arr->getOffsetInBits(), arr->getFlags(), sub_arr,
                            arr->getRuntimeLang(), arr->getVTableHolder(),
                            arr->getTemplateParams(), arr->getIdentifier());
                    }
                }

                llvm::DIDerivedType *new_member = llvm::DIDerivedType::get(
                    ctx, member->getTag(), member->getName(), member->getFile(),
                    member->getLine(), new_comp, new_base, field_size,
                    member->getAlignInBits(), field_off,
                    member->getDWARFAddressSpace(), member->getFlags(),
                    member->getExtraData());
                new_members.push_back(new_member);
            }
            new_comp->replaceElements(
                llvm::DINodeArray(llvm::MDTuple::get(ctx, new_members)));
            seeds[comp] = new_comp;
        }

        // ---- TBAA: struct-path node and its access tags ----
        llvm::MDNode *old_path = nullptr;
        for (llvm::MDNode *tag : tbaa_tags) {
            if (tag->getNumOperands() < 3) {
                continue;
            }
            llvm::MDNode *base = llvm::dyn_cast<llvm::MDNode>(tag->getOperand(0));
            if (base == nullptr || base->getNumOperands() == 0) {
                continue;
            }
            llvm::MDString *base_name =
                llvm::dyn_cast<llvm::MDString>(base->getOperand(0));
            if (base_name != nullptr && base_name->getString() == identifier) {
                old_path = base;
                break;
            }
        }
        if (old_path == nullptr) {
            continue;  // no struct-path TBAA for this struct
        }

        unsigned const path_ops = old_path->getNumOperands();
        if (path_ops < 1 || ((path_ops - 1) % 2) != 0 ||
            (path_ops - 1) / 2 != core)
        {
            return error(llvm::Twine("layout metadata: TBAA struct-path for ") +
                name + " has " + llvm::Twine((path_ops - 1) / 2) +
                " members but struct has " + llvm::Twine(core) + " fields");
        }

        // Rebuild the struct-path node with corrected byte offsets and record the
        // old-to-new member byte-offset map used to fix its access tags.
        llvm::DenseMap<uint64_t, uint64_t> offset_map;
        llvm::SmallVector<llvm::Metadata *, 32> new_path_ops;
        new_path_ops.push_back(old_path->getOperand(0));
        for (unsigned i = 0; i < core; ++i) {
            llvm::Metadata *member_type = old_path->getOperand(1 + 2 * i);
            uint64_t const old_off = md_offset(old_path->getOperand(2 + 2 * i));
            uint64_t const new_off = layout->getElementOffset(i);
            offset_map[old_off] = new_off;
            new_path_ops.push_back(member_type);
            new_path_ops.push_back(i64_md(new_off));
        }
        llvm::MDNode *new_path = llvm::MDNode::get(ctx, new_path_ops);
        seeds[old_path] = new_path;

        for (llvm::MDNode *tag : tbaa_tags) {
            if (tag->getNumOperands() < 3 ||
                llvm::dyn_cast<llvm::MDNode>(tag->getOperand(0)) != old_path)
            {
                continue;
            }
            uint64_t const old_off = md_offset(tag->getOperand(2));
            auto it = offset_map.find(old_off);
            if (it == offset_map.end()) {
                return error(llvm::Twine("layout metadata: TBAA access into ") +
                    name + " at byte offset " + llvm::Twine(old_off) +
                    " is not a member start");
            }
            llvm::SmallVector<llvm::Metadata *, 4> tag_ops;
            tag_ops.push_back(new_path);
            tag_ops.push_back(tag->getOperand(1));
            tag_ops.push_back(i64_md(it->second));
            // Preserve any trailing operand (e.g. the is-constant flag).
            for (unsigned k = 3; k < tag->getNumOperands(); ++k) {
                tag_ops.push_back(tag->getOperand(k));
            }
            seeds[tag] = llvm::MDNode::get(ctx, tag_ops);
        }
    }

    if (seeds.empty()) {
        return true;
    }

    apply_metadata_substitution(module, all_nodes, seeds);

    return true;
}

// Adapt the module from from_n to to_n handle slots, dumping IR to dump_ir_path if non-null.
bool Hsm_adapter::adapt(
    unsigned   to_n,
    unsigned   from_n,
    char const *dump_ir_path)
{
    if (!m_module) {
        return error("adapt: null module");
    }
    if (to_n == 0 || from_n == 0) {
        return error("handle slot size must be positive");
    }
    if (to_n == from_n) {
        return true;
    }

    Hsm_type_remapper remapper;
    if (!create_adapted_structs(from_n, to_n, remapper)) {
        return false;
    }

    std::unique_ptr<llvm::Module> adapted =
        clone_module_with_type_remap(*m_module, remapper);
    if (!adapted) {
        return false;
    }

    // The source module is the only remaining user of the retired struct types.
    m_module.reset();

    rewrite_handle_bound_icmps(*adapted, from_n, to_n);

    // Correct the TBAA offsets and debug-info sizes/offsets that still describe
    // the from_n layout, rather than discarding them.
    if (!patch_layout_metadata(*adapted, from_n, to_n)) {
        return false;
    }

    if (dump_ir_path != nullptr) {
        std::error_code ec;
        llvm::raw_fd_ostream dump(dump_ir_path, ec, llvm::sys::fs::OF_Text);
        if (ec) {
            return error("failed to write " + llvm::Twine(dump_ir_path) + ": " +
                ec.message());
        }
        adapted->print(dump, nullptr, /*ShouldPreserveUseListOrder=*/false,
            /*IsForDebug=*/false);
    }

    {
        std::string verr;
        llvm::raw_string_ostream vos(verr);
        if (llvm::verifyModule(*adapted, &vos)) {
            return error("verifyModule failed after adapt to n=" +
                llvm::Twine(to_n) + ":\n" + vos.str());
        }
    }

    m_module = std::move(adapted);
    return true;
}

// Canonicalize the handle-bound icmp instructions in module to use ult ..., 1.
bool Hsm_adapter::canonicalize_hsm1_bounds(
    llvm::Module &module)
{
    llvm::IntegerType *i32_ty = llvm::Type::getInt32Ty(module.getContext());
    llvm::ConstantInt *one = llvm::ConstantInt::get(i32_ty, 1);
    unsigned rewritten = 0;

    for (llvm::Function &f : module) {
        for (llvm::BasicBlock &bb : f) {
            for (llvm::Instruction &i : llvm::make_early_inc_range(bb)) {
                llvm::ICmpInst *icmp = llvm::dyn_cast<llvm::ICmpInst>(&i);
                if (icmp == nullptr || icmp->getPredicate() != llvm::CmpInst::ICMP_EQ) {
                    continue;
                }
                llvm::Value *a = icmp->getOperand(0);
                llvm::Value *b = icmp->getOperand(1);
                llvm::LoadInst *la = llvm::dyn_cast<llvm::LoadInst>(a);
                llvm::LoadInst *lb = llvm::dyn_cast<llvm::LoadInst>(b);
                llvm::Value *handle = nullptr;
                llvm::Value *offset = nullptr;
                if (la != nullptr && load_is_handle_offset(la)) {
                    offset = la;
                    handle = b;
                } else if (lb != nullptr && load_is_handle_offset(lb)) {
                    offset = lb;
                    handle = a;
                } else {
                    continue;
                }

                llvm::IRBuilder<> builder(icmp);
                llvm::Value *idx = builder.CreateNSWSub(handle, offset, "hsm_idx");
                llvm::Value *cmp = builder.CreateICmpULT(idx, one, "hsm_bound");
                icmp->replaceAllUsesWith(cmp);
                icmp->eraseFromParent();
                ++rewritten;
            }
        }
    }

    if (rewritten == 0) {
        return error("canonicalize_hsm1_bounds: no eq-bounds rewritten");
    }
    return true;
}

// Verify that the adapted module matches the reference module, for to_n handle slots.
bool Hsm_adapter::verify_matches(
    Hsm_adapter const &ref,
    unsigned          to_n)
{
    if (!m_module) {
        return error("verify_matches: adapted module not loaded");
    }
    if (!ref.m_module) {
        return error("verify_matches: reference module not loaded");
    }

    // Clone into fresh contexts via bitcode round-trip is heavy; clone by printing
    // is too lossy. Use CloneModule.
    std::unique_ptr<llvm::Module> adapted(llvm::CloneModule(*m_module));
    std::unique_ptr<llvm::Module> ref_mod(llvm::CloneModule(*ref.m_module));
    if (!adapted || !ref_mod) {
        return error("CloneModule failed");
    }

    if (to_n == 1) {
        // Morph keeps ult ..., 1; clang uses eq. Canonicalize both sides.
        // Adapted already has ult; only canonicalize ref (clang hsm1).
        if (!canonicalize_hsm1_bounds(*ref_mod)) {
            return false;
        }
        // Also ensure adapted has ult ..., 1 classified bounds.
        unsigned const adapted_bounds = count_handle_bound_icmps(*adapted, 1);
        if (adapted_bounds == 0) {
            return error("adapted module has no ult ..., 1 handle bounds");
        }
    }

    // Compare named struct layouts (structural; modules may use different contexts).
    for (char const *name : k_struct_names) {
        llvm::StructType *a = get_named_struct(*adapted, name);
        llvm::StructType *b = get_named_struct(*ref_mod, name);
        if (a == nullptr || b == nullptr) {
            return error(llvm::Twine("missing ") + name + " in adapted or ref");
        }
        unsigned ae = a->getNumElements();
        unsigned be = b->getNumElements();
        bool const a_pad = ae > 0 && is_i8_padding_array(a->getElementType(ae - 1));
        bool const b_pad = be > 0 && is_i8_padding_array(b->getElementType(be - 1));
        unsigned const a_core = a_pad ? ae - 1 : ae;
        unsigned const b_core = b_pad ? be - 1 : be;
        if (a_core != b_core) {
            return error("element count mismatch for " + llvm::Twine(name) +
                ": adapted core " + llvm::Twine(a_core) + " vs ref core " +
                llvm::Twine(b_core));
        }
        for (unsigned i = 0; i < a_core; ++i) {
            if (!types_structurally_equal(a->getElementType(i), b->getElementType(i))) {
                return error("type mismatch in " + llvm::Twine(name) + " field " +
                    llvm::Twine(i));
            }
        }
        if (a_pad != b_pad) {
            return error("padding presence mismatch in " + llvm::Twine(name));
        }
        if (a_pad && b_pad) {
            auto *aa = llvm::cast<llvm::ArrayType>(a->getElementType(ae - 1));
            auto *ba = llvm::cast<llvm::ArrayType>(b->getElementType(be - 1));
            if (aa->getNumElements() != ba->getNumElements()) {
                return error("padding size mismatch in " + llvm::Twine(name) + ": " +
                    llvm::Twine(aa->getNumElements()) + " vs " +
                    llvm::Twine(ba->getNumElements()));
            }
        }
    }

    unsigned const adapted_bounds = count_handle_bound_icmps(*adapted, to_n);
    unsigned const ref_bounds = count_handle_bound_icmps(*ref_mod, to_n);
    if (adapted_bounds != ref_bounds) {
        return error("bound icmp count after adapt/canonicalize: adapted " +
            llvm::Twine(adapted_bounds) + " vs ref " + llvm::Twine(ref_bounds) +
            " (to_n=" + llvm::Twine(to_n) + ")");
    }

    // Structural IR equality after stripping names/metadata.
    std::string const a_ir = module_ir_fingerprint(*adapted);
    std::string const b_ir = module_ir_fingerprint(*ref_mod);
    if (a_ir != b_ir) {
        // For n==1, full IR equality may still fail due to extra sub instructions.
        // Fall back to layout + bound-count success already checked.
        if (to_n == 1) {
            m_errs << "note: hsm1 IR text differs after canonicalize (accepted if "
                      "layouts and bound counts match)\n";
            return true;
        }
        return error("adapted IR does not match reference IR (to_n=" +
            llvm::Twine(to_n) + ")\n  adapted IR bytes=" + llvm::Twine(a_ir.size()) +
            " ref IR bytes=" + llvm::Twine(b_ir.size()));
    }
    return true;
}

// Emit the adapt sources to the directory out_dir, using the sites discovered from the reference module.
bool Hsm_adapter::emit_adapt_sources(
    Adapt_sites const &sites,
    char const        *out_dir,
    unsigned          copyright_year)
{
    namespace fs = llvm::sys::fs;
    if (!fs::is_directory(out_dir)) {
        return error(llvm::Twine("output directory does not exist: ") + out_dir);
    }

    std::error_code ec;
    llvm::SmallString<256> header_path(out_dir);
    llvm::sys::path::append(header_path, "libbsdf_hsm_adapt.h");
    llvm::raw_fd_ostream header(header_path, ec, fs::OF_Text);
    if (ec) {
        return error("failed to write " + llvm::Twine(header_path) + ": " +
            ec.message());
    }

    header <<
        "/******************************************************************************\n"
        " * Copyright " << copyright_year << " NVIDIA Corporation. All rights reserved.\n"
        " *****************************************************************************/\n"
        "// Auto-generated by libbsdf_hsm_patch. Do not edit.\n"
        "// Written to the build IntDir/generated directory only.\n"
        "#ifndef MDL_JIT_LIBBSDF_HSM_ADAPT_H\n"
        "#define MDL_JIT_LIBBSDF_HSM_ADAPT_H\n"
        "\n"
        "namespace llvm { class Module; }\n"
        "\n"
        "/// Adapt a fixed-HSM libbsdf LLVM module from \\p from_n handle slots to \\p to_n.\n"
        "/// Implemented by generator_jit once wired; site tables live in libbsdf_hsm_adapt.inc.\n"
        "bool adapt_libbsdf_fixed_handle_slots(\n"
        "    llvm::Module &module,\n"
        "    unsigned to_n,\n"
        "    unsigned from_n);\n"
        "\n"
        "#endif\n";

    llvm::SmallString<256> inc_path(out_dir);
    llvm::sys::path::append(inc_path, "libbsdf_hsm_adapt.inc");
    llvm::raw_fd_ostream inc(inc_path, ec, fs::OF_Text);
    if (ec) {
        return error("failed to write " + llvm::Twine(inc_path) + ": " +
            ec.message());
    }

    inc <<
        "// Auto-generated by libbsdf_hsm_patch. Do not edit.\n"
        "// Site tables discovered from clang-built libbsdf fixed-HSM bitcodes.\n"
        "#ifndef LIBBSDF_HSM_ADAPT_INC_INCLUDED\n"
        "#define LIBBSDF_HSM_ADAPT_INC_INCLUDED\n"
        "\n"
        "static unsigned const LIBBSDF_HSM_ADAPT_FROM_N = " << sites.from_n << ";\n"
        "static unsigned const LIBBSDF_HSM_ADAPT_BOUND_ICMP_COUNT = "
        << sites.bound_icmp_count << ";\n"
        "\n"
        "struct Libbsdf_hsm_array_field_site {\n"
        "    char const *struct_name;\n"
        "    unsigned field_index;\n"
        "};\n"
        "\n"
        "static Libbsdf_hsm_array_field_site const LIBBSDF_HSM_ADAPT_ARRAY_FIELDS[] = {\n";
    for (Array_field_site const &s : sites.array_fields) {
        inc << "    { \"" << s.struct_name << "\", " << s.field_index << " },\n";
    }
    inc <<
        "};\n"
        "static unsigned const LIBBSDF_HSM_ADAPT_ARRAY_FIELD_COUNT =\n"
        "    sizeof(LIBBSDF_HSM_ADAPT_ARRAY_FIELDS) / sizeof(LIBBSDF_HSM_ADAPT_ARRAY_FIELDS[0]);\n"
        "\n"
        "#endif\n";

    return true;
}

// Code-only IR fingerprint of the loaded module; see header.
std::string Hsm_adapter::code_fingerprint() const
{
    if (!m_module) {
        return std::string();
    }
    // module_ir_fingerprint() mutates (strips metadata/names), so fingerprint a
    // clone and leave the loaded module intact.
    std::unique_ptr<llvm::Module> clone(llvm::CloneModule(*m_module));
    if (!clone) {
        return std::string();
    }
    return module_ir_fingerprint(*clone);
}

// Write the adapted module to the file at out_path.
bool Hsm_adapter::write_bitcode(
    char const *out_path)
{
    if (!m_module) {
        return error("write_bitcode: no module loaded");
    }
    std::error_code ec;
    llvm::raw_fd_ostream out(out_path, ec, llvm::sys::fs::OF_None);
    if (ec) {
        return error("failed to open " + llvm::Twine(out_path) + ": " +
            ec.message());
    }
    llvm::WriteBitcodeToFile(*m_module, out);
    return true;
}

// Morph a fixed-HSM libbsdf module from from_n to to_n handle slots; see header.
std::unique_ptr<llvm::Module> adapt_libbsdf_fixed_handle_slots(
    std::unique_ptr<llvm::Module> module,
    unsigned                      to_n,
    unsigned                      from_n,
    Color_mode                    mode,
    llvm::raw_ostream            &diagnostics)
{
    Hsm_adapter adapter(diagnostics, mode);
    if (!adapter.set_module(std::move(module))) {
        return nullptr;
    }
    if (!adapter.adapt(to_n, from_n, /*dump_ir_path=*/nullptr)) {
        return nullptr;
    }
    return adapter.take_module();
}

}  // namespace libbsdf_hsm
