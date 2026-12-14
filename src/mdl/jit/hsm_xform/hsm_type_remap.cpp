/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

#include "hsm_adapt.h"

#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/GlobalAlias.h>
#include <llvm/IR/GlobalVariable.h>
#include <llvm/IR/Module.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/Transforms/Utils/Cloning.h>
#include <llvm/Transforms/Utils/ValueMapper.h>

namespace libbsdf_hsm {

/// \copydoc Hsm_adapter::clone_module_with_type_remap()
std::unique_ptr<llvm::Module> Hsm_adapter::clone_module_with_type_remap(
    llvm::Module const         &src,
    llvm::ValueMapTypeRemapper &type_remapper)
{
    if (src.alias_begin() != src.alias_end()) {
        error("clone: global aliases are not supported");
        return nullptr;
    }
    if (src.ifunc_begin() != src.ifunc_end()) {
        error("clone: ifuncs are not supported");
        return nullptr;
    }

    std::unique_ptr<llvm::Module> dst(
        new llvm::Module(src.getModuleIdentifier(), src.getContext()));
    dst->setSourceFileName(src.getSourceFileName());
    dst->setDataLayout(src.getDataLayout());
    dst->setTargetTriple(src.getTargetTriple());
    dst->setModuleInlineAsm(src.getModuleInlineAsm());

    llvm::ValueToValueMapTy value_map;

    // Declarations first: initializers and bodies may reference each other.
    for (llvm::GlobalVariable const &gv : src.globals()) {
        llvm::GlobalVariable *new_gv = new llvm::GlobalVariable(
            *dst,
            type_remapper.remapType(gv.getValueType()),
            gv.isConstant(),
            gv.getLinkage(),
            /*Initializer=*/nullptr,
            gv.getName(),
            /*InsertBefore=*/nullptr,
            gv.getThreadLocalMode(),
            gv.getType()->getAddressSpace());
        new_gv->copyAttributesFrom(&gv);
        value_map[&gv] = new_gv;
    }

    for (llvm::Function const &f : src) {
        llvm::Type *remapped = type_remapper.remapType(f.getValueType());
        llvm::FunctionType *fty = llvm::dyn_cast<llvm::FunctionType>(remapped);
        if (fty == nullptr) {
            error("clone: remapped type of function " + f.getName() +
                " is not a function type");
            return nullptr;
        }
        llvm::Function *new_f = llvm::Function::Create(
            fty, f.getLinkage(), f.getAddressSpace(), f.getName(), dst.get());
        new_f->copyAttributesFrom(&f);
        value_map[&f] = new_f;
    }

    for (llvm::GlobalVariable const &gv : src.globals()) {
        llvm::GlobalVariable *new_gv =
            llvm::cast<llvm::GlobalVariable>(value_map[&gv]);

        llvm::SmallVector<std::pair<unsigned, llvm::MDNode *>, 1> mds;
        gv.getAllMetadata(mds);
        for (auto const &md : mds) {
            new_gv->addMetadata(md.first, *llvm::MapMetadata(md.second, value_map,
                llvm::RF_MoveDistinctMDs, &type_remapper));
        }
        if (gv.hasInitializer()) {
            new_gv->setInitializer(llvm::MapValue(
                gv.getInitializer(), value_map, llvm::RF_MoveDistinctMDs,
                &type_remapper));
        }
    }

    for (llvm::Function const &f : src) {
        if (f.isDeclaration()) {
            continue;
        }
        llvm::Function *new_f = llvm::cast<llvm::Function>(value_map[&f]);

        llvm::Function::arg_iterator dst_arg = new_f->arg_begin();
        for (llvm::Argument const &arg : f.args()) {
            dst_arg->setName(arg.getName());
            value_map[&arg] = &*dst_arg++;
        }

        llvm::SmallVector<llvm::ReturnInst *, 8> returns;
        llvm::CloneFunctionInto(new_f, &f, value_map, /*ModuleLevelChanges=*/true,
            returns, /*NameSuffix=*/"", /*CodeInfo=*/nullptr, &type_remapper);

        if (f.hasPersonalityFn()) {
            new_f->setPersonalityFn(llvm::MapValue(f.getPersonalityFn(), value_map,
                llvm::RF_MoveDistinctMDs, &type_remapper));
        }
    }

    llvm::NamedMDNode const *dbg_cu = src.getNamedMetadata("llvm.dbg.cu");
    for (llvm::NamedMDNode const &nmd : src.named_metadata()) {
        llvm::NamedMDNode *new_nmd = dst->getOrInsertNamedMetadata(nmd.getName());
        if (&nmd == dbg_cu) {
            // Compile units must not be listed twice.
            llvm::SmallPtrSet<llvm::Metadata const *, 8> seen;
            for (llvm::MDNode const *op : new_nmd->operands()) {
                seen.insert(op);
            }
            for (llvm::MDNode const *op : nmd.operands()) {
                llvm::MDNode *mapped = llvm::MapMetadata(
                    op, value_map, llvm::RF_MoveDistinctMDs, &type_remapper);
                if (seen.insert(mapped).second) {
                    new_nmd->addOperand(mapped);
                }
            }
        } else {
            for (unsigned i = 0, e = nmd.getNumOperands(); i != e; ++i) {
                new_nmd->addOperand(llvm::MapMetadata(nmd.getOperand(i), value_map,
                    llvm::RF_MoveDistinctMDs, &type_remapper));
            }
        }
    }

    return dst;
}

}  // namespace libbsdf_hsm
