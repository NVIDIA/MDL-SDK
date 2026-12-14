/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef MDL_GENERATOR_JIT_LLVM_H
#define MDL_GENERATOR_JIT_LLVM_H 1

#include <mi/base/iinterface.h>
#include <mi/base/lock.h>

#include <mi/mdl/mdl_declarations.h>
#include <mi/mdl/mdl_generated_dag.h>
#include <mi/mdl/mdl_target_types.h>
#include <mi/mdl/mdl_types.h>
#include <mdl/compiler/compilercore/compilercore_cc_conf.h>
#include <mdl/compiler/compilercore/compilercore_bitset.h>
#include <mdl/compiler/compilercore/compilercore_cstring_hash.h>
#include <mdl/compiler/compilercore/compilercore_function_instance.h>
#include <mdl/compiler/compilercore/compilercore_memory_arena.h>
#include <mdl/compiler/compilercore/compilercore_promotion.h>
#include <mdl/codegenerators/generator_code/generator_code_tools.h>
#include <mdl/codegenerators/generator_code/generator_code_state_usage.h>

#include "generator_jit_context.h"
#include "generator_jit_generated_code.h"
#include "generator_jit_type_map.h"

#include <llvm/ExecutionEngine/Orc/Core.h>

namespace llvm {
    class Argument;
    class DIBuilder;
    class DIFile;
    class ExecutionEngine;
    class Function;
    class Module;
    class TargetMachine;
    namespace legacy {
        class FunctionPassManager;
    }
}  // llvm

namespace mi {

namespace mdl {

class Df_component_info;
class DAG_call;
class DAG_node;
class Derivative_infos;
class Func_deriv_info;
class Function_context;
class Function_instance;
class ICall_name_resolver;
class IDag_builder;
class ILambda_call_transformer;
class ILambda_resource_attribute;
class IMDL_exception_handler;
class IModule;
class IResource_manager;
class IStatement;
class IStatement_compound;
class Lambda_function;
class LLVM_code_generator;
class Distribution_function;
class MDL;
class Dwarf_helper;
class MDL_runtime_creator;
class MDL_JIT;

using MDL_JIT_module_key = llvm::orc::ResourceTrackerSP;

/// The Jitted code interface holds jitted code.
class IJitted_code : public
    mi::base::Interface_declare<0x933809eb,0x0449,0x4c29,0xaf,0x04,0xc4,0x90,0x1e,0xaa,0xd3,0x3e>
{
};

///
/// The Jitted code object holds jitted code.
///
class Jitted_code : public Allocator_interface_implement<IJitted_code>
{
    typedef Allocator_interface_implement<IJitted_code> Base;
    friend class Allocator_builder;
public:
    /// Retrieve the global LLVM context.
    llvm::LLVMContext *get_llvm_context() { return m_llvm_context; }

    /// Add this LLVM module to the execution engine.
    ///
    /// \param llvm_module  the LLVM module, takes ownership
    MDL_JIT_module_key add_llvm_module(llvm::Module *llvm_module);

    /// Remove this module from the execution engine and delete it.
    ///
    /// \param llvm_module  the LLVM module
    void delete_llvm_module(MDL_JIT_module_key module_key);

    /// JIT compile the given LLVM function.
    ///
    /// \param module_key  the module key returned by add_llvm_module() for the module containing
    ///                    the function
    /// \param func_name   the name of the LLVM function to compile
    /// \param code_gen    the code generator used for reporting errors
    ///
    /// \return The address of the jitted code of the function or NULL on error.
    void *jit_compile(
        MDL_JIT_module_key module_key,
        char const *func_name,
        LLVM_code_generator &code_gen);

    /// Get the only instance.
    ///
    /// \param alloc  the allocator
    static Jitted_code *get_instance(
        mi::mdl::IAllocator *alloc);

    /// Registers a native function for symbol resolving by the JIT.
    ///
    /// \param func_name  The mangled name as used for symbol resolving.
    /// \param address    The address of the native implementation of the function.
    void register_function(llvm::StringRef const &func_name, void *address);

    /// Get the layout data for the current JITer target.
    llvm::DataLayout get_layout_data() const;

    /// Returns true if optimization remarks are enabled.
    bool opt_remarks_enabled() const { return m_enable_opt_remarks; }

    /// Returns the Dwarf_helper that indexes every JIT-loaded object
    /// (symbol entries, DWARFContext, MDL marker flags). Used by the
    /// native disassembler printer to resolve runtime addresses back to
    /// their containing JIT object.
    Dwarf_helper *get_dwarf_helper() const;

private:
    /// Constructor.
    ///
    /// \param alloc               the allocator
    /// \param enable_exceptions   True, if exception handling is enabled
    /// \param enable_opt_remarks  True, if optimization remarks are enabled
    explicit Jitted_code(
        mi::mdl::IAllocator *alloc,
        bool                enable_exceptions,
        bool                enable_opt_remarks);

    /// Destructor.
    ///
    /// Terminates all jitted code modules.
    ~Jitted_code();

    /// One time LLVM initialization.
    ///
    /// \param enable_opt_remarks  True, if optimization remarks are enabled.
    static void init_llvm(
        bool enable_opt_remarks);

private:
    // NOT implemented
    Jitted_code(Jitted_code const &) MDL_DELETED_FUNCTION;
    Jitted_code &operator=(Jitted_code const &) MDL_DELETED_FUNCTION;

private:
    /// The singleton.
    static Jitted_code *m_instance;

    /// The singleton lock.
    static mi::base::Lock m_singleton_lock;

    /// Set for the very first time of the singleton creation.
    static bool m_first_time_init;

    /// The LLVMContext to use for the code generator.
    llvm::LLVMContext *m_llvm_context;

    /// The LLVM JIT for MDL.
    MDL_JIT *m_mdl_jit;

    /// True if optimization remarks are enabled.
    bool m_enable_opt_remarks;
};

///
/// Class providing information about an internal function.
///
class Internal_function
{
public:
    // Same as LLVM_context_data
    enum Flag {
        FL_NONE           = 0,        ///< No flags.
        FL_SRET           = 1 << 0,   ///< Uses struct return.
        FL_HAS_STATE      = 1 << 1,   ///< Has state parameter.
        FL_HAS_RES        = 1 << 2,   ///< Has resource_data parameter.
        FL_HAS_EXC        = 1 << 3,   ///< Has exc_state parameter.
        FL_HAS_CAP_ARGS   = 1 << 4,   ///< Has captured arguments parameter.
        FL_HAS_LMBD_RES   = 1 << 5,   ///< Has lambda_results parameter (libbsdf).
        FL_HAS_OBJ_ID     = 1 << 6,   ///< Has object_id parameter.
        FL_HAS_TRANSFORMS = 1 << 7,   ///< Has transform (matrix) parameters.
        FL_UNALIGNED_RET  = 1 << 8,   ///< The address for the struct return is might be unaligned.
        FL_HAS_EXEC_CTX   = 1 << 9,   ///< The state, resource_data, exc_state, captured_arguments
                                      ///< and lambda_results parameter is provided in an execution
                                      ///< context parameter. The other flags should also be set
                                      ///< to indicate, that the information is available.
    };  // can be or'ed

    typedef unsigned Flags;

    enum Kind {
        KI_STATE_SET_NORMAL,                    ///< Kind of state::set_normal(float3)
        KI_STATE_GET_TEXTURE_RESULTS,           ///< Kind of state::get_texture_results()
        KI_STATE_GET_ARG_BLOCK,                 ///< Kind of state::get_arg_block()
        KI_STATE_GET_RO_DATA_SEGMENT,           ///< Kind of state::get_ro_data_segment()
        KI_STATE_OBJECT_ID,                     ///< Kind of state::object_id()
        KI_STATE_CALL_LAMBDA_FLOAT,             ///< Kind of state::call_lambda_float(int)
        KI_STATE_CALL_LAMBDA_FLOAT3,            ///< Kind of state::call_lambda_float3(int)
        KI_STATE_CALL_LAMBDA_UINT,              ///< Kind of state::call_lambda_uint(int)
        KI_STATE_GET_ARG_BLOCK_FLOAT,           ///< Kind of state::get_arg_block_float(int)
        KI_STATE_GET_ARG_BLOCK_FLOAT3,          ///< Kind of state::get_arg_block_float3(int)
        KI_STATE_GET_ARG_BLOCK_UINT,            ///< Kind of state::get_arg_block_uint(int)
        KI_STATE_GET_ARG_BLOCK_BOOL,            ///< Kind of state::get_arg_block_bool(int)
        KI_STATE_GET_MEASURED_CURVE_VALUE,      ///< Kind of state::get_measured_curve_value()
        KI_STATE_ADAPT_MICROFACET_ROUGHNESS,    ///< Kind of state::adapt_microfacet_roughness()
        KI_STATE_ADAPT_NORMAL,                  ///< Kind of state::adapt_normal()
        KI_STATE_RGB_TO_SPECTRAL_IOR,           ///< Kind of state::rgb_to_spectral_ior()
        KI_STATE_RGB_TO_SPECTRAL_REFLECTANCE,   ///< Kind of state::rgb_to_spectral_reflectance()
        KI_STATE_RGB_TO_SPECTRAL_LUMINANCE,     ///< Kind of state::rgb_to_spectral_luminance()
        KI_STATE_RGB_TO_SPECTRAL_VOLUME_COEFFICIENT,
                                           ///< Kind of state::rgb_to_spectral_volume_coefficient()
        KI_STATE_GET_WAVELENGTHS,               ///< Kind of state::get_wavelengths()

        /// Kind of df::bsdf_measurement_resolution(int,int)
        KI_DF_BSDF_MEASUREMENT_RESOLUTION,

        /// Kind of df::bsdf_measurement_evaluate(int,float2,float2,int)
        KI_DF_BSDF_MEASUREMENT_EVALUATE,

        /// Kind of df::bsdf_measurement_sample(int,float2,float3,int)
        KI_DF_BSDF_MEASUREMENT_SAMPLE,

        /// Kind of df::bsdf_measurement_pdf(int,float2,float2,int)
        KI_DF_BSDF_MEASUREMENT_PDF,

        /// Kind of df::bsdf_measurement_albedos(int,float2)
        KI_DF_BSDF_MEASUREMENT_ALBEDOS,

        /// Kind of df::_light_profile_evaluate(int,float2)
        KI_DF_LIGHT_PROFILE_EVALUATE,

        /// Kind of df::_light_profile_sample(int,float3)
        KI_DF_LIGHT_PROFILE_SAMPLE,

        /// Kind of df::_light_profile_pdf(int,float2)
        KI_DF_LIGHT_PROFILE_PDF,

        KI_NUM_INTERNAL_FUNCTIONS
    };

    /// Construct an internal function.
    ///
    /// \param arena          the arena
    /// \param name           the name of the internal function
    /// \param mangled_name   the mangled name of the internal function (because the mangler would
    ///                       need an IDefinition)
    /// \param kind           the kind of the internal function
    /// \param flags          the LLVM_context_data flags
    /// \param ret_type       the return type of the internal function
    /// \param param_types    the parameter types of the internal function
    /// \param param_names    the parameter names of the internal function
    Internal_function(
        Memory_arena                   *arena,
        char const                     *name,
        char const                     *mangled_name,
        Kind                           kind,
        Flags                          flags,
        llvm::Type                     *ret_type,
        Array_ref<IType const *> const &param_types,
        Array_ref<char const *> const  &param_names);

    /// Get the name of the internal function.
    char const *get_name() const { return m_name; }

    /// Get the mangled name of the internal function.
    char const *get_mangled_name() const { return m_mangled_name; }

    /// Get the kind of the internal function.
    Kind get_kind() const { return m_kind; }

    /// Get the LLVM_context_data flags of the internal function.
    Flags get_flags() const { return m_flags; }

    /// Get the return type of the internal function.
    llvm::Type *get_return_type() const { return m_ret_type; }

    /// Get the number of parameters.
    size_t get_parameter_number() const;

    /// Get the parameter type of the internal function at the given index.
    IType const *get_parameter_type(size_t index) const;

    /// Get the parameter names of the internal function.
    char const *get_parameter_name(size_t index) const;

private:
    /// The name of the internal function.
    char const *m_name;

    /// The mangled name of the internal function.
    char const *m_mangled_name;

    /// The kind of the internal function.
    Kind m_kind;

    /// The LLVM_context_data flags of the internal function.
    Flags m_flags;

    /// The return type of the internal function.
    llvm::Type *m_ret_type;

    /// The parameter types of the internal function.
    Arena_VLA<IType const *> m_param_types;

    /// The parameter names of the internal function.
    Arena_VLA<char const *> m_param_names;
};

/// Helper class to handle exception locations.
class Exc_location
{
public:
    /// Constructor.
    ///
    /// \param code_gen  the LLVM code generator
    /// \param pos       the MDL position of the exceptional expression if any
    Exc_location(
        LLVM_code_generator const &code_gen,
        mi::mdl::Position const   *pos);

    /// Get the module.
    mi::mdl::IModule const *get_module() const { return m_mod; }

    /// Get the position.
    Position const *get_position() const { return m_pos; }

    /// Get the line.
    unsigned get_line() const { return m_pos != NULL ? m_pos->get_start_line() : 0; }

private:
    /// The module of the exception occurrence.
    mi::mdl::IModule const *m_mod;

    /// The position of the exception occurrence.
    mi::mdl::Position const *m_pos;
};

///
/// LLVM backend context data.
///
/// Note: this is a thin wrapper around a union. Objects of this type are allocated
/// on a memory arena, hence no destructor.
///
class LLVM_context_data
{
public:
    enum Flag {
        FL_NONE           = 0,        ///< No flags.
        FL_SRET           = 1 <<  0,  ///< Uses struct return.
        FL_HAS_STATE      = 1 <<  1,  ///< Has state parameter.
        FL_HAS_RES        = 1 <<  2,  ///< Has resource_data parameter.
        FL_HAS_EXC        = 1 <<  3,  ///< Has exc_state parameter.
        FL_HAS_CAP_ARGS   = 1 <<  4,  ///< Has captured arguments parameter.
        FL_HAS_LMBD_RES   = 1 <<  5,  ///< Has lambda_results parameter (libbsdf).
        FL_HAS_OBJ_ID     = 1 <<  6,  ///< Has object_id parameter.
        FL_HAS_TRANSFORMS = 1 <<  7,  ///< Has transform (matrix) parameters
        FL_UNALIGNED_RET  = 1 <<  8,  ///< The address for the struct return is might be unaligned.
        FL_HAS_EXEC_CTX   = 1 <<  9,  ///< The state, resource_data, exc_state, captured_arguments
                                      ///< and lambda_results parameter is provided in an execution
                                      ///< context parameter. The other flags should also be set
                                      ///< to indicate, that the information is available.
        FL_IS_MAPPED      = 1 << 10,  ///< This function is mapped to external implementation.
    };  // can be or'ed

    typedef unsigned Flags;

public:
    /// Constructor for a function.
    ///
    /// \param func      the LLVM function object
    /// \param ret_type  the real return type of this function
    /// \param flags     flags bitset
    LLVM_context_data(
        llvm::Function *func,
        llvm::Type     *ret_type,
        Flags          flags)
    {
        u.f.m_function = func;
        u.f.m_ret_type = ret_type;
        u.f.m_flags    = flags;
    }

    /// Constructor for a variable that needs an address (lvalue).
    ///
    /// \param ctx           the function context of this variable life time
    /// \param var_type      the type of the variable
    /// \param var_name      the name of the variable
    LLVM_context_data(
        Function_context *ctx,
        llvm::Type       *var_type,
        char const       *var_name)
    {
        u.v.m_ctx             = ctx;
        u.v.m_var_type        = var_type;
        u.v.m_var_storage_mod = SM_NORMAL;
        u.v.m_var_adr         = ctx->create_local(var_type, var_name);
        u.v.m_var_value       = NULL;
    }

    /// Constructor for a variable/parameter.
    ///
    /// \param ctx           the function context of this variable life time
    /// \param value         the initial value of the variable
    /// \param name          the name of the variable/parameter
    /// \param by_reference  if true, value is the address of the variable, else its value
    /// \param storage_mod   the storage modifier of the variable
    LLVM_context_data(
        Function_context *ctx,
        llvm::Value      *value,
        char const       *name,
        bool             by_reference,
        Storage_modifier storage_mod)
    {
        u.v.m_ctx             = ctx;
        u.v.m_var_type        = value->getType();
        u.v.m_var_storage_mod = storage_mod;
        if (by_reference) {
            u.v.m_var_adr   = value;
            u.v.m_var_value = NULL;
        } else {
            u.v.m_var_adr   = NULL;
            u.v.m_var_value = value;
        }
    }

    /// Get the LLVM function object.
    llvm::Function *get_function() const { return u.f.m_function; }

    /// Get the return type of the function.
    llvm::Type *get_return_type() const { return u.f.m_ret_type; }

    /// Returns true if the current function uses struct return.
    bool is_sret_return() const { return (u.f.m_flags & FL_SRET) != 0; }

    /// Returns true if the current function has an execution context parameter
    /// containing the state, resource_data, exc_state, lambda_results and captured arguments.
    bool has_exec_ctx_param() const { return (u.f.m_flags & FL_HAS_EXEC_CTX) != 0; }

    /// Returns true if the current function has a state parameter.
    bool has_state_param() const { return (u.f.m_flags & FL_HAS_STATE) != 0; }

    /// Returns true if the current function has a resource_data parameter.
    bool has_resource_data_param() const { return (u.f.m_flags & FL_HAS_RES) != 0; }

    /// Returns true if the current function has a exc_state parameter.
    bool has_exc_state_param() const { return (u.f.m_flags & FL_HAS_EXC) != 0; }

    /// Returns true if the current function has a captured_arguments parameter.
    bool has_captured_args_param() const { return (u.f.m_flags & FL_HAS_CAP_ARGS) != 0; }

    /// Returns true if the current function has a lambda_results parameter.
    bool has_lambda_results_param() const { return (u.f.m_flags & FL_HAS_LMBD_RES) != 0; }

    /// Returns true if the current function has an object_id parameter.
    bool has_object_id_param() const { return (u.f.m_flags & FL_HAS_OBJ_ID) != 0; }

    /// Returns true if the current function has two transform (matrix) parameters.
    bool has_transform_params() const { return (u.f.m_flags & FL_HAS_TRANSFORMS) != 0; }

    /// Returns true if the current function is mapped to an external.
    bool is_mapped_to_external() const { return (u.f.m_flags & FL_IS_MAPPED) != 0; }

    /// Get the function flags.
    Flags get_function_flags() const { return u.f.m_flags; }

    /// Get the address of a variable.
    llvm::Value *get_var_address() const { return u.v.m_var_adr; }

    /// Get the type of a variable.
    llvm::Type *get_var_type() const { return u.v.m_var_type; }

    /// Get the value of a variable.
    llvm::Value *get_var_value() const {
        if (u.v.m_var_value != NULL)
            return u.v.m_var_value;

        Function_context &ctx = *u.v.m_ctx;
        llvm::Value *l = ctx->CreateLoad(u.v.m_var_adr);
        return l;
    }

    /// Get the storage modifier of a variable.
    Storage_modifier get_var_storage_modifier() const { return u.v.m_var_storage_mod; }

    /// Set the value of a variable.
    ///
    /// \param data  the new value of the variable
    void set_var_value(llvm::Value *data) const {
        (*u.v.m_ctx)->CreateStore(data, u.v.m_var_adr);
    }

    /// Get the offset to the first true function parameter.
    size_t get_func_param_offset() const {
        size_t ofs = 0;
        if (u.f.m_flags & FL_SRET)           ++ofs;
        if (u.f.m_flags & FL_HAS_EXEC_CTX) ++ofs;
        else {
            if (u.f.m_flags & FL_HAS_STATE)      ++ofs;
            if (u.f.m_flags & FL_HAS_RES)        ++ofs;
            if (u.f.m_flags & FL_HAS_EXC)        ++ofs;
            if (u.f.m_flags & FL_HAS_CAP_ARGS)   ++ofs;
            if (u.f.m_flags & FL_HAS_LMBD_RES)   ++ofs;
        }
        if (u.f.m_flags & FL_HAS_OBJ_ID)     ++ofs;
        if (u.f.m_flags & FL_HAS_TRANSFORMS) ofs += 2;
        return ofs;
    }

private:
    union {
        struct {
            /// The LLVM function object.
            llvm::Function *m_function;

            /// The real LLVM return type of the function.
            llvm::Type *m_ret_type;

            /// Flags bitset.
            Flags m_flags;
        } f;
        struct {
            /// The function context of this variable life time.
            Function_context *m_ctx;

            /// The LLVM type of the variable.
            llvm::Type *m_var_type;

            /// The address of a variable if it exists.
            llvm::Value *m_var_adr;

            /// The value of a variable if no address exists so far.
            llvm::Value *m_var_value;

            /// The storage modifier of a variable if it has an address.
            Storage_modifier m_var_storage_mod;
        } v;
    } u;
};

/// Helper class to represent an expression result that can be handled like a value
/// OR like a memory address containing the value.
class Expression_result {
public:
    /// The kind of the result.
    enum Result_kind
    {
        RK_VALUE,              ///< This result is a value
        RK_POINTER,            ///< This result is a pointer
        RK_OFFSET              ///< This result is an offset into something
    };

    /// The kind of the offset, if this result is an offset.
    enum Offset_kind
    {
        OK_NONE,               ///< This is not an offset
        OK_RO_DATA_SEGMENT,    ///< The offset points into the read-only data segment
        OK_ARG_BLOCK           ///< The offset points into the argument block
    };

    /// Construct an Expression result from a pointer (reference).
    static Expression_result ptr(llvm::Value *ptr) {
        return Expression_result(ptr, RK_POINTER);
    }

    /// Construct an Expression result from a value.
    static Expression_result value(llvm::Value *value) {
        return Expression_result(value, RK_VALUE);
    }

    /// Construct an Expression result from an offset.
    static Expression_result offset(
            llvm::Value          *offset,
            Offset_kind           offs_kind,
            llvm::Type           *llvm_type,
            mi::mdl::IType const *mdl_type) {
        return Expression_result(offset, RK_OFFSET, offs_kind, llvm_type, mdl_type);
    }

    /// Create an undefined result of the given type.
    static Expression_result undef(llvm::Type *type) {
        return Expression_result::value(llvm::UndefValue::get(type));
    }

    /// An unset result, do NOT use it.
    static Expression_result unset() {
        return Expression_result();
    }

    /// Returns a pointer to the value. Puts it in a newly allocated temporary if necessary.
    llvm::Value *as_ptr(Function_context &context) {
        // turn offset result into value
        if (m_res_kind == RK_OFFSET) {
            m_content = as_value(context);
            m_res_kind = RK_VALUE;
        }

        if (m_res_kind == RK_VALUE) {
            // do not add debug info here, it is not clear, when this is executed
            llvm::Value *ptr = context.create_local(m_content->getType(), "tmp");
            context->CreateStore(m_content, ptr);
            return ptr;
        } else {  // RK_POINTER
            return m_content;
        }
    }

    /// Return the value.
    llvm::Value *as_value(Function_context &context);

    /// Ensures that the expression result is a derivative value or not, by stripping or zero
    /// extending.
    ///
    /// \param context                the function context
    /// \param should_be_deriv_value  if true, the expression result value will be zero extended
    ///                               to a derivative value, if necessary,
    ///                               if false, any derivative information will be stripped
    void ensure_deriv_result(Function_context &context, bool should_be_deriv_value) {
        if (should_be_deriv_value) {
            if (!is_deriv_value(context)) {
                llvm::Value *val = as_value(context);
                m_res_kind = RK_VALUE;
                m_content = context.get_dual(val);
            }
        } else if (is_deriv_value(context)) {
            if (m_res_kind == RK_OFFSET) {
                m_content = as_value(context);
                m_res_kind = RK_VALUE;
            }

            if (m_res_kind == RK_VALUE) {
                m_content = context.get_dual_val(m_content);
            } else {
                // change pointer to dual into pointer to value component of dual
                m_content = context.get_dual_val_ptr(m_content);
            }
        }
    }

    /// Strip the derivative part of a value (if any), if it not wanted
    ///
    /// \param context            the function context
    /// \param wants_deriv_value  if false, any derivative information will be stripped
    void strip_deriv_if_not_wanted(Function_context &context, bool wants_deriv_value) {
        // nothing to do?
        if (wants_deriv_value || !is_deriv_value(context))
            return;

        if (m_res_kind == RK_OFFSET) {
            m_content = as_value(context);
            m_res_kind = RK_VALUE;
        }

        if (m_res_kind == RK_VALUE) {
            m_content = context.get_dual_val(m_content);
        } else {
            // change pointer to dual into pointer to value component of dual
            m_content = context.get_dual_val_ptr(m_content);
        }
    }

    /// Returns true, if the expression result is a derivative value or a pointer to such value.
    bool is_deriv_value(Function_context &context) {
        return context.is_deriv_type(get_value_type());
    }

    /// Returns true if this expression result is a constant.
    bool is_constant() const {
        if (m_res_kind == RK_VALUE) {
            // a constant
            return llvm::isa<llvm::Constant>(m_content);
        } else if (m_res_kind == RK_OFFSET) {
            return m_offs_kind == OK_RO_DATA_SEGMENT;
        } else if (llvm::GlobalVariable *gv = llvm::dyn_cast<llvm::GlobalVariable>(m_content)) {
            // The address of a constant
            return gv->isConstant();
        }
        return false;
    }

    /// Return true if it is unset.
    bool is_unset() const { return m_content == NULL && m_res_kind == RK_VALUE; }

    /// Return true if this expression result represents a value.
    bool is_value() const { return m_res_kind == RK_VALUE; }

    /// Return true if this expression result represents a pointer.
    bool is_pointer() const { return m_res_kind == RK_POINTER; }

    /// Return true if this expression result represents an offset.
    bool is_offset() const { return m_res_kind == RK_OFFSET; }

    /// Get the storage modifier for the expression result.
    Storage_modifier get_storage_modifier() const {
        if (is_offset()) {
            if (get_offset_kind() == Expression_result::OK_RO_DATA_SEGMENT) {
                return SM_RODATA;
            } else {
                return SM_PARAMETER;
            }
        }
        return SM_NORMAL;
    }

    /// Return the type of the value.
    llvm::Type *get_value_type() const {
        if (m_res_kind == RK_VALUE)
            return m_content->getType();
        else if (m_res_kind == RK_POINTER)
            return m_content->getType()->getPointerElementType();
        else  // RK_OFFSET
            return m_offset_res_llvm_type;
    }

    /// Return the offset.
    llvm::Value *get_offset() const {
        MDL_ASSERT(is_offset());
        return m_content;
    }

    /// Return the offset kind.
    Offset_kind get_offset_kind() const { return m_offs_kind; }

    /// Return the LLVM type of the result pointed to by the offset.
    llvm::Type *get_offset_res_llvm_type() const { return m_offset_res_llvm_type; }

    /// Return the MDL type of the result pointed to by the offset.
    mi::mdl::IType const *get_offset_res_mdl_type() const { return m_offset_res_mdl_type; }

    static Expression_result clone(Expression_result const &other) {
        return Expression_result(
            other.m_content,
            other.m_res_kind,
            other.m_offs_kind,
            other.m_offset_res_llvm_type,
            other.m_offset_res_mdl_type);
    }

private:
    /// Constructor.
    Expression_result(
        llvm::Value *content,
        Result_kind res_kind,
        Offset_kind offs_kind = OK_NONE,
        llvm::Type *offset_res_llvm_type = NULL,
        mi::mdl::IType const *offset_res_mdl_type = NULL)
    : m_content(content)
    , m_res_kind(res_kind)
    , m_offs_kind(offs_kind)
    , m_offset_res_llvm_type(offset_res_llvm_type)
    , m_offset_res_mdl_type(offset_res_mdl_type)
    {}

public:
    /// Default constructor, creates an unset result.
    Expression_result()
    : m_content(NULL)
    , m_res_kind(RK_VALUE)
    , m_offs_kind(OK_NONE)
    , m_offset_res_llvm_type(NULL)
    , m_offset_res_mdl_type(NULL)
    {}

private:
    /// The value/ptr/offset itself.
    llvm::Value *m_content;

    /// The kind of the result.
    Result_kind m_res_kind;

    /// The kind of the offset;
    Offset_kind m_offs_kind;

    /// The LLVM type of the result pointed to by the offset.
    llvm::Type           *m_offset_res_llvm_type;

    /// The MDL type of the result pointed to by the offset.
    mi::mdl::IType const *m_offset_res_mdl_type;
};

/// A Helper interface to unify access to call AST expressions and call DAG expressions.
class ICall_expr {
public:
    /// Check if the called function is an array constructor.
    virtual bool is_array_constructor() const = 0;

    /// Return the semantics of a the called function.
    virtual mi::mdl::IDefinition::Semantics get_semantics() const = 0;

    /// Get the callee definition if one exists.
    virtual mi::mdl::IDefinition const *get_callee_definition() const = 0;

    /// Get the number of arguments.
    virtual size_t get_argument_count() const = 0;

    /// Translate the i'th argument.
    ///
    /// \param i              the argument index
    /// \param wants_derivs   if true, the result should have derivatives, if available
    virtual Expression_result translate_argument(
        size_t              i,
        bool                wants_derivs) const = 0;

    /// Get the LLVM context data of the callee.
    ///
    /// \param inst           the function instance for this function call
    virtual LLVM_context_data *get_callee_context(
        Function_instance const &inst) const = 0;

    /// Get the result type of the call.
    virtual mi::mdl::IType const *get_type() const = 0;

    /// Get the type of the i'th call argument.
    ///
    /// \param i    the argument index
    virtual mi::mdl::IType const *get_argument_type(size_t i) const = 0;

    /// Get the storage modifier of the i'th call argument.
    ///
    /// \param i    the argument index
    virtual Storage_modifier get_argument_storage_modifier(
        size_t           i) const = 0;

    /// Get the source position of the i'th call argument.
    ///
    /// \param i  the argument index
    virtual mi::mdl::Position const *get_argument_position(size_t i) const = 0;

    /// Get the i'th call argument if it is a constant.
    ///
    /// \param i  the argument index
    ///
    /// \returns the value of the i'th argument if it is a constant, NULL otherwise
    virtual mi::mdl::IValue const *get_const_argument(size_t i) const = 0;

    /// If this is a DS_INTRINSIC_DAG_FIELD_ACCESS, the accessed field index, else -1.
    virtual int get_field_index() const = 0;

    /// Translate this call as a boolean condition.
    /// If this is a ternary operator call, translate the first argument.
    ///
    /// \param true_bb   branch target for the true case
    /// \param false_bb  branch target for the false case
    virtual void translate_boolean_branch(
        llvm::BasicBlock    *true_bb,
        llvm::BasicBlock    *false_bb) const = 0;

    /// If possible, convert into a DAG_call node.
    virtual mi::mdl::DAG_call const *as_dag_call() const = 0;

    /// If possible, convert into an AST expression.
    virtual mi::mdl::IExpression_call const *as_expr_call() const = 0;

    /// Get the AST source position of this call itself if exists.
    virtual mi::mdl::Position const *get_position() const = 0;

    /// Get the DAG source position of this call itself if exists.
    virtual bool get_dag_dbg_info(DAG_DbgInfo &dbg_info) const = 0;

    /// Returns true, if the call should return derivatives.
    ///
    /// \param code_gen  the LLVM code generator
    virtual bool returns_derivatives() const = 0;
};

/// Helper struct for a texture attribute entry.
struct Texture_attribute_entry {
    /// Constructor.
    ///
    /// \param valid   True, if this is a valid texture
    /// \param width   the width of the texture
    /// \param height  the height of the texture (or 0 if not applicable)
    /// \param depth   the depth of the texture (or 0 if not applicable)
    Texture_attribute_entry(bool valid = false, int width = 0, int height = 0, int depth = 0)
    : valid(valid), width(width), height(height), depth(depth)
    {
    }

    bool valid;
    int width, height, depth;
};

/// Helper struct for a light profile attribute entry.
struct Light_profile_attribute_entry {
    /// Constructor.
    ///
    /// \param valid    True, if this is a valid light profile
    /// \param power    the result of light_profile_power()
    /// \param maximum  the result of light_profile_maximum()
    Light_profile_attribute_entry(bool valid = false, float power = 0.0f, float maximum = 0.0f)
    : valid(valid), power(power), maximum(maximum)
    {
    }

    bool valid;
    float power, maximum;
};

/// Helper struct for a bsdf measurement attribute entry.
struct Bsdf_measurement_attribute_entry {
    /// Constructor.
    ///
    /// \param valid    True, if this is a valid bsdf measurement
    Bsdf_measurement_attribute_entry(bool valid = false)
        : valid(valid)
    {
    }

    bool valid;
};

typedef vector<Texture_attribute_entry>::Type          Texture_table;
typedef vector<Light_profile_attribute_entry>::Type    Light_profile_table;
typedef vector<Bsdf_measurement_attribute_entry>::Type Bsdf_measurement_table;
typedef vector<string>::Type                           String_table;

// Forward declaration of LLVM_code_generator for the type alias
class LLVM_code_generator;

/// Specialized State_usage_analysis for LLVM code generator
typedef State_usage_analysis<llvm::Function, LLVM_code_generator> LLVM_state_usage_analysis;

/// Helper struct containing all structured language API helper functions.
struct SL_api_functions
{
    /// Default Constructor.
    SL_api_functions()
    : m_argblock_as_int(nullptr)
    , m_argblock_as_uint(nullptr)
    , m_argblock_as_float(nullptr)
    , m_argblock_as_double(nullptr)
    , m_argblock_as_bool(nullptr)
    , m_rodata_as_int(nullptr)
    , m_rodata_as_uint(nullptr)
    , m_rodata_as_float(nullptr)
    , m_rodata_as_double(nullptr)
    , m_rodata_as_bool(nullptr)
    , m_scene_data_lookup_int(nullptr)
    , m_scene_data_lookup_int2(nullptr)
    , m_scene_data_lookup_int3(nullptr)
    , m_scene_data_lookup_int4(nullptr)
    , m_scene_data_lookup_float(nullptr)
    , m_scene_data_lookup_float2(nullptr)
    , m_scene_data_lookup_float3(nullptr)
    , m_scene_data_lookup_float4(nullptr)
    , m_scene_data_lookup_color(nullptr)
    , m_scene_data_lookup_float4x4(nullptr)
    , m_scene_data_lookup_deriv_float(nullptr)
    , m_scene_data_lookup_deriv_float2(nullptr)
    , m_scene_data_lookup_deriv_float3(nullptr)
    , m_scene_data_lookup_deriv_float4(nullptr)
    , m_scene_data_lookup_deriv_color(nullptr)
    , m_scene_data_lookup_deriv_float4x4(nullptr)
    {
    }

    /// The SL function asint().
    llvm::Function *m_argblock_as_int;

    /// The SL function asuint().
    llvm::Function *m_argblock_as_uint;

    /// The SL function asfloat().
    llvm::Function *m_argblock_as_float;

    /// The SL function asdouble().
    llvm::Function *m_argblock_as_double;

    /// A helper function to get an bool from the argument block.
    llvm::Function *m_argblock_as_bool;

    /// A helper function to get an int from the read-only data segment.
    llvm::Function *m_rodata_as_int;

    /// A helper function to get an uint from the read-only data segment.
    llvm::Function *m_rodata_as_uint;

    /// A helper function to get an float from the read-only data segment.
    llvm::Function *m_rodata_as_float;

    /// A helper function to get an double from the read-only data segment.
    llvm::Function *m_rodata_as_double;

    /// A helper function to get an bool from the read-only data segment.
    llvm::Function *m_rodata_as_bool;

    /// The SL renderer runtime function for scene::data_lookup_int.
    llvm::Function *m_scene_data_lookup_int;

    /// The SL renderer runtime function for scene::data_lookup_int2.
    llvm::Function *m_scene_data_lookup_int2;

    /// The SL renderer runtime function for scene::data_lookup_int3.
    llvm::Function *m_scene_data_lookup_int3;

    /// The SL renderer runtime function for scene::data_lookup_int4.
    llvm::Function *m_scene_data_lookup_int4;

    /// The SL renderer runtime function for scene::data_lookup_float.
    llvm::Function *m_scene_data_lookup_float;

    /// The SL renderer runtime function for scene::data_lookup_float2.
    llvm::Function *m_scene_data_lookup_float2;

    /// The SL renderer runtime function for scene::data_lookup_float3.
    llvm::Function *m_scene_data_lookup_float3;

    /// The SL renderer runtime function for scene::data_lookup_float4.
    llvm::Function *m_scene_data_lookup_float4;

    /// The SL renderer runtime function for scene::data_lookup_color.
    llvm::Function *m_scene_data_lookup_color;

    /// The SL renderer runtime function for scene::data_lookup_float4x4.
    llvm::Function *m_scene_data_lookup_float4x4;

    /// The SL renderer runtime function for scene::data_lookup_float with derivatives.
    llvm::Function *m_scene_data_lookup_deriv_float;

    /// The SL renderer runtime function for scene::data_lookup_float2 with derivatives.
    llvm::Function *m_scene_data_lookup_deriv_float2;

    /// The SL renderer runtime function for scene::data_lookup_float3 with derivatives.
    llvm::Function *m_scene_data_lookup_deriv_float3;

    /// The SL renderer runtime function for scene::data_lookup_float4 with derivatives.
    llvm::Function *m_scene_data_lookup_deriv_float4;

    /// The SL renderer runtime function for scene::data_lookup_color with derivatives.
    llvm::Function *m_scene_data_lookup_deriv_color;

    /// The SL renderer runtime function for scene::data_lookup_float4x4 with derivatives.
    llvm::Function *m_scene_data_lookup_deriv_float4x4;
};

///
/// Helper class to handle function remapping.
///
class Function_remap
{
public:
    /// An entry in the function remap map.
    struct Remap_entry {
        /// Constructor.
        Remap_entry(char const *from, char const *to, Remap_entry *next)
        : from(from)
        , to(to)
        , used(false)
        , next(next)
        {
        }

        char const   *from;  ///< The original name.
        char const   *to;    ///< The destination name.
        mutable bool used;   ///< Remapping was used in the code.
        Remap_entry  *next;
    };

    typedef ptr_hash_map<char const, Remap_entry *, cstring_hash, cstring_equal_to>::Type
        Remap_map;

    typedef Remap_map::const_iterator const_iterator;

public:
    /// Constructor.
    ///
    /// \param alloc  the allocator
    /// \param list   the map list, a string in the form from=to, from=to, ...
    Function_remap(
        IAllocator *alloc,
        char const *list)
    : m_arena(alloc)
    , m_func_remap_map(0, Remap_map::hasher(), Remap_map::key_equal(), alloc)
    , m_first(nullptr)
    {
        fill_function_remap(list);
    }

    /// Fill the map from a option list.
    ///
    /// \param list  an option argument in the form name=remapped, name=remapped
    void fill_function_remap(
        char const *list);

    /// Get the mapped name if there is any.
    ///
    /// \param src  the source name
    ///
    /// \note sets the used bit in the Remap_entry if found.
    char const *get_mapper_symbol(
        char const *src) const;

    Remap_entry const *first() const { return m_first; }

private:
    /// The memory arena to allocate strings on.
    Memory_arena m_arena;

    /// The function remap map.
    Remap_map m_func_remap_map;

    /// Linear list of entries
    Remap_entry *m_first;
};


/// RAII-like helper for handling basic block chains.
class BB_store {
public:
    /// Constructor.
    BB_store(size_t &store, size_t bb) : m_store(store) { old_bb = store; store = bb; }

    /// Destructor.
    ~BB_store() { m_store = old_bb; }

private:
    size_t &m_store;
    size_t old_bb;
};


/// Struct representing a DAG node to calculate in mdl_init.
struct Schedule_entry
{
    /// The DAG node to calculate.
    DAG_node const *node;

    /// Bit flags representing the special kinds of this node (1 << kind).
    unsigned special_kinds;

    /// True, if the result of the DAG node depends on the evaluation state,
    /// i.e. does change when evaluating before or after evaluating geometry normal.
    bool is_eval_state_dependent;

    /// The evaluation state, when this result is valid, if \ref is_eval_state_dependent is true.
    Distribution_function::Eval_state eval_state;

    /// The index of the texture result field in the texture results struct, or -1 if not stored
    /// in the texture results.
    int texture_result_index;

    /// The offset into the texture results, where the result should be stored,
    /// or ~0, if this is just a temporary result.
    size_t texture_result_offset;

    /// True, if the result of the scheduled DAG node is stored in texture results.
    bool is_stored_in_texture_results() const
    {
        return texture_result_offset != ~0;
    }

    /// Returns true, if this result candidate has the given special kind.
    bool has_special_kind(Distribution_function::Special_kind special_kind) const
    {
        MDL_ASSERT(special_kind != Distribution_function::SK_INVALID);

        return (special_kinds & (1 << unsigned(special_kind))) != 0;
    }

    /// Constructor.
    Schedule_entry(
        DAG_node const                    *node,
        unsigned                           special_kinds,
        bool                               is_eval_state_dependent,
        Distribution_function::Eval_state  eval_state,
        int                                texture_result_index,
        size_t                             texture_result_offset)
    : node(node)
    , special_kinds(special_kinds)
    , is_eval_state_dependent(is_eval_state_dependent)
    , eval_state(eval_state)
    , texture_result_index(texture_result_index)
    , texture_result_offset(texture_result_offset)
    {}
};

/// A `Loop_schedule` collects the information required to generate code
/// for the `mdl_init` loop.
class Loop_schedule {
public:
    /// Simple hash set of DAG node pointers.
    typedef ptr_hash_set<DAG_node const>::Type Node_ptr_set;

    /// Vector of DAG node pointers.
    typedef vector<DAG_node const *>::Type Node_ptr_vector;

    /// Vector of size_t/IType pointers, used for relating locals to their types.
    typedef vector<std::pair<size_t, IType const *>>::Type Node_allocation_vector;

    /// Abstraction over node pointer sets, implementing some common
    /// set operations.
    class Node_set {
    public:
        /// Create a new, empty node set which uses the given allocator.
        Node_set(IAllocator *alloc)
            : m_alloc(alloc)
            , m_nodes(alloc) {}

        /// Return the number of node pointers in the set.
        size_t size() const {
            return m_nodes.size();
        }

        /// Insert a single node pointer into the set.
        void insert(DAG_node const *node);

        /// Change the set by intersecting it with `other`.
        void intersect_with(Node_set const &other);

        /// Change the set by unioning it with `other`.
        void union_with(Node_set const &other);

        /// Erase the given node pointer from the set.
        void erase(DAG_node const *other);

        /// Erase all node pointers from the set `other`.
        void erase(Node_set const &other);

        /// Return true if `node` is contained in the set, false otherwise.
        bool contains(DAG_node const *node) const;

        /// Return the underlying set structure (for iteration, for example).
        Node_ptr_set const &nodes() const {
            return m_nodes;
        }

        /// Return a vector containing all the node pointers in the set,
        /// in increasing order of their node IDs.
        Node_ptr_vector sorted() const;

        /// Clear out the set.
        void clear() {
            m_nodes.clear();
        }

        /// Return a clone of the set.
        Node_set clone() const {
            Node_set cloned(m_alloc);
            cloned.m_nodes.insert(m_nodes.begin(), m_nodes.end());
            return cloned;
        }
    private:
        IAllocator *m_alloc;
        Node_ptr_set m_nodes;
    };

    struct Evaluation {
        /// There are different kind of evaluations. Some result in code generated,
        /// other are markers or provide additional information for code generation.
        enum Kind {
            /// Marks where the state normal is set, and where certain values in
            /// the manual node value map need to be invalidated.
            EK_SET_NORMAL,
            /// Evaluate a node and store the result in a texture result slot. Also make
            /// it available for later expressions.
            EK_WRITE_TEXTURE,
            /// Evaluate a node and make it available for later expressions.
            EK_EVAL,
            /// Save evaluation results to local variables or texture result slots.
            EK_SAVE,
            /// Reload evaluation results from local variables or texture result slots.
            EK_RELOAD,
            /// Marker for a control-flow split between different loop iterations.
            EK_CASE_SPLIT,
            /// Marker for a control-flow split between parameter cases and expensive
            /// function calls.
            EK_EXP_PARAM_SPLIT,
            /// Marker for a control-flow split between an expensive function call and
            /// the reduction evaluations operating on it's result.
            EK_EXP_RED_SPLIT
        };

        /// Create a save evaluation. The set contains the nodes to be saved.
        static Evaluation save(IAllocator *alloc, Node_set const &values) {
            Evaluation eval(alloc, Kind::EK_SAVE);
            eval.values = values.clone();
            return eval;
        }

        /// Create a reload evaluation. The set contains the nodes to be reloaded.
        static Evaluation reload(IAllocator *alloc, Node_set const &values) {
            Evaluation eval(alloc, Kind::EK_RELOAD);
            eval.values = values.clone();
            return eval;
        }

        /// Create a case split evaluation.
        static Evaluation case_split(IAllocator *alloc) {
            Evaluation eval(alloc, Kind::EK_CASE_SPLIT);
            return eval;
        }

        /// Create a case parameter evaluation.
        static Evaluation exp_param_split(IAllocator *alloc) {
            Evaluation eval(alloc, Kind::EK_EXP_PARAM_SPLIT);
            return eval;
        }

        /// Create a reduction split evaluation.
        static Evaluation exp_red_split(IAllocator *alloc) {
            Evaluation eval(alloc, Kind::EK_EXP_RED_SPLIT);
            return eval;
        }

        /// Constructor for one of the save/reload/split evaluations.
        Evaluation(IAllocator *alloc, Kind k)
            : m_alloc(alloc)
            , kind(k)
            , node(nullptr)
            , texture_result_index(~0)
            , texture_result_offset(~0)
            , is_geom_normal(false)
            , to_invalidate(alloc)
            , expensive(false)
            , from_schedule(false)
            , state_dep(false)
            , live_in(alloc)
            , live_out(alloc)
            , values(alloc)
            , tmp_map(alloc) {
        }

        /// Constructor for `set_normal' evaluation.
        Evaluation(IAllocator *alloc, Node_ptr_vector to_invalidate)
            : m_alloc(alloc)
            , kind(Kind::EK_SET_NORMAL)
            , node(nullptr)
            , texture_result_index(~0)
            , texture_result_offset(~0)
            , is_geom_normal(false)
            , to_invalidate(std::move(to_invalidate))
            , expensive(false)
            , from_schedule(false)
            , state_dep(false)
            , live_in(alloc)
            , live_out(alloc)
            , values(alloc)
            , tmp_map(alloc) {
        }

        /// Constructor for `write_texture' evaluation.
        Evaluation(IAllocator *alloc, DAG_node const *n, size_t index, size_t offset, size_t total_texture_bytes,
            bool is_normal, bool exp)
            : m_alloc(alloc)
            , kind(Kind::EK_WRITE_TEXTURE)
            , node(n)
            , texture_result_index(index)
            , texture_result_offset(offset)
            , is_geom_normal(is_normal)
            , to_invalidate(alloc)
            , expensive(exp)
            , from_schedule(false)
            , state_dep(false)
            , live_in(alloc)
            , live_out(alloc)
            , values(alloc)
            , tmp_map(alloc) {
        }

        /// Constructor for `eval' evaluation.
        Evaluation(IAllocator *alloc, DAG_node const *n, bool is_normal, bool exp)
            : m_alloc(alloc)
            , kind(Kind::EK_EVAL)
            , node(n)
            , texture_result_index(~0)
            , texture_result_offset(~0)
            , is_geom_normal(is_normal)
            , to_invalidate(alloc)
            , expensive(exp)
            , from_schedule(false)
            , state_dep(false)
            , live_in(alloc)
            , live_out(alloc)
            , values(alloc)
            , tmp_map(alloc) {
        }

        /// Allocator to use internally.
        IAllocator *m_alloc;

        /// Evaluation kind.
        Kind kind;

        /// DAG node to evaluate.
        DAG_node const *node;

        /// Texture result index to write to, if `write_to_texture_result` is true.
        size_t texture_result_index;

        /// Texture result offset to write to, if `write_to_texture_result` is true.
        size_t texture_result_offset;

        /// True if the evaluation determines the geometry normal.
        bool is_geom_normal;

        /// List of nodes to invalidate. Only used for set-normal evaluations.
        Node_ptr_vector to_invalidate;

        /// True if this evaluation is a call to an expensive function, false otherwise.
        bool expensive;
        /// True if this evaluation is coming from an entry in the expression schedule,
        /// false if it was scheduled by the loop scheduler.
        bool from_schedule;
        /// True if this evaluation depends on the evaluation state, false otherwise.
        bool state_dep;
        /// Set of DAG nodes that are live before the evaluation.
        Node_set live_in;
        /// Set of DAG nodes that are live after the evaluation.
        Node_set live_out;
        /// Set of DAG nodes that have to be saved (for a save evaluation) or reloaded
        /// (for a reload evaluation).
        Node_set values;
        /// Description of a value location to be saved across split points.
        struct Tmp_location {
            /// True if this location is texture result slot. Field `tex_result_offset`
            /// specifies which slot.
            bool tex_result;
            /// Index of the local variable, if `tex_result` is false.
            size_t index;
            /// Node to be stored/reloaded.
            DAG_node const *node;
            /// Texture result slot offset, if `tex_result` is true.
            size_t tex_result_offset;
        };
        /// Vector of the above.
        typedef vector<Tmp_location >::Type Tmp_map;

        /// Description of stored values, used by save and reload evaluations.
        Tmp_map tmp_map;
    };

    /// Vector of the above.
    typedef vector<Evaluation>::Type Evaluation_vector;

    struct exp_func_equal_to {
        bool operator()(std::pair<char const *, char const *> const &x, std::pair<char const *, char const *> const &y) const {
            return strcmp(x.first, y.first) == 0 && strcmp(x.second, y.second) == 0;
        }
    };

    /// A functor for hashing C-strings.
    struct exp_func_hash {
        size_t operator()(std::pair<char const *, char const *> const &p) const {
            char const *s = p.first;
            size_t h = 0;
            for (; *s != '\0'; ++s)
                h = 5 * h + *s;
            h = 5 * h + '_';
            s = p.second;
            for (; *s != '\0'; ++s)
                h = 5 * h + *s;
            return h;
        }
    };

    /// Relates an expensive call site for the given DAG node to a slice of
    /// the evaluations.
    struct Expensive_call_site {
        /// Call site index, is also used for the switch expressions.
        size_t index;
        /// First evaluation of the evaluation slice for this call site.
        size_t first;
        /// Last evaluation of the evaluation slice for this call site.
        size_t last;
        /// Call node for this call site.
        DAG_call const *call;

        /// Create a new call site description.
        ///
        /// \param index  the call site index (also used as the switch case
        ///               value when the loop is materialized)
        /// \param first  index of the first evaluation in the slice covered
        ///               by this call site
        /// \param last   index of the last evaluation in the slice (inclusive)
        /// \param call   the call node this call site refers to
        Expensive_call_site(
            size_t index, size_t first, size_t last, DAG_call const *call)
        : index(index), first(first), last(last), call(call)
        {}
    };

    /// An expensive call sites collects all matching calls and their common
    /// parameter properties.
    struct Expensive_call {
        Bitset equal_params;
        Bitset material_param_params;
        Bitset trivial_params;
        vector<Expensive_call_site>::Type cases;

        /// Create a new, empty expensive call entry whose per-argument
        /// bitsets are sized for a call with \p nargs arguments and whose
        /// containers all use the given allocator.
        ///
        /// All bitsets start out cleared; \c cases is empty and is expected
        /// to be populated by the caller (typically via \c cases.push_back()).
        ///
        /// \param alloc  the allocator to be used
        /// \param nargs  the number of arguments of the call this entry
        ///               describes; determines the size of each of the
        ///               per-argument bitsets
        Expensive_call(IAllocator *alloc, size_t nargs)
        : equal_params(alloc, nargs)
        , material_param_params(alloc, nargs)
        , trivial_params(alloc, nargs)
        , cases(alloc)
        {}
    };

    typedef hash_map<
        std::pair<char const *, char const *>,
        Expensive_call,
        exp_func_hash,
        exp_func_equal_to>::Type Expensive_call_site_map;

    /// Create a new loop schedule object which uses the given allocator.
    Loop_schedule(IAllocator *alloc)
        : m_alloc(alloc)
        , iterations(0)
        , evaluations(m_alloc)
        , call_site_map(m_alloc)
        , local_types(m_alloc)
    {}

    /// Update evaluation entry texture result indices from schedule entries.
    void update_texres_indices(mi::mdl::vector<Schedule_entry>::Type &entries);

    /// Print the given node pointer set to the output stream (for debugging only).
    void print_debug_node_set(std::ostream &outs, Node_set &s);

    /// Print the given node pointer vector to the output stream (for debugging only).
    void print_debug_node_ptr_vector(std::ostream &outs, Node_ptr_vector &s);

    IAllocator *m_alloc;
    size_t iterations;
    Evaluation_vector evaluations;
    Expensive_call_site_map call_site_map;
    Node_allocation_vector local_types;

    /// Configuration option. If true, a loop for mdl_init is generated.
    bool schedule_loop{ true };
    /// Configuration option. If true, expressions are scheduled like for loop
    /// generetion, but the actual code is evaluated sequentially.
    bool evaluate_sequentially{ false };
    /// Total number of bytes used in the texture result space.
    size_t total_texture_bytes{ 0 };
};

///
/// Implementation of the LLVM jit code generator.
///
class LLVM_code_generator
{
    typedef LLVM_code_generator Self;

    friend class Allocator_builder;
    friend class MDL_runtime_creator;
    friend class Code_generator_jit;
    friend class Link_unit_jit;
    friend class Function_context;
    friend class Df_component_info;
    friend class Derivative_infos;
    friend class State_usage_analysis<llvm::Function, LLVM_code_generator>;
    friend class Module_scope<Self>;
    friend class Call_ast_expr;
    friend class Call_dag_expr;
    friend class Function_context;

public:
    static char const MESSAGE_CLASS = 'J';

    typedef Type_mapper::State_subset_mode State_subset_mode;
    typedef Type_mapper::Type_mapping_mode Type_mapping_mode;

    typedef IGenerated_code_lambda_function::State_usage  State_usage;

    typedef vector<size_t>::Type Offset_vector;
    typedef vector<mi::mdl::IType const *>::Type Type_vector;
    typedef vector<llvm::Function *>::Type Function_vector;

    ///
    /// The target language for the code generator.
    ///
    typedef ICode_generator::Target_language Target_language;

    ///
    /// Debug modes for the generated JIT code.
    ///
    enum Jit_debug_mode {
        JDBG_NONE     = 0,   /**< Default. Do not generate enter()/leave calls at all. */
        JDBG_STACK    = 1,   /**< Generate enter()/leave() calls in jitted code,
                                  maintain an internal call stack. */
        JDBG_PRINT    = 2,   /**< Generate enter()/leave() calls in jitted code,
                                  print enter/leave messages to stdout. */
        JDBG_BP_ENTER = 4,   /**< Generate enter()/leave() calls in jitted code,
                                  break point on function enter. */
        JDBG_PAUSE    = 8,   /**< Generate enter()/leave() calls in jitted code,
                                  pause on function enter (to connect the debugger). */
    }; // can be or'ed

    /// The coordinate space encoding, must match the definitions in state.mdl.
    enum coordinate_space {
        coordinate_internal,
        coordinate_object,
        coordinate_world
    };

    /// States in code generation of a distribution function, responsible for choosing different
    /// data types and selecting different library functions during code generation.
    enum Distribution_function_state {
        DFSTATE_NONE,       ///< Not generating a distribution function
        DFSTATE_INIT,       ///< Generating BSDF init functions
        DFSTATE_SAMPLE,     ///< Generating BSDF sample functions
        DFSTATE_EVALUATE,   ///< Generating BSDF evaluate functions
        DFSTATE_PDF,        ///< Generating BSDF PDF functions
        DFSTATE_AUXILIARY,  ///< Generating BSDF auxiliary functions
        DFSTATE_GET_FACTOR, ///< Generating BSDF get_factor helper functions
        DFSTATE_END_STATE
    };

    /// The kinds of resource lookup tables we have.
    enum Resource_table_kind {
        RTK_TEXTURE,            ///< Texture attributes.
        RTK_LIGHT_PROFILE,      ///< Light profile attributes.
        RTK_BSDF_MEASUREMENT,   ///< Bsdf measurement attributes.
        RTK_STRINGS,            ///< String table.
        RTK_LAST = RTK_STRINGS
    };

    /// Specifies how functions return their results.
    enum Return_mode {
        RETMODE_DEFAULT,        ///< Chooses the return mode based on the selected target language.
        RETMODE_SRET,           ///< Return the result in a buffer provided as first argument
        RETMODE_VALUE,          ///< Return the result directly as return value. If the type
                                ///< is not supported as return type, it falls back to RETMODE_SRET
    };

    typedef Module_scope<Self> MDL_module_scope;

    /// Helper value type for the global value map.
    struct Value_offset_pair {
        /// Constructor.
        Value_offset_pair(
            llvm::Value *value,
            bool        is_offset)
        : value(value), is_offset(is_offset)
        {
        }

        /// Default Constructor (needed by the hash map).
        Value_offset_pair()
        : value(NULL), is_offset(false)
        {
        }

        llvm::Value *value;
        bool        is_offset;
    };

    /// Description of exported functions used to generate function information.
    struct Exported_function {
        /// The LLVM function object of the exported function.
        llvm::Function                                *func;
        /// The distribution kind of the exported function.
        IGenerated_code_executable::Distribution_kind  distribution_kind;
        /// The function kind of the exported function.
        IGenerated_code_executable::Function_kind      function_kind;
        /// The index of the argument block to use for the exported function.
        size_t                                         arg_block_index;

        /// The name of the exported function.
        /// \note The name may later be updated by the actual target code generator.
        /// HLSLWriterPass:runOnModule() currently does this.
        string                                         name;
        /// The prototypes of the exported function indexed by target language.
        vector<string>::Type                           prototypes;
        /// The distribution function handles used by the exported function.
        vector<string>::Type                           df_handles;
        /// The state usage of the exported function.
        State_usage                                    state_usage;

        /// Constructor.
        ///
        /// \param alloc              the allocator
        /// \param func               the LLVM function object of the exported function
        /// \param distribution_kind  the distribution kind of the exported function
        /// \param function_kind      the function kind of the exported function
        /// \param arg_block_index    the index of the argument block to use for the exported function
        Exported_function(
            IAllocator                                    *alloc,
            llvm::Function                                *func,
            IGenerated_code_executable::Distribution_kind  distribution_kind,
            IGenerated_code_executable::Function_kind      function_kind,
            size_t                                         arg_block_index)
        : func(func)
        , distribution_kind(distribution_kind)
        , function_kind(function_kind)
        , arg_block_index(arg_block_index)
        , name(func->getName().begin(), func->getName().end(), alloc)
        , prototypes(alloc)
        , df_handles(alloc)
        , state_usage(0)
        {
        }

        /// Set the function prototype for the given target language.
        ///
        /// \param lang       the target language of the prototype
        /// \param prototype  the prototype
        void set_function_prototype(
            IGenerated_code_executable::Prototype_language lang,
            char const                                     *prototype)
        {
            if (prototypes.size() <= size_t(lang)) {
                prototypes.resize(size_t(lang) + 1, string(prototypes.get_allocator()));
            }
            prototypes[size_t(lang)] = prototype;
        }

        /// Add a distribution function handle.
        ///
        /// \param handle_name  the name of the distribution function handle
        void add_df_handle(char const *handle_name)
        {
            df_handles.push_back(string(handle_name, df_handles.get_allocator()));
        }
    };

    typedef vector<Exported_function>::Type Exported_function_list;

    /// Struct describing a texture result slot.
    struct Texture_result_slot
    {
        /// Index of field in texture results struct.
        int      index;

        /// Byte offset of field in texture results struct.
        unsigned offset;

        /// Constructor.
        Texture_result_slot(int index = -1, unsigned offset = ~0)
        : index(index)
        , offset(offset)
        {}
    };

    typedef mi::mdl::ptr_hash_map<mi::mdl::DAG_node const, Texture_result_slot>::Type
        Texture_result_map;

public:
    /// Constructor.
    ///
    /// \param jitted_code          the jitted code object
    /// \param compiler             the MDL compiler
    /// \param module_cache         the module cache if any
    /// \param messages             messages object
    /// \param context              the LLVM context to be used for this generator
    /// \param target_lang          the language that will be targeted
    /// \param tm_mode              if ptx_mode is false, the type mapping mode
    /// \param sm_version           if ptx_mode is true, the SM_version we compile for
    /// \param has_tex_handler      True if a texture handler interface is available
    /// \param state_mode           the supported state subset
    /// \param num_texture_spaces   the number of supported texture spaces
    /// \param num_texture_results  the number of texture result entries
    /// \param options              the backend options
    /// \param incremental          if true, this code generator will allow incremental compilation
    /// \param state_mapping        how to map the MDL state
    /// \param res_manag            if non-NULL, the resource manager to use
    /// \param enable_debug         if true, generate debug info
    ///
    /// \note Exceptions are always disabled if \c ptx_mode is true.
    LLVM_code_generator(
        Jitted_code        *jitted_code,
        MDL                *compiler,
        IModule_cache      *module_cache,
        Messages_impl      &messages,
        llvm::LLVMContext  &context,
        Target_language    target_lang,
        Type_mapping_mode  tm_mode,
        unsigned           sm_version,
        bool               has_tex_handler,
        State_subset_mode  state_mode,
        unsigned           num_texture_spaces,
        unsigned           num_texture_results,
        Options_impl const &options,
        bool               incremental,
        unsigned           state_mapping,
        IResource_manager  *res_manag,
        bool               enable_debug);

    /// Destructor.
    ~LLVM_code_generator();

    /// Returns true if strings are mapped to IDs.
    bool strings_mapped_to_ids() const { return m_type_mapper.strings_mapped_to_ids(); }

    /// Returns true if init loop generation is enabled.
    bool init_loop_enabled() const { return m_enable_init_loop_generation; }

    /// Returns true if spectral support is enabled.
    bool is_spectral_enabled() const { return m_enable_libbsdf_spectral; }

    /// Enable name mangling.
    void enable_name_mangling() { m_mangle_name = true; }

    /// Enable the generation of the RO segment if allowed.
    void enable_ro_data_segment() { m_use_ro_data_segment = m_enable_ro_segment; }

    /// Mark all exported functions as entry points.
    void mark_exported_funcs_as_entries() { m_exported_funcs_are_entries = true; }

    /// Get the layout data of the target machine.
    llvm::DataLayout const *get_target_layout_data() const;

    /// Get the read-only segment if one was generated.
    ///
    /// \param[out] size  get the size of the segment
    unsigned char const *get_ro_segment(size_t &size) const;

    /// Check if the given value can be stored in the RO data segment.
    ///
    /// \param t  an MDL type to check
    bool can_be_stored_in_ro_segment(IType const *t);

    typedef vector<Resource_tag_tuple>::Type Resource_tag_map;

    /// Set a resource to tag map.
    void set_resource_tag_map(Resource_tag_map const *resource_tag_map) {
        m_resource_tag_map = resource_tag_map;
    }

    /// Find a tag for a given resource if available in the resource tag map.
    ///
    /// \param res  the resource
    int find_resource_tag(IValue_resource const *res) const;

    /// Compile all functions of a module.
    ///
    /// \param module   the module to compile
    ///
    /// \return the created LLVM module or NULL on compilation errors
    llvm::Module *compile_module(
        mi::mdl::Module const *module);

    /// Compile a distribution function into an LLVM Module and return the LLVM module.
    ///
    /// \param incremental            if true, the module will not be finished
    /// \param dist_func              the distribution function
    /// \param resolver               the call resolver interface to be used
    /// \param llvm_funcs             the generated LLVM functions
    /// \param next_arg_block_index   the next argument block index to use, if an argument block
    ///                               is used by the function
    /// \param req_func_indices       array which will receive the index of the first exported
    ///                               function per explicitly requested node
    ///
    /// \returns The LLVM module containing the generated functions for this material
    ///          or NULL on compilation errors.
    llvm::Module *compile_distribution_function(
        bool                        incremental,
        Distribution_function const &dist_func,
        ICall_name_resolver const   *resolver,
        Function_vector             &llvm_funcs,
        size_t                      next_arg_block_index,
        size_t                      *req_func_indices);

    /// Compile an constant lambda function into an LLVM Module and return the LLVM function.
    ///
    /// \param lambda             the lambda function
    /// \param resolver           the call resolver interface to be used
    /// \param attr               an interface to retrieve resource attributes
    /// \param has_uniform_state  if true, uniform state is compiled into the code
    /// \param world_to_object    the world-to-object transformation matrix for this function
    /// \param object_to_world    the object-to-world transformation matrix for this function
    /// \param object_id          the result of state::object_id() for this function
    ///
    /// \return the compiled function or NULL on compilation errors
    llvm::Function *compile_const_lambda(
        Lambda_function const      &lambda,
        ICall_name_resolver const  *resolver,
        ILambda_resource_attribute *attr,
        bool                       has_uniform_state,
        Float4_struct const        world_to_object[4],
        Float4_struct const        object_to_world[4],
        int                        object_id);

    /// Compile a switch lambda function into an LLVM Module and return the LLVM function.
    ///
    /// \param incremental           if true, the module will not be finished
    /// \param lambda                the lambda function
    /// \param resolver              the call resolver interface to be used
    /// \param next_arg_block_index  the next argument block index to use, if an argument block
    ///                              is used by the function
    ///
    /// \returns The LLVM function for this lambda function or NULL on compilation errors.
    llvm::Function *compile_switch_lambda(
        bool                      incremental,
        Lambda_function const     &lambda,
        ICall_name_resolver const *resolver,
        size_t                    next_arg_block_index);

    /// Compile a generic or environment lambda function into an LLVM Module and return the
    /// LLVM function.
    ///
    /// \param incremental           if true, the module will not be finished
    /// \param lambda                the lambda function
    /// \param resolver              the call resolver interface to be used
    /// \param transformer           if non-NULL, a DAG call transformer
    /// \param next_arg_block_index  the next argument block index to use, if an argument block
    ///                              is used by the function
    ///
    /// \return the compiled function or NULL on compilation errors
    ///
    /// \note the lambda function must have only one root expression.
    llvm::Function *compile_lambda(
        bool                      incremental,
        Lambda_function const     &lambda,
        ICall_name_resolver const *resolver,
        ILambda_call_transformer  *transformer,
        size_t                    next_arg_block_index);

    /// Retrieve the LLVM module.
    llvm::Module const *get_llvm_module() const { return m_module; }

    /// Retrieve the LLVM module.
    llvm::Module *get_llvm_module() { return m_module; }

    /// Set the LLVM module.
    void set_llvm_module(llvm::Module *M) { m_module = M; }

    /// Retrieve a reference to the LLVM context that will own the LLVM module.
    llvm::LLVMContext &get_llvm_context() { return m_llvm_context; }

    /// Get the target language.
    ICode_generator::Target_language get_target_language() const { return m_target_lang; }

    /// Retrieve the resource manager if any.
    IResource_manager *get_resource_manager() const { return m_res_manager; }

    /// Get a reference to the type mapper.
    Type_mapper &get_type_mapper() { return m_type_mapper; }

    /// Get the debug info builder if any.
    llvm::DIBuilder *get_debug_info_builder() const { return m_di_builder; }

    /// Get the debug info file entry.
    llvm::DIFile *get_debug_info_file_entry() { return m_di_file; }

    /// Returns true if full debug info should be generated.
    bool generate_full_debug_info() const { return m_enable_full_debug; }

    /// Returns true if the LLVM code is optimized.
    bool is_optimized() const { return m_opt_level > 0; }

    /// Returns true if fast-math is enabled.
    bool is_fast_math_enabled() const { return m_fast_math; }

    /// Return true if finite-math is enabled.
    bool is_finite_math_enabled() const { return m_finite_math; }

    /// Return true if reciprocal math is enabled (i.e. a/b = a * 1/b).
    bool is_reciprocal_math_enabled() const { return m_reciprocal_math; }

    /// Returns true if generated LLVM functions should receive the AlwaysInline attribute.
    bool is_always_inline_enabled() const { return m_always_inline; }

    /// Set the LLVM attributes for generated functions.
    ///
    /// \param func  generated LLVM function which should get the attributes
    ///
    /// Currently mark the given LLVM function as AlwaysInline if all generated LLVM functions
    /// should receive the AlwaysInline attribute.
    void add_generated_attributes(llvm::Function *func) const;

    /// Set LLVM function attributes which need to be consistent to avoid loosing
    /// them during inlining (e.g. for fast math).
    ///
    /// \param func           LLVM function which should get the attributes
    /// \param mark_noinline  if true, mark the function as noinline
    void set_llvm_function_attributes(
        llvm::Function *func,
        bool           mark_noinline);

    /// Return true, if the state parameter was used inside the generated code.
    ///
    /// \note Currently this property is calculated statically at code generation
    /// time. It could be improved if the generated code AFTER the optimization is
    /// analyzed ...
    bool get_state_param_usage() const { return m_uses_state_param; }

    /// Get the potential render state usage of the currently compiled entity.
    IGenerated_code_lambda_function::State_usage get_render_state_usage() const
    {
        return m_state_usage_analysis.get_module_state_usage();
    }

    /// Get the MDL types of the captured arguments if any.
    Type_vector const &get_captured_argument_mdl_types() const {
        return m_captured_args_mdl_types;
    }

    /// Get the LLVM type of all captured arguments if any.
    llvm::StructType *get_captured_arguments_llvm_type() const {
        return m_captured_args_type;
    }

    /// Returns true if the render state includes the uniform state.
    bool state_include_uniform_state() const {
        return m_type_mapper.state_includes_uniform_state();
    }

    /// Create resource attribute lookup tables for a lambda function if necessary.
    ///
    /// \param lambda  the lambda function
    void create_resource_tables(Lambda_function const &lambda);

    /// Create the argument struct for captured material parameters.
    ///
    /// \param context  the LLVM context
    /// \param lambda   the lambda function
    void create_captured_argument_struct(
        llvm::LLVMContext     &context,
        Lambda_function const &lambda);

    /// Translate an expression to LLVM IR, returning its value.
    ///
    /// \param expr           the expression to translate
    /// \param wants_derivs   if true, the result should have derivatives, if available
    llvm::Value *translate_expression_value(
        mi::mdl::IExpression const *expr,
        bool                       wants_derivs);

    /// Translate an (r-value) expression to LLVM IR.
    ///
    /// \param expr           the expression to translate
    /// \param wants_derivs   if true, the result should have derivatives, if available
    Expression_result translate_expression(
        mi::mdl::IExpression const *expr,
        bool                       wants_derivs);

    /// Translate a DAG node into LLVM IR.
    ///
    /// \param node      the DAG node to translate
    /// \param resolver  the entity name resolver
    Expression_result translate_node(
        mi::mdl::DAG_node const            *node,
        mi::mdl::ICall_name_resolver const *resolver);

    /// Create a branch from a boolean expression (with short cut evaluation).
    ///
    /// \param cond       the boolean conditional expression
    /// \param true_bb    the branch target in the true case
    /// \param false_bb   the branch target in the false case
    void translate_boolean_branch(
        mi::mdl::IExpression const *cond,
        llvm::BasicBlock           *true_bb,
        llvm::BasicBlock           *false_bb);

    /// Create a branch from a boolean expression (with short cut evaluation).
    ///
    /// \param cond       the boolean conditional expression
    /// \param resolver   the entity name resolver
    /// \param true_bb    the branch target in the true case
    /// \param false_bb   the branch target in the false case
    void translate_boolean_branch(
        mi::mdl::ICall_name_resolver const *resolver,
        mi::mdl::DAG_node const            *cond,
        llvm::BasicBlock                   *true_bb,
        llvm::BasicBlock                   *false_bb);

    /// Translate a DAG parameter into LLVM IR
    ///
    /// \param param_node  the DAG parameter node to translate
    Expression_result translate_parameter(
        mi::mdl::DAG_parameter const *param_node);

    /// Get the read function for a value of the given kind in the given storage space.
    ///
    /// \param storage_space   the storage space where the value is stored (may not be normal)
    /// \param kind            the kind of the data to read
    llvm::Function *get_sl_value_read_function(
        Storage_modifier     storage_space,
        mi::mdl::IType::Kind kind);

    /// Translate a parameter or RO-data-segment offset into LLVM IR by adding
    /// the corresponding base offset of the state.
    ///
    /// \param cur_offs        the current offset
    /// \param add_val         additional value added to the offset, if non-NULL
    llvm::Value *translate_sl_value_offset(
        int               cur_offs,
        llvm::Value      *add_val);

    /// Translate a part of a DAG parameter or the RO-data-segment for GLSL/HLSL into LLVM IR.
    ///
    /// \param storage_space   the storage space where the value is stored (may not be normal)
    /// \param param_type      the type of the part to translate
    /// \param cur_offs        the current offset, will be updated
    /// \param add_val         additional value added to the offset, if non-NULL
    /// \param force_as_value  if true, the returned result will always be a value
    Expression_result translate_sl_value_impl(
        Storage_modifier              storage_space,
        mi::mdl::IType const         *param_type,
        int                          &cur_offs,
        llvm::Value                  *add_val,
        bool                          force_as_value = false);

    /// Translate a part of a DAG parameter or the RO-data-segment for GLSL/HLSL into LLVM IR.
    ///
    /// \param storage_space   the storage space where the value is stored (may not be normal)
    /// \param param_type      the type of the part to translate
    /// \param cur_offs        the current offset, will be updated
    /// \param add_val         additional value added to the offset, if non-NULL
    /// \param force_as_value  if true, the returned result will always be a value
    Expression_result translate_sl_value(
        Storage_modifier              storage_space,
        mi::mdl::IType const         *param_type,
        int                          &cur_offs,
        llvm::Value                  *add_val,
        bool                          force_as_value = false);

    /// Retrieve the LLVM context data for a MDL function instance, create it if not available.
    ///
    /// \param owner         the owner of the definition
    /// \param inst          the function instance
    /// \param module_name   the name of the owner module if owner is NULL
    /// \param is_prototype  true if this should just declare a prototype
    LLVM_context_data *get_or_create_context_data(
        mi::mdl::Module const   *owner,
        Function_instance const &inst,
        char const              *module_name = NULL,
        bool                    is_prototype = false);

    /// Retrieve the LLVM context data for a MDL function instance, return NULL if not available.
    ///
    /// \param func_instance  the function instance
    LLVM_context_data *get_context_data(
        Function_instance const &func_instance);

    /// Retrieve the LLVM function for a MDL function instance, return NULL if not available.
    ///
    /// \param func_instance  the function instance
    llvm::Function *get_function(
        Function_instance const &func_instance);

    /// Retrieve the LLVM context data for a lambda function, create it if not available.
    ///
    /// \param lambda        the lambda function
    LLVM_context_data *get_or_create_context_data(
        mi::mdl::Lambda_function const *lambda);

    /// Create an LLVM context data for an existing LLVM function.
    ///
    /// \param def            the function definition
    /// \param return_derivs  if true, the function returns derivatives
    /// \param func           the LLVM function
    LLVM_context_data *create_context_data(
        IDefinition const *def,
        bool               return_derivs,
        llvm::Function    *func);

    /// Create an LLVM context data for an existing LLVM function.
    ///
    /// \param def        the function definition
    /// \param func       the LLVM function
    LLVM_context_data *create_context_data(
        Internal_function const *int_func,
        llvm::Function *func);

    /// Returns true if the module stack is empty.
    bool module_stack_empty() const { return m_module_stack.empty(); }

    /// Get the top level module on the stack.
    ///
    /// \note Does NOT increase the reference count of the returned
    ///       module, do NOT decrease it just because of this call.
    mi::mdl::Module const *tos_module() const;

    /// Retrieve the out-of-bounds reporting routine.
    llvm::Function *get_out_of_bounds() const;

    /// Retrieve the div-by-zero reporting routine.
    llvm::Function *get_div_by_zero() const;

    /// Retrieve the enter_func routine.
    llvm::Function *get_enter_func() const;

    /// Retrieve the target specific compare function if any.
    ///
    /// \param op       the MDL compare operator
    /// \param op_type  the LLVM operator (result) type
    llvm::Function *get_target_compare_function(
        mi::mdl::IExpression_binary::Operator op,
        llvm::Type                            *op_type);

    /// Retrieve the target specific (binary) operator function if any.
    ///
    /// \param op        the LLVM instruction opcode
    /// \param arg_type  the LLVM argument(result) type
    llvm::Function *get_target_operator_function(
        unsigned   op,
        llvm::Type *arg_type);

    /// Retrieve the target specific (binary) operator function if any.
    ///
    /// \param op        the MDL binary operator
    /// \param arg_type  the LLVM argument(result) type
    llvm::Function *get_target_operator_function(
        mi::mdl::IExpression_binary::Operator op,
        llvm::Type                            *arg_type);

    /// Create the target machine for PTX code generation.
    std::unique_ptr<llvm::TargetMachine> create_ptx_target_machine();

    /// Compile the given module into PTX code.
    ///
    /// \param module       the LLVM module to JIT compile
    /// \param code         will be filled with the PTX code
    void ptx_compile(
        llvm::Module *module,
        string       &code);

    /// Compile the given module into HLSL or GLSL code.
    ///
    /// \param mod       the LLVM module to JIT compile
    /// \param target    the target language
    /// \param options   backend options
    /// \param code      will be filled with the generated code
    void sl_compile(
        llvm::Module          *mod,
        Target_language       target,
        Options_impl const    &options,
        Generated_code_source &code);

    /// Get the HLSL function suffix for the texture type in the first parameter of the given
    /// function definition.
    ///
    /// \param tex_func_def  the definition of the texture function
    ///
    /// \returns the function suffix to use for this function, like "_2d"
    char const *get_sl_tex_type_func_suffix(IDefinition const *tex_func_def);

    /// If the given definition has the since flags set, find the latest, still valid overload
    /// and compute the parameter transforms needed to call it with the arguments of \p idef.
    ///
    /// This reuses the parameter promotion rule table of the MDL core compiler itself.
    ///
    /// note that the JIT backend does not call BSDF/EDF/VDF distribution functions directly.
    /// Any promotion that would require one of those, or a semantic change of the called function
    /// (e.g. fresnel_layer() -> color_fresnel_layer()), is safely ignored: \p idef is returned
    /// unchanged with an empty \p xforms in that case.
    ///
    /// \param[in]  idef     a function definition
    /// \param[out] xforms   the parameter transforms to apply if idef gets promoted;
    ///                      empty if no (supported) promotion is necessary
    ///
    /// \return idef, or the definition of the latest overload if a supported promotion
    ///         was found
    static IDefinition const *promote_to_highest_version(
        IDefinition const    *idef,
        Param_transform_vec  &xforms);

    /// Add the default-valued arguments requested by a set of parameter transforms.
    ///
    /// promote_to_highest_version() only ever produces transforms that insert a constant
    /// default value at the end of the parameter list (inserting at other positions, removing
    /// parameters, or wrapping/unwrapping argument expressions is only needed for BSDF/EDF/VDF
    /// related promotions, which are filtered out by promote_to_highest_version() already), so
    /// this is all that needs to be supported here.
    ///
    /// \param xforms  the parameter transforms as computed by promote_to_highest_version()
    /// \param args    arguments of the function call to create
    template<unsigned N>
    void add_promoted_arguments(
        Param_transform_vec const           &xforms,
        llvm::SmallVector<llvm::Value *, N> &args)
    {
        Function_context &ctx = *this->m_ctx;

        for (size_t i = 0, n = xforms.size(); i < n; ++i) {
            switch (xforms[i].get_action()) {
            case PA_INS_UV_TILE:
                // insert int2 uv_tile = int2(0, 0)
                args.push_back(ctx.get_constant(m_type_mapper.get_int2_type(), 0));
                break;
            case PA_INS_FRAME:
                // insert float frame = 0.0
                args.push_back(ctx.get_constant(0.0f));
                break;
            case PS_INS_ROUNDNESS:
                // insert float roundness = 1.0
                args.push_back(ctx.get_constant(1.0f));
                break;
            default:
                // all other actions are BSDF/EDF/VDF related and must have already been
                // filtered out by promote_to_highest_version()
                MDL_ASSERT(!"unsupported parameter transform in JIT backend");
                break;
            }
        }
    }

    /// Determine if function call arguments are overridden.
    ///
    /// \returns  true if function call arguments for the next call to be translated
    ///           are already available, false otherwise
    ///
    bool has_argument_overrides() const;

    /// Determine number of overridden function call arguments.
    ///
    /// \returns  number of arguments that are overridden
    size_t argument_override_count() const;

    /// Return the pre-computed argument value for a parameter index.
    ///
    /// \param index  index of the argument to return the parameter override for
    ///
    /// \returns      the expression result for the argument for the given index
    Expression_result *argument_override(size_t index) const;

    /// Set the argument override for the next call to be translated.
    ///
    /// This is required to correctly translate calls to expensive function when
    /// the mdl_init function is compiled to a loop to avoid excessive inlining. In
    /// that case, arguments to expensive function calls are prepared before the
    /// call itself is being translated, so we need a way to override the argument
    /// values inside of a call to translate_node(). By setting arguments with this
    /// functions, the overridden values are picked up inside of translate_argument().
    ///
    /// \param arguments  the arguments to use for the next call expression
    void set_argument_overrides(Expression_result *arguments, size_t argument_count);

    /// Get the intrinsic LLVM function for a MDL function for HLSL code.
    ///
    /// \param def            the definition of the MDL function
    /// \param return_derivs  if true, derivatives will be generated for the return value
    ///
    /// \returns the requested function or NULL if no special handling for HLSL is required
    ///
    /// \note def might be replaced by another overload
    llvm::Function *get_sl_intrinsic_function(
        IDefinition const *&def,
        bool              return_derivs);

    /// Compile the given module into LLVM-IR code.
    ///
    /// \param module       the LLVM module to JIT compile
    /// \param code         will be filled with the LLVM-IR code
    void llvm_ir_compile(llvm::Module *module, string &code);

    /// Compile the given module into LLVM-BC code.
    ///
    /// \param module       the LLVM module to JIT compile
    /// \param code         will be filled with the LLVM-BC code
    void llvm_bc_compile(llvm::Module *module, string &code);

    /// Get the current number of exported functions.
    size_t get_current_exported_function_count() const {
        return m_exported_func_list.size();
    }

    /// Get the exported function with the given index.
    Exported_function *get_current_exported_function(size_t index) {
        if (index >= m_exported_func_list.size())
            return nullptr;
        return &m_exported_func_list[index];
    }

    /// Fill the function information in the given code object with the info about the generated
    /// exported functions.
    ///
    /// \param code   the generated code executable object to fill
    void fill_function_info(IGenerated_code_executable *code);

    /// Set a call transformer for DAG calls.
    ///
    /// \param transformer  the call transformer
    /// \param builder      the DAG builder to be used by the call transformer
    void set_call_transformer(
        mi::mdl::ILambda_call_transformer *transformer,
        mi::mdl::IDag_builder             *builder)
    {
        m_transformer   = transformer;
        m_trans_builder = builder;
    }

    /// Prepare a dummy resource attribute table only containing an invalid resource and declare
    /// the access functions.
    /// To be used, when no corresponding resources were registered but the attribute table
    /// is accessed.
    ///
    /// \param kind  the resource table kind to prepare
    void init_dummy_attribute_table(Resource_table_kind kind);

    /// Initialize the string attribute table, adding the unknown string and declaring
    /// the access functions.
    void init_string_attribute_table();

    /// Get a attribute lookup table.
    ///
    /// \param kind  the requested resource table kind
    ///
    /// \return the table
    llvm::Value *get_attribute_table(
        Resource_table_kind kind);

    /// Get a attribute lookup table size.
    ///
    /// \param kind  the requested resource table kind
    ///
    /// \return the table size
    llvm::Value *get_attribute_table_size(
        Resource_table_kind kind);

    /// Set the uniform state for evaluating uniform state functions.
    ///
    /// \param world_to_object  if non-NULL, use this matrix to implement world-to-object
    ///                         transform calls, otherwise get the matrix from the state parameter
    /// \param object_to_world  if non-NULL, use this matrix to implement object-to-world
    ///                         transform calls, otherwise get the matrix from the state parameter
    /// \param object_id        the result of state::object_id()
    void set_uniform_state(
        Float4_struct const world_to_object[4],
        Float4_struct const object_to_world[4],
        int                 object_id)
    {
        m_world_to_object = world_to_object;
        m_object_to_world = object_to_world;
        m_object_id       = object_id;
    }

    /// Set the uniform object id.
    ///
    /// \param object_id        the result of state::object_id()
    void set_object_id(int object_id)
    {
        m_object_id = object_id;
    }

    /// Set the world-to-object transformation matrix.
    ///
    /// \param w2o        the world-to-object matrix used to implement state::transform*()
    /// \param o2w        the object-to-world matrix used to implement state::transform*()
    void set_transforms(
        mi::mdl::IValue_matrix const *w2o,
        mi::mdl::IValue_matrix const *o2w);

    /// Set the uniform world-to-object transform matrix.
    ///
    /// \param world_to_object  if non-NULL, use this matrix to implement world-to-object
    ///                         transform calls, otherwise get the matrix from the state parameter
    /// \param object_to_world  if non-NULL, use this matrix to implement object-to_world
    ///                         transform calls, otherwise get the matrix from the state parameter
    void set_transforms(
        Float4_struct const world_to_object[4],
        Float4_struct const object_to_world[4])
    {
        m_world_to_object = world_to_object;
        m_object_to_world = object_to_world;
    }

    /// Returns true, if a texture result is stored for this node.
    ///
    /// \param node  the DAG node
    bool has_texture_result(DAG_node const *node) const;

    /// Returns the texture result for the given node in the evaluation state of the current
    /// requested node, or nullptr if there is none.
    ///
    /// \param node  the DAG node
    Texture_result_slot const *get_texture_result_slot(DAG_node const *node) const;

    /// Get the texture results pointer from the state.
    llvm::Value *get_texture_results();

    /// Get the read-only data segment pointer from the state.
    llvm::Value *get_ro_data_segment();

    /// Get the current object_id value from the uniform state.
    llvm::Value *get_current_object_id();

    /// Get the LLVM value of the current world-to-object matrix.
    llvm::Value *get_w2o_transform_value();

    /// Get the LLVM value of the current object-to-world matrix.
    llvm::Value *get_o2w_transform_value();

    /// Disable array instancing support.
    ///
    /// \note This is currently only possible for CPU executed code.
    void disable_function_instancing();

    /// Get an LLVM type for an MDL type.
    ///
    /// \param type      the MDL type
    /// \param arr_size  if >= 0, the instantiated array size of type
    llvm::Type *lookup_type(
        mdl::IType const *type,
        int              arr_size = -1);

    /// Get an LLVM type for the result of a call expression.
    /// If necessary, a derivative type will be used.
    ///
    /// \param call_expr  the call expression
    llvm::Type *lookup_type_or_deriv_type(
        mi::mdl::ICall_expr const *call_expr);

    /// Get an LLVM type for the result of a expression.
    /// If necessary, a derivative type will be used.
    ///
    /// \param expr       the expression
    llvm::Type *lookup_type_or_deriv_type(
        mi::mdl::IExpression const *expr);

    /// Returns true if for the given expression derivatives should be calculated.
    bool is_deriv_expr(mi::mdl::IExpression const *expr) const;

    /// Returns true if for the given variable derivatives should be calculated.
    bool is_deriv_var(mi::mdl::IDefinition const *def) const;

    /// Returns whether the texture runtime uses derivatives.
    bool is_texruntime_with_derivs() const {
        return m_texruntime_with_derivs;
    }

    /// Returns true, if a value with the given type and size will be stored in the RO data segment.
    bool is_stored_in_ro_data_segment(mi::mdl::IType const *type, uint64_t size);

    /// Returns true, if the given value will be stored in the RO data segment.
    bool is_stored_in_ro_data_segment(mi::mdl::IValue const *v);

    /// Drop an LLVM module and clear the layout cache.
    void drop_llvm_module(llvm::Module *module);

    /// Get the call mode for tex_lookup() functions.
    Function_context::Tex_lookup_call_mode get_tex_lookup_call_mode() const {
        return m_tex_calls_mode;
    }

    /// Get the option rt_callable_program_from_id(_64) function.
    llvm::Function *get_optix_cp_from_id();

    /// Set a resource manager.
    ///
    /// \param manag  the manager
    void set_resource_manag(IResource_manager *manag) { m_res_manager = manag; }

    /// Add a string constant mapping to the string table.
    ///
    /// \param s   the string constant to add
    /// \param id  the assigned ID
    void add_string_constant(char const *s, Type_mapper::Tag id);

    /// Register all native runtime functions with the Jitted_code object.
    /// Should only be called by the Jitted_code constructor.
    ///
    /// \param jitted_code  the Jitted_code object containing the JIT
    static void register_native_runtime_functions(Jitted_code *jitted_code);

    /// Get the number of error messages.
    size_t get_error_message_count();

    /// Add a JIT backend warning message to the messages.
    ///
    /// \param code    the code of the error message
    /// \param loc     the location of the warning
    /// \param params  the message parameters
    void warning(int code, Exc_location const &loc, Error_params const &params);

    /// Add a JIT backend error message to the messages.
    ///
    /// \param code    the code of the error message
    /// \param params  the message parameters
    void error(int code, Error_params const &params);

    /// Add a JIT backend error message to the messages.
    ///
    /// \param code    the code of the error message
    /// \param param   a string parameter for the error message
    void error(int code, char const *str_param);

    /// Add a JIT backend error message to the messages.
    ///
    /// \param code    the code of the error message
    /// \param param   a string parameter for the error message
    void error(int code, llvm::StringRef const &str_param)
    {
        string str(str_param.data(), str_param.size(), get_allocator());
        error(code, str.c_str());
    }

    /// Add a JIT backend error message to the messages.
    ///
    /// \param code    the code of the error message
    /// \param param   a string parameter for the error message
    void error(int code, std::string const &str_param)
    {
        error(code, str_param.c_str());
    }

    /// Add a JIT backend error message to the messages.
    ///
    /// \param code    the code of the error message
    /// \param param   a string parameter for the error message
    void error(int code, string const &str_param)
    {
        error(code, str_param.c_str());
    }

    /// Get the current module cache.
    mi::mdl::IModule_cache *get_module_cache() const { return m_module_cache; }

    /// Set a new module cache.
    void set_module_cache(mi::mdl::IModule_cache *cache) { m_module_cache = cache; }

private:
    /// Helper to retrieve the allocator.
    mi::mdl::IAllocator *get_allocator() { return m_arena.get_allocator(); }

    /// Mangle a name for PTX output.
    ///
    /// \param def    the function to mangle
    /// \name_prefix  the MDL package prefix
    string mangle(mi::mdl::Function_instance const &inst, char const *name_prefix);

    /// Get the first (real) parameter of the given function.
    ///
    /// \param func  a LLVM function
    /// \param ctx   the context data of this function
    llvm::Function::arg_iterator get_first_parameter(
        llvm::Function          *func,
        LLVM_context_data const *ctx);

    /// Optimize an LLVM function.
    ///
    /// \param func  The LLVM function to optimize.
    ///
    /// \return true if function was modified, false otherwise
    bool optimize(llvm::Function *func);

    /// Optimize LLVM code.
    ///
    /// \param module  The LLVM module to optimize.
    ///
    /// \return true if module was modified, false otherwise
    bool optimize(llvm::Module *module);

    /// Check if a given type needs reference return calling convention.
    ///
    /// \param type  the type to check
    /// \param arr_size  if >= 0, the instantiated array size of type
    bool need_reference_return(mi::mdl::IType const *type, int arr_size) const;

    /// Check if the given parameter type must be passed by reference.
    ///
    /// \param type      the type of the parameter
    /// \param arr_size  if >= 0, the instantiated array size of type
    bool is_passed_by_reference(mi::mdl::IType const *type, int arr_size) const;

    /// Determine the function context flags for a function definition.
    ///
    /// \param inst   the function instance
    /// \param def    the function definition
    LLVM_context_data::Flags get_function_flags(
        Function_instance const &inst,
        IDefinition const       *def);


    /// Declare an LLVM function from a MDL function instance.
    ///
    /// \param owner         the MDL owner module of the function
    /// \param inst          the function instance
    /// \param name_prefix   the name prefix for this function
    /// \param is_prototype  true if this should just declare a prototype
    LLVM_context_data *declare_function(
        mi::mdl::Module const   *owner,
        Function_instance const &inst,
        char const              *name_prefix,
        bool                    is_prototype);

    /// Declare an LLVM function from a internal function instance.
    ///
    /// \param inst          the function instance
    /// \param is_prototype  true if this should just declare a prototype
    LLVM_context_data *declare_internal_function(
        Function_instance const &inst,
        bool                     is_prototype);

    /// Declare an LLVM function from a lambda function.
    ///
    /// \param lambda       the lambda function
    LLVM_context_data *declare_lambda(
        mi::mdl::Lambda_function const *lambda);

    /// Declare an LLVM function from a requested node of a distribution function.
    ///
    /// \param dist_func     the distribution function
    /// \param req_node_idx  the index of the requested node
    LLVM_context_data *declare_requested_node(
        mi::mdl::Distribution_function const *dist_func,
        size_t                                req_node_idx);

    /// Returns true if the given variable needs storage to be allocated.
    ///
    /// \param var_def  the definition of the variable
    bool need_storage_for_var(mi::mdl::IDefinition const *var_def) const;

    /// Compile a function instance.
    ///
    /// \param inst       the function instance
    /// \param func_decl  the function declaration
    void compile_function_instance(
        Function_instance const              &inst,
        mi::mdl::IDeclaration_function const *func_decl);

    /// Push a module on the stack.
    void push_module(mi::mdl::Module const *module);

    /// Pop a module from the stack.
    void pop_module();

    /// Enter the give function context as the current one.
    ///
    /// \param ctx  the new current context
    ///
    /// \return the previous context
    MDL_CHECK_RESULT Function_context *enter_function_context(
        Function_context &ctx)
    {
        Function_context *old = m_ctx;
        m_ctx = &ctx;
        return old;
    }

    /// Leave the current function context.
    ///
    /// \param old  the old function context to be restored
    void leave_function_context(
        Function_context *old)
    {
        m_ctx = old;
    }

    /// Create extra instructions at function start for debugging.
    ///
    /// \param func  the LLVM function that is entered
    void create_enter_function_call(
        llvm::Function *func);

    /// Translate a statement to LLVM IR.
    ///
    /// \param stmt  the statement to translate
    void translate_statement(
        mi::mdl::IStatement const *stmt);

    /// Translate a block statement to LLVM IR.
    ///
    /// \param block  the block statement to translate
    void translate_block(
        mi::mdl::IStatement_compound const *block);

    /// Translate a declaration statement to LLVM IR.
    ///
    /// \param decl_stmt  the declaration statement to translate
    void translate_decl_stmt(
        mi::mdl::IStatement_declaration const *decl_stmt);

    /// Translate a declaration to LLVM IR.
    ///
    /// \param decl_stmt  the declaration statement to translate
    void translate_declaration(
        mi::mdl::IDeclaration const *decl);

    /// Translate a variable declaration to LLVM IR.
    ///
    /// \param var_decl  the declaration to translate
    void translate_var_declaration(
        mi::mdl::IDeclaration_variable const *var_decl);

    /// Translate an if statement to LLVM IR.
    ///
    /// \param if_stmt    the if statement to translate
    void translate_if(
        mi::mdl::IStatement_if const *if_stmt);

    /// Translate a switch statement to LLVM IR.
    ///
    /// \param switch_stmt  the switch statement to translate
    void translate_switch(
        mi::mdl::IStatement_switch const *switch_stmt);

    /// Translate a while statement to LLVM IR.
    ///
    /// \param while_stmt  the while statement to translate
    void translate_while(
        mi::mdl::IStatement_while const *while_stmt);

    /// Translate a do-while statement to LLVM IR.
    ///
    /// \param do_stmt  the do-while statement to translate
    void translate_do_while(
        mi::mdl::IStatement_do_while const *do_stmt);

    /// Translate a for statement to LLVM IR.
    ///
    /// \param for_stmt  the for statement to translate
    void translate_for(
        mi::mdl::IStatement_for const *for_stmt);

    /// Translate a break statement to LLVM IR.
    ///
    /// \param break_stmt  the break statement to translate
    void translate_break(
        mi::mdl::IStatement_break const *break_stmt);

    /// Translate a continue statement to LLVM IR.
    ///
    /// \param cont_stmt  the continue statement to translate
    void translate_continue(
        mi::mdl::IStatement_continue const *cont_stmt);

    /// Translate a return statement to LLVM IR.
    ///
    /// \param ret_stmt     the return statement to translate
    void translate_return(
        mi::mdl::IStatement_return const *ret_stmt);

    /// Calculate &matrix[index], index is assured to be in bounds.
    ///
    /// \param m_type      the type of the matrix object that is indexed
    /// \param matrix_ptr  the pointer to the matrix object
    /// \param index       the index value (in MDL an signed integer)
    llvm::Value *calc_matrix_index_in_bounds(
        mi::mdl::IType_matrix const *m_type,
        llvm::Value                 *matrix_ptr,
        llvm::Value                 *index);

    /// If bounds check exceptions are disabled and instancing is enabled,
    /// returns a select operation returning index 0 if the index is out of bounds.
    /// Otherwise just returns the index.
    ///
    /// \param index  the index
    /// \param bound  the upper bound to check the index against
    llvm::Value *adapt_index_for_bounds_check(
        llvm::Value *index,
        llvm::Value *bound);

    /// Translate an l-value index expression to LLVM IR.
    ///
    /// \param comp_type  the type of the compound object that is indexed
    /// \param comp_ptr   the pointer to the compound object
    /// \param index      the index value (in MDL an signed integer)
    /// \param index_pos  the source position of the index expression for bound checks
    llvm::Value *translate_lval_index_expression(
        mi::mdl::IType const    *comp_type,
        llvm::Value             *comp_ptr,
        llvm::Value             *index,
        mi::mdl::Position const *index_pos);

    /// Translate a dual l-value index expression to LLVM IR.
    ///
    /// \param ctx           the function context
    /// \param comp_type     the type of the compound object that is indexed
    /// \param comp_val_ptr  the pointer to the value component of the compound object
    /// \param comp_dx_ptr   the pointer to the dx component of the compound object
    /// \param comp_dy_ptr   the pointer to the dy component of the compound object
    /// \param index         the index value (in MDL an signed integer)
    /// \param index_pos     the source position of the index expression for bound checks
    /// \param[out] adr_val  a reference for the resulting address of the value component
    /// \param[out] adr_dx   a reference for the resulting address of the dx component
    /// \param[out] adr_dy   a reference for the resulting address of the dy component
    void translate_lval_index_expression_dual(
        mi::mdl::IType const    *comp_type,
        llvm::Value             *comp_val_ptr,
        llvm::Value             *comp_dx_ptr,
        llvm::Value             *comp_dy_ptr,
        llvm::Value             *index,
        mi::mdl::Position const *index_pos,
        llvm::Value             *&adr_val,
        llvm::Value             *&adr_dx,
        llvm::Value             *&adr_dy);

    /// Translate an r-value index expression to LLVM IR.
    ///
    /// \param comp_type  the type of the compound object that is indexed
    /// \param compound   the compound object
    /// \param index      the index value (in MDL an signed integer)
    /// \param index_pos  the source position of the index expression for bound checks
    Expression_result translate_index_expression(
        mi::mdl::IType const    *comp_type,
        Expression_result       compound,
        llvm::Value             *index,
        mi::mdl::Position const *index_pos);

    /// Translate an l-value expression to LLVM IR.
    ///
    /// \param expr   the expression to translate
    llvm::Value *translate_lval_expression(
        mi::mdl::IExpression const *expr);

    /// Translate a dual l-value expression to LLVM IR.
    ///
    /// \param[in]  expr     the expression to translate
    /// \param[out] adr_val  a reference for the resulting address of the value component
    /// \param[out] adr_dx   a reference for the resulting address of the dx component
    /// \param[out] adr_dy   a reference for the resulting address of the dy component
    void translate_lval_expression_dual(
        mi::mdl::IExpression const *expr,
        llvm::Value                *&adr_val,
        llvm::Value                *&adr_dx,
        llvm::Value                *&adr_dy);

    /// Append the given value to the RO data segment.
    ///
    /// \param v           the value to append
    /// \param alloc_size  the allocation size for this value
    ///
    /// \return the offset of the value in the RO segment
    size_t add_to_ro_data_segment(
        mi::mdl::IValue const *v,
        size_t                alloc_size);

    /// Creates a global constant for a value in the LLVM IR.
    ///
    /// \param[in]  v                  the value to translate
    /// \param[out] is_ro_segment_ofs  if true, the constant is accessed through an offset in the
    ///                                RO segment
    ///
    /// \return the global value (the address)
    llvm::Value *create_global_const(
        mi::mdl::IValue_compound const *v,
        bool                           &is_ro_segment_ofs);

    /// Translate a value to LLVM IR.
    ///
    /// \param v      the value to translate
    Expression_result translate_value(
        mi::mdl::IValue const *v);

    /// Translate a literal expression to LLVM IR.
    ///
    /// \param lit    the literal expression to translate
    Expression_result translate_literal(
        mi::mdl::IExpression_literal const *lit);

    /// Translate an unary expression without side-effect to LLVM IR.
    llvm::Value *translate_unary(
        mi::mdl::IExpression_unary::Operator op,
        llvm::Value                          *arg);

    /// Translate an unary expression to LLVM IR.
    ///
    /// \param un_expr        the unary expression to translate
    /// \param wants_derivs   if true, the result should have derivatives, if available
    Expression_result translate_unary(
        mi::mdl::IExpression_unary const *un_expr,
        bool                             wants_derivs);

    /// Helper for pre/post inc/decrement.
    ///
    /// \param op        the operator to be executed
    /// \param tp        the result type of the operation
    /// \param old_v     the initial value
    /// \param r         out: the result value
    /// \param v         out: the new value
    void do_inner_inc_dec(
        mi::mdl::IExpression_unary::Operator op,
        llvm::Type                           *tp,
        llvm::Value                          *old_v,
        llvm::Value                          *&r,
        llvm::Value                          *&v);

    /// Translate an inplace change expression.
    ///
    /// \param un_expr   the expression to translate
    Expression_result translate_inplace_change_expression(
        mi::mdl::IExpression_unary const *un_expr);

    /// Translate an MDL 1.5 cast expression.
    ///
    /// \param arg            the argument of the cast expression
    /// \param res_type       the result type of the cast expression
    Expression_result translate_cast_expression(
        Expression_result                &arg,
        mi::mdl::IType const             *res_type);

    /// Translate an MDL 1.5 cast expression.
    ///
    /// \param un_expr        the expression to translate
    /// \param wants_derivs   if true, the result should have derivatives, if available
    Expression_result translate_cast_expression(
        mi::mdl::IExpression_unary const *un_expr,
        bool                             wants_derivs);

    /// Translate a binary expression to LLVM IR.
    ///
    /// \param bin_expr      the binary expression to translate
    /// \param wants_derivs  if true, the result should have derivatives, if available
    Expression_result translate_binary(
        mi::mdl::IExpression_binary const *bin_expr,
        bool                              wants_derivs);

    /// Translate a side effect free binary expression to LLVM IR.
    ///
    /// \param bin_expr      the binary expression to translate
    /// \param wants_derivs  if true, the result should have derivatives, if available
    llvm::Value *translate_binary_no_side_effect(
        mi::mdl::IExpression_binary const *bin_expr,
        bool                              wants_derivs);

    /// Translate a side effect free binary expression to LLVM IR.
    ///
    /// \param bin_expr  the binary expression to translate
    llvm::Value *translate_binary_no_side_effect(
        mi::mdl::ICall_expr const *bin_expr);

    /// Translate a side effect free binary simple expressions that require only one
    /// instruction to LLVM IR.
    ///
    /// \param op        the operator
    /// \param l         the left hand side expression
    /// \param r         the right hand side expression
    /// \param expr_pos  the source position of the expression
    llvm::Value *translate_binary_basic(
        mi::mdl::IExpression_binary::Operator op,
        llvm::Value                           *l,
        llvm::Value                           *r,
        mi::mdl::Position const               *expr_pos);

    /// Translate a multiplication expression to LLVM IR.
    ///
    /// \param res_llvm_type  the LLVM result type of the expression
    /// \param l_type         the MDL type of the left hand side expression
    /// \param lhs            the left hand side expression
    /// \param rhs            the MDL type of the right hand side expression
    /// \param rhs            the right hand side expression
    llvm::Value *translate_multiply(
        llvm::Type                 *res_llvm_type,
        mi::mdl::IType const       *l_type,
        llvm::Value                *l,
        mi::mdl::IType const       *r_type,
        llvm::Value                *r);

    /// Translate a multiplication expression to LLVM IR.
    ///
    /// \param res_llvm_type  the LLVM result type of the expression
    /// \param lhs            the left hand side expression
    /// \param rhs            the right hand side expression
    /// \param wants_derivs   if true, the result should have derivatives, if available
    llvm::Value *translate_multiply(
        llvm::Type                 *res_llvm_type,
        mi::mdl::IExpression const *lhs,
        mi::mdl::IExpression const *rhs,
        bool                       wants_derivs);

    /// Translate an assign expression to LLVM IR.
    ///
    /// \param bin_expr       the assign expression to translate
    /// \param wants_derivs   if true, the result should have derivatives, if available
    Expression_result translate_assign(
        mi::mdl::IExpression_binary const *bin_expr,
        bool                              wants_derivs);

    /// Translate a binary compare expression to LLVM IR.
    ///
    /// \param op        the operator kind to translate
    /// \param l_type    the MDL type of the left argument
    /// \param lv        the left argument value
    /// \param r_type    the MDL type of the right argument
    /// \param rv        the right argument value
    Expression_result translate_compare(
        mi::mdl::IExpression_binary::Operator op,
        mi::mdl::IType const                  *l_type,
        llvm::Value                           *lv,
        mi::mdl::IType const                  *r_type,
        llvm::Value                           *rv);

    /// Translate a conditional expression to LLVM IR.
    ///
    /// \param cond_expr     the conditional expression to translate
    /// \param wants_derivs  if true, the result should have derivatives, if available
    Expression_result translate_conditional(
        mi::mdl::IExpression_conditional const *cond_expr,
        bool                                   wants_derivs);

    /// Create the float4x4 identity matrix.
    llvm::Value *create_identity_matrix();

    /// Translate a call expression to LLVM IR.
    ///
    /// \param call_expr  the call expression to translate
    Expression_result translate_call(
        ICall_expr const *call_expr);

    /// Returns the BSDF function name suffix for the current distribution function state.
    static char const *get_dist_func_state_suffix(Distribution_function_state state);

    /// Returns the BSDF function name suffix for the current distribution function state.
    char const *get_dist_func_state_suffix() const
    {
        return get_dist_func_state_suffix(m_dist_func_state);
    }

    /// Returns the distribution function state requested by the given call.
    ///
    /// \param call  the LLVM call instruction calling a BSDF member function
    Distribution_function_state get_dist_func_state_from_call(llvm::CallInst *call);

    /// Get the BSDF function for the given DAG call and the current distribution function state
    /// from the BSDF library.
    ///
    /// \param dag_call  the DAG_call
    /// \param prefix    if non-NULL, a prefix for the name of the BSDF_function to lookup
    llvm::Function *get_libbsdf_function(
        DAG_call const *dag_call,
        char const      *prefix);

    /// Store a value inside a float4 array at the given byte offset, updating the offset.
    ///
    /// \param val        the value to store
    /// \param dest       the float4 array
    /// \param dest_offs  the byte offset inside the float4 array, will be updated to point
    ///                   after the written value
    void store_to_float4_array_impl(
        llvm::Value      *val,
        llvm::Value      *dest,
        unsigned         &dest_offs);

    /// Store a value inside a float4 array at the given byte offset.
    ///
    /// \param val        the value to store
    /// \param dest       the float4 array
    /// \param dest_offs  the byte offset inside the float4 array
    void store_to_float4_array(
        llvm::Value      *val,
        llvm::Value      *dest,
        unsigned         dest_offs);

    /// Load a value inside a float4 array at the given byte offset, updating the offset.
    ///
    /// \param val_type  the type of the value to load
    /// \param src       the float4 array
    /// \param src_offs  the byte offset inside the float4 array, will be updated to point
    ///                  after the written value
    ///
    /// \returns the loaded value
    llvm::Value *load_from_float4_array_impl(
        llvm::Type       *val_type,
        llvm::Value      *src,
        unsigned         &src_offs);

    /// Load a value inside a float4 array at the given byte offset.
    ///
    /// \param val_type  the type of the value to load
    /// \param src       the float4 array
    /// \param src_offs  the byte offset inside the float4 array
    ///
    /// \returns the loaded value
    llvm::Value *load_from_float4_array(
        llvm::Type       *val_type,
        llvm::Value      *src,
        unsigned         src_offs);

private:
    /// Translate a DAG call argument which may be a precalculated lambda function to LLVM IR.
    ///
    /// \param arg             the DAG call argument to translate
    /// \param expected_type   the result will be converted to this type if necessary
    Expression_result translate_call_arg(
        DAG_node const   *arg,
        llvm::Type       *expected_type);

    /// Translate a DAG node which may be a precalculated lambda function to LLVM IR
    /// at the current insert point.
    ///
    /// \param node            the DAG node to translate
    /// \param expected_type   the result will be converted to this type if necessary
    Expression_result translate_node_at_insert_point(
        DAG_node const   *node,
        llvm::Type       *expected_type);

    /// Get the BSDF parameter ID metadata for an instruction.
    ///
    /// \param inst            the instruction for which the metadata should be retrieved
    /// \param kind            kind of distribution function TK_BSDF, TK_EDF, ...
    ///
    /// \returns the ID or a negative value (-1) if instruction does not have this metadata
    int get_metadata_df_param_id(
        llvm::Instruction   *inst,
        IType::Kind         kind);

    /// Rewrite all usages of a DF component variable using the given weight array and the
    /// BSDF component information.
    ///
    /// \param inst            the alloca instruction representing the array parameter
    /// \param weight_array    the array containing the component weights, can be local or global
    /// \param df_flags_array  the array containing the component df_flags, can be local or global,
    ///                        is nullptr if flags are disabled
    /// \param comp_info       the bsdf component information to use for the replacements
    /// \param delete_list     list of instructions to be deleted when function is fully processed
    void rewrite_df_component_usages(
        llvm::AllocaInst                           *inst,
        llvm::Value                                *weight_array,
        llvm::Value                                *df_flags_array,
        Df_component_info                          &comp_info,
        llvm::SmallVector<llvm::Instruction *, 16> &delete_list);

    /// Rewrite the address of a memcpy from a color_bsdf_component to the given weight array.
    ///
    /// \param weight_array    the array containing the component weights, can be local or global
    /// \param addr_bitcast    the address supposedly used by memcpy calls
    /// \param index           the index into a color_bsdf_component array
    /// \param delete_list     list of instructions to be deleted when function is fully processed
    ///
    /// \returns true if the rewrite was successful
    bool rewrite_weight_memcpy_addr(
        llvm::Value *weight_array,
        llvm::BitCastInst *addr_bitcast,
        llvm::Value *index,
        llvm::SmallVector<llvm::Instruction *, 16> &delete_list);

    /// Get the array index accessor function for the spectral sample array.
    ///
    /// \param arg  the DAG node of the curve_values BSDF argument
    ///
    /// \returns the array index accessor function for this DAG node
    llvm::Function *get_measured_curve_array_index_accessor(
        DAG_node const *arg);

    /// Handle BSDF array parameter during BSDF instantiation.
    ///
    /// \param ctx          the function context
    /// \param sema         the semantic of the called function
    /// \param inst         the alloca instruction representing the array parameter
    /// \param arg          the DAG node of the BSDF array parameter
    /// \param delete_list  list of instructions to be deleted when function is fully processed
    void handle_df_array_parameter(
        Function_context                           &ctx,
        IDefinition::Semantics                     sema,
        llvm::AllocaInst                           *inst,
        DAG_node const                             *arg,
        llvm::SmallVector<llvm::Instruction *, 16> &delete_list);

    /// Returns true, if the given DAG node is a call to
    /// diffuse_reflection_bsdf(color(1), 0, color(0)).
    bool is_default_diffuse_reflection(DAG_node const *node);

    /// Returns the scatter components the given DAG node can return.
    Df_flags get_bsdf_scatter_components(DAG_node const *node);

    // An optimization context for DF instantiation.
    class Instantiate_opt_context
    {
    public:
        Instantiate_opt_context()
        : m_skip_bsdf_call(false)
        , m_ternary_cond(NULL)
        , m_thin_film_if_true(false)
        {
        }

        Instantiate_opt_context(
            bool skip_bsdf_call,
            DAG_node const *ternary_cond,
            bool thin_film_if_true)
        : m_skip_bsdf_call(skip_bsdf_call)
        , m_ternary_cond(ternary_cond)
        , m_thin_film_if_true(thin_film_if_true)
        {
        }

        /// Returns a context, where any calls to BSDF functions are ignored
        static Instantiate_opt_context skip_bsdf_call_ctx()
        {
            return Instantiate_opt_context(true, NULL, false);
        }

        /// Returns a context, where the thickness argument of a thin_film node is replaced
        static Instantiate_opt_context opt_ternary_thin_film(
            DAG_node const *cond_node,
            bool thin_film_if_true)
        {
            return Instantiate_opt_context(
                false,
                cond_node,
                thin_film_if_true);
        }

        /// If true, any calls to BSDF functions are ignored.
        bool m_skip_bsdf_call;

        /// The condition during a ternary operator optimization.
        DAG_node const *m_ternary_cond;

        /// When the condition is true, the thin_film node should be used, otherwise the base.
        bool m_thin_film_if_true;
    } ;

    /// Instantiate a DF from the given DAG node and call the resulting function.
    llvm::CallInst *instantiate_and_call_df(
        Function_context &ctx,
        DAG_node const *node,
        Distribution_function_state df_state,
        llvm::Value *res_pointer,
        llvm::Value *inherited_normal,
        llvm::Value *opt_inherited_weight,
        llvm::Instruction *insertBefore,
        Instantiate_opt_context opt_ctx = Instantiate_opt_context());

    /// Returns the base BSDF of the given node, if the node is a factor BSDF, otherwise NULL.
    static DAG_node const *get_factor_base_bsdf(
        DAG_node const *node);

    /// Returns the common node, if both nodes are either the common node or a factor
    /// BSDF of the common node, otherwise NULL.
    static DAG_node const *matches_factor_pattern(
        DAG_node const *left,
        DAG_node const *right);

    /// Recursively instantiate a DF from the given DAG node from code in the DF library
    /// according to current distribution function state.
    ///
    /// \param caller_ctx   the context of the caller
    /// \param node         the DAG call with DF semantics or a DF constant node.
    ///                     For a DAG call, the arguments will be used to instantiate the DF.
    /// \param opt_ctx      the optimization context
    llvm::Function *instantiate_df(
        Function_context &caller_ctx,
        DAG_node const   *node,
        Instantiate_opt_context opt_ctx = Instantiate_opt_context());

    /// Recursively instantiate a ternary operator of type DF.
    ///
    /// \param caller_ctx   the context of the caller
    /// \param node         the DAG call of the ternary operator
    ///
    /// \returns a function implementing the ternary operator.
    llvm::Function *instantiate_ternary_df(
        Function_context &caller_ctx,
        DAG_call const *dag_call);


    /// Translate the distribution function DAG node to LLVM IR.
    ///
    /// \param df_node              the distribution function DAG node to translate
    /// \param mat_data_global      if non-null, the global variable containing the material data
    ///                             for the interpreter for the current distribution function
    void translate_distribution_function(
        DAG_node const       *df_node,
        llvm::GlobalVariable *mat_data_global);

    /// Translate the init function of the current distribution function to LLVM IR.
    ///
    /// \param schedule           the list of expressions scheduled for the init function
    /// \param loop_schedule      loop schedule forr loop-based mdl_init compilation
    /// \param use_loop_schedule  if true, use the loop schedule, otherwise use the schedule
    void translate_distribution_function_init(
        mi::mdl::vector<Schedule_entry>::Type const &schedule,
        Loop_schedule                         const &loop_schedule);
    void translate_distribution_function_init_loop(
        Loop_schedule                         const &loop_schedule);

    //void debug_print_distribution_function_init(
    //    Function_context &ctx,
    //    mi::mdl::vector<Schedule_entry>::Type const &schedule,
    //    Loop_schedule                         const &loop_schedule);

    /// Translate a DAG intrinsic call expression to LLVM IR.
    ///
    /// \param call_expr  the call expression to translate
    Expression_result translate_dag_intrinsic(
        ICall_expr const *call_expr);

    /// Translate a JIT intrinsic call expression to LLVM IR.
    ///
    /// \param call_expr  the call expression to translate
    Expression_result translate_jit_intrinsic(
        ICall_expr const *call_expr);

    /// Get the argument type instances for a given call.
    ///
    /// \param call       the call.
    Function_instance get_call_instance(
        ICall_expr const *call);

    /// Instantiate a type size using array type instances.
    ///
    /// \param type       the type
    /// \param arr_inst   the array instantiate data
    int instantiate_call_param_type_size(
        IType const                              *type,
        Function_instance::Array_instances const &arr_inst);

    /// Translate a call to an user defined function to LLVM IR.
    ///
    /// \param call_expr  the call expression to translate
    Expression_result translate_call_user_defined_function(
        ICall_expr const *call_expr);

    /// Translate a state::transform_*() call expression to LLVM IR.
    ///
    /// \param sema       the semantic of the called function
    /// \param call_expr  the call expression to translate
    Expression_result translate_transform_call(
        IDefinition::Semantics sema,
        ICall_expr const       *call_expr);

    /// Translate a state::object_id() call expression to LLVM IR.
    Expression_result translate_object_id_call();

    /// Check if the given argument is an index and return its bound.
    ///
    /// \param sema  the semantic of the called function
    /// \param idx   the parameter index to check
    ///
    /// \return -1 if the parameter is not an index, its bound (>=0) otherwise
    int is_index_argument(mi::mdl::IDefinition::Semantics sema, int i);

    /// Translate a call to a compiler known function to LLVM IR.
    ///
    /// \param call_expr  the call expression to translate
    Expression_result translate_call_intrinsic_function(
        mi::mdl::ICall_expr const *call_expr);

    /// Get the intrinsic LLVM function for a MDL function.
    ///
    /// \param def            the definition of the MDL function
    /// \param return_derivs  if true, derivatives will be generated for the return value
    llvm::Function *get_intrinsic_function(
        IDefinition const *def,
        bool               return_derivs);

    /// Get the LLVM function for an internal function.
    ///
    /// \param int_func  the internal function description
    llvm::Function *get_internal_function(Internal_function const *int_func);

    /// Call a void runtime function.
    ///
    /// \param callee  the LLVM function to call
    /// \param args    the call arguments
    void call_rt_func_void(
        llvm::Function                *callee,
        llvm::ArrayRef<llvm::Value *> args);

    /// Call a runtime function.
    ///
    /// \param callee  the LLVM function to call
    /// \param args    the call arguments
    ///
    /// \return the return value of the function
    llvm::Value *call_rt_func(
        llvm::Function                *callee,
        llvm::ArrayRef<llvm::Value *> args);

    /// Translate a conversion call to LLVM IR.
    ///
    /// \param call_expr  the call expression to translate
    Expression_result translate_conversion(
        ICall_expr const *call_expr);

    /// Translate a conversion call to LLVM IR.
    ///
    /// \param call_expr  the call expression to translate
    llvm::Value *translate_conversion(
        mi::mdl::IType const *tgt,
        mi::mdl::IType const *src,
        llvm::Value          *v);

    /// Translate a conversion call to a vector type to LLVM IR.
    ///
    /// \param tgt        the target type
    /// \param src        the source type
    /// \param v          the LLVM value to convert
    llvm::Value *translate_vector_conversion(
        mi::mdl::IType_vector const *tgt,
        mi::mdl::IType const        *src,
        llvm::Value                 *v);

    /// Translate a conversion call to a matrix type to LLVM IR.
    ///
    /// \param tgt        the target type
    /// \param src        the source type
    /// \param v          the LLVM value to convert
    llvm::Value *translate_matrix_conversion(
        mi::mdl::IType_matrix const *tgt,
        mi::mdl::IType const        *src,
        llvm::Value                 *v);

    /// Translate a conversion call to the color type to LLVM IR.
    ///
    /// \param src        the source type
    /// \param v          the LLVM value to convert
    llvm::Value *translate_color_conversion(
        mi::mdl::IType const        *src,
        llvm::Value                 *v);

    /// Translate an elemental constructor call to LLVM IR.
    ///
    /// \param call_expr  the call expression to translate
    Expression_result translate_elemental_constructor(
        mi::mdl::ICall_expr const *call_expr);

    /// Translate a matrix elemental constructor call to LLVM IR.
    ///
    /// \param call_expr  the call expression to translate
    Expression_result translate_matrix_elemental_constructor(
        mi::mdl::ICall_expr const *call_expr);

    /// Translate a matrix diagonal constructor call to LLVM IR.
    ///
    /// \param call_expr  the call expression to translate
    Expression_result translate_matrix_diagonal_constructor(
        mi::mdl::ICall_expr const *call_expr);

    /// Translate an array constructor call to LLVM IR.
    ///
    /// \param call_expr  the call expression to translate
    Expression_result translate_array_constructor_call(
        ICall_expr const *call_expr);

    /// Translate a let expression to LLVM IR.
    ///
    /// \param let_expr       the let expression to translate
    /// \param wants_derivs   if true, the result should have derivatives, if available
    Expression_result translate_let(
        mi::mdl::IExpression_let const *let_expr,
        bool                           wants_derivs);

    /// Create a matrix by matrix multiplication.
    ///
    /// \param res_type  the LLVM result type of the multiplication
    /// \param l         the left NxM matrix
    /// \param r         the right MxK matrix
    /// \param N         number of rows of the left matrix
    /// \param M         number of columns of the left and number of rows of the right matrix
    /// \param K         number of columns of the right matrix
    llvm::Value *do_matrix_multiplication_MxM(
        llvm::Type       *res_type,
        llvm::Value      *l,
        llvm::Value      *r,
        int              N,
        int              M,
        int              K);

    /// Create a matrix by matrix multiplication with derivatives.
    ///
    /// \param res_type  the LLVM result type of the multiplication
    /// \param l         the left NxM matrix
    /// \param r         the right MxK matrix
    /// \param N         number of rows of the left matrix
    /// \param M         number of columns of the left and number of rows of the right matrix
    /// \param K         number of columns of the right matrix
    llvm::Value *do_matrix_multiplication_MxM_deriv(
        llvm::Type       *res_type,
        llvm::Value      *l,
        llvm::Value      *r,
        int              N,
        int              M,
        int              K);

    /// Create a vector by matrix multiplication.
    ///
    /// \param res_type  the LLVM result type of the multiplication
    /// \param l         the left vector
    /// \param r         the right MxK matrix
    /// \param M         size of the left vector and number of rows of the right matrix
    /// \param K         number of columns of the right matrix
    llvm::Value *do_matrix_multiplication_VxM(
        llvm::Type       *res_type,
        llvm::Value      *l,
        llvm::Value      *r,
        int              M,
        int              K);

    /// Create a vector by matrix multiplication with derivatives.
    ///
    /// \param res_type  the LLVM result type of the multiplication
    /// \param l         the left derivable vector
    /// \param r         the right MxK derivable matrix
    /// \param M         size of the left vector and number of rows of the right matrix
    /// \param K         number of columns of the right matrix
    llvm::Value *do_matrix_multiplication_VxM_deriv(
        llvm::Type       *res_type,
        llvm::Value      *l,
        llvm::Value      *r,
        int              M,
        int              K);

    /// Create a matrix by vector multiplication.
    ///
    /// \param res_type  the LLVM result type of the multiplication
    /// \param l         the left NxM matrix
    /// \param r         the right vector
    /// \param N         number of rows of the left matrix
    /// \param M         number of columns of the left matrix and size of the right vector
    llvm::Value *do_matrix_multiplication_MxV(
        llvm::Type       *res_type,
        llvm::Value      *l,
        llvm::Value      *r,
        int              N,
        int              M);

    /// Create a matrix by vector multiplication with derivatives.
    ///
    /// \param res_type  the LLVM result type of the multiplication
    /// \param l         the left NxM derivable matrix
    /// \param r         the right derivable vector
    /// \param N         number of rows of the left matrix
    /// \param M         number of columns of the left matrix and size of the right vector
    llvm::Value *do_matrix_multiplication_MxV_deriv(
        llvm::Type       *res_type,
        llvm::Value      *l,
        llvm::Value      *r,
        int              N,
        int              M);

    /// Create a matrix by scalar multiplication.
    ///
    /// \param res_type  the LLVM result type of the multiplication
    /// \param l         the left matrix
    /// \param r         the right scalar
    llvm::Value *do_matrix_multiplication_MxS(
        llvm::Type       *res_llvm_type,
        llvm::Value      *l,
        llvm::Value      *r);

    /// Create a matrix by scalar multiplication with derivatives.
    ///
    /// \param res_type  the LLVM result type of the multiplication
    /// \param l         the left matrix
    /// \param r         the right scalar
    llvm::Value *do_matrix_multiplication_MxS_deriv(
        llvm::Type       *res_llvm_type,
        llvm::Value      *l,
        llvm::Value      *r);

    /// Create a matrix by matrix addition.
    ///
    /// \param res_type  the LLVM result type of the multiplication
    /// \param l         the left matrix
    /// \param r         the right matrix
    llvm::Value *do_matrix_addition(
        llvm::Type  *res_llvm_type,
        llvm::Value *l,
        llvm::Value *r);

    /// Compile all functions waiting in the wait queue into the current module.
    void compile_waiting_functions();

    /// Create the RO data segment.
    void create_ro_segment();

    /// Create a new LLVM module.
    ///
    /// \param mod_name   the name of the module
    /// \param mod_fname  the file name of the module's origin
    void create_module(char const *mod_name, char const *mod_fname);

    /// Initialize the current LLVM module with user-specified LLVM implementations.
    bool init_user_modules();

    /// Declare an user-provided HLSL/GLSL read function, which gets an int offset as parameter.
    ///
    /// \param ret_type  the type the function should return
    /// \param name      the name of the function
    llvm::Function *declare_sl_read_func(
        llvm::Type *ret_type,
        char const *name);

    /// Initialize types and functions needed for HLSL/GLSL.
    void init_sl_code_gen();

    /// Finalize compilation of the current module that was created by create_module().
    ///
    /// \returns the LLVM module (that was create using create_module()) or NULL on error;
    ///          in that case the module is destroyed
    llvm::Module *finalize_module();

    /// JIT compile all functions of the given module.
    /// The JIT takes ownership of the module.
    ///
    /// \param module  the LLVM module to JIT compile
    MDL_JIT_module_key jit_compile(llvm::Module *module);

    /// Get the address of a JIT compiled LLVM function.
    ///
    /// \param module_key  the module key returned by add_llvm_module() for the module containing
    ///                    the function
    /// \param func_name   the name of the LLVM function
    void *get_entry_point(MDL_JIT_module_key module_key, char const *func_name);

    /// Create a runtime.
    ///
    /// \param arena_builder        an arena builder
    /// \param code_gen             the code generator to be used
    /// \param target_lang          the language that will be targeted
    /// \param fast_math            True, if fast-math is enabled
    /// \param has_texture_handler  True, if a texture handler interface is available
    /// \param always_inline_rt      True, if small runtime functions should always be inlined
    /// \param internal_space       the internal space
    static MDL_runtime_creator *create_mdl_runtime(
        mi::mdl::Arena_builder &arena_builder,
        LLVM_code_generator    *code_gen,
        Target_language        target_lang,
        bool                   fast_math,
        bool                   has_texture_handler,
        bool                   always_inline_rt,
        char const             *internal_space);

    /// Terminate the runtime.
    ///
    /// \param creator  the runtime creator
    static void terminate_mdl_runtime(MDL_runtime_creator *creator);

    /// Handle out of bounds.
    ///
    /// \param exc_state  the exception state
    /// \param index      the faulty index
    /// \param bound      the object bound ([0 .. bound-1])
    /// \param fname      if non-NULL, the file name of the occurrence
    /// \param line       if non-zero, the line of the occurrence
    static void mdl_out_of_bounds(
        Exc_state  &exc_state,
        int        index,
        size_t     bound,
        char const *fname,
        int        line);

    /// Handle (integer) division by zero.
    ///
    /// \param exc_state  the exception state
    /// \param fname      if non-NULL, the file name of the occurrence
    /// \param line       if non-zero, the line of the occurrence
    static void mdl_div_by_zero(
        Exc_state  &exc_state,
        char const *fname,
        int        line);

public:
    /// Specifies, whether an resource data parameter should be provided to subfunctions
    /// which use resources.
    bool target_uses_resource_data_parameter() const {
        switch (m_target_lang) {
        case ICode_generator::TL_NATIVE:
        case ICode_generator::TL_PTX:
        case ICode_generator::TL_LLVM_IR:
            return true;
        case ICode_generator::TL_HLSL:
        case ICode_generator::TL_GLSL:
            return m_sl_use_resource_data;
        }
        MDL_ASSERT(!"unsupported target language");
        return false;
    }

    /// Specifies, whether an exception state parameter should be provided to subfunctions
    /// which could cause exceptions.
    bool target_uses_exception_state_parameter() const {
        switch (m_target_lang) {
        case ICode_generator::TL_NATIVE:
            return true;
        case ICode_generator::TL_PTX:
        case ICode_generator::TL_LLVM_IR:
        case ICode_generator::TL_HLSL:
        case ICode_generator::TL_GLSL:
            return false;
        }
        MDL_ASSERT(!"unsupported target language");
        return false;
    }

    /// Returns true if the target supports sret parameters for lambda functions.
    bool target_supports_sret_for_lambda() const {
        switch (m_target_lang) {
        case ICode_generator::TL_NATIVE:
        case ICode_generator::TL_PTX:
        case ICode_generator::TL_LLVM_IR:
            return true;
        case ICode_generator::TL_HLSL:
        case ICode_generator::TL_GLSL:
            return false;
        }
        MDL_ASSERT(!"unsupported target language");
        return false;
    }

    /// Returns true if the target supports an captured arguments parameter.
    bool target_supports_captured_argument_parameter() const {
        switch (m_target_lang) {
        case ICode_generator::TL_NATIVE:
        case ICode_generator::TL_PTX:
        case ICode_generator::TL_LLVM_IR:
            return true;
        case ICode_generator::TL_HLSL:
        case ICode_generator::TL_GLSL:
            return false;
        }
        MDL_ASSERT(!"unsupported target language");
        return false;
    }

    /// Returns true if the target supports an lambda results parameter.
    bool target_supports_lambda_results_parameter() const {
        switch (m_target_lang) {
        case ICode_generator::TL_NATIVE:
        case ICode_generator::TL_PTX:
        case ICode_generator::TL_LLVM_IR:
            return true;
        case ICode_generator::TL_HLSL:
        case ICode_generator::TL_GLSL:
            return false;
        }
        MDL_ASSERT(!"unsupported target language");
        return false;
    }

    /// Returns true if the target supports pointers.
    bool target_supports_pointers() const {
        switch (m_target_lang) {
        case ICode_generator::TL_NATIVE:
        case ICode_generator::TL_PTX:
        case ICode_generator::TL_LLVM_IR:
            return true;
        case ICode_generator::TL_HLSL:
            return false;
        case ICode_generator::TL_GLSL:
            // FIXME: check extension
            return false;
        }
        MDL_ASSERT(!"unsupported target language");
        return false;
    }

    /// Returns true if the target supports access to argblock and ro-data segment through
    /// storage spaces.
    bool target_supports_storage_spaces() const {
        return target_is_structured_language();
    }

    /// Returns true if the target uses the renderer normal adaption.
    bool target_uses_renderer_adapt_normal() const {
        switch (m_target_lang) {
        case ICode_generator::TL_NATIVE:
        case ICode_generator::TL_PTX:
        case ICode_generator::TL_LLVM_IR:
            return false;
        case ICode_generator::TL_HLSL:
        case ICode_generator::TL_GLSL:
            return m_use_renderer_adapt_normal;
        }
        MDL_ASSERT(!"unsupported target language");
        return false;
    }

    /// Specifies, whether the target language is a structured language (HLSL, GLSL).
    static bool target_is_structured_language(Target_language target_lang) {
        switch (target_lang) {
        case ICode_generator::TL_NATIVE:
        case ICode_generator::TL_PTX:
        case ICode_generator::TL_LLVM_IR:
            return false;
        case ICode_generator::TL_HLSL:
        case ICode_generator::TL_GLSL:
            return true;
        }
        MDL_ASSERT(!"unsupported target language");
        return false;
    }

    /// Specifies, whether the target language is a structured language (HLSL, GLSL).
    bool target_is_structured_language() const {
        return target_is_structured_language(m_target_lang);
    }

    /// Specifies, whether the target has a sincos() implementation that should be used.
    bool target_has_sincos() const {
        return m_target_lang == ICode_generator::TL_PTX;
    }

private:
    /// Mark a function as AlwaysInline if it has pointer typed parameters and the current
    /// target does not support pointer.
    ///
    /// \param f  the LLVM function
    void always_inline_if_pointer_parameters(llvm::Function &f) const;

    /// Find the definition of a signature of a standard library function.
    ///
    /// \param module_name  the absolute name of a standard library module
    /// \param signature    a (function) signature
    mi::mdl::IDefinition const *find_stdlib_signature(
        char const *module_name,
        char const *signature) const;

    /// Add a texture attribute table.
    ///
    /// \param table  the table data
    void add_texture_attribute_table(
        Texture_table const &table);

    /// Creates the light profile attribute table.
    ///
    /// \param table  the table data
    void add_light_profile_attribute_table(
        Light_profile_table const &table);

    /// Creates the bsdf measurement attribute table.
    ///
    /// \param table  the table data
    void add_bsdf_measurement_attribute_table(
        Bsdf_measurement_table const &table);

    /// Get the number of string constants.
    size_t get_string_constant_count() const { return m_string_table.size(); }

    /// Get string constant for a tag.
    ///
    /// \param id  the ID for the string constant
    ///
    /// \return the string constant or NULL if id is out of bounds
    char const *get_string_constant(size_t id) const;

    /// Creates the texture attribute table finally.
    void create_texture_attribute_table();

    /// Creates the light profile attribute table finally.
    void create_light_profile_attribute_table();

    /// Creates the bsdf measurement attribute table finally.
    void create_bsdf_measurement_attribute_table();

    /// Creates the string table finally.
    void create_string_table();

    /// Replace all calls to state::get_bsdf_data_texture_id() by the registered texture IDs.
    /// Must happen in finalize_module() when all texture IDs of a link unit are known.
    void replace_bsdf_data_calls();


    /// Get libdevice as LLVM bitcode.
    ///
    /// \param[in]  arch             the architecture
    /// \param[out] size             the size of the library in bytes
    /// \param[out] min_ptx_version  if non-zero, the minimum PTX version required
    static unsigned char const *get_libdevice(
        size_t   &size,
        unsigned &min_ptx_version);

    /// Load libdevice.
    ///
    /// \param[in]  llvm_context     the context for the loader
    /// \param[out] min_ptx_version  if non-zero, the minimum PTX version required for the library
    std::unique_ptr<llvm::Module> load_libdevice(
        llvm::LLVMContext &llvm_context,
        unsigned          &min_ptx_version);

    /// Prepare the internal functions.
    void prepare_internal_functions();

    /// Create the BSDF function types using the BSDF data types from the already linked libbsdf
    /// module.
    ///
    /// \param compiler  the MDL compiler
    void create_bsdf_function_types();

    /// Create the EDF function types using the EDF data types from the already linked libbsdf
    /// module.
    ///
    /// \param compiler  the MDL compiler
    void create_edf_function_types();

    /// Load the libbsdf LLVM module.
    ///
    /// \param llvm_context  the context for the loader
    /// \param hsm           df handle type to use, which will be used to select the libbsdf version
    std::unique_ptr<llvm::Module> load_libbsdf(
        llvm::LLVMContext        &llvm_context,
        mdl::Df_handle_slot_mode hsm);

    /// Load the libmdlrt LLVM module.
    ///
    /// \param llvm_context  the context for the loader
    std::unique_ptr<llvm::Module> load_libmdlrt(llvm::LLVMContext &llvm_context);

    /// Determines the semantics for a libbsdf df function name.
    ///
    /// \param name      the name of the function
    ///
    /// \returns the semantics of the function or IDefinition::DS_UNKNOWN if the name
    ///          was not recognized
    IDefinition::Semantics get_libbsdf_function_semantics(llvm::StringRef name);

    /// Check whether the given parameter of the given df function is an array parameter.
    ///
    /// \param sema          the semantics of the df function
    /// \param df_param_idx  the parameter index of the df function
    bool is_libbsdf_array_parameter(
        IDefinition::Semantics sema,
        int                    df_param_idx);

    /// Translate a potential runtime call in a libbsdf function to a call to the according
    /// intrinsic, converting the arguments as necessary.
    ///
    /// \param call      the call instruction to translate
    /// \param ii        the instruction iterator, which will be updated if the call is translated
    ///
    /// \returns false if there was any error
    bool translate_libbsdf_runtime_call(
        llvm::CallInst             *call,
        llvm::BasicBlock::iterator &ii);

    /// Transitively walk over the uses of the given argument and mark any calls as DF calls,
    /// storing the provided parameter index as "libbsdf.bsdf_param" or "libbsdf.edf_param"
    /// or ... metadata.
    ///
    /// \param arg             the argument to be followed
    /// \param df_param_idx    the DF parameter index of the argument
    /// \param kind            kind of distribution function TK_BSDF, TK_EDF, ...
    void mark_df_calls(
        llvm::Argument *arg,
        int            df_param_idx,
        IType::Kind    kind);

    /// Load and link libbsdf into the current LLVM module.
    /// It maps the types from libbsdf to our types and resolves referenced API functions
    /// to our intrinsics.
    /// \param hsm       df handle type to use, which will be used to select the libbsdf version
    ///
    /// \returns false if there was any error.
    bool load_and_link_libbsdf(mdl::Df_handle_slot_mode hsm);

    /// Returns the set of context data flags to use for functions used with distribution functions.
    LLVM_context_data::Flags get_df_function_flags(const llvm::Function *func);

    /// Translate a potential runtime call in a libmdlrt function to a call to the according
    /// intrinsic, converting the arguments as necessary.
    ///
    /// \param call      the call instruction to translate
    /// \param ii        the instruction iterator, which will be updated if the call is translated
    /// \param ctx       the context for the translation
    ///
    /// \returns false if there was any error
    bool translate_libmdlrt_runtime_call(
        llvm::CallInst             *call,
        llvm::BasicBlock::iterator &ii,
        Function_context           &ctx);

    /// Load and link libmdlrt into the current LLVM module.
    /// It maps the types from libmdlrt to our types and resolves referenced API functions
    /// to our intrinsics.
    ///
    /// \returns false if there was any error.
    bool load_and_link_libmdlrt(llvm::Module *llvm_module);

    /// Load and link user-defined renderer module into the given LLVM module.
    bool load_and_link_renderer_module(llvm::Module *llvm_module);

    /// Clear the DAG-to-LLVM-IR node map.
    void clear_dag_node_map() { m_node_value_map.clear(); }

    /// Reset the lambda function compilation state.
    void reset_lambda_state();

    /// Get the next basic block chain.
    size_t get_next_bb() { return ++m_last_bb; }

    /// Parse a call mode option.
    ///
    /// \param name  a valid call mode name
    static Function_context::Tex_lookup_call_mode parse_call_mode(char const *name);

    // Parse a return mode option.
    ///
    /// \param name  a valid return mode name
    Return_mode parse_return_mode(char const *name);

    /// Parse the Df_handle_slot_mode
    ///
    /// \param name  a valid Df_handle_slot_mode name
    static mi::mdl::Df_handle_slot_mode parse_df_handle_slot_mode(char const *name);

    /// Get a unique string value object used to represent the string of the value.
    ///
    /// \param s  the string value object
    mi::mdl::IValue_string const *get_internalized_string(mi::mdl::IValue_string const *s);

    /// Returns true if full debug information should be enabled.
    ///
    /// \param options       The JIT options to consult.
    /// \param enable_debug  Caller-supplied default; overridden by option / env if either is set.
    static bool get_enable_full_debug(
        Options_impl const &options,
        bool               enable_debug);

    /// Get the optimization level from the options and environment.
    static unsigned get_opt_level_from_options(
        Target_language target_lang,
        Options_impl const &options);

    /// Get the math options from the options and environment, returning the fast math option
    /// and setting the finite and reciprocal math in the given buffers.
    ///
    /// \param options             the options
    /// \param finite_math         the finite math option to be set
    /// \param reciprocal_math     the reciprocal math option to be set
    /// \param allow_fused_fp_ops  the allow fused float point operations option to be set
    ///
    /// \returns the fast math option
    static bool get_math_options_from_options(
        Options_impl const &options,
        bool               &finite_math,
        bool               &reciprocal_math,
        bool               &allow_fused_fp_ops);

private:
    /// The memory arena used to allocate context data on.
    mi::mdl::Memory_arena m_arena;

    /// The builder for objects on the memory arena.
    mi::mdl::Arena_builder m_arena_builder;

    /// If non-NULL, a DAG call transformer.
    mi::mdl::ILambda_call_transformer *m_transformer;

    /// The DAG builder to be used by the transformer.
    mi::mdl::IDag_builder             *m_trans_builder;

    /// The context for this code generator.
    llvm::LLVMContext &m_llvm_context;

    /// The supported state subset.
    State_subset_mode m_state_mode;

    /// The internal space for which to compile.
    string m_internal_space;

    /// If true, occurrences of the functions state::meters_per_scene_unit() and
    /// state::scene_units_per_meter() will be folded using \c m_meters_per_scene_unit.
    bool m_fold_meters_per_scene_unit;

    /// The value for the meter/scene unit conversion, only used when folding is enabled.
    float m_meters_per_scene_unit;

    /// The value for the state::wavelength_min() function.
    float m_wavelength_min;

    /// The value for the state::wavelength_max() function.
    float m_wavelength_max;

    /// The resource manager if any.
    IResource_manager *m_res_manager;

    /// AN entry in the resource lookup table info.
    struct Resource_lut_info {
        /// The LLVM function to retrieve the lookup table.
        llvm::Function *m_get_lut;

        /// The LLVM function to retrieve the lookup table size.
        llvm::Function *m_get_lut_size;
    };

    /// Resource lookup table handling.
    Resource_lut_info m_lut_info[RTK_LAST + 1];

    /// The current texture table.
    Texture_table m_texture_table;

    /// The current light profile table.
    Light_profile_table m_light_profile_table;

    /// The current bsdf_measurement table.
    Bsdf_measurement_table m_bsdf_measurement_table;

    /// The current string (constant) table.
    String_table m_string_table;

    /// The map from bsdf texture kinds to texture ids.
    size_t m_bsdf_data_texture_ids[IValue_texture::BDK_LAST_KIND];

    /// The jitted code singleton.
    mi::base::Handle<Jitted_code> m_jitted_code;

    /// The MDL compiler.
    mi::base::Handle<MDL> m_compiler;

    /// The MDL module cache if any.
    IModule_cache *m_module_cache;

    /// The messages object.
    Messages_impl &m_messages;

    /// The current module.
    llvm::Module *m_module;

    /// The current function context.
    Function_context *m_ctx;

    /// List of functions exported by the module.
    Exported_function_list m_exported_func_list;

    vector<char>::Type m_user_state_store;

    /// A user-specified LLVM implementation of the state module.
    BinaryOptionData m_user_state_module;

    vector<char>::Type m_renderer_store;

    /// A user-specified LLVM renderer module.
    BinaryOptionData m_renderer_module;

    /// User specified comma-separated list of names of functions which will be visible in the
    /// generated code.
    string m_visible_functions;

    /// The LLVM function pass manager for the current module.
    std::unique_ptr<llvm::legacy::FunctionPassManager> m_func_pass_manager;

    /// If true, finite-math-only transformations are enabled.
    bool m_finite_math;

    /// If true, reciprocal math transformations are enabled (i.e. a/b = a * 1/b).
    bool m_reciprocal_math;

    /// If true, allow fused float point operations.
    bool m_allow_fused_fp_ops;

    /// If true, fast-math transformations are enabled.
    bool m_fast_math;

    /// If true, the read-only segment generation is enabled.
    bool m_enable_ro_segment;

    /// Maximum size of a constant to be put into the generated code, if the read-only data segment
    /// is enabled. Bigger constants will be put into the read-only data segment.
    size_t m_max_const_size;

    /// If true, generated functions should get an AlwaysInline attribute.
    bool m_always_inline;

    /// If true, ternary operators on the DAG are to be evaluated strictly
    bool m_eval_dag_ternary_strictly;

    /// If true, pass a user defined resource data struct to all resource callbacks.
    bool m_sl_use_resource_data;

    /// If true, use a renderer provided function to adapt microfacet roughness,
    /// otherwise use a function returning roughness unmodified.
    bool m_use_renderer_adapt_microfacet_roughness;

    /// If true, use a renderer provided function to adapt normals,
    /// otherwise use a function returning normals unmodified.
    bool m_use_renderer_adapt_normal;

    /// If true, spectral rendering in libbsdf is enabled.
    bool m_enable_libbsdf_spectral;

    /// If true, we generating code for an intrinsic function.
    bool m_in_intrinsic_generator;


    /// The target language.
    Target_language m_target_lang;

    /// The return mode for lambda functions.
    Return_mode m_lambda_return_mode;

    /// If true, the init-loop optimization is enabled.
    bool m_enable_init_loop_generation;

    /// The function remapper.
    Function_remap m_func_remap;

    /// The runtime creator.
    MDL_runtime_creator *m_runtime;

    /// True, if a resource handler I/F is used.
    bool m_has_res_handler;

    /// Cache for the tex_lookup functions once created.
    mutable llvm::Function *m_tex_lookup_functions[mi::mdl::Type_mapper::THV_LAST];

    /// Cache for generated Optix callable programs.
    mutable llvm::Value *m_optix_cps[mi::mdl::Type_mapper::THV_LAST];

    /// The debug info builder if any.
    llvm::DIBuilder *m_di_builder;

    /// DIFile object corresponding to the source file where the current function was defined.
    llvm::DIFile *m_di_file;

    /// If non-NULL, this matrix will be used to implement world-to-object
    /// state::transform_*() calls.
    Float4_struct const *m_world_to_object;

    /// If non-NULL, this matrix will be used to implement object-to-world
    /// state::transform_*() calls.
    Float4_struct const *m_object_to_world;

    /// If the world-to-object matrix was created locally, its values are stored here.
    Float4_struct m_world_to_object_store[4];

    /// If the object-to-world matrix was created locally, its values are stored here.
    Float4_struct m_object_to_world_store[4];

    /// The result of state::object_id().
    int m_object_id;

    typedef mi::mdl::hash_map<
        Function_instance,
        LLVM_context_data *,
        Function_instance::Hash<>,
        Function_instance::Equal<> >::Type Context_data_map;

    /// The map storing context data for definitions.
    Context_data_map m_context_data;

    /// Optimization level.
    unsigned m_opt_level;

    /// If true, generate full debug info.
    bool m_enable_full_debug;

    /// If true, generate debug info for types only.
    bool m_enable_type_debug;

    /// If true, the module is intended to be executed with FP exception
    /// trapping enabled; emit a marker into the produced object file.
    bool m_trap_fp_exceptions;

    /// If PTX mode is enabled, the SM_version we compile for.
    unsigned m_sm_version;

    /// If non-zero, the minimum PTX version required.
    unsigned m_min_ptx_version;

    /// The target machine used with this code generator in PTX mode.
    std::unique_ptr<llvm::TargetMachine> m_ptx_target_machine;

    /// The data layout to be used with this code generator.
    llvm::DataLayout m_data_layout;

    /// The type mapper.
    Type_mapper m_type_mapper;

    /// The MDL module stack.
    mi::mdl::vector<mi::mdl::Module const *>::Type m_module_stack;

    /// The wait queue for functions.
    Function_wait_queue m_functions_q;

    class Value_entry {
    public:
        /// Constructor.
        Value_entry(DAG_node const *node, size_t bb)
        : m_node(node), m_bb(bb)
        {
        }

        /// Get the node.
        DAG_node const *get_node() const { return m_node; }

        /// Get the basic block chain.
        size_t get_bb() const { return m_bb; }
    private:
        /// The node computing the value.
        DAG_node const *m_node;

        /// The basic block-chain that owns the node.
        size_t m_bb;
    };

    struct Value_entry_hash {
        size_t operator()(Value_entry const &ve) const {
            Hash_ptr<DAG_node const> hasher;
            return hasher(ve.get_node()) ^ ve.get_bb();
        }
    };

    struct Value_entry_equal {
        inline unsigned operator()(Value_entry const &a, Value_entry const &b) const {
            return a.get_bb() == b.get_bb() && a.get_node() == b.get_node();
        }
    };

    typedef mi::mdl::hash_map<
        Value_entry const,
        Expression_result,
        Value_entry_hash,
        Value_entry_equal>::Type Node_value_map;

    /// Map to translate DAG expressions to LLVM IR.
    Node_value_map m_node_value_map;

    typedef mi::mdl::ptr_hash_map<DAG_node const, Expression_result>::Type Manual_node_value_map;

    /// Map from translated DAG expression to LLVM IR, which does not depend on basic blocks
    /// and must be handled manually, knowing that the values dominate all users.
    Manual_node_value_map m_manual_node_value_map;

    typedef mi::mdl::ptr_hash_map<DAG_node const, llvm::Function *>::Type
        Measured_curve_array_index_accessor_map;

    /// Map from DAG nodes to the array index accessor function for the measured curve BSDFs.
    Measured_curve_array_index_accessor_map m_measured_curve_array_index_accessor_map;

    /// Number of the last created basic block chain.
    size_t m_last_bb;

    /// The current basic block chain.
    size_t m_curr_bb;

    typedef mi::mdl::ptr_hash_map<DAG_call const, Df_flags>::Type Scatter_components_map;

    /// Map from DAG calls to their scatter components.
    Scatter_components_map m_scatter_components_map;

    typedef mi::mdl::ptr_hash_map<void const, Value_offset_pair>::Type Global_const_map;

    /// Map large constants to llvm global constants.
    Global_const_map m_global_const_map;

    typedef hash_map<
        char const *,
        mi::mdl::IValue_string const*,
        cstring_hash,
        cstring_equal_to>::Type Internalized_string_map;

    /// Map from cstrings to the IValue_string representatives.
    Internalized_string_map m_internalized_string_map;

    /// The RO segment once created.
    unsigned char *m_ro_segment;

    /// The next offset in the RO data segment.
    size_t m_next_ro_data_offset;

    typedef list<mi::mdl::IValue const *>::Type Value_list;

    /// The list of all values that goes into the RO data segment.
    Value_list m_ro_data_values;

    typedef hash_map<char const *, unsigned, cstring_hash, cstring_equal_to>::Type
        Force_inline_targets;

    /// Map from mangled names of functions to a bitfield of targets where the function
    /// should be marked as force-inline.
    Force_inline_targets m_force_inlining_targets;

    /// The option rt_callable_program_from_id(_64) function once created.
    llvm::Function *m_optix_cp_from_id;

    /// The MDL types of all captured arguments if any.
    Type_vector m_captured_args_mdl_types;

    /// The type of all captured arguments if any.
    llvm::StructType *m_captured_args_type;

    /// API helper functions for structured languages.
    SL_api_functions m_sl_funcs;

    /// If set, a resource map for mapping resources to tags.
    Resource_tag_map const *m_resource_tag_map;

    /// The debug mode.
    Jit_debug_mode m_jit_dbg_mode;

    /// The number of supported texture spaces.
    unsigned m_num_texture_spaces;

    /// The number of texture result entries.
    unsigned m_num_texture_results;

    /// Analysis object storing state usage information per function and updating
    LLVM_state_usage_analysis m_state_usage_analysis;

    /// Mark some generated functions as noinline.
    bool m_enable_noinline;

    /// If true, all exported functions are entry points.
    bool m_exported_funcs_are_entries;

    /// If true, do not create bounds check exceptions for state function, but return zero.
    bool m_state_functions_no_bounds_exception;

    /// If true, bounds checks exceptions for all index expressions are disabled.
    bool m_bounds_check_exception_disabled;

    /// If true, checks for division by zero exceptions are disabled.
    bool m_divzero_check_exception_disabled;

    /// If true, the state is used in the generated code.
    bool m_uses_state_param;

    /// If true, MDL names are mangled.
    bool m_mangle_name;

    /// If true, function instancing is enabled (default).
    bool m_enable_instancing;

    /// If true, lambda return value is enforced to be sret.
    bool m_lambda_force_sret;

    /// If true, the first lambda function parameter will be passed by reference.
    bool m_lambda_first_param_by_ref;

    /// If true, the (render) state usage of lambda functions is enforced.
    bool m_lambda_force_render_state;

    /// If true, no lambda results parameter will be generated.
    bool m_lambda_force_no_lambda_results;

    /// If true, big constants are places into the RO data segment.
    bool m_use_ro_data_segment;

    /// If true, the libdevice is linked into PTX output.
    bool m_link_libdevice;

    /// If true, link libmdlrt.
    bool m_link_libmdlrt;

    /// The selected version of libbsdf that will be linked to the output.
    mdl::Df_handle_slot_mode m_link_libbsdf_df_handle_slot_mode;

    /// If true, the BSDF data structures have an additional uint32 flags field as last field.
    bool m_libbsdf_flags_in_bsdf_data;

    /// If true, this code generator will allow incremental compilation.
    bool m_incremental;

    /// If true, the texture lookup functions with derivatives will be used.
    bool m_texruntime_with_derivs;

    /// If non-null, the derivative analysis information.
    Derivative_infos const *m_deriv_infos;

    /// If non-null, the derivative analysis information of the current function.
    /// Used during compilation of waiting functions.
    Func_deriv_info const *m_cur_func_deriv_info;

    /// The call mode for texture lookup functions.
    Function_context::Tex_lookup_call_mode m_tex_calls_mode;

    /// Current distribution function.
    Distribution_function const *m_dist_func;

    /// Current state of generating a distribution function.
    Distribution_function_state m_dist_func_state;

    /// Current name resolver while executing compile_distribution_function.
    ICall_name_resolver const *m_cur_resolver;

    /// Current requested node.
    Distribution_function::Requested_node const *m_cur_req_node;

    /// Helper struct used as key for cached instantiated df functions.
    struct Instantiated_df {
        /// Constructor
        /// \param node     the instantiated df call
        /// \param opt_ctx  the optimization context
        Instantiated_df(DAG_node const *node, Instantiate_opt_context opt_ctx)
            : node(node), opt_ctx(opt_ctx)
        {}

        DAG_node const *node;
        Instantiate_opt_context opt_ctx;
    };

    /// Hash operator for Instantiated_df keys.
    struct Instantiated_df_hash {
        size_t operator()(Instantiated_df const &id) const {
            Hash_ptr<DAG_node const> hasher;
            return hasher(id.node)
                ^ (id.opt_ctx.m_skip_bsdf_call ? 1103 : 0)
                ^ hasher(id.opt_ctx.m_ternary_cond)
                ^ (id.opt_ctx.m_thin_film_if_true ? 2237 : 0);
        }
    };

    /// Equal operator for Instantiated_df keys.
    struct Instantiated_df_equal {
        inline unsigned operator()(Instantiated_df const &a, Instantiated_df const &b) const {
            return a.node == b.node &&
                a.opt_ctx.m_skip_bsdf_call == b.opt_ctx.m_skip_bsdf_call &&
                a.opt_ctx.m_ternary_cond == b.opt_ctx.m_ternary_cond &&
                a.opt_ctx.m_thin_film_if_true == b.opt_ctx.m_thin_film_if_true;
        }
    };

    typedef mi::mdl::hash_map<
        Instantiated_df const,
        llvm::Function *,
        Instantiated_df_hash,
        Instantiated_df_equal>::Type Instantiated_dfs;

    /// Map of DAG nodes instantiated to LLVM functions per distribution function state.
    mi::mdl::vector<Instantiated_dfs>::Type m_instantiated_dfs;

    /// List of all libbsdf template functions which should be removed before optimizing.
    mi::mdl::vector<llvm::Function *>::Type m_libbsdf_template_funcs;


    /// If true, auxiliary functions are generated for DFs.
    bool m_enable_auxiliary;

    /// If true, PDF functions are generated.
    bool m_enable_pdf;

    /// If true, warn if a spectrum color is converted into an RGB value.
    bool m_warn_spectrum_conversion;

    /// List of all compiled lambda functions in the module.
    mi::mdl::vector<llvm::Function *>::Type m_module_lambda_funcs;

    typedef mi::mdl::ptr_hash_map<ILambda_function const, unsigned int>::Type
        Module_lambda_index_map;

    /// Map from ILambda_function objects to the index in m_module_lambda_funcs.
    Module_lambda_index_map m_module_lambda_index_map;

    /// A structure type for storing the results of all lambda functions.
    llvm::StructType *m_lambda_results_struct_type;

    /// Array which maps expression lambda indices to lambda result indices.
    /// For expression lambdas without a lambda result entry the array contains -1.
    mi::mdl::vector<int>::Type m_lambda_result_indices;

    /// A structure type for storing the results of all lambda functions.
    llvm::StructType *m_texture_results_struct_type;

    /// Map from DAG nodes to texture result slots per evaluation state.
    Texture_result_map m_texture_result_map[Distribution_function::ES_LAST + 1];

    /// Array which maps expression lambda indices to texture result indices.
    /// For expression lambdas without a texture result entry the array contains -1.
    mi::mdl::vector<int>::Type m_texture_result_indices;

    /// Array which maps expression lambda indices to texture result offsets.
    mi::mdl::vector<unsigned>::Type m_texture_result_offsets;

    /// A float3 struct type used in libbsdf.
    llvm::StructType *m_float3_struct_type;


    /// Function type of the BSDF sample function.
    llvm::FunctionType *m_type_bsdf_sample_func;

    /// Return type of the BSDF sample function.
    llvm::Type *m_type_bsdf_sample_data;

    /// Function type of the BSDF evaluate function.
    llvm::FunctionType *m_type_bsdf_evaluate_func;

    /// Function type of the BSDF get_factor function.
    llvm::FunctionType *m_type_bsdf_get_factor_func;

    /// Return type of the BSDF evaluate function.
    llvm::Type *m_type_bsdf_evaluate_data;

    /// Function type of the BSDF pdf function.
    llvm::FunctionType *m_type_bsdf_pdf_func;

    /// Return type of the BSDF PDF function.
    llvm::Type *m_type_bsdf_pdf_data;

    /// Function type of the BSDF auxiliary function.
    llvm::FunctionType *m_type_bsdf_auxiliary_func;

    /// Return type of the BSDF auxiliary function.
    llvm::Type *m_type_bsdf_auxiliary_data;

    /// Function type of the EDF sample function.
    llvm::FunctionType *m_type_edf_sample_func;

    /// Return type of the EDF sample function.
    llvm::Type *m_type_edf_sample_data;

    /// Function type of the EDF evaluate function.
    llvm::FunctionType *m_type_edf_evaluate_func;

    /// Function type of the EDF get_factor function.
    llvm::FunctionType *m_type_edf_get_factor_func;

    /// Return type of the EDF evaluate function.
    llvm::Type *m_type_edf_evaluate_data;

    /// Function type of the EDF pdf function.
    llvm::FunctionType *m_type_edf_pdf_func;

    /// Return type of the EDF PDF function.
    llvm::Type *m_type_edf_pdf_data;

    /// Function type of the EDF auxiliary function.
    llvm::FunctionType *m_type_edf_auxiliary_func;

    /// Return type of the EDF PDF function.
    llvm::Type *m_type_edf_auxiliary_data;


    /// The LLVM metadata kind ID for the BSDF parameter information attached to allocas.
    unsigned m_bsdf_param_metadata_id;

    /// The LLVM metadata kind ID for the EDF parameter information attached to allocas.
    unsigned m_edf_param_metadata_id;

    /// The internal state::set_normal(float3) function, only available for libbsdf.
    Internal_function *m_int_func_state_set_normal;

    /// The internal state::get_texture_results() function, only available for libbsdf.
    Internal_function *m_int_func_state_get_texture_results;

    /// The internal state::get_arg_block() function, only available for libbsdf.
    Internal_function *m_int_func_state_get_arg_block;

    /// The internal state::get_ro_data_segment() function, only available for libbsdf.
    Internal_function *m_int_func_state_get_ro_data_segment;

    /// The internal implementation of the state::object_id() function.
    Internal_function *m_int_func_state_object_id;

    /// The internal state::call_lambda_float(int) function, only available for libbsdf.
    Internal_function *m_int_func_state_call_lambda_float;

    /// The internal state::call_lambda_float3(int) function, only available for libbsdf.
    Internal_function *m_int_func_state_call_lambda_float3;

    /// The internal state::call_lambda_uint(int) function, only available for libbsdf.
    Internal_function *m_int_func_state_call_lambda_uint;

    /// The internal state::get_arg_block_float(int) function, only available for libbsdf.
    Internal_function *m_int_func_state_get_arg_block_float;

    /// The internal state::get_arg_block_float3(int) function, only available for libbsdf.
    Internal_function *m_int_func_state_get_arg_block_float3;

    /// The internal state::get_arg_block_uint(int) function, only available for libbsdf.
    Internal_function *m_int_func_state_get_arg_block_uint;

    /// The internal state::get_arg_block_bool(int) function, only available for libbsdf.
    Internal_function *m_int_func_state_get_arg_block_bool;

    /// The internal state::get_measured_curve_value() function, only available for libbsdf.
    Internal_function *m_int_func_state_get_measured_curve_value;

    /// The internal state::adapt_microfacet_roughness(float2) function, only available for libbsdf.
    Internal_function *m_int_func_state_adapt_microfacet_roughness;

    /// The internal state::adapt_normal(float3) function, only available for libbsdf.
    Internal_function* m_int_func_state_adapt_normal;

    /// The internal state::rgb_to_spectral_ior(float3,spectral_sample) function,
    /// only available for libbsdf.
    Internal_function* m_int_func_state_rgb_to_spectral_ior;

    /// The internal state::rgb_to_spectral_reflectance(float3,spectral_sample) function,
    /// only available for libbsdf.
    Internal_function* m_int_func_state_rgb_to_spectral_reflectance;

    /// The internal state::rgb_to_spectral_luminance(float3,spectral_sample) function,
    /// only available for libbsdf.
    Internal_function* m_int_func_state_rgb_to_spectral_luminance;

    /// The internal state::rgb_to_spectral_volume_coefficient(float3,spectral_sample) function,
    /// only available for libbsdf.
    Internal_function* m_int_func_state_rgb_to_spectral_volume_coefficient;

    /// The internal state::get_wavelengths() function,
    /// only available for libbsdf.
    Internal_function* m_int_func_state_get_wavelengths;

    /// The internal df::bsdf_measurement_resolution(int,int) function, only available for libbsdf.
    Internal_function *m_int_func_df_bsdf_measurement_resolution;

    /// The internal df::bsdf_measurement_evaluate(int,float2,float2,int) function,
    /// only available for libbsdf.
    Internal_function *m_int_func_df_bsdf_measurement_evaluate;

    /// The internal df::bsdf_measurement_sample(int,float2,float3,int) function,
    /// only available for libbsdf.
    Internal_function *m_int_func_df_bsdf_measurement_sample;

    /// The internal df::bsdf_measurement_pdf(int,float2,float2,int) function,
    /// only available for libbsdf.
    Internal_function *m_int_func_df_bsdf_measurement_pdf;

    /// The internal df::bsdf_measurement_albedos(int,float2) function,
    /// only available for libbsdf.
    Internal_function *m_int_func_df_bsdf_measurement_albedos;

    /// The internal df::light_profile_evaluate(int,float2) function,
    /// only available for libbsdf.
    Internal_function *m_int_func_df_light_profile_evaluate;

    /// The internal df::light_profile_sample(int,float3) function,
    /// only available for libbsdf.
    Internal_function *m_int_func_df_light_profile_sample;

    /// The internal df::light_profile_pdf(int,float2) function,
    /// only available for libbsdf.
    Internal_function *m_int_func_df_light_profile_pdf;

    /// The next ID used to create unique function names for cloned LLVM functions.
    unsigned m_next_func_name_id;

    /// Overridden arguments. When set, translate_argument() will take argument
    /// values from this array rather than translating the argument in a call.
    Expression_result *m_overridden_arguments;

    /// Number of entries in the array above. 0 if no arguments are set.
    size_t m_overridden_argument_count;

    /// HACK: This variable is used to avoid loop-invariant-code-motion (LICM) moving
    /// offset + constant values out of the mdl_init loop and cause a high stack frame size.
    llvm::Value *m_sl_value_hack_loop_var;
};

/// copysignf implementation for windows runtime.
float copysignf(const float x, const float y);

}  // mdl
}  // mi

#endif // MDL_GENERATOR_JIT_LLVM_H

