/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef MDL_GENERATOR_DAG_H
#define MDL_GENERATOR_DAG_H 1

#include <mi/mdl/mdl_code_generators.h>
#include <mi/mdl/mdl_generated_dag.h>
#include <mdl/compiler/compilercore/compilercore_cc_conf.h>
#include <mdl/compiler/compilercore/compilercore_allocator.h>
#include <mdl/codegenerators/generator_code/generator_code.h>

#include "generator_dag_lambda_function.h"

namespace mi {
namespace mdl {

class MDL;
class IModule;
class IType_factory;

///
/// Implementation of the code generator for DAGs.
///
class Code_generator_dag : public Code_generator<ICode_generator_dag>
{
    typedef Code_generator<ICode_generator_dag> Base;
    friend class Allocator_builder;
public:
    /// Get the name of the target language.
    char const *get_target_language() const MDL_FINAL;

    /// Compile a module.
    /// \param      module  The module to compile.
    /// \returns            The generated code.
    IGenerated_code_dag *compile(IModule const *module) MDL_FINAL;

    /// Create a new MDL lambda function.
    ///
    /// \param context  the execution context for this lambda function.
    ///
    /// \returns  a new lambda function.
    Lambda_function *create_lambda_function(
        ILambda_function::Lambda_execution_context context) MDL_FINAL;

    /// Create a new MDL distribution function.
    ///
    /// \returns  a new distribution function.
    Distribution_function *create_distribution_function() MDL_FINAL;

    /// Serialize a lambda function to the given serializer.
    ///
    /// \param lambda                the lambda function to serialize
    /// \param is                    the serializer data is written to
    void serialize_lambda(
        ILambda_function const *lambda,
        ISerializer            *is) const MDL_FINAL;

    /// Deserialize a lambda function from a given de-serializer.
    ///
    /// \param ds  the deserializer data is read from
    ///
    /// \return the lambda function
    Lambda_function *deserialize_lambda(IDeserializer *ds) MDL_FINAL;

private:
    /// Constructor.
    ///
    /// \param alloc        The allocator.
    /// \param mdl          The compiler interface.
    explicit Code_generator_dag(
        IAllocator *alloc,
        MDL        *mdl);

private:
    /// The builder for code DAGs.
    Allocator_builder m_builder;
};

}  // mdl
}  // mi

#endif // MDL_GENERATOR_DAG_H
