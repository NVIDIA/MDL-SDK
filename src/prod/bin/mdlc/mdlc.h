/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 ******************************************************************************/

#ifndef _MDLC_
#define _MDLC_ 1

#include <mi/base/handle.h>

#include <string>
#include <list>

namespace mi {
    namespace mdl {
        class IMDL;
        class IModule;
        class IGenerated_code;
        class ISyntax_coloring;
        class Options;
    }
}

/// The MDL command line compiler application.
class Mdlc
{
    /// Target languages.
    enum Target_language {
        TL_NONE,        ///< Don't output any target code.
        TL_MDL,         ///< MDL.
        TL_DAG,         ///< DAG
        TL_DAGTM,       ///< DAG target model
        TL_GLSL,        ///< GLSL
        TL_HLSL,        ///< HLSL
        TL_JIT,         ///< Executable machine code
        TL_PTX,         ///< PTX code
        TL_BIN          ///< binary output (serialization result)
    };

public:

    //! Constructor.
    ///
    /// \param program_name  The name of the command line application.
    Mdlc(char const *program_name);

    //! Destructor.
    ~Mdlc();

    //! Run the application.
    ///
    /// \param  argc    The argument count.
    /// \param  argv    The argument values.
    ///
    /// \returns    The number of compilation types that failed,
    ///             or a negative number if there was a problem
    ///             with the option settings.
    int run(int argc, char *argv[]);

private:
    /// Prints usage.
    void usage();

    /// Compile one module.
    /// \param      module_name     The name of the module to compile.
    /// \param      errors          The number of errors detected during compilation.
    /// \returns                    NULL: Some serious error occurred and no modules was created.
    ///                             The created module.
    mi::mdl::IModule const *compile(char const *module_name, size_t &errors);

    // Apply backend options.
    void apply_backend_options(mi::mdl::Options &opts);

    /// Compile a module to a target language.
    /// \param      module          The module to compile.
    /// \returns                    false: Some serious error occurred.
    ///                             true: compiled to target
    bool backend(mi::mdl::IModule const *module);

    /// Check if the given filename exists and if it represents a binary,
    ///
    /// \param filename  The name of the file to check.
    bool is_binary(char const *filename) const;

    /// Load a module binary.
    /// \param      filename        The name of the binary file.
    /// \param      errors          The number of errors detected during compilation.
    /// \returns                    NULL: Some serious error occurred and no modules was created.
    ///                             The created module.
    mi::mdl::IModule const *load_binary(
        char const *filename,
        size_t     &errors);

    /// Prints colorized code to stdout.
    void print_generated_code(mi::mdl::IModule const *mod);

    /// Prints colorized code to stdout.
    void print_generated_code(mi::mdl::IGenerated_code const *code);

    /// Find all modules in a library.
    void find_all_modules(char const *root, char const *package);

private:

    /// The program name.
    const char *m_program;

    /// Optimization level.
    char m_opt_level;

    /// If set, request the backends to emit full debug information.
    bool m_debug_info;

    /// true, if material.ior is varying.
    bool m_mat_ior_is_varying;

    /// If set, dump DAGs in the DAG backend.
    bool m_dump_dag;

    /// If set, dump dependence graph.
    bool m_dump_dg;

    /// If set, dump call graph.
    bool m_dump_cg;

    /// If true, compile in strict mode (default).
    bool m_strict;

    /// If true, resolve resources (default).
    bool m_resolve_resources;


    /// True if verbose mode enabled.
    bool m_verbose;

    /// True if syntax coloring is enabled.
    bool m_syntax_coloring;

    /// True if position should be printed.
    bool m_show_positions;

    /// True if resource table should be printed.
    bool m_show_resource_table;

    /// The MDL compiler interface.
    mi::base::Handle<mi::mdl::IMDL> m_imdl;

    /// If non empty, a library root to check
    std::string m_check_root;

    /// The internal space to be used.
    std::string m_internal_space;

    typedef std::list<std::string> String_list;

    /// The list of backend options.
    String_list m_backend_options;

    /// The target language
    Target_language m_target_lang;

    /// The list of modules to compile.
    String_list m_input_modules;

    /// If set and target equals MDL, inline all imports except for stdlib/builtins
    bool m_inline;

    /// If set, the modules are loaded in syntax-only mode: the compiler does not rewrite them,
    /// and their comments are collected (and printed again if the target equals MDL).
    bool m_syntax_only;
};

#endif

