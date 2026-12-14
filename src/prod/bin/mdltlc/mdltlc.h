/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 ******************************************************************************/

#ifndef _MDLTLC_
#define _MDLTLC_ 1

#include <mdl/compiler/compilercore/compilercore_allocator.h>
#include <mdl/compiler/compilercore/compilercore_mdl.h>

#include "mdltlc_compiler.h"

class Compilation_unit;

/// The MDLTL command line compiler application.
class Mdltlc
{
public:

    //! Constructor.
    ///
    /// \param program_name  The name of the command line application.
    Mdltlc(char const *program_name);

    //! Run the application.
    ///
    /// \param  argc    The argument count.
    /// \param  argv    The argument values.
    ///
    /// \returns    EXIT_SUCCESS on success, EXIT_FAILURE otherwise.
    int run(int argc, char *argv[]);

private:
    /// Prints usage.
    void usage();

    /// Compile all the given files in order. Increase err_count by
    /// the total number of errors encountered.
    void compile(Compiler_options &comp_options, unsigned& err_count);

    mi::base::Handle<Compiler> create_compiler();

private:

    /// The program name.
    const char *m_program;

    /// The MDL compiler interface. Instantiated when starting
    /// compilation.
    mi::base::Handle<mi::mdl::IMDL> m_imdl;
};

#endif
