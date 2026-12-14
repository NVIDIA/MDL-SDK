/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

// examples/mdl_core/calls/example_calls.cpp
//
// Uses function calls to create a textured material.

#include <iostream>
#include <string>
#include <vector>

#include "example_shared.h"
#include "example_shared_color_space.h"

using Call_argument = mi::mdl::DAG_call::Call_argument;


// Creates a diffuse material with a texture supplied as tint parameter.
void create_textured_material(Material_compiler &mc, bool use_class_compilation)
{
    // Load the "example" and "base" modules found via the configured module search path.
    mi::base::Handle<mi::mdl::IGenerated_code_dag const> example_dag(mc.compile_module("::nvidia::sdk_examples::tutorials"));
    mi::base::Handle<mi::mdl::IGenerated_code_dag const> base_dag(mc.compile_module("::base"));

    // Create a material instance which we will use to create DAG nodes for the material arguments
    Material_instance mat_instance(
        mc.create_material_instance(example_dag.get(), "::nvidia::sdk_examples::tutorials::example_material"));
    check_success(mat_instance);

    // Get factories of the material instance
    mi::mdl::IValue_factory *vf = mat_instance->get_value_factory();
    mi::mdl::IType_factory  *tf = vf->get_type_factory();

    //
    // Build the DAG node for
    //   ::base::file_texture(texture_2d("/nvidia/sdk_examples/resources/example.png",
    //       ::tex::gamma_default)).tint
    //

    // Look up the color space for the texture value in the ::color_space standard
    // module. "cs_legacy" reproduces the behavior of the former legacy default
    // gamma mode (zero primaries, gamma -2.0).
    mi::base::Handle<mi::mdl::IModule const> cs_module(mc.load_module("::color_space"));
    check_success(cs_module && cs_module->is_valid());
    mi::mdl::IValue_struct const *color_space =
        create_stdlib_color_space(cs_module.get(), *vf, "cs_legacy");
    check_success(color_space != nullptr);

    // Create the texture value for the ::base::file_texture() call
    mi::mdl::IValue_texture const *tex = vf->create_texture(
        tf->create_texture(mi::mdl::IType_texture::TS_2D),
        "/nvidia/sdk_examples/resources/example.png",
        color_space,
        /*selector=*/ "",
        /*tag=*/ 0,
        /*tag_version=*/ 0);

    // Create the ::base::file_texture() call.
    // We don't provide a full signature here, but just take the first with a matching name
    mi::mdl::DAG_node const *file_texture_call = mat_instance.create_call(
        base_dag.get(),
        "::base::file_texture(texture_2d,color,color,::base::mono_mode,"
        "::base::texture_coordinate_info,float2,float2,::tex::wrap_mode,::tex::wrap_mode,bool,"
        "float,int2,::tex::wrap_mode,float)",
        { Call_argument(mat_instance->create_constant(tex, mi::mdl::DAG_DbgInfo()), "texture") });
    check_success(file_texture_call);

    // Build the ".tint" accessor call. The parameter name of struct accessors is always "s"
    mi::mdl::DAG_node const *tex_ret_tint_call = mat_instance.create_call(
        base_dag.get(),
        "::base::texture_return.tint(::base::texture_return)",
        { Call_argument(file_texture_call, "s")});
    check_success(tex_ret_tint_call);

    // Initialize the material instance with the DAG node we created as "tint" material argument.
    // Note: As we don't specify the "roughness" argument, the default value will be used
    mi::mdl::Dag_error_code err =
        mc.initialize_material_instance(
            mat_instance,
            { Call_argument(tex_ret_tint_call, "tint") },
            use_class_compilation, 0);
    check_success(err == mi::mdl::EC_NONE);

    // Dump the DAG of the material instance together with the material instance arguments.
    // Note, that they are usually different from the material arguments we specified above.
    // With instance-compilation there will be no arguments, with class-compilation the arguments
    // will basically consist of the constants used in the material arguments. In our case,
    // we would see a lot of the constants from the default parameters of the file_texture() call.
    std::cout << "Dumping material instance:\n" << std::endl;
    mc.get_printer()->print(mat_instance.get_material_instance().get());
}

void usage(int exit_code = EXIT_FAILURE)
{
    std::cerr
        << "Usage: example_calls [options]\n"
        << "-h|--help            print this text and exit\n"
        << "--cc                 use class compilation\n"
        << "-p|--mdl_path <path> mdl search path, can occur multiple times\n"
        << std::endl;

    keep_console_open();
    exit(exit_code);
}

int MAIN_UTF8(int argc, char *argv[])
{
    // Collect command line parameters
    std::vector<std::string> mdl_paths;
    mdl_paths.push_back(get_examples_mdl_root());

    bool use_class_compilation = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0)
            usage(EXIT_SUCCESS);
        else if (strcmp(argv[i], "--cc") == 0)
            use_class_compilation = true;
        else if (strcmp(argv[i], "-p") == 0 || strcmp(argv[i], "--mdl_path") == 0) {
            if (i + 1 < argc)
                mdl_paths.push_back(argv[++i]);
            else
                usage();
        }
        else
            usage();
    }

    // Access the MDL Core compiler
    mi::base::Handle<mi::mdl::IMDL> mdl_compiler(load_mdl_compiler());
    check_success(mdl_compiler);

    {
        // Initialize the material compiler
        Material_compiler mc(mdl_compiler.get());
        for (auto path : mdl_paths)
            mc.add_module_path(path.c_str());

        // Create a textured material
        create_textured_material(mc, use_class_compilation);
    }

    // Free MDL compiler before shutting down MDL Core
    mdl_compiler = 0;

    // Unload MDL Core
    check_success(unload());

    keep_console_open();
    return EXIT_SUCCESS;
}

// Convert command line arguments to UTF8 on Windows
COMMANDLINE_TO_UTF8
