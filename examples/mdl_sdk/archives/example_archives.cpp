/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

// examples/mdl_sdk/archives/example_archives.cpp
//
// Creates an MDL archive, extracts an MDL archive, or queries the manifest of an MDL archive.
//
// The example expects the following command line arguments:
//
//   example_archives create <directory> <archive> <mdl_path> [<key=value> ...]
//   example_archives extract <archive> <directory>
//   example_archives query_count <archive>
//   example_archives query_key <archive> <index>
//   example_archives query_value <archive> <index>
//   example_archives query_key_count <archive> <key>
//   example_archives query_key_value <archive> <key> <index>
//   example_archives -h|--help
//
// directory   Directory to create an archive from or to extract an existing archive into
// archive     File name of the archive to create, to extract, or to query its manifest
// key=value   Optional or user-defined fields to add to the manifest
// index       Index of a manifest field
// key         Key of a manifest field
//
// For example: example_archives create archives main.mdr . foo=bar

#include <iostream>
#include <string>

// Include code shared by all examples.
#include "example_shared.h"

// Creates an MDL archive from a directory. Allows to add optional or user-defined fields to the
// manifest.
bool create_archive(
    mi::neuraylib::IMdl_archive_api* mdl_archive_api,
    int argc,
    char* argv[],
    mi::neuraylib::INeuray* neuray)
{
    const char* directory   = argv[2];
    const char* archive     = argv[3];
    const char* module_path = argv[4];
    mi::Size fields_count   = static_cast<mi::Size>( argc-5);

    // set the search path for .mdl files
    mi::base::Handle<mi::neuraylib::IMdl_configuration> mdl_conf(
        neuray->get_api_component<mi::neuraylib::IMdl_configuration>());
    mi::Sint32 result = mdl_conf->add_mdl_path( module_path);
    if( result != 0) {
        fprintf( stderr, "Failed to add MDL path \"%s\" with error code %d.\n", module_path, result);
        return false;
    }

    // convert argv[5], etc. to manifest fields
    mi::base::Handle<mi::neuraylib::IFactory> factory(
        neuray->get_api_component<mi::neuraylib::IFactory>());
    mi::base::Handle<mi::IDynamic_array> manifest_fields(
        factory->create<mi::IDynamic_array>( "Manifest_field[]"));
    manifest_fields->set_length( fields_count);
    for( mi::Size i = 0; i < fields_count; ++i) {
        std::string arg = argv[5+i];
        size_t pos = arg.find( "=");
        mi::base::Handle<mi::IStructure> field( manifest_fields->get_value<mi::IStructure>( i));
        mi::base::Handle<mi::IString> key( field->get_value<mi::IString>( "key"));
        mi::base::Handle<mi::IString> value( field->get_value<mi::IString>( "value"));
        key->set_c_str( arg.substr( 0, pos).c_str());
        value->set_c_str( arg.substr( pos+1).c_str());
    }

    result = mdl_archive_api->create_archive( directory, archive, manifest_fields.get());
    if( result < 0)
        fprintf( stderr, "Archive creation failed with error code %d.\n", result);
    return result >= 0;
}

// Extracts an MDL archive into a directory.
bool extract_archive( mi::neuraylib::IMdl_archive_api* mdl_archive_api, char* argv[])
{
    const char* archive   = argv[2];
    const char* directory = argv[3];

    mi::Sint32 result = mdl_archive_api->extract_archive( archive, directory);
    if( result < 0)
        fprintf( stderr, "Archive extraction failed with error code %d.\n", result);
    return result >= 0;
}

// Outputs the number of fields in a manifest.
bool query_count( const mi::neuraylib::IManifest* manifest)
{
    mi::Size count = manifest->get_number_of_fields();
    fprintf( stderr, "The manifest contains %" MI_BASE_FMT_MI_SIZE " fields.\n", count);
    return true;
}

// Outputs the key of a manifest field identified by its index.
bool query_key( const mi::neuraylib::IManifest* manifest, char* argv[])
{
    mi::Size index = mi::examples::io::parse_number<mi::Size>(argv[3], "archive index", 0);
    const char* key = manifest->get_key( index);
    if( !key) {
        fprintf( stderr, "Index %" MI_BASE_FMT_MI_SIZE " is out of bounds.\n", index);
        return false;
    }

    fprintf( stderr, "The key of field %" MI_BASE_FMT_MI_SIZE " is \"%s\".\n", index, key);
    return true;
}

// Outputs the value of a manifest field identified by its index.
bool query_value( const mi::neuraylib::IManifest* manifest, char* argv[])
{
    mi::Size index = mi::examples::io::parse_number<mi::Size>(argv[3], "archive index", 0);
    const char* value = manifest->get_value( index);
    if( !value) {
        fprintf( stderr, "Index %" MI_BASE_FMT_MI_SIZE " is out of bounds.\n", index);
        return false;
    }

    fprintf( stderr, "The value of field %" MI_BASE_FMT_MI_SIZE " is \"%s\".\n", index, value);
    return true;
}

// Outputs the number of fields in a manifest for a given key.
bool query_key_count( const mi::neuraylib::IManifest* manifest, char* argv[])
{
    const char* key = argv[3];
    mi::Size count = manifest->get_number_of_fields( key);
    fprintf( stderr, "The manifest contains %" MI_BASE_FMT_MI_SIZE " fields for key \"%s\".\n",
        count, key);
    return true;
}

// Outputs the value of a manifest field identified by its key and index.
bool query_key_value( const mi::neuraylib::IManifest* manifest, char* argv[])
{
    const char* key = argv[3];
    mi::Size index = mi::examples::io::parse_number<mi::Size>(argv[4], "archive index", 0);
    const char* value = manifest->get_value( key, index);
    if( !value) {
        fprintf( stderr, "Index %" MI_BASE_FMT_MI_SIZE " for key \"%s\" is out of bounds.\n",
            index, key);
        return false;
    }

    fprintf( stderr, "The value of field %" MI_BASE_FMT_MI_SIZE " for key \"%s\" is \"%s\".\n",
        index, key, value);
    return true;
}

// Outputs various information from the manifest of an MDL archive.
bool query( mi::neuraylib::IMdl_archive_api* mdl_archive_api, char* argv[])
{
    const char* archive = argv[2];
    mi::base::Handle<const mi::neuraylib::IManifest> manifest(
        mdl_archive_api->get_manifest( archive));
    if( !manifest) {
        fprintf( stderr, "Failed to retrieve manifest from \"%s\".\n", archive);
        return false;
    }

    std::string mode = argv[1];
    if( mode == "query_count")
        return query_count( manifest.get());
    else if( mode == "query_key")
        return query_key( manifest.get(), argv);
    else if( mode == "query_value")
        return query_value( manifest.get(), argv);
    else if( mode == "query_key_count")
        return query_key_count( manifest.get(), argv);
    else if( mode == "query_key_value")
        return query_key_value( manifest.get(), argv);
    else
        fprintf( stderr, "Invalid mode \"%s\".\n", mode.c_str());
    return false;
}

// Prints usage and exits with the given exit code.
void print_usage_and_exit( int exit_code = EXIT_FAILURE)
{
    std::cerr << "Usage: example_archives create <directory> <archive> <mdl_path> "
        "[key=value ...]" << std::endl;
    std::cerr << "       example_archives extract <archive> <directory>" << std::endl;
    std::cerr << "       example_archives query_count <archive>" << std::endl;
    std::cerr << "       example_archives query_key <archive> <index>" << std::endl;
    std::cerr << "       example_archives query_value <archive> <index>" << std::endl;
    std::cerr << "       example_archives query_key_count <archive> <key>" << std::endl;
    std::cerr << "       example_archives query_key_value <archive> <key> <index>" << std::endl;
    std::cerr << "       example_archives -h|--help  Print this text and exit" << std::endl;
    if( exit_code == EXIT_SUCCESS)
        exit( EXIT_SUCCESS);
    exit_failure();
}

// Validates command arguments before loading the SDK.
bool validate_arguments( int argc, char* argv[])
{
    std::string mode = argv[1];
    int expected = 0;
    if( mode == "create" || mode == "query_key_value")
        expected = 5;
    else if( mode == "extract" || mode == "query_key" || mode == "query_value"
        || mode == "query_key_count")
        expected = 4;
    else if( mode == "query_count")
        expected = 3;
    else {
        fprintf( stderr, "Invalid mode \"%s\".\n", mode.c_str());
        return false;
    }

    if( mode == "create" ? argc < expected : argc != expected) {
        fprintf( stderr, "Wrong number of arguments for mode \"%s\" (expected %s%d, "
            "got %d).\n", argv[1], mode == "create" ? "at least " : "", expected-1, argc-1);
        return false;
    }

    if( mode == "query_key" || mode == "query_value")
        mi::examples::io::parse_number<mi::Size>(argv[3], "archive index", 0);
    else if( mode == "query_key_value")
        mi::examples::io::parse_number<mi::Size>(argv[4], "archive index", 0);

    if( mode == "create") {
        for( int i = 5; i < argc; ++i) {
            std::string arg = argv[i];
            size_t pos = arg.find( "=");
            if( pos == 0 || pos == std::string::npos) {
                fprintf( stderr, "Wrong format for field \"%s\".\n", arg.c_str());
                return false;
            }
        }
    }
    return true;
}

int MAIN_UTF8( int argc, char* argv[])
{
    // Collect command line parameters
    if( argc == 1)
        print_usage_and_exit();
    std::string mode = argv[1];
    if( mode == "-h" || mode == "--help")
        print_usage_and_exit( EXIT_SUCCESS);
    if( !validate_arguments( argc, argv))
        return EXIT_FAILURE;

    // Access the neuray library
    mi::base::Handle<mi::neuraylib::INeuray> neuray( mi::examples::mdl::load_and_get_ineuray());
    check_success( neuray.is_valid_interface());

    // Start the neuray library
    mi::Sint32 ret = neuray->start();
    if (ret != 0)
        exit_failure("Failed to initialize the SDK. Result code: %d", ret);

    bool success;
    {
        mi::base::Handle<mi::neuraylib::IMdl_archive_api> mdl_archive_api(
            neuray->get_api_component<mi::neuraylib::IMdl_archive_api>());

        if( mode == "create")
            success = create_archive( mdl_archive_api.get(), argc, argv, neuray.get());
        else if( mode == "extract")
            success = extract_archive( mdl_archive_api.get(), argv);
        else
            success = query( mdl_archive_api.get(), argv);
    }

    // Shut down the MDL SDK
    if (neuray->shutdown() != 0)
        exit_failure("Failed to shutdown the SDK.");

    // Unload the MDL SDK
    neuray = nullptr;
    if (!mi::examples::mdl::unload())
        exit_failure("Failed to unload the SDK.");

    if( !success)
        return EXIT_FAILURE;
    exit_success();
}

// Convert command line arguments to UTF8 on Windows
COMMANDLINE_TO_UTF8
