/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/
#include "command.h"
#include "util.h"
#include "application.h"
#include "errors.h"
#include "version_helper.h"
#include "search_path.h"
#include "xliff.h"
#include <iostream>
#include <map>
using namespace i18n;
using std::vector;
using std::string;
using std::cout;
using std::endl;
using std::find;
using std::map;
using mi::base::Handle;
using mi::neuraylib::IMdl_info;

int Help::execute()
{
    I18N_option_parser parser;
    parser.output_usage(cout);

    Option_set options = parser.get_known_options().find_options_from_name(m_command);
    if (options.empty())
    {
        Util::log_error("Invalid command: " + m_command);
        return -1;
    }

    Option_set::iterator it;
    for (it = options.begin(); it != options.end(); it++)
    {
        it->output_usage(cout);
    }
    return 0;
}

Command * Command_factory::build_command(const Option_set & option)
{
    Option_set_type::const_iterator it;
    for (it = option.begin(); it != option.end(); it++)
    {
        if (it->is_valid() && it->get_is_command())
        {
            // Check the number of arguments for the command
            if (it->get_number_of_parameters() != it->value().size())
            {
                break;
            }

            if (it->id() == I18N_option_parser::HELP_CMD)
            {
                return new Help(it->value()[0]);
            }
            else if (it->id() == I18N_option_parser::CREATE_XLIFF)
            {
                Create_xliff_command * cmd = new Create_xliff_command();

                Option_parser * command_options = it->get_options();
                if (command_options)
                {
                    Option_set modopt;
                    if (command_options->is_set(I18N_option_parser::MODULE, modopt))
                    {
                        for (auto& o : modopt)
                        {
                            const std::vector<std::string> & v = o.value();
                            for (auto& module : v)
                            {
                                cmd->add_module(module);
                            }
                        }
                    }
                    if (command_options->is_set(I18N_option_parser::PACKAGE, modopt))
                    {
                        for (auto& o : modopt)
                        {
                            const std::vector<std::string> & v = o.value();
                            for (auto& package : v)
                            {
                                cmd->add_package(package);
                            }
                        }
                    }
                    if (command_options->is_set(I18N_option_parser::LOCALE, modopt))
                    {
                        cmd->set_locale(modopt[0].value()[0]);
                    }
                    if (command_options->is_set(I18N_option_parser::NO_RECURSIVE, modopt))
                    {
                        cmd->set_recursive(false);
                    }
                    if (command_options->is_set(I18N_option_parser::NO_CONTEXT, modopt))
                    {
                        cmd->set_output_context(false);
                    }
                    if (command_options->is_set(I18N_option_parser::DRY_RUN, modopt))
                    {
                        cmd->set_dry_run(true);
                    }
                    if (command_options->is_set(I18N_option_parser::FORCE, modopt))
                    {
                        cmd->set_force(true);
                    }
                }
                return cmd;
            }
        }
    }
    return NULL;
}
