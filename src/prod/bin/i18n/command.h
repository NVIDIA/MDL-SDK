/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 ******************************************************************************/
#pragma once

#include <mi/mdl_sdk.h>
#include <string>
#include <vector>

namespace i18n
{
    /// Command class
    class Command
    {
    private:
        Command(const Command &); // prevent copy ctor
    public:
        Command() {}
        virtual ~Command() {}
        virtual int execute()=0;
    };

    /// Help command
    /// 
    class Help : public Command
    {
        std::string m_command;
    public:
        Help(const std::string & command)
            : m_command(command)
        {}

        /// \return
        ///             - SUCCESS: Success
        ///             - UNSPECIFIED_FAILURE: Unspecified failure.
        int execute();
    };

    /// Command class
    class Option_set;
    class Command_factory
    {
    public:
        static Command * build_command(const Option_set & option);
    };

} // namespace i18n
