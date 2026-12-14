/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/// \file
/// \brief Several system-specific utilites incl the path-related Ospath

#ifndef BASE_HAL_HAL_HAL_H
#define BASE_HAL_HAL_HAL_H

#include "i_hal_ospath.h"

#include <string>

namespace MI {
namespace HAL{

//------------------------------------ system errors ----------------------
/// return system error code, like standard thread-local errno variable but
/// this works on weird operating systems too.
int get_errno();

/// return an error string describing a system error code, like get_errno().
/// The Disk module has error() functions that return system error codes.
/// \param err the system error code
/// \return error string describing the given system error code
std::string strerror(
    int         err);

/// Indicate whether we have somewhere to write stderr. Windows apps don't
/// have a console and can not easily write msgs to stderr. No stderr-having
/// apps may decide they want to do something other than quietly doing
/// nothing for critical messages. Note that this function will return true
/// if stderr is open but has been redirected (including to /dev/null)
bool has_stderr();

/// Perform a fatal exit -- this should only be called to terminate the app
/// based on really fatal errors
/// \param exit_code exit code to return
[[noreturn]]
void fatal_exit(
    int exit_code);


//------------------------------------ ui ---------------------------------
/// Pop a message box with the given caption and message.
/// Applications should be extremely judicious about popping message boxes;
/// for server applications this should never happen and applications should
/// not pop an endless stream of these (or even more than one)
void message_box(
    const char *caption,                // the caption for the box
    const char *msg);           // the message to display

enum Color {
    C_DEFAULT, C_BLACK, C_RED, C_GREEN, C_YELLOW,
    C_BLUE, C_MAGENTA, C_CYAN, C_WHITE, C_NUM };

/// change the text color of the console
/// \param one of C_*
void set_console_color(
    Color c);

/// Emits am UTF8-encoded message to stderr.
///
/// On Windows, if stderr is connected to the console, WriteConsoleW is used instead of fprintf() to
/// ensure correct output of non-ASCII characters.
void fprintf_stderr_utf8( const char* message);

//------------------------------------ misc -------------------------------
/// return the name of a writable temp directory (/tmp on Unix/Linux)
std::string get_tmpdir();

/// return the name of a suitable userdata directory
std::string get_userdata_dir();

/// return the value of an environment variable or empty string else
/// \param name name of env variable
std::string get_env(
    const std::string& name);


} // namespace HAL

} // namespace MI

#endif // BASE_HAL_HAL_HAL_H

