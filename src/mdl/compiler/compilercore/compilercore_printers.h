/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef MDL_COMPILERCORE_PRINTERS_H
#define MDL_COMPILERCORE_PRINTERS_H 1

#include <cstdarg>
#include <type_traits>

#include <mi/base/handle.h>
#include <mi/base/iallocator.h>
#include <mi/base/iinterface.h>
#include <mi/base/interface_declare.h>

#include <mi/mdl/mdl_printers.h>
#include <mi/mdl/mdl_streams.h>
#include <mi/mdl/mdl_expressions.h>
#include <mi/mdl/mdl_declarations.h>
#include <mi/mdl/mdl_messages.h>

#include "compilercore_cc_conf.h"
#include "compilercore_allocator.h"

namespace mi {
namespace mdl {

class IOutput_stream;
class Printer;
class Sema_printer;
class Comment;
class Comment_replay;
class Module;
class Scope;
class Source_point;

///
/// An interface allowing to delegate printing of an interface to the interface itself.
///
class IPrinter_interface : public
    mi::base::Interface_declare<0x0f802d754,0xf042,0x4915,0x8b,0xe2,0x2f,0x74,0x6a,0xa0,0x84,0xcf,
                                mi::base::IInterface>
{
public:
    /// Print the interface to the given printer.
    virtual void print(Printer *printer, mi::base::IInterface const *code) const = 0;
};

/// Entries in the color table.
struct Color_entry {
    /// Default constructor.
    Color_entry()
    : fg_color(IOutput_stream_colored::DEFAULT)
    , bg_color(IOutput_stream_colored::DEFAULT)
    , fg_bold(false)
    , bg_bold(false)
    {}

    /// Constructor.
    Color_entry(
        IOutput_stream_colored::Color fg_color,
        bool                          fg_bold,
        IOutput_stream_colored::Color bg_color,
        bool                          bg_bold)
    : fg_color(fg_color)
    , bg_color(bg_color)
    , fg_bold(fg_bold)
    , bg_bold(bg_bold)
    {}

    /// The foreground color.
    IOutput_stream_colored::Color fg_color;

    /// The background color.
    IOutput_stream_colored::Color bg_color;

    /// Flag to indicate if the foreground should be rendered in bold font.
    bool                          fg_bold;

    /// Flag to indicate if the background should be rendered in bold font.
    bool                          bg_bold;
};

/// A color table, containing colors for all colored entities.
class Color_table {
public:
    /// Set the default colors.
    void set_default_colors()
    {
        typedef IOutput_stream_colored Color;
        typedef ISyntax_coloring       Sc;

        entries[Sc::C_KEYWORD] =    Color_entry(Color::YELLOW,  true,  Color::DEFAULT, false);
        entries[Sc::C_TYPE] =       Color_entry(Color::GREEN,   true,  Color::DEFAULT, false);
        entries[Sc::C_LITERAL] =    Color_entry(Color::MAGENTA, true,  Color::DEFAULT, false);
        entries[Sc::C_ANNOTATION] = Color_entry(Color::CYAN,    true,  Color::DEFAULT, false);
        entries[Sc::C_ENTITY] =     Color_entry(Color::CYAN,    false, Color::DEFAULT, false);
        entries[Sc::C_ERROR] =      Color_entry(Color::WHITE,   false, Color::RED,     true);
        entries[Sc::C_COMMENT] =    Color_entry(Color::GREEN,   false, Color::DEFAULT, false);
    }

    Color_entry &operator[](ISyntax_coloring::Syntax_elements index) //-V302
    {
        return entries[index];
    }

private:
    Color_entry entries[ISyntax_coloring::C_LAST + 1];
};

///
/// Mixin class for ISyntax_coloring implementation.
///
template <typename Base>
class Syntax_coloring : public Base {
public:
    /// Set the color for a particular syntax element.
    /// \param  element             The syntax element for which to set the color.
    /// \param  foreground_color    The foreground color of the syntax element.
    /// \param  foreground_bold     Flag to indicate if the foreground of the syntax element
    ///                             should be rendered in bold font.
    /// \param  background_color    The background color of the syntax element.
    /// \param  background_bold     Flag to indicate if the background of the syntax element
    ///                             should be rendered in bold font.
    void set_color(
        ISyntax_coloring::Syntax_elements element,
        IOutput_stream_colored::Color     foreground_color,
        bool                              foreground_bold = false,
        IOutput_stream_colored::Color     background_color = IOutput_stream_colored::DEFAULT,
        bool                              background_bold = false) MDL_OVERRIDE
    {
        m_color_table[element] = Color_entry(
            foreground_color,
            foreground_bold,
            background_color,
            background_bold);
    }

protected:
    /// Constructor.
    explicit Syntax_coloring(IAllocator *alloc)
    : Base(alloc)
    {
        m_color_table.set_default_colors();
    }

protected:
    /// The color table, containing colors for all colored entities.
    Color_table m_color_table;
};

/// Handling for Streams.
template<typename Stream>
struct Stream_store {
    typedef Stream &Stream_holder;
    typedef Stream *Stream_ptr;

    Stream_store(Stream *stream)
    : m_holder(*stream)
    , m_stream(stream)
    {}

    Stream_holder m_holder;
    Stream_ptr    m_stream;
};

template<>
class Stream_store<IOutput_stream> {
protected:
    typedef mi::base::Handle<IOutput_stream> Stream_holder;
    typedef IOutput_stream                   *Stream_ptr;

    Stream_store(IOutput_stream *stream)
    : m_holder(stream, mi::base::DUP_INTERFACE)
    , m_stream(stream)
    {}

    Stream_holder m_holder;
    Stream_ptr    m_stream;
};

/// A Stream_printer supports basic print operations on a stream.
template <typename Stream>
class Stream_printer : public Stream_store<Stream> {
    friend class Printer;
    friend class Sema_printer;
    typedef Stream_store<Stream> Base;
public:
    /// Constructor.
    Stream_printer(Stream *stream)
    : Base(stream)
    {}

    /// Write a char.
    void write(char c) { Base::m_stream->write_char(c); }

    /// Write an string.
    void write(char const *s) { Base::m_stream->write(s); }

    /// Write an unsigned number.
    void write(size_t v) {
        char buf[64];
        size_t i = 63;

        buf[i--] = '\0';
        do {
            size_t d = v % 10;
            buf[i--] = '0' + char(d);
            v /= 10;
        } while (v > 0);
        write(&buf[i + 1]);
    }

    /// Write a long.
    void write(long l) {
        if (l < 0) {
            write('-');
            l = -l;
        }
        write(size_t(l));
    }

    /// Write an integer.
    void write(int l) {
        if (l < 0) {
            write('-');
            l = -l;
        }
        write(size_t(l));
    }

    // Flush output.
    void flush() { Base::m_stream->flush(); }
};

/// A Type_printer supports printing a types to a stream.
///
/// \tparam Stream    the stream
/// \tparam Redirect  either void or a class supporting push/pop_color() and print_type()
template <typename Stream, typename Redirect, bool allow_extra_modifiers>
class Type_printer : public Stream_printer<Stream> {
    typedef Stream_printer<Stream> Base;

public:
    /// Constructor.
    ///
    /// \param stream                the output stream
    /// \param redirect              the redirect object if any
    /// \param show_extra_modifiers  show extra modifiers if enabled
    Type_printer(
        Stream   *stream,
        Redirect *redirect,
        bool     show_extra_modifiers)
    : Base(stream)
    , m_redirect(redirect)
    , m_show_extra_modifiers(show_extra_modifiers)
    {}

    /// Print a type.
    ///
    /// \param type  the type to print
    /// \param name  if type is a function type, print name instead of * if != NULL
    void print_type(IType const *type, ISymbol const *name = NULL);

    template<typename T, class = typename std::enable_if_t<!std::is_void<T>::value> >
    void redirect_print_type(T *redirect, IType const *type, ISymbol const *name)
    {
        redirect->print_type(type, name);
    }

    template<typename T, class = typename std::enable_if_t<std::is_void<T>::value> >
    void redirect_print_type(T *redirect, IType const *type, ISymbol const *name, int x = 0)
    {
        this->print_type(type, name);
    }

    void redirect_print_type(IType const *type, ISymbol const *name = NULL) {
        this->redirect_print_type(m_redirect, type, name);
    }

    /// Set the given color and push it on the color stack.
    template<typename T, class = typename std::enable_if_t<!std::is_void<T>::value> >
    void push_color(T *redirect, ISyntax_coloring::Syntax_elements code)
    {
        redirect->push_color(code);
    }

    template<typename T, class = typename std::enable_if_t<std::is_void<T>::value> >
    void push_color(T *redirect, ISyntax_coloring::Syntax_elements code, int x = 0) {}

    void push_color(ISyntax_coloring::Syntax_elements code)
    {
        this->push_color(m_redirect, code);
    }

    /// Remove one entry from the color stack.
    template<typename T, class = typename std::enable_if_t<!std::is_void<T>::value> >
    void pop_color(T *redirect) { redirect->pop_color(); }

    template<typename T, class = typename std::enable_if_t<std::is_void<T>::value> >
    void pop_color(T *redirect, int y = 0) {}

    void pop_color() { this->pop_color(m_redirect); }

    /// Enable/disable all type modifiers.
    void show_extra_modifiers(bool enable)
    {
        m_show_extra_modifiers = enable;
    }

private:
    Redirect *m_redirect;
    bool m_show_extra_modifiers;
};

///
/// Implementation of the Pretty-printer for MDL ASTs.
///
/// \note: This printer prints AST information only and does NOT use semantic
/// informations. Use it primary for debugging.
///
class Printer : public Syntax_coloring<Allocator_interface_implement<IPrinter> >
{
    typedef Syntax_coloring<Allocator_interface_implement<IPrinter> > Base;
public:

    /// Indent output.
    ///  \param  depth   The depth to which to indent.
    void indent(int depth) MDL_FINAL;

    /// Print string.
    ///  \param  string  The string to print.
    void print(char const *string) MDL_FINAL;

    /// Print character.
    ///  \param  c  The character to print.
    void print(char c) MDL_FINAL;

    /// Print boolean.
    ///  \param  b  The boolean to print.
    void print(bool b) MDL_FINAL;

    /// Print unsigned.
    ///  \param  n  The unsigned integer to print.
    void print(unsigned n) MDL_FINAL;

    /// Print signed.
    ///  \param  n  The integer to print.
    void print(int n) MDL_FINAL;

    /// Print size_t.
    ///  \param n   The unsigned integer to print.
    void print(size_t n) MDL_FINAL;

    /// Print double.
    ///  \param  d  The double to print.
    void print(double d) MDL_FINAL;

    /// Print a symbol.
    /// \param  sym    The symbol to print.
    void print(ISymbol const *sym) MDL_FINAL;

    /// Print simple name.
    /// \param  name    The name to print.
    void print(ISimple_name const *name) MDL_OVERRIDE;

    /// Print qualified name.
    /// \param  name    The name to print.
    void print(IQualified_name const *name) MDL_OVERRIDE;

    /// Print type name.
    /// \param  name    The name to print.
    void print(IType_name const *name) MDL_OVERRIDE;

    /// Print type.
    /// \param  type    The type to print.
    void print(IType const *type) MDL_FINAL;

    /// Print value.
    /// \param  value    The value to print.
    void print(IValue const *value) MDL_FINAL;

    /// Print expression.
    /// \param  expr    The expression to print.
    void print(IExpression const *expr) MDL_FINAL;

    /// Print statement.
    /// \param  stmt   The statement to print.
    void print(IStatement const *stmt) MDL_FINAL;

    /// Print declaration.
    /// \param  decl    The declaration to print.
    void print(IDeclaration const *decl) MDL_FINAL;

    /// Print qualifier.
    /// \param qualifier    The qualifier to print.
    virtual void print(Qualifier qualifier);

    /// Print parameter.
    /// \param parameter    The parameter to print.
    virtual void print(IParameter const *parameter);

    /// Print annotation.
    /// \param  anno    The annotation to print.
    void print(IAnnotation const *anno) MDL_FINAL;

    /// Print enable_if annotation.
    /// \param  anno    The annotation to print.
    void print(IAnnotation_enable_if const *anno) MDL_OVERRIDE;

    /// Print annotation block.
    /// \param  anno    The annotation block to print.
    void print(IAnnotation_block const *anno) MDL_FINAL;

    /// Print an argument.
    /// \param  arg    The argument to print.
    void print(IArgument const *arg) MDL_FINAL;

    /// Print module.
    /// \param  module  The module to print.
    void print(IModule const *module) MDL_OVERRIDE;

    /// Print message.
    /// \param  message        The message to print.
    /// \param  include_nodes  If true, include notes.
    void print(IMessage const *message, bool include_nodes) MDL_FINAL;

    /// Print semantic version.
    /// \param  sem_ver        The semantic version to print.
    void print(ISemantic_version const *sem_ver) MDL_FINAL;

    /// Print generated code.
    /// \param  code The generated code to print.
    void print(IGenerated_code const *code) MDL_FINAL;

    /// Print a general interface.
    /// \param  iface The interface to print.
    void print(mi::base::IInterface const *iface) MDL_FINAL;

    /// Flush output.
    void flush() MDL_FINAL;

    /// Enable color output.
    void enable_color(bool enable = true) MDL_FINAL;

    /// Enable/disable positions output.
    ///
    /// If locations output are enabled, every statement and declaration is preceded
    /// by a comment telling the position where it was declared.
    ///
    /// \param  enable   true if position output should be enabled
    void show_positions(bool enable = true) MDL_FINAL;

    /// Enable/disable all type modifiers.
    ///
    /// The MDL type system supports more type modifiers then used in MDL
    /// languages. If disabled (default), ignore those extra modifiers and
    /// print the type unmodified, if enabled print extra modifiers as comments.
    ///
    /// \param  enable   true if extra modifiers should be printed
    void show_extra_modifiers(bool enable = true) MDL_FINAL;

    /// Enable/disable MDL language levels.
    ///
    /// The MDL compiler assigns two MDL language level to every entity.
    /// if enabled print these levels as comments.
    ///
    /// \param  enable   true if MDL language levels should be printed
    void show_mdl_versions(bool enable = true) MDL_FINAL;

    /// Enable/disable MDL resource table comments.
    ///
    /// The MDL compiler computes for every module a resource table.
    /// if enabled print this table as comments.
    ///
    /// \param  enable   true if the resource table should be printed
    void show_resource_table(bool enable = true) MDL_FINAL;

    /// Enable/disable MDL function hash table comments.
    ///
    /// The MDL compiler computes for some modules a function hash table.
    /// if enabled print this table as comments.
    ///
    /// \param  enable   true if the function hash table should be printed
    void show_function_hash_table(bool enable = true) MDL_FINAL;

    // ------------------- non-interface methods -------------------

    /// Print namespace.
    /// \param  ns    The namespace to print.
    void print_namespace(IQualified_name const *name);

    /// Prints an annotation block.
    ///
    /// \param block   the annotation block or NULL
    /// \param prefix  if non-NULL, print this in front of an non-empty block
    virtual void print_anno_block(
        IAnnotation_block const *block,
        char const              *prefix);

    /// Prints a resource value.
    ///
    /// \param res   the resource value
    virtual void print_resource(IValue_resource const *res);

    /// Print an utf8 string with escapes.
    void print_utf8(char const *utf8_string, bool escapes);

    /// Format print.
    ///
    /// \param format  standard printf like format string
    ///
    /// \note: Beware: this function uses an internal (limited) buffer,
    ///        do not print prints with it
    void vprintf(char const *format, va_list ap);

    /// Format print.
    ///
    /// \param format  standard printf like format string
    ///
    /// \note: Beware: this function uses an internal (limited) buffer,
    ///        do not print prints with it
    void printf(char const *format, ...);

    /// Prints a newline and do indentation.
    void nl();

    /// Set the given color.
    void color(ISyntax_coloring::Syntax_elements code);

    /// Set the given color and push it on the color stack.
    void push_color(ISyntax_coloring::Syntax_elements code);

    /// Remove one entry from the color stack.
    void pop_color();

    /// Print a keyword.
    void keyword(char const *w);

    /// Print a literal.
    void literal(char const *w);

    /// Print a type with current color.
    ///
    /// \param type  the type to print
    /// \param name  if type is a function type, print name instead of * if != NULL
    virtual void print_type(IType const *type, ISymbol const *name = NULL);

    /// Print a type prefix (i.e. only the package name).
    ///
    /// \param e_type  the enum type to print
    virtual void print_type_prefix(IType_enum const *e_type);

    /// Returns true if a variable declaration of kind T v(a); can be rewritten as T v = a;
    virtual bool can_rewrite_constructor_init(IExpression const * init);

    /// Print a type part.
    void typepart(char const *w);

    /// Returns the priority of an operator.
    int get_priority(int op) const;

    /// Prints a statement.
    void print(IStatement const *stmt, bool is_toplevel);

    /// Prints a statement that is followed by another statement.
    ///
    /// \param stmt         the statement
    /// \param is_toplevel  if true, the statement starts a new line
    /// \param next_begin   the begin of the statement that follows this one in the source, or an
    ///                     invalid point if there is none. A comment that is behind this point
    ///                     belongs to the next statement and is not printed as trailing comment
    ///                     of this one (`a; b; // c`).
    void print(IStatement const *stmt, bool is_toplevel, Source_point const &next_begin);

    /// Print declaration.
    void print(IDeclaration const *decl, bool is_toplevel);

    /// Print expression.
    /// \param  exp       The expression to print.
    /// \param  priority  The priority of the parent.
    virtual void print(IExpression const *exp, int priority);

    /// Print an argument.
    /// \param  arg           The argument to print.
    /// \param  priority      The priority of the parent expression.
    /// \param  ignore_named  If true, ignore named argument prefix
    void print(IArgument const *arg, int priority, bool ignore_named = false);

    /// Prints the position of the given statement as a comment.
    void print_position(IStatement const *stmt);

    /// Prints the position of the given declaration as a comment.
    void print_position(IDeclaration const *decl);

    /// Prints the MDL language levels for the given definition.
    void print_mdl_versions(IDefinition const *idef, bool insert = false);

    // ------------------- comments -------------------
    //
    // The comments of a module that was loaded in syntax-only mode are printed again at the place
    // where they were. This works by position, see Comment_replay: the printer asks at the places
    // where it can start a new line. If the module has no comments, all methods do nothing.

    /// Print one comment as it was written. The lines behind the first one of a block comment get
    /// the indentation of the printer instead of the one of the source.
    ///
    /// \param comment  the comment to print
    void print_comment(Comment const &comment);

    template <typename T>
    void print_leading_comments(T const *ast_node);

    /// Print the comments that begin in front of a node, each on a line of its own. The printer
    /// must be at the begin of a line.
    ///
    /// \param node_begin  the begin of the node that is printed next
    void print_leading_comments(Source_point const &node_begin);

    /// Print the comments that follow a node on its last line, each one space behind the node.
    /// The printer must be behind the node, and the next thing that it prints must be a line break.
    ///
    /// \param node_end    the end of the node that was printed
    /// \param next_begin  the begin of the next node, or an invalid point if there is none
    ///
    /// \return true if at least one comment was printed (the line must be ended then, a line
    ///         comment would hide everything that follows it)
    bool print_trailing_comments(
        Source_point const &node_end,
        Source_point const &next_begin);

    /// Print the comments that begin in front of the end of a node, but that were not printed
    /// yet, each on a line of its own. The printer must be at the end of a line inside the node.
    ///
    /// \param node_end  the end of the node that is printed
    void print_closing_comments(Source_point const &node_end);

    /// Skip the comments that begin in front of the end of a node and that were not printed. These
    /// are the comments inside the node where the printer has no place for them, for example
    /// inside an expression. They are not printed, printing them at some other place would
    /// be worse. Call it after the node is printed and before print_trailing_comments(), so that
    /// a comment inside the node does not hide the comments behind it.
    ///
    /// \param node_end  the end of the node that was printed
    void skip_inner_comments(Source_point const &node_end);

    /// Print all comments that were not printed yet, each on a line of its own, behind a blank
    /// line. The printer must be at the end of a line.
    void print_remaining_comments();

public:
    /// Constructor.
    explicit Printer(IAllocator *alloc, IOutput_stream *stream);

    /// Set the string used to quote string values, default is "\"".
    ///
    /// \param quote  new quote string
    void set_string_quote(char const *quote);

protected:
    /// Destructor.
    ~Printer() MDL_OVERRIDE;

    /// Print a message.
    /// \param message   The message.
    /// \param sev       The severity for the message.
    void print_message(IMessage const *message, IMessage::Severity sev);

private:
    // Copy constructor not implemented.
    Printer(Printer const &) MDL_DELETED_FUNCTION;
    // Assignment operator not implemented.
    Printer &operator=(Printer const &) MDL_DELETED_FUNCTION;

protected:
    /// The type printer.
    Type_printer<IOutput_stream, Printer, true> m_type_printer;

    /// The version for printing.
    unsigned m_version;

    /// The name of the module currently being printed, or NULL.
    char const *m_module_name;

    /// The symbol of the top-level constant whose initializer is currently being printed, or NULL.
    ISymbol const *m_current_constant;

    /// The current indentation depth;
    int m_indent;

    /// The replay of the comments of the module that is printed at the moment, NULL if the
    /// comments are not printed.
    Comment_replay *m_replay;

    /// The priority map
    int m_priority_map[IExpression::OK_LAST + 1];

    /// If set, allow color output
    bool m_color_output;

    /// if set, positions are shown.
    bool m_show_positions;

    /// if set, print all MDL language levels
    bool m_show_mdl_versions;

    /// If set, prints the resource table as comment.
    bool m_show_res_table;

    /// If set, prints the function hash table as comment.
    bool m_show_func_hashes;

    /// The colored output stream to write to.
    mi::base::Handle<IOutput_stream_colored> m_c_ostr;

    typedef stack<ISyntax_coloring::Syntax_elements>::Type Syntax_elements_stack;

    /// The color stack.
    Syntax_elements_stack m_color_stack;

    /// The quote string.
    char m_string_quote[16];

    bool m_in_module_name;
};

///
/// A printer that uses the semantic information of a module: names of definitions are printed with
/// their scope, resources with the names of the resource callback, and everything as the MDL version
/// of the module writes it.
///
/// Outside of print(IModule const *) the module must be set with set_module() before a type, value,
/// expression or any other entity is printed.
///
class Sema_printer : public Printer
{
public:
    typedef Printer Base;

    // The overrides below must not hide the other print() overloads of the base class.
    using Base::print;

    /// Constructor.
    ///
    /// \param alloc        the allocator
    /// \param ostr         the output stream
    /// \param resource_cb  the resource callback
    Sema_printer(
        IAllocator                      *alloc,
        IOutput_stream                  *ostr,
        IMDL_exporter_resource_callback *resource_cb)
    : Base(alloc, ostr)
    , m_sym_stack(Symbol_stack::container_type(get_allocator()))
    , m_resource_cb(resource_cb)
    , m_module(NULL)
    , m_global(NULL)
    , m_replace_auto(false)
    {
    }

    /// Prints a module.
    void print(IModule const *mod) MDL_FINAL;

    /// Print simple name.
    void print(ISimple_name const *name) MDL_FINAL;

    /// Print qualified name.
    void print(IQualified_name const *name) MDL_FINAL;

    /// Print type name.
    /// \param  name    The name to print.
    void print(IType_name const *name) MDL_FINAL;

    // Print enable_if annotation.
    void print(IAnnotation_enable_if const *anno) MDL_FINAL;

    /// Print annotation block.
    void print_anno_block(
        IAnnotation_block const *anno,
        char const              *prefix) MDL_FINAL;

    /// Print a type with current color.
    ///
    /// \param type  the type to print
    /// \param name  if type is a function type, print name instead of * if != NULL
    void print_type(
        IType const   *type,
        ISymbol const *name = NULL) MDL_FINAL;

    /// Print a type prefix (i.e. only the package name).
    ///
    /// \param e_type  the enum type to print
    void print_type_prefix(IType_enum const *e_type) MDL_FINAL;

    /// Returns true if a variable declaration of kind T v(a); can be rewritten as T v = a;
    virtual bool can_rewrite_constructor_init(IExpression const * init) MDL_FINAL;

    /// Prints a resource value.
    ///
    /// \param res   the resource value
    void print_resource(IValue_resource const *res) MDL_FINAL;

    /// Given a definition, prints its scope.
    ///
    /// \param def  the imported definition
    ///
    /// \return false if the scope is empty, true otherwise
    bool print_scope(IDefinition const *def);

    /// Prints a definition name.
    ///
    /// \param def              the definition
    /// \param enforce_simple   if true, only print the name itself, ignore scope
    /// \param no_color_change  do not change color
    /// \param only_package     print only the package, not the name
    void print_def_name(
        IDefinition const *def,
        bool              enforce_simple,
        bool              no_color_change,
        bool              only_package);

    /// Sets the module whose semantic information and MDL version are used to print entities
    /// outside of print(IModule const *).
    ///
    /// \param module  the module, must stay alive as long as the printer prints with it
    void set_module(IModule const *module);

    /// Set colors from another color table.
    ///
    /// \param table   a color table
    /// \param enable  true if color output is enabled, false otherwise
    void set_colors(Color_table const &table, bool enable);

private:
    typedef stack<ISymbol const *>::Type Symbol_stack;

    /// Temporary used symbol stack.
    Symbol_stack m_sym_stack;

    /// The resource callback.
    IMDL_exporter_resource_callback *m_resource_cb;

    /// The current module.
    Module const *m_module;

    /// The global scope of the current module.
    Scope const *m_global;

    /// If true, replace 'auto' by deduced type.
    bool m_replace_auto;
};

///
/// Implementation of the MDL module export.
///
class MDL_exporter MDL_FINAL : public Syntax_coloring<Allocator_interface_implement<IMDL_exporter> >
{
    typedef Syntax_coloring<Allocator_interface_implement<IMDL_exporter> > Base;
public:
    /// Export a module in MDL syntax to an output stream.
    ///
    /// \param stream       The output stream.
    /// \param module       The module to export.
    /// \param resource_cb  If non-NULL this resource callback is used to retrieve the name of
    ///                     resource values.
    void export_module(
        IOutput_stream                  *stream,
        IModule const                   *module,
        IMDL_exporter_resource_callback *resource_cb) MDL_FINAL;

    /// Enable color output.
    ///
    /// \param  enable   true if output should be colored.
    void enable_color(bool enable = true) MDL_FINAL;

public:
    /// Constructor.
    ///
    /// \param alloc   the allocator
    explicit MDL_exporter(IAllocator *alloc);

    /// Destructor.
    ~MDL_exporter() MDL_FINAL;

private:
    // Copy constructor not implemented.
    MDL_exporter(MDL_exporter const &) MDL_DELETED_FUNCTION;
    // Assignment operator not implemented.
    MDL_exporter &operator=(MDL_exporter const &) MDL_DELETED_FUNCTION;

private:
    /// The builder.
    Allocator_builder m_builder;

    /// True, if color output is enabled.
    bool m_color_output;
};

}  // mdl
}  // mi

#endif
