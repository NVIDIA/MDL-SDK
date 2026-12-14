/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef MDL_COMPILERCORE_MODULES_H
#define MDL_COMPILERCORE_MODULES_H 1

#include <mi/base/handle.h>
#include <mi/base/lock.h>
#include <mi/mdl/mdl_mdl.h>
#include <mi/mdl/mdl_streams.h>
#include <mi/mdl/mdl_modules.h>

#include "compilercore_cc_conf.h"
#include "compilercore_allocator.h"
#include "compilercore_comment.h"
#include "compilercore_memory_arena.h"
#include "compilercore_factories.h"
#include "compilercore_messages.h"
#include "compilercore_promotion.h"
#include "compilercore_symbols.h"
#include "compilercore_names.h"
#include "compilercore_def_table.h"

namespace mi {
namespace mdl {

class Analysis;
class Comment_run;
class Doc_comment_checker;
class Doc_comment_table;
class File_resolver;
class MDL;
class Module_serializer;
class Module_deserializer;
class IResource_restriction_handler;

namespace doc {
class Full_comment;
}

/// An interface that allows to modify cloned AST.
class IClone_modifier
{
public:
    /// Clone a reference expression.
    ///
    /// \param ref   the expression to clone
    virtual IExpression *clone_expr_reference(IExpression_reference const *ref) = 0;

    /// Clone a call expression.
    ///
    /// \param call  the expression to clone
    virtual IExpression *clone_expr_call(IExpression_call const *call) = 0;

    /// Clone a literal.
    ///
    /// \param lit  the literal to clone
    virtual IExpression *clone_literal(IExpression_literal const *lit) = 0;

    /// Clone a qualified name.
    ///
    /// \param name  the name to clone
    virtual IQualified_name *clone_name(IQualified_name const *qname) = 0;

    /// Adapt the position file name if necessary.
    ///
    /// \param expr  the expression whose position must be adapted
    virtual void adapt_position_owner(IExpression *expr) = 0;
};

/// Implementation of the semantic version.
class Semantic_version : public ISemantic_version {
public:
    /// Get the major version.
    int get_major() const MDL_FINAL;

    /// Get the minor version.
    int get_minor() const MDL_FINAL;

    /// Get the patch version.
    int get_patch() const MDL_FINAL;

    /// Get the pre-release string.
    char const *get_prerelease() const MDL_FINAL;

    // ------------------- non interface -------------------

    /// Compare for less or equal.
    bool operator<=(Semantic_version const &o) const;

public:
    /// Constructor.
    ///
    /// \param major       major number
    /// \param minor       minor number
    /// \param patch       patch number
    /// \param prerelease  optional pre-release
    ///
    /// \note Does not copy the prerelease string, this must be placed at a arena by the caller
    Semantic_version(
        int        major,
        int        minor,
        int        patch,
        char const *prerelease);

    /// Constructor.
    explicit Semantic_version(
        ISemantic_version const &ver);

private:
    int m_major;
    int m_minor;
    int m_patch;
    char const *m_prelease;
};

/// Implementation of a module.
class Module MDL_FINAL : public Allocator_interface_implement<IModule>
{
    typedef Allocator_interface_implement<IModule> Base;
    friend class Allocator_builder;
    friend class Analysis;
    friend class NT_analysis;
    friend class Expression_call;
    friend class MDL;

public:
    /// Special module property flags.
    enum Module_flags {
        MF_STANDARD     = 0,      ///< Standard flags.
        MF_IS_STDLIB    = 1 << 0, ///< This is a standard library module.
        MF_IS_BUILTIN   = 1 << 1, ///< This is the builtins module.
        MF_IS_OWNED     = 1 << 2, ///< This module is owned by the compiler.
        MF_IS_DEBUG     = 1 << 3, ///< This is the debug module.
        MF_IS_NATIVE    = 1 << 4, ///< This module is native.
        MF_IS_HASHED    = 1 << 5, ///< This module has function hashes.
        MF_IS_MDLE      = 1 << 6, ///< This is an MDLE module.
        MF_IS_FOREIGN   = 1 << 7, ///< This module is converted from a foreign language.
        MF_HAS_COMMENTS = 1 << 8, ///< The module has comments.
    };  // can be or'ed

    typedef set<Function_hash>::Type Function_hash_set;

    /// An archive version.
    class Archive_version {
    public:
        /// Constructor.
        Archive_version(
            char const              *archive_name,
            ISemantic_version const *version)
        : m_archive_name(archive_name)
        , m_version(*version)
        {
        }

        /// Get the archive name.
        char const *get_name() const { return m_archive_name; }

        /// Get the archive version.
        Semantic_version const &get_version() const { return m_version; }

    private:
        char const       *m_archive_name;
        Semantic_version m_version;
    };

    /// Helper POTS entry of the resource table.
    struct Resource_entry {
        //// Constructor.
        Resource_entry(
            char const           *url,
            char const           *filename,
            IType_resource const *type,
            bool                 exists)
        : m_url(url)
        , m_filename(filename)
        , m_type(type)
        , m_exists(exists)
        {
        }

    public:
        char const           *m_url;
        char const           *m_filename;
        IType_resource const *m_type;
        bool                 m_exists;
    };

public:
    /// Get the absolute name of the module.
    char const *get_name() const MDL_FINAL;

    /// Get the absolute name of the file from which the module was loaded.
    ///
    /// \returns    The absolute path of the file from which the module was loaded,
    ///             or null if no such file exists.
    char const *get_filename() const MDL_FINAL;

    /// Get the language version.
    ///
    /// \param[out] major  get the major version number
    /// \param[out] minor  get the minor version number
    void get_version(int &major, int &minor) const MDL_FINAL;

    /// Analyze the module.
    ///
    /// \param cache  if non-NULL, a cache of already loaded modules
    /// \param ctx    the thread context
    ///
    /// \returns      True if the module is valid and false otherwise.
    ///
    /// This runs the MDL compiler's semantical analysis on this module.
    bool analyze(
        IModule_cache   *cache,
        IThread_context *ctx) MDL_FINAL;

    /// Check if the module has been analyzed.
    bool is_analyzed() const MDL_FINAL;

    /// Check if the module contents are valid.
    bool is_valid() const MDL_FINAL;

    /// Get the number of imported modules.
    size_t get_import_count() const MDL_FINAL;

    /// Get the imported module at index.
    ///
    /// \param index        The index of the imported module.
    /// \returns            The imported Module.
    ///
    MDL_CHECK_RESULT Module const *get_import(size_t index) const MDL_FINAL;

    /// Get the number of exported definitions.
    ///
    /// \returns The number of exported definitions.
    ///
    size_t get_exported_definition_count() const MDL_FINAL;

    /// Get the exported definition at index.
    ///
    /// \param index    The index of the exported definition.
    /// \returns        The exported definition at index.
    ///
    Definition const *get_exported_definition(size_t index) const MDL_FINAL;

    /// Get the number of declarations.
    size_t get_declaration_count() const MDL_FINAL;

    /// Get the declaration at index.
    IDeclaration const *get_declaration(size_t index) const MDL_FINAL;

    /// Add a declaration.
    void add_declaration(IDeclaration const *decl) MDL_FINAL;

    /// Add an import at the end of all other imports or namespace aliases.
    void add_import(char const *name);

    /// Add a namespace alias at the end of all other namespace aliases.
    void add_namespace_alias(char const *alias_name, char const *namespace_name);

    /// Get the name factory.
    Name_factory *get_name_factory() const MDL_FINAL;

    /// Get the expression factory.
    Expression_factory *get_expression_factory() const MDL_FINAL;

    /// Get the statement factory.
    Statement_factory *get_statement_factory() const MDL_FINAL;

    /// Get the declaration factory.
    Declaration_factory *get_declaration_factory() const MDL_FINAL;

    /// Get the type factory.
    Type_factory *get_type_factory() const MDL_FINAL;

    /// Get the value factory.
    Value_factory *get_value_factory() const MDL_FINAL;

    /// Get the annotation factory.
    Annotation_factory *get_annotation_factory() const MDL_FINAL;

    /// Access messages.
    Messages const &access_messages() const MDL_FINAL;

    /// Get the absolute name of the module a definition belongs to.
    ///
    /// \param def  the definition
    ///
    /// \note  def must belong to this module, else this function returns NULL.
    char const *get_owner_module_name(IDefinition const *def) const MDL_FINAL;

    /// Get the module a definitions belongs to.
    ///
    /// \param def  the definition
    ///
    /// \return the owner module, refcount increased
    ///
    /// \note  def must belong to this module, else this function returns NULL
    Module const *get_owner_module(IDefinition const *def) const MDL_FINAL;

    /// Get the original definition (if imported from another module).
    ///
    /// \param def  the definition
    ///
    /// \return the original definition, owned by get_owner_module(def)
    ///
    /// \note  If def is originated by this module, the definite definition of def is returned
    ///        if available.
    Definition const *get_original_definition(IDefinition const *def) const MDL_FINAL;

    /// Get the the number of constructors of a given type.
    /// The type must exists in this module, or -1 will be returned.
    ///
    /// \param type  the type
    int get_type_constructor_count(IType const *type) const MDL_FINAL;

    /// Get the i'th constructor of a type or NULL.
    ///
    /// \param type   the type
    /// \param index  the index of the requested constructor
    Definition const *get_type_constructor(IType const *type, int index) const MDL_FINAL;

    /// Get the the number of conversion operators of a given type.
    /// The type must exists in this module, or -1 will be returned.
    ///
    /// \param type  the type
    int get_conversion_operator_count(IType const *type) const MDL_FINAL;

    /// Get the i'th conversion operator of a type or NULL.
    ///
    /// \param type   the type
    /// \param index  the index of the requested conversion operator
    Definition const *get_conversion_operator(
        IType const *type,
        int         index) const MDL_FINAL;

    /// Check if a given identifier is defined at global scope in this module.
    ///
    /// \param name  an unqualified MDL name
    ///
    /// \return true  if name names an entity in the module as analyzed during
    ///               the last call to analyze()
    ///         false otherwise
    bool is_name_defined(char const *name) const MDL_FINAL;

    /// Get the number of builtin definitions.
    ///
    /// \returns The number of builtin definitions if this is the builtin module, else 0.
    size_t get_builtin_definition_count() const MDL_FINAL;

    /// Get the builtin definition at index.
    ///
    /// \param index    The index of the builtin definition.
    /// \returns        The exported definition at index.
    IDefinition const *get_builtin_definition(size_t index) const MDL_FINAL;

    /// Returns true if this is a module from the standard library.
    bool is_stdlib() const MDL_FINAL;

    /// Returns true if this is a module is the one and only builtins module.
    bool is_builtins() const MDL_FINAL;

    /// Returns true if this is an MDLE module.
    bool is_mdle() const MDL_FINAL;

    /// Returns the amount of used memory by this module.
    size_t get_memory_size() const MDL_FINAL;

    /// Drop all import entries.
    void drop_import_entries() const MDL_FINAL;

    /// Restore all import entries using a module cache.
    ///
    /// \param cache  A module cache used to restore all import entries.
    ///
    /// \returns true on success, false if at least one import was not restored.
    ///
    /// \note Note that modules with missing import entries cannot be compiled.
    bool restore_import_entries(IModule_cache *cache) const MDL_FINAL;

    /// Lookup a function definition given by its name and an array of (positional) parameter
    /// types. Apply overload rules.
    ///
    /// \param func_name              the name of the function
    /// \param param_type_names       the parameter type names
    /// \param num_param_type_names   the number of parameter type names
    ///
    /// \return the found overload set if there is at least one match, NULL otherwise
    IOverload_result_set const *find_overload_by_signature(
        char const         *func_name,
        char const * const param_type_names[],
        size_t             num_param_type_names) const MDL_FINAL;

    /// Returns the mangled MDL name of a definition that is owned by the current module
    /// if one exists.
    ///
    /// \param def      a definition
    /// \param context  a thread context
    ///
    /// This method is thread safe, if every thread uses its own thread context object.
    /// A name mangling scheme similar to the Itanium C++ name mangling is used.
    char const *mangle_mdl_name(
        IDefinition const *def,
        IThread_context   *context) const MDL_FINAL;

    /// Returns the mangled DAG name of a definition that is owned by the current module
    /// if one exists.
    ///
    /// \param def      a definition
    /// \param context  a thread context
    ///
    /// This method is thread safe, if every thread uses its own thread context object.
    /// The simple name mangling of the MDL DAG backend is used.
    char const *mangle_dag_name(
        IDefinition const *def,
        IThread_context   *context) const MDL_FINAL;

    /// Find a type defined at global scope of this module given by its name.
    ///
    /// \param name  the name of the type
    ///
    /// \return The type if the type was defined in this module, NULL otherwise.
    IType const *find_type(
        char const *name) const MDL_FINAL;

    /// Lookup an exact annotation definition given by its name and an array of of all (positional
    /// parameter types.
    ///
    /// \param anno_name              the name of the annotation
    /// \param param_type_names       the parameter type names
    /// \param num_param_type_names   the number of parameter type names
    ///
    /// \return the definition of the function if there is exactly one match, NULL otherwise
    ///
    /// \note This method currently does not support the lookup of annotations with deferred size
    ///       parameters.
    IDefinition const *find_annotation(
        char const         *anno_name,
        char const * const param_type_names[],
        size_t             num_param_type_names) const MDL_FINAL;

    /// Lookup an annotation definition given by its name and an array of (positional) parameter
    /// types. Apply overload rules.
    ///
    /// \param anno_name              the name of the annotation
    /// \param param_type_names       the parameter type names
    /// \param num_param_type_names   the number of parameter type names
    ///
    /// \return the found overload set if there is at least one match, NULL otherwise
    IOverload_result_set const *find_annotation_by_signature(
        char const         *anno_name,
        char const * const param_type_names[],
        size_t             num_param_type_names) const MDL_FINAL;

    /// Get the module declaration of this module if any.
    ///
    /// \return the module declaration or NULL if there was none.
    IDeclaration_module const *get_module_declaration() const MDL_FINAL;

    /// Get the semantic version of this module if one was set.
    ISemantic_version const *get_semantic_version() const MDL_FINAL;

    /// Get the number of referenced resources in this module.
    size_t get_referenced_resources_count() const MDL_FINAL;

    /// Get the absolute URL of the i'th referenced resource.
    ///
    /// \param i  the index of the referenced resource
    char const *get_referenced_resource_url(size_t i) const MDL_FINAL;

    /// Get the type of the i'th referenced resource.
    ///
    /// \param i  the index of the referenced resource
    IType_resource const *get_referenced_resource_type(size_t i) const MDL_FINAL;

    /// Get the exists flag of the i'th referenced resource.
    ///
    /// \param i  the index of the referenced resource
    bool get_referenced_resource_exists(size_t i) const MDL_FINAL;

    /// Get the OS-specific filename of the i'th referenced resource if any.
    ///
    /// \param i  the index of the referenced resource
    ///
    /// \note This file name is OS and machine specific, hence it is not serialized
    ///       and set to NULL after deserialisation.
    ///
    /// \return The OS-specific file name of NULL f the name is not known.
    char const *get_referenced_resource_file_name(size_t i) const MDL_FINAL;

    /// Returns true if this module supports function hashes.
    bool has_function_hashes() const MDL_FINAL;

    /// Get the function hash for a given function definition if any.
    ///
    /// \param def  the function definition (must be owned by this module)
    Function_hash const *get_function_hash(IDefinition const *def) const MDL_FINAL;

    // --------------------------- non interface methods ---------------------------

    /// Set the absolute name of the file from which the module was loaded.
    ///
    /// \param  name    The absolute path of the file from which the module was loaded.
    void set_filename(char const *name);

    /// Get the original definition (if imported from another module).
    ///
    /// \param[in]  def    the definition
    /// \param[out] owner  if def was imported, the owner module (refcount NOT increased)
    ///
    /// \return the original definition, owned by get_owner_module(def)
    ///
    /// \note  If def is originated by this module, the definite definition of def is returned
    ///        if available.
    Definition const *get_original_definition(
        IDefinition const *def,
        Module const      *&owner) const;

    /// Returns true if this is a native module.
    bool is_native() const {
        return m_is_native;
    }

    /// Returns true if this module has comments.
    ///
    /// If true, the comments were collected while the module was parsed, and are available
    /// via get_comment_count() and get_comment(). If false, the comments were not collected,
    /// so there are none available, even if the source text contains comments.
    bool has_comments() const {
        return m_has_comments;
    }

    /// Get the number of comments of this module.
    size_t get_comment_count() const;

    /// Get the comment at the given index. The comments are in source order. The text of the
    /// comment is zero terminated and owned by the module.
    ///
    /// \param index  the index of the comment
    ///
    /// \return the comment at the given index or NULL if index is out of range
    Comment const *get_comment(size_t index) const;

    /// Add a comment to this module. Must be called in source order, only while the module
    /// is parsed and only if has_comments() is true.
    ///
    /// \param comment  the comment to add, its text is copied to the module
    void add_comment(Comment const &comment);

    /// Parse and check the documentation comments of all top-level declarations of this module.
    ///
    /// The comment of a declaration is found by its position (see Doc_comment_table for the
    /// rules) and attached to the definitions that the declaration introduces, a constant
    /// declaration with several names documents all of them. The problems of a comment are
    /// reported as warnings of the message class 'D' to the messages of this module: the problems
    /// of its text, and what the comment says about the declaration (see Doc_comment_checker).
    ///
    /// A function or a material can have a prototype and a definition, each is a declaration with
    /// its own definition (see IDefinition::get_prototype_declaration()). The comment of the
    /// definition is the one that counts. If only the prototype has a comment, the definition gets
    /// it. If both have a comment, the one of the prototype is ignored, this is reported.
    ///
    /// Must be called exactly once, by the compiler, when the module was parsed and analyzed and
    /// before it is handed out. Afterwards the module does not change anymore. Does nothing if the
    /// module has no comments (see has_comments()).
    void parse_doc_comments();

    /// Get the documentation comment of a definition of this module.
    ///
    /// The comments were parsed when the module was loaded, see parse_doc_comments(). This only
    /// looks the result up, the module is not changed, so the method can be called by several
    /// threads at the same time. The tree is owned by the module.
    ///
    /// \param definition  a definition of this module, introduced by a top-level declaration, or
    ///                    the definition of a field of a struct or a value of an enum
    ///
    /// \return the parsed comment, or NULL if the module has no comments (see has_comments()), the
    ///         definition has no documentation comment, or the comment is not a Doxygen comment
    doc::Full_comment const *get_doc_comment(Definition const *definition) const;

    /// Get the documentation comment of the module declaration of this module.
    ///
    /// The module declaration has no definition, so it cannot be asked for with
    /// get_doc_comment(). Otherwise like get_doc_comment().
    ///
    /// \return the parsed comment, or NULL if the module has no comments (see has_comments()), has
    ///         no module declaration, or the declaration has no documentation comment
    doc::Full_comment const *get_module_doc_comment() const;

    /// Returns true if this is a owned module (by the compiler).
    bool is_compiler_owned() const {
        return m_is_compiler_owned;
    }

    /// Get the owner file name of the message list.
    char const *get_msg_name() const;

    /// Set the owner file name of the message list.
    void set_msg_name(char const *msg_name);

    /// Get the name of the module as a qualified name.
    IQualified_name const *get_qualified_name() const;

    /// Get the language version.
    IMDL::MDL_version get_version() const { return m_mdl_version; }

    /// Convert a MDL version into major, minor pair.
    ///
    /// \param[in] version  the MDL version
    /// \param[out] major   the major version
    /// \param[out] minor   the minor version
    static void get_version(IMDL::MDL_version version, int &major, int &minor);

    /// Set the language version if possible.
    ///
    /// \param major                desired major version
    /// \param minor                desired minor version
    /// \param enable_mdl_next      if true, allow features from next MDL version
    /// \param enable_experimental  if true, enable experimental MDL features
    ///
    /// \return true on success, false on error
    bool set_version(
        int  major,
        int  minor,
        bool enable_mdl_next,
        bool enable_experimental);

    /// Get the position of the version statement "mdl X.Y;", from the "mdl" to the ';'.
    ///
    /// A comment that begins in front of it is a header comment of the module. The position is
    /// invalid if it is not known, for example if the module was not loaded from a source.
    Position const &get_version_statement_position() const {
        return m_version_statement_position;
    }

    /// Set the position of the version statement. Must be called only while the module is
    /// parsed.
    ///
    /// \param position  the position of the statement
    void set_version_statement_position(Position const &position);

    /// Access messages.
    Messages_impl &access_messages_impl();

    /// Access messages.
    Messages_impl const &access_messages_impl() const;

    /// Get the symbol table of this module.
    Symbol_table &get_symbol_table() { return m_sym_tab; }

    /// Get the symbol table of this module.
    Symbol_table const &get_symbol_table() const { return m_sym_tab; }

    /// Get the definition table of this module.
    Definition_table &get_definition_table() { return m_def_tab; }

    /// Get the definition table of this module.
    Definition_table const &get_definition_table() const { return m_def_tab; }

    /// Get the module symbol for a foreign symbol if it exists.
    ///
    /// \param sym  the symbol to lookup
    ///
    /// \return the module's own symbol or NULL if the name
    ///         is not defined in this module.
    /// \note   in contrast to \see import_symbol() a new symbol is not
    ///         created if it does not exists.
    const ISymbol *lookup_symbol(const ISymbol *sym) const;

    /// Import a symbol from another module.
    ///
    /// \param sym  the symbol to import
    ///
    /// \return The module's symbol for the given name.
    ///         Creates one if none exist.
    /// \see    lookup_symbol()
    const ISymbol *import_symbol(const ISymbol *sym);

    /// Import a type from another module.
    ///
    /// \param type  the type to import
    const IType *import_type(const IType *type);

    /// Import a struct category from another module.
    ///
    /// \param cat  the struct category to import
    IStruct_category const *import_struct_category(IStruct_category const *cat);

    /// Import a value from another module.
    ///
    /// \param value  the value to import
    IValue const *import_value(IValue const *value) const;

    /// Import a position from another module.
    ///
    /// \param pos  the position to import
    Position *import_position(const Position *pos);

    /// Register a module to be imported into this module.
    ///
    /// \param[in]  cache    the module cache
    /// \param[in]  imp_mod  the module to import
    /// \param[out] first    if non-NULL, will be set to TRUE if this is the first time imp_mod
    ///                      was registered
    ///
    /// \return the import index of imp_mod
    size_t register_import(
        IModule_cache *cache,
        Module const  *imp_mod,
        bool          *first = NULL);

    /// Register a module to be imported into this module lazy.
    ///
    /// \param abs_name   the absolute name of the module to import
    /// \param fname      the file name of the module to import
    /// \param is_stdlib  this is a standard library module
    ///
    /// \return the import index of this module
    size_t register_import(char const *abs_name, char const *fname, bool is_stdlib);

    /// Register an exported entity.
    ///
    /// \param def  the definition of the exported entity
    void register_exported(Definition const *def);

    /// Get the unique id of this module.
    size_t get_unique_id() const { return m_unique_id; }

    /// Set the analyzed and valid states.
    ///
    /// \param is_valid   true if the module is error free, false otherwise
    void set_analyze_result(bool is_valid) { m_is_analyzed = true; m_is_valid = is_valid; }

    /// Allocate initializers for a function definition.
    ///
    /// \param def  the definition
    /// \param num  number of needed initializers
    void allocate_initializers(Definition *def, size_t num);

    /// Clone the given expression.
    ///
    /// \param expr      the expression to clone
    /// \param modifier  an optional clone modifier, may be NULL
    MDL_CHECK_RESULT IExpression *clone_expr(
        IExpression const *expr,
        IClone_modifier   *modifier);

    /// Clone the given argument.
    ///
    /// \param arg       the argument to clone
    /// \param modifier  an optional clone modifier, may be NULL
    MDL_CHECK_RESULT IArgument const *clone_arg(
        IArgument const *arg,
        IClone_modifier *modifier);

    /// Clone the given type name.
    ///
    /// \param type_name  the type name to clone
    /// \param modifier   an optional clone modifier, may be NULL
    MDL_CHECK_RESULT IType_name *clone_name(
        IType_name const *type_name,
        IClone_modifier  *modifier);

    /// Clone the given simple name.
    ///
    /// \param sname  the name to clone
    MDL_CHECK_RESULT ISimple_name const *clone_name(
        ISimple_name const *sname);

    /// Clone the given qualified name.
    ///
    /// \param qname  the qualified name
    /// \param modifier   an optional clone modifier, may be NULL
    MDL_CHECK_RESULT IQualified_name *clone_name(
        IQualified_name const *qname,
        IClone_modifier       *modifier);

    /// Clone the given parameter.
    ///
    /// \param param      the parameter to clone
    /// \param clone_init if true, the init expression is cloned
    /// \param clone_anno if true, the annotations are cloned
    /// \param modifier   an optional clone modifier, may be NULL
    MDL_CHECK_RESULT IParameter const *clone_param(
        IParameter const   *param,
        bool               clone_init,
        bool               clone_anno,
        IClone_modifier    *modifier);

    /// Clone the given variable declaration.
    ///
    /// \param decl       the variable declaration to clone
    /// \param modifier   an optional clone modifier, may be NULL
    MDL_CHECK_RESULT IDeclaration *clone_decl(
        IDeclaration_variable const *decl,
        IClone_modifier             *modifier);

    /// Clone the given annotation block.
    ///
    /// \param anno_block the annotation block to clone
    /// \param modifier   an optional clone modifier, may be NULL
    MDL_CHECK_RESULT IAnnotation_block *clone_annotation_block(
        IAnnotation_block const *anno_block,
        IClone_modifier         *modifier);

    /// Clone the given annotation.
    ///
    /// \param anno       the annotation to clone
    /// \param modifier   an optional clone modifier, may be NULL
    MDL_CHECK_RESULT IAnnotation *clone_annotation(
        IAnnotation const *anno,
        IClone_modifier   *modifier);

    /// Get the first constructor of a given type.
    /// The type must exists in this module, or NULL will be returned.
    ///
    /// \param type  the type
    Definition const *get_first_constructor(IType const *type) const;

    /// Get the next constructor of a type or NULL.
    ///
    /// \param constr_def  a previous constructor definition
    Definition const *get_next_constructor(Definition const *constr_def) const;

    /// Get the first conversion operator of a given type.
    /// The type must exists in this module, or NULL will be returned.
    ///
    /// \param type  the type
    Definition const *get_first_conversion_operator(IType const *type) const;

    /// Get the next conversion operator of a type or NULL.
    ///
    /// \param op_def  a previous conversion operator definition
    Definition const *get_next_conversion_operator(Definition const *op_def) const;

    /// Get the elemental constructor of a given type.
    /// The type must exists in this module, or NULL will be returned.
    ///
    /// \param type  the type
    Definition const *get_elemental_constructor(IType const *type) const;

    /// Return the filename of an imported module.
    ///
    /// \param mod_id  the module ID of the searched module
    char const *get_import_fname(size_t mod_id) const;

    /// Return the value create by a const default constructor of a type.
    ///
    /// \param factory  the factory to create the value
    /// \param type     the type of the value (must be owned by this module)
    IValue const *create_default_value(
        IValue_factory *factory,
        IType const    *type) const;

    /// Replace the global declarations by new collection.
    ///
    /// \param decls  array of new declarations
    /// \param len    length of decls
    void replace_declarations(IDeclaration const * const decls[], size_t len);

    /// Get the imported definition for an outside definition if it is imported.
    ///
    /// \param def   the definition
    ///
    /// \return If def is imported in this module, return its imported definition.
    ///         If def is from this module, returns def itself.
    ///         In all other cases returns NULL.
    Definition const *find_imported_definition(Definition const *def) const;

    /// Get the imported definition for an outside type if it is imported.
    ///
    /// \param type   the type
    ///
    /// \return If type is imported in this module, return its imported definition.
    ///         If type is from this module, returns def itself.
    ///         In all other cases returns NULL.
    Definition const *find_imported_type_definition(IType const *type) const;

    /// Get the module for a given module id.
    ///
    /// \param id      the ID of the module
    /// \param direct  is set to true if this module already imports the searched module
    ///
    /// \note: The module must be either directly or indirectly imported by the current module
    ///        (or it must be a standard module).
    ///        Does NOT increase the module reference count!
    Module const *find_imported_module(size_t id, bool &direct) const;

    /// Get the module for a given module name.
    ///
    /// \param absname  the absolute name of the module
    /// \param direct   is set to true if this module already imports the searched module
    ///
    /// \note: The module must be either directly or indirectly imported by the current module
    ///        (or it must be a standard module).
    ///        Does NOT increase the module reference count!
    Module const *find_imported_module(char const *absname, bool &direct) const;

    /// Add an auto-import.
    ///
    /// \param import  the import declaration to add
    void add_auto_import(IDeclaration_import const *import);

    /// Find the definition of a standard library entity.
    ///
    /// \param mod_name  the name of the stdlib module
    /// \param sym       the name of the entity to lookup
    ///
    /// \return the definition or NULL if this symbol was not found
    ///
    /// \note  The returned definition is owned by its original module
    ///        even if it is already imported into the current one!
    Definition const *find_stdlib_symbol(
        char const    *mod_name,
        ISymbol const *sym) const;

    /// Create a literal or a scoped literal from a value.
    ///
    /// \param value  The literal value.
    /// \param pos    If non-NULL, the position for the literal.
    ///
    /// \return The newly created literal.
    IExpression_literal *create_literal(IValue const *value, Position const *pos);

    /// Lookup the original definition on an imported one.
    ///
    /// \param def  the imported definition
    ///
    /// \return the original definition
    Definition const *lookup_original_definition(Definition const *def) const;

    /// Insert a constant declaration after all other constant declarations.
    void insert_constant_declaration(IDeclaration_constant *decl);

    /// Find the definition of a signature.
    ///
    /// \param signature         a (function or annotation) signature
    /// \param only_exported     if true, only exported entities are found, else
    ///                          local ones are allowed
    /// \param find_function     find function or annotation?
    IDefinition const *find_signature(
        char const *signature,
        bool       only_exported,
        bool       find_function = true) const;

    /// Check if the given definition is owned by this module.
    bool is_owner(IDefinition const *def) const;

private:
    /// Find the definition of a signature (internal implementation).
    ///
    /// \param signature         a (function or annotation) signature
    Definition const *find_signature_impl(
        char const *signature) const;

public:
    /// Find the definition of a signature of a standard library function.
    ///
    /// \param module_name  the absolute name of a standard library module
    /// \param signature    a (function) signature
    IDefinition const *find_stdlib_signature(
        char const *module_name,
        char const *signature) const;

    /// Mark the module as deprecated.
    ///
    /// \param msg  if non-null, an optional deprecation message
    void mark_deprecated(IValue_string const *msg);

    /// Get the deprecated message for the module if any.
    ///
    /// \return the message or NULL if no message was set
    bool is_deprecated(IValue_string const *&msg) const;

    /// Set a deprecated message for a given definition.
    ///
    /// \param def  the definition, NULL if message regards to the whole module
    /// \param msg  the message
    void set_deprecated_message(Definition const *def, IValue_string const *msg);

    /// Get the deprecated message for a given definition if any.
    ///
    /// \param def  the definition
    ///
    /// \return the message or NULL if no message was set
    IValue_string const *get_deprecated_message(Definition const *def) const;

    /// Find function overloads.
    void find_overload(Definition const *def, IType const *param_types[], size_t num_params);

    /// Returns true if this is the debug module.
    bool is_debug() const { return m_is_debug; }

    /// Fix the state namespace after the deserialization.
    void fix_state_import_after_deserialization();

    /// Serialize this module.
    ///
    /// \param serializer  the module serializer
    void serialize(Module_serializer &serializer) const;

    /// Check that owned imports match the builtin version after deserialization.
    void check_owned_imports();

    /// Deserialize a module.
    ///
    /// \param deserializer  the module deserializer
    ///
    /// \return the deserialized module
    static Module const *deserialize(Module_deserializer &deserializer);

    /// Get the MDL version of this module.
    IMDL::MDL_version get_mdl_version() const { return m_mdl_version; }

    /// Get the compiler of this module.
    ///
    /// \return the compiler, refcount increased
    MDL_CHECK_RESULT MDL *get_compiler() const;

    /// Enter a new semantic version for given module.
    ///
    /// \param major       the major version
    /// \param minor       the minor version
    /// \param patch       the patch version
    /// \param prerelease  the pre-release string
    bool set_semantic_version(
        int            major,
        int            minor,
        int            patch,
        char const     *prelease);

    /// Set the module info from an archive manifest.
    void set_archive_info(
        IArchive_manifest const *manifest);

    /// Get the owner archive version if any.
    Archive_version const *get_owner_archive_version() const;

    /// Get the number of archive dependencies.
    size_t get_archive_dependencies_count() const;

    /// Get the i'th archive dependency.
    Archive_version const *get_archive_dependency(size_t i) const;

    /// Add a new resource entry.
    ///
    /// \param url         an absolute MDL url
    /// \param file_name   the OS specific file name of the url
    /// \param type        the type of the resource
    /// \param exists      if FALSE, the resource does not exists
    void add_resource_entry(
        char const           *url,
        char const           *file_name,
        IType_resource const *type,
        bool                 exists);


    /// Clear all function hashes.
    void clear_function_hashes() { m_func_hashes.clear(); }

    /// Add a function hash.
    void add_function_hash(IDefinition const *def, IModule::Function_hash const &hash) {
        m_func_hashes[def] = hash;
    }

    /// Get all known function hashes.
    ///
    /// \param[out]  a set that will be filled with all hashes
    void get_all_function_hashes(Function_hash_set &hashes) const;

private:
    class Import_entry {
    public:
        /// Constructor.
        ///
        /// \param id        the unique ID of the module to import
        /// \param mod       the module, the entry does NOT take ownership
        /// \param fname     the file name of the module
        /// \param abs_name  the absolute name of the module
        Import_entry(
            size_t       id,
            Module const *mod,
            char const   *fname,
            char const   *abs_name)
        : id(id)
        , h_mod(mod, mi::base::DUP_INTERFACE)
        , f_name(fname)
        , abs_name(abs_name)
        , m_refcnt(1)
        , is_stdlib(mod->is_stdlib())
        {
        }

        /// Constructor of a weak entry.
        ///
        /// \param fname     the file name of the module
        /// \param abs_name  the absolute name of the module
        Import_entry(char const *fname, char const *abs_name, bool is_stdlib)
        : id(0)
        , h_mod()
        , f_name(fname)
        , abs_name(abs_name)
        , m_refcnt(0)
        , is_stdlib(is_stdlib)
        {
        }

        /// Get the unique id of the imported module.
        size_t get_id() const { return id; }

        /// Get the module handle, not retained.
        ///
        /// \note Does NOT increase the reference count of the returned
        ///       module, do NOT decrease it just because of this call.
        Module const *get_module() const { return h_mod.get(); }

        /// Get the module handle, not retained.
        ///
        /// \note Does NOT increase the reference count of the returned
        ///       module, do NOT decrease it just because of this call.
        Module const *lock_module(mi::base::Lock &lock) const {
            if (is_stdlib) {
                return h_mod.get();
            }
            mi::base::Lock::Block block(&lock);

            Module const *mod = h_mod.get();
            if (mod != NULL) {
                ++m_refcnt;
            }
            return mod;
        }

        /// Get the file name of this module.
        char const *get_file_name() const { return f_name; }

        /// Get the absolute module name of this module.
        char const *get_absolute_name() const { return abs_name; }

        /// Drop the imported module from this entry.
        Uint32 drop_module(mi::base::Lock &lock) {
            if (!is_stdlib) {
                mi::base::Lock::Block block(&lock);

                Uint32 refcount = --m_refcnt;
                if (refcount == 0) {
                    h_mod.reset();
                    id = 0;
                }
                return refcount;
            }
            return 1;
        }

        /// Re-enter a module.
        void enter_module(mi::base::Lock &lock, Module const *mod) {
            mi::base::Lock::Block block(&lock);

            ++m_refcnt;
            h_mod = mi::base::make_handle_dup(mod);
            id    = mod->get_unique_id();
        }

    private:
        size_t                         id;       ///< The unique id of the imported module.
        mi::base::Handle<Module const> h_mod;    ///< The module itself.
        char const *                   f_name;   ///< The file name of this module.
        char const *                   abs_name; ///< The absolute name of this module.
        mutable mi::base::Atom32       m_refcnt; ///< The weak reference count.
        bool                           is_stdlib;///< True, if this is a standard lib entry.
    };

    friend size_t dynamic_memory_consumption(Import_entry const &s);
    friend bool   has_dynamic_memory_consumption(Import_entry const &s);

    typedef vector<Import_entry>::Type Import_vector;

private:
    /// Set the absolute name of the module.
    ///
    /// \param  name    The absolute name of the module in MDL notation.
    void set_name(char const *name);

    /// Get the import entry for a given import index.
    ///
    /// \param idx  the import index
    ///
    /// \returns the import entry, NULL if idx is out of range.
    MDL_CHECK_RESULT Import_entry const *get_import_entry(size_t idx) const;

    /// Get the import index plus 1 for a given (already imported) module.
    ///
    /// \param mod  the imported module
    ///
    /// \returns the import index plus 1, or 0 if mod is not part of the import table.
    size_t get_import_index(Module const *mod) const;

public:
    /// Get the import index plus 1 for a given (already imported) module.
    ///
    /// \param abs_name  the absolute module name of the imported module
    ///
    /// \returns the import index plus 1, or 0 if abs_name is not part of the import table.
    size_t get_import_index(char const *abs_name) const;

    /// Create an integer literal.
    ///
    /// \param v  the integer value
    IExpression_literal const *create_int_literal(int v);

    /// Create an int2 literal.
    ///
    /// \param v  the integer value for both components, i.e. returns int2(v, v)
    IExpression_literal const *create_int2_literal(int v);

    /// Create a float literal.
    ///
    /// \param v  the float value
    IExpression_literal const *create_float_literal(float v);

    /// Create an (RGB) color(v) literal.
    ///
    /// \param v  the value, set to all RGB channels
    IExpression_literal const *create_color_literal(float v);

    // Create a string literal.
    ///
    /// \param v  the value
    IExpression_literal const *create_string_literal(char const *v);

private:
    /// Get the unique id of the original owner module of a definition.
    ///
    /// \param def  the definition, must be owned by this module
    ///
    /// \returns the unique ID of the module where a (possible imported) definition
    ///          was defined originally
    size_t get_original_owner_id(Definition const *def) const;

    /// Find the import entry for a given module ID.
    ///
    /// \param id  the module ID
    ///
    /// \returns the import entry if the module with ID id is imported, NULL otherwise.
    Import_entry const *find_import_entry(size_t module_id) const;

    /// Find the import entry for a given module name.
    ///
    /// \param absname  the absolute module name
    ///
    /// \returns the import entry if the module with name id is imported, NULL otherwise.
    Import_entry const *find_import_entry(char const *absname) const;

    /// Creates a qualified name from a C-string.
    IQualified_name *qname_from_cstring(char const *name);

    /// Serialize the AST of this module.
    ///
    /// \param serializer  the module serializer
    void serialize_ast(Module_serializer &serializer) const;

    /// Deserialize the AST of this module.
    ///
    /// \param deserializer  the module deserializer
    void deserialize_ast(Module_deserializer &deserializer);

    /// Serialize the comments of this module. Nothing is written for the trees of the
    /// documentation comments, they are derived data and built again after deserialization.
    ///
    /// \param serializer  the module serializer
    void serialize_comments(Module_serializer &serializer) const;

    /// Deserialize the comments of this module, see serialize_comments().
    ///
    /// \param deserializer  the module deserializer
    void deserialize_comments(Module_deserializer &deserializer);

    /// Parse the documentation comments of all top-level declarations, the work of
    /// parse_doc_comments().
    ///
    /// \param messages  receives the warnings about the comments
    void build_doc_comments(Messages_impl &messages);

    /// Parse the comments of a run, the work of build_doc_comments().
    ///
    /// \param run       a run of comments of this module
    /// \param messages  receives the warnings of the parser
    ///
    /// \return the parsed comment, or NULL if it is not a Doxygen comment
    doc::Full_comment const *parse_doc_comment_run(
        Comment_run const &run,
        Messages_impl     &messages);

    /// Parse and check the documentation comments of the members of a struct or an enum
    /// declaration and remember them for the definitions of the members, the work of
    /// build_doc_comments(). Does nothing for any other declaration.
    ///
    /// \param declaration  a top-level declaration of this module
    /// \param table        tells which comments document the members
    /// \param checker      checks a comment
    /// \param messages     receives the warnings about the comments
    void build_member_doc_comments(
        IDeclaration const        &declaration,
        Doc_comment_table const   &table,
        Doc_comment_checker const &checker,
        Messages_impl             &messages);

    /// Get the module for a given module id.
    ///
    /// \param id      the ID of the module
    /// \param direct  is set to true if this module already imports the searched module
    ///
    /// \note: The module must be either directly or indirectly imported by the current module.
    Module const *do_find_imported_module(size_t id, bool &direct) const;

    /// Get the module for a given module name.
    ///
    /// \param absname  the absolute name of the module
    /// \param direct   is set to true if this module already imports the searched module
    ///
    /// \note: The module must be either directly or indirectly imported by the current module.
    Module const *do_find_imported_module(char const *absname, bool &direct) const;


    /// Helper function to parse definition and the parameter types from a signature.
    Definition const *parse_annotation_params(
        char const                  *anno_name,
        char const * const          param_type_names[],
        int                         num_param_type_names,
        vector<IType const *>::Type &arg_types) const;

    /// Check all referenced resources by this module for restrictions.
    ///
    /// \param ana           the calling analysis
    /// \param res_resolver  the file resolver used to resolve resources
    /// \param rrh           the resource restriction handler
    void check_referenced_resources(
        Analysis                      &ana,
        File_resolver                 &res_resolver,
        IResource_restriction_handler &rrh);

private:
    /// Constructor.
    ///
    /// \param alloc        the allocator
    /// \param compiler     the compiler that creates this module
    /// \param unique_id    the unique id for this module, assigned by the compiler
    /// \param module_name  the name of the module
    /// \param file_name    the file name of the module
    /// \param version      the MDL language level of this module
    /// \param flags        Module property flags
    explicit Module(
        IAllocator        *alloc,
        MDL               *compiler,
        size_t            unique_id,
        char const        *module_name,
        char const        *file_name,
        IMDL::MDL_version version,
        unsigned          flags);

    /// Destructor.
    ~Module() MDL_FINAL;

private:
    // non copyable
    Module(Module const &) MDL_DELETED_FUNCTION;
    Module &operator=(Module const &) MDL_DELETED_FUNCTION;

private:
    /// The memory arena of this module, use to allocate all elements of this module.
    Memory_arena m_arena;

    /// The compiler interface that "owns" this module.
    MDL *m_compiler;

    /// An unique number for this module in (unique across all modules of the same compiler).
    const size_t m_unique_id;

    /// The absolute name of the module.
    char const *m_absname;

    /// The name of the file from which the module was loaded.
    char const *m_filename;

    /// The name of the module as a qualified name (deprecated).
    IQualified_name const *m_qual_name;

    /// Set if this module was analyzed.
    bool m_is_analyzed;

    /// Set if this module is valid.
    bool m_is_valid;

    /// Set if this module is a module from the standard library.
    bool m_is_stdlib;

    /// Set if this module is the one and only builtins module.
    bool m_is_builtins;

    /// Set if this is an MDLE module.
    bool m_is_mdle;

    /// Set if this module is native.
    bool m_is_native;

    /// Set if this module is a owned by the compiler.
    bool m_is_compiler_owned;

    /// Set if this module is only visible in debug configuration.
    bool m_is_debug;

    /// Set if this module has function hashes.
    bool m_is_hashed;

    /// Set if this module has comments.
    bool m_has_comments;

    /// Set if this module is deprecated.
    bool m_is_deprecated;

    /// The semantic version if any.
    Semantic_version const *m_sema_version;

    /// The MDL language version.
    IMDL::MDL_version m_mdl_version;

    /// The compiler Messages of this module.
    Messages_impl m_msg_list;

    /// The symbol table of this module.
    Symbol_table m_sym_tab;

    /// The name factory of this module.
    mutable Name_factory m_name_factory;

    /// The declaration factory of this module.
    mutable Declaration_factory m_decl_factory;

    /// The expression factory of this module.
    mutable Expression_factory m_expr_factory;

    /// The statement factory of this module.
    mutable Statement_factory m_stmt_factory;

    /// The type factory of this module.
    mutable Type_factory m_type_factory;

    /// The value factory of this module.
    mutable Value_factory m_value_factory;

    /// The annotation factory of this module.
    mutable Annotation_factory m_anno_factory;

    /// The definition table of this module;
    Definition_table m_def_tab;

    /// The type of vectors of declarations.
    typedef Arena_vector<IDeclaration const *>::Type Declaration_vector;

    /// The vector of declarations.
    Declaration_vector m_declarations;

    /// The vector of all imported other modules.
    mutable Import_vector m_imported_modules;

    typedef vector<Definition const *>::Type Export_vector;

    /// The vector of all exported definitions of the module.
    Export_vector m_exported_definitions;

    /// If vector of all builtins, if this is the ::std module.
    Export_vector m_builtin_definitions;

    // ----- Comments -----
    typedef vector<Comment>::Type Comment_vector;

    /// The comments of the module in source order, only filled if m_has_comments is set.
    Comment_vector m_comments;

    /// The position of the version statement "mdl X.Y;" from its "mdl" to its ';', invalid
    /// (see Position_impl::is_invalid()) if not set. Serialized with the comments.
    Position_impl m_version_statement_position;

    typedef ptr_hash_map<Definition const, doc::Full_comment const *>::Type Doc_comment_map;

    /// The documentation comments that were parsed, by definition. A definition without a
    /// documentation comment is not in the map. Filled by parse_doc_comments(), never changed
    /// afterwards. The trees are allocated in the arena of the module.
    Doc_comment_map m_doc_comments;

    /// The documentation comment of the module declaration, NULL if there is none. Set by
    /// parse_doc_comments(), never changed afterwards.
    doc::Full_comment const *m_module_doc_comment;

    typedef map<Definition const *, IValue_string const *>::Type Deprecated_msg_map;

    /// Contains deprecated messages for entities defined or imported in this module.
    Deprecated_msg_map m_deprecated_msg_map;

    // ----- archive info -----

    /// The MDL version of the archive.
    IMDL::MDL_version m_arc_mdl_version;

    typedef Arena_vector<Archive_version>::Type Arc_version_vec;

    /// The archive versions if any.
    Arc_version_vec m_archive_versions;

    // ----- resource table -----
    typedef Arena_vector<Resource_entry>::Type Res_table;

    /// The resource table.
    Res_table m_res_table;

    // ----- function hashes -----
    typedef ptr_map<IDefinition const, Function_hash>::Type Func_hash_map;

    /// The function hash map.
    Func_hash_map m_func_hashes;

    typedef hash_map<string, Definition const*, string_hash<string> >::Type
        Definition_map;

    /// Cache for the find_signature function (not-serialized).
    mutable Definition_map m_find_signature_cache;

};

/// Construct a Type_name AST element for an MDL type.
///
/// \param type   the MDL type
/// \param owner  the MDL module that will own the newly constructed type name
IType_name *create_type_name(
    IType const *type,
    IModule     *owner);

/// Promote a given expression to the MDL version of the owner module.
///
/// \param owner  the owner module
/// \param expr   the expression
///
/// This function modifies a given expression to the MDL version of the owner module.
/// Several restrictions apply:
/// - only forward promotion is supported, i.e. only promotion to "newer" version
/// - the detection of "deprecated" entities works solely on the names, i.e. this function
///   expects that the "$version" prefixes are used.
IExpression const *promote_expressions_to_mdl_version(
    IModule           *owner,
    IExpression const *expr);

/// Compute the parameter transforms needed when a call (represented by a definition)
/// will be promoted from one MDL version to a target version.
///
/// \param[in]  dst_version  the target version
/// \param[in]  src_version  the version of the source module (that owns the call)
/// \param[in]  def          the call definition
/// \param[out] xforms       receives the parameter transforms
///
/// \return the semantic effect of the promotion (e.g. call another bsdf function)
Promotion_semantic get_promotion_rules(
    IMDL::MDL_version   dst_version,
    IMDL::MDL_version   src_version,
    IDefinition const   *def,
    Param_transform_vec &xforms);

/// Promote a call reference from a given MDL version to the target MDL version.
///
/// \param[in]  dst_mod      the target module
/// \param[in]  src_version  the version of the source module (that owns the call)
/// \param[in]  ref          the callee reference
/// \param[in]  modifier     a clone modifier for cloning expressions
/// \param[out] xforms       output: parameter transforms to apply to the call arguments
/// \param[out] semantic     output: semantic effect of the promotion
///                          (e.g. call another bsdf function instead of fresnel_layer())
///
/// \return the (potentially modified) callee reference
IExpression_reference const *promote_call_reference(
    Module                      &dst_mod,
    IMDL::MDL_version           src_version,
    IExpression_reference const *ref,
    IClone_modifier             *modifier,
    Param_transform_vec         &xforms,
    Promotion_semantic          &semantic);

/// Apply parameter transforms to build the arguments of a promoted call.
///
/// \param[in]  mod       the module (provides factories for creating AST nodes)
/// \param[in]  src_call  the original call expression
/// \param[out] dst_call  the new call expression to populate with arguments
/// \param[in]  modifier  a clone modifier for cloning expressions
/// \param[in]  xforms    the parameter transforms to apply
void apply_param_transforms(
    Module                    &mod,
    IExpression_call const    *src_call,
    IExpression_call          *dst_call,
    IClone_modifier           *modifier,
    Param_transform_vec const &xforms);

// Helper shims for calculation the dynamic memory consumption
inline size_t dynamic_memory_consumption(Module::Import_entry const &s) { return 0; }
inline bool has_dynamic_memory_consumption(Module::Import_entry const &s) { return false; }

/// Compare two function hashes.
bool operator<(IModule::Function_hash const &a, IModule::Function_hash const &b);

}  // mdl
}  // mi

#endif

