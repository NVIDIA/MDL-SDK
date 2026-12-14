/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/
/// \file
/// \brief   Utility class for MDL material instances and function calls.

#ifndef MI_NEURAYLIB_ARGUMENT_EDITOR_H
#define MI_NEURAYLIB_ARGUMENT_EDITOR_H

#include <mi/base/handle.h>
#include <mi/neuraylib/assert.h>
#include <mi/neuraylib/iexpression.h>
#include <mi/neuraylib/ifunction_call.h>
#include <mi/neuraylib/imaterial_instance.h>
#include <mi/neuraylib/imdl_factory.h>
#include <mi/neuraylib/imdl_evaluator_api.h>
#include <mi/neuraylib/itransaction.h>
#include <mi/neuraylib/itype.h>
#include <mi/neuraylib/ivalue.h>

#include <initializer_list>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace mi {

namespace neuraylib {

class IMdl_execution_context;

/** \addtogroup mi_neuray_mdl_elements
@{
*/

/// A path to an argument or a value nested within it.
///
/// The first path component selects an argument by name or index, regardless of the argument's
/// type. Subsequent path components select within the current value:
/// - Structs: field indices or field names.
/// - Arrays: element indices only.
/// - Vectors and colors: component indices only.
/// - Matrices: column indices, followed by row indices when selecting a scalar element.
///
/// Indices must be integral values. Strings are literal names; they are not parsed as indices or
/// expressions. For example, <tt>{"layers", 2}</tt> selects an array element, whereas
/// <tt>{"layers", "2"}</tt> attempts to select a struct field named "2" and fails if "layers" is an
/// array. All names are copied.
///
/// Invalid names or indices (null or empty names, negative indices, or indices not representable as
/// #mi::Size) are recorded and rejected when an editor resolves the path, not while the path is
/// being constructed.
class Argument_path
{
public:
    /// A path component containing a name or integral index.
    class Component
    {
    public:
        /// Constructs a path component containing a name, copying the name.
        ///
        /// Records null or empty names as invalid.
        Component( const char* name)
          : m_is_index( false),
            m_valid( name && name[0] != '\0'),
            m_index( 0),
            m_name( name ? name : "") { }

        /// Constructs a path component containing a name, copying the name.
        ///
        /// Records empty names as invalid.
        Component( const std::string& name)
          : m_is_index( false),
            m_valid( !name.empty()),
            m_index( 0),
            m_name( name) { }

        /// Constructs a path component containing an index.
        ///
        /// Integral literals, including \c 0, select this overload.
        template<class T, typename std::enable_if<std::is_integral<T>::value, int>::type = 0>
        Component( T index)
          : m_is_index( true),
            m_valid( index >= T( 0) && static_cast<T>( static_cast<Size>( index)) == index),
            m_index( m_valid ? static_cast<Size>( index) : 0) { }

        /// Indicates whether this path component contains an index rather than a name.
        bool is_index() const { return m_is_index; }

        /// Indicates whether the name or index is valid, independently of the selected MDL value.
        bool is_valid() const { return m_valid; }

        /// Returns the index.
        ///
        /// Only meaningful for a path component containing a valid index.
        Size get_index() const { return m_index; }

        /// Returns the name, or \c nullptr for an invalid name.
        ///
        /// Only meaningful for a path component containing a name.
        const char* get_name() const { return m_valid ? m_name.c_str() : nullptr; }

    private:
        bool m_is_index;
        bool m_valid;
        Size m_index;
        std::string m_name;
    };

    /// Constructs an empty path, which can be extended with #append().
    Argument_path() = default;

    /// Constructs a path from path components, allowing braced lists in editor operations.
    Argument_path( std::initializer_list<Component> components)
      : m_inline{
          components.size() > 0 ? components.begin()[0] : Component( 0),
          components.size() > 1 ? components.begin()[1] : Component( 0)},
        m_inline_size(
            components.size() < s_inline_capacity ? components.size() : s_inline_capacity)
    {
        if( components.size() > s_inline_capacity)
            m_overflow.assign( components.begin() + s_inline_capacity, components.end());
    }

    /// Constructs a path with one path component containing a name, copying the name.
    ///
    /// Allows implicit conversion from a bare argument name in editor operations.
    /// A null or empty name is invalid.
    Argument_path( const char* name)
      : m_inline{Component( name), Component( 0)}, m_inline_size( 1) { }

    /// Constructs a path with one path component containing a name, copying the name.
    ///
    /// Allows implicit conversion from a bare argument name in editor operations.
    /// An empty name is invalid.
    Argument_path( const std::string& name)
      : m_inline{Component( name), Component( 0)}, m_inline_size( 1) { }

    /// Constructs a path with one path component containing an index.
    ///
    /// Allows implicit conversion from a bare argument index in editor operations.
    ///
    /// Integral literals, including \c 0, select this overload. Negative or unrepresentable indices
    /// are recorded as invalid, as for #mi::neuraylib::Argument_path::Component.
    template<class T, typename std::enable_if<std::is_integral<T>::value, int>::type = 0>
    Argument_path( T index)
      : m_inline{Component( index), Component( 0)}, m_inline_size( 1) { }

    /// Copies a path, including its owned names.
    Argument_path( const Argument_path& other) = default;

    /// Moves a path, leaving the source empty.
    Argument_path( Argument_path&& other) noexcept { swap( other); }

    /// Assigns a path by copying or moving it.
    Argument_path& operator=( Argument_path other) noexcept
    {
        swap( other);
        return *this;
    }

    /// Appends a path component and returns this path. Names are copied.
    Argument_path& append( Component component)
    {
        if( m_inline_size < s_inline_capacity) {
            m_inline[m_inline_size] = std::move( component);
            ++m_inline_size;
        } else
            m_overflow.push_back( std::move( component));
        return *this;
    }

    /// Returns the number of path components.
    Size size() const { return m_inline_size + m_overflow.size(); }

    /// Returns a path component. The index must be less than #size().
    const Component& operator[]( Size index) const
    {
        return index < m_inline_size ? m_inline[index] : m_overflow[index - m_inline_size];
    }

private:
    void swap( Argument_path& other) noexcept
    {
        for( Size i = 0; i < s_inline_capacity; ++i)
            std::swap( m_inline[i], other.m_inline[i]);
        std::swap( m_inline_size, other.m_inline_size);
        m_overflow.swap( other.m_overflow);
    }

    /// Number of components that are stored inline to avoid the vector allocations.
    ///
    /// The value 2 covers entire arguments and the first level of compounds.
    static constexpr Size s_inline_capacity = 2;

    /// Inline components.
    Component m_inline[s_inline_capacity] = {Component( 0), Component( 0)};

    /// Number of occupied inline components.
    Size m_inline_size = 0;

    /// Remaining components that do not fit into \c m_inline.
    std::vector<Component> m_overflow;
};

/// A wrapper around the interface for MDL material instances and function calls.
///
/// The purpose of the MDL argument editor is to simplify working with MDL material instances and
/// function calls. The key benefit is that it wraps API call sequences occurring in typical tasks
/// into one single method call, e.g., changing arguments or arbitrarily nested values:
/// Typically this requires at least seven API calls (even more in case of arrays or if
/// you do not use #mi::neuraylib::set_value()). The argument editor offers a single method to
/// support this task.
///
/// For example, given an argument editor \c ae for a call to \c base::blend_color_layers() one
/// can simply write
/// \code
/// ae.set_value({"layers", 2, "weight"}, 0.5f);
/// \endcode
///
/// Or the same example with an incrementally constructed path:
/// \code
/// mi::neuraylib::Argument_path path;
/// path.append("layers");
/// path.append(2);
/// path.append("weight");
/// ae.set_value(path, 0.5f);
/// \endcode
///
/// For entire arguments, the name or index can be passed directly (no need for an initializer list)
/// and an instance of #mi::neuraylib::Argument_path is created implicitly:
/// \code
/// ae.set_value("base", mi::math::Color(0.1, 0.2, 0.3));
/// \endcode
///
/// Use #get_value(const Argument_path&,T&)const and #set_value(const Argument_path&,const T&)
/// to read and modify values. Overloads taking #mi::neuraylib::Argument_path support arbitrary
/// compound nesting, including paths assembled incrementally at runtime. Bare argument names and
/// integral indices implicitly convert to paths with one path component. Legacy overloads accept an
/// argument name or index followed by a single component index or field name.
///
/// \note The index-based overloads are faster than the name-based overloads and should be
/// preferred if the index/indices are known.
///
/// \note The argument editor does not expose the full functionality of the underlying interface,
/// but provides access to it via #get_scene_element().
///
/// \note For path-based operations, literal \c 0 selects the argument at parameter index zero
/// without requiring a cast (no ambiguity with \c nullptr). For array operations with character
/// output buffers, use an explicit #mi::neuraylib::Argument_path to avoid ambiguity with legacy
/// component overloads. The legacy component overloads still require casts to disambiguate literal
/// \c 0 indices from null names.
///
/// See #mi::neuraylib::IFunction_call for the underlying interface. See also
/// #mi::neuraylib::Definition_wrapper for a similar wrapper for MDL material and function
/// definitions.
class Argument_editor
{
public:

    /// \name General methods
    ///@{

    /// Constructs an MDL argument editor for a fixed material instance or function call.
    ///
    /// \param transaction       The transaction to be used.
    /// \param name              The name of the wrapped material instance or function call.
    /// \param mdl_factory       A pointer to the API component #mi::neuraylib::IMdl_factory.
    ///                          Needed by all mutable methods, can be \c nullptr if only const
    ///                          methods are used.
    /// \param intent_to_edit    For best performance, the parameter should be set to \c true iff
    ///                          the intention is to edit the material instance or function call.
    ///                          This parameter is for performance optimizations only; the argument
    ///                          editor will work correctly independently of the value used. The
    ///                          performance penalty for setting it incorrectly to \c true is
    ///                          usually higher than setting it incorrectly to \c false. If in
    ///                          doubt, use the default of \c false.
    Argument_editor(
        ITransaction* transaction,
        const char* name,
        IMdl_factory* mdl_factory,
        bool intent_to_edit = false);

    /// Indicates whether the argument editor is in a valid state.
    ///
    /// The argument editor is valid if and only if the name passed in the constructor identifies a
    /// material instance or function call. This method should be immediately called after invoking
    /// the constructor. If it returns \c false, no other methods of this class should be called.
    bool is_valid() const;

    /// Indicates whether the material instance or function call referenced by this argument editor
    /// is valid. A material instance or function call is valid if itself and all calls attached
    /// to its arguments point to a valid definition.
    ///
    /// \param context  Execution context that can be queried for error messages
    ///                 after the operation has finished. Can be \c nullptr.
    ///
    /// \return         \c true, if the instance is valid, \c false otherwise.
    bool is_valid_instance( IMdl_execution_context* context) const;

    /// Attempts to repair an invalid material instance or function call.
    ///
    /// \param flags    Repair options, see #mi::neuraylib::Mdl_repair_options.
    /// \param context  Execution context that can be queried for error messages
    ///                 after the operation has finished. Can be \c nullptr.
    /// \return
    ///     -   0:   Success.
    ///     -  -1:   Repair failed. Check the \c context for details.
    mi::Sint32 repair( mi::Uint32 flags, IMdl_execution_context* context);

    /// Indicates whether the argument editor acts on a material instance or on a function call.
    ///
    /// \return    #mi::neuraylib::ELEMENT_TYPE_FUNCTION_CALL, or undefined if #is_valid()
    ///            returns \c false.
    Element_type get_type() const;

    /// Returns the DB name of the corresponding material or function definition.
    const char* get_definition() const;

    /// Returns the MDL name of the corresponding material or function definition.
    const char* get_mdl_definition() const;

    /// Indicates whether the argument editor acts on a function call that is an instance of the
    /// array constructor.
    ///
    /// \see \ref mi_neuray_mdl_arrays
    bool is_array_constructor() const;

    /// Indicates whether the corresponding material or function definition is declarative.
    bool is_declarative() const;

    /// Indicates whether the argument editor acts on a material instance.
    bool is_material() const;

    /// Returns the return type.
    const IType* get_return_type() const;

    /// Returns the number of parameters.
    Size get_parameter_count() const;

    /// Returns the name of the parameter at \p index.
    ///
    /// \param index    The index of the parameter.
    /// \return         The name of the parameter, or \c nullptr if \p index is out of range.
    const char* get_parameter_name( Size index) const;

    /// Returns the index position of a parameter.
    ///
    /// \param name     The name of the parameter.
    /// \return         The index of the parameter, or -1 if \p name is invalid.
    Size get_parameter_index( const char* name) const;

    /// Returns the types of all parameters.
    const IType_list* get_parameter_types() const;

    /// Checks the \c enable_if condition of the given parameter.
    ///
    /// \param index      The index of the parameter.
    /// \param evaluator  A pointer to the API component #mi::neuraylib::IMdl_evaluator_api.
    /// \return           \c false if the \c enable_if condition of this parameter evaluated to
    ///                   \c false, \c true otherwise
    bool is_parameter_enabled( Size index, IMdl_evaluator_api* evaluator) const;

    /// Returns all arguments.
    const IExpression_list* get_arguments() const;

    /// Returns the expression kind of an argument.
    ///
    /// This method should be used to figure out whether
    /// #mi::neuraylib::Argument_editor::get_value() or #mi::neuraylib::Argument_editor::get_call()
    /// should be used for reading an argument.
    IExpression::Kind get_argument_kind( Size parameter_index) const;

    /// Returns the expression kind of an argument.
    ///
    /// This method should be used to figure out whether
    /// #mi::neuraylib::Argument_editor::get_value() or #mi::neuraylib::Argument_editor::get_call()
    /// should be used for reading an argument.
    IExpression::Kind get_argument_kind( const char* parameter_name) const;

    ///@}
    /// \name Member accessors
    ///@{

    /// Returns the transaction.
    ITransaction* get_transaction() const;

    /// Returns the MDL factory (or \c nullptr if none was provided in the constructor).
    IMdl_factory* get_mdl_factory() const;

    /// Returns the value factory (or \c nullptr if no MDL factory was provided in the constructor).
    IValue_factory* get_value_factory() const;

    /// Returns the expression factory (or \c nullptr if no MDL factory was provided in the
    /// constructor).
    IExpression_factory* get_expression_factory() const;

    /// Returns the MDL function call or material instance.
    const IFunction_call* get_scene_element() const;

    /// Returns the MDL function call or material instance.
    IFunction_call* get_scene_element();

    /// Returns the element type.
    Element_type get_element_type() const;

    /// Returns the DB name of the MDL function call or material instance.
    const std::string& get_name() const;

    ///@}
    /// \name Resetting of arguments
    ///@{

    /// Resets the argument at \p index.
    ///
    /// If the definition has a default for this parameter (and it does not violate a
    /// potential uniform requirement), then a clone of it is used as new argument. Otherwise, a
    /// constant expression is created, observing range annotations if present (see the overload of
    /// #mi::neuraylib::IValue_factory::create() with two arguments).
    ///
    /// \param index        The index of the argument.
    /// \return
    ///                     -   0: Success.
    ///                     -  -2: Parameter \p index does not exist.
    ///                     -  -4: The function call or material instance is immutable (because it
    ///                            appears in a default of a function or material definition).
    ///                     -  -9: The function call or material instance is not valid (see
    ///                            #is_valid_instance()).
    Sint32 reset_argument( Size index);

    /// Sets an argument identified by name to its default.
    ///
    /// If the definition has a default for this parameter (and it does not violate a
    /// potential uniform requirement), then a clone of it is used as new argument. Otherwise, a
    /// constant expression is created, observing range annotations if present (see the overload of
    /// #mi::neuraylib::IValue_factory::create() with two arguments).
    ///
    /// \param name         The name of the parameter.
    /// \return
    ///                     -   0: Success.
    ///                     -  -1: Invalid parameters (\c nullptr).
    ///                     -  -2: Parameter \p name does not exist.
    ///                     -  -4: The function call or material instance is immutable (because it
    ///                            appears in a default of a function or material definition).
    ///                     -  -9: The function call or material instance is not valid (see
    ///                            #is_valid_instance()).
    Sint32 reset_argument( const char* name);

    ///@}
    /// \name Constant expressions
    ///@{

    /// Returns the value selected by a path.
    ///
    /// Supports atomic MDL types with the corresponding C++ type as \p value (and \c int for
    /// #mi::neuraylib::IValue_enum). Vectors and matrices are supported with #mi::math::Vector and
    /// #mi::math::Matrix, respectively. Structs must be read field by field, using field indices or
    /// names. To read an entire array, use #get_value(const Argument_path&,T*,Size)const.
    ///
    /// The root of the path must be a constant expression; call expressions are not followed or
    /// evaluated. See #mi::neuraylib::Argument_path for the supported names and indices.
    ///
    /// \param path        The path to the value.
    /// \param[out] value  Receives the selected value.
    /// \return
    ///     -  0: Success.
    ///     - -1: Invalid editor.
    ///     - -2: Empty path or invalid root argument.
    ///     - -3: Invalid component index in a compound value, or invalid field name in a struct.
    ///     - -4: The root argument is not a constant.
    ///     - -5: Incompatible value type, or a name or index applied to an unsuitable container
    ///           type.
    template<class T>
    Sint32 get_value( const Argument_path& path, T& value) const;

    /// Returns all elements of the array selected by a path.
    ///
    /// \param path        The path to the array.
    /// \param[out] value  Output buffer with space for \p n elements. A failed conversion can leave
    ///                    previously converted elements in this buffer.
    /// \param n           Number of elements, which must match the array length.
    /// \return            As for #get_value(const Argument_path&,T&)const; a non-array target or
    ///                    mismatched length returns -5.
    template<class T>
    Sint32 get_value( const Argument_path& path, T* value, Size n) const;

    /// Sets the value selected by a path.
    ///
    /// Supports the same C++ value types as #get_value(const Argument_path&,T&)const. Structs must
    /// be set field by field, using field indices or names. To set an entire array, use
    /// #set_value(const Argument_path&,const T*,Size).
    ///
    /// Replacing a whole argument creates a fresh value of its type. Nested edits clone an existing
    /// constant expression, preserving other parts of the compound value. For a call argument, a
    /// fresh value of the root type is created instead: the call expression is not evaluated, and
    /// definition defaults are not used. Arrays are never implicitly grown. The stored argument is
    /// changed only after traversal and conversion succeed.
    ///
    /// \param path     The path to the value.
    /// \param value    The value to set.
    /// \return
    ///     -  0: Success.
    ///     - -1: Invalid editor.
    ///     - -2: Empty path or invalid root argument.
    ///     - -3: Invalid component index in a compound value, or invalid field name in a struct.
    ///     - -4: The edited function call or material instance is an immutable default.
    ///     - -5: Incompatible value, or a name or index applied to an unsuitable container type.
    template<class T>
    Sint32 set_value( const Argument_path& path, const T& value);

    /// Sets all elements of the array selected by a path.
    ///
    /// Deferred-sized arrays are resized to \p n; immediate-sized arrays must already have that
    /// length. Values outside of that array are preserved for constant roots. Call roots are
    /// replaced by a fresh value of their type. The stored argument is unchanged if any element
    /// conversion fails.
    ///
    /// \param path     The path to the array.
    /// \param value    Buffer containing \p n values.
    /// \param n        Number of elements to set.
    /// \return         As for #set_value(const Argument_path&,const T&); a non-array target,
    ///                 rejected resize, or mismatched length returns -5.
    template<class T>
    Sint32 set_value( const Argument_path& path, const T* value, Size n);

    /// Returns the current length of an array selected by a path.
    ///
    /// \param path       The path to the array.
    /// \param[out] size  Contains the array length on success.
    /// \return           As for #get_value(const Argument_path&,T&)const; a non-array target
    ///                   returns -5.
    Sint32 get_array_length( const Argument_path& path, Size& size) const;

    /// Resizes a deferred-sized array selected by a path.
    ///
    /// Preserves existing elements retained by the new size and values outside the selected
    /// array. For a call root, starts from a fresh value of the root type, without evaluating the
    /// call or using definition defaults. Intermediate arrays are not grown. A failed operation
    /// leaves the stored argument unchanged. Immediate-sized arrays cannot be resized.
    ///
    /// \param path     The path to the array.
    /// \param size     The new array length.
    /// \return         As for #set_value(const Argument_path&,const T&); a non-array target or
    ///                 rejected resize returns -5.
    Sint32 set_array_size( const Argument_path& path, Size size);

    ///@}
    /// \name Call expressions
    ///@{

    /// Returns an argument.
    ///
    /// If a literal \c 0 is passed for \p parameter_index, the call is ambiguous. You need to
    /// explicitly cast the value to #mi::Size.
    ///
    /// \param parameter_index  The index of the argument in question.
    /// \return                 The name of the call, or \c nullptr if \p parameter_index is out of
    ///                         bounds or the argument expression is not a call.
    const char* get_call( Size parameter_index) const;

    /// Returns an argument.
    ///
    /// \param parameter_name   The name of the argument in question.
    /// \return                 The name of the call, or \c nullptr if \p parameter_name is invalid
    ///                         or the argument expression is not a call.
    const char* get_call( const char* parameter_name) const;

    /// Sets an argument.
    ///
    /// If a literal \c 0 is passed for \p parameter_index, the call is ambiguous. You need to
    /// explicitly cast the value to #mi::Size.
    ///
    /// \param parameter_index  The index of the argument in question.
    /// \param call_name        The name of the call to set.
    /// \return
    ///                         -   0: Success.
    ///                         -  -1: #is_valid() returns \c false.
    ///                         -  -2: \p parameter_index is out of range.
    ///                         -  -3: The return type of \p call_name does not match the argument
    ///                                type.
    ///                         -  -4: The material instance or function call is immutable.
    ///                         -  -5: The parameter is uniform, but the return type of the
    ///                                call is varying.
    ///                         -  -6: \p call_name is invalid.
    ///                         -  -7: The call is in a more private DB scope than the edited
    ///                                material instance or function call.
    ///                         -  -8: The parameter is uniform, but the argument is a call
    ///                                expression and the return type of the called function
    ///                                definition is effectively varying since the function
    ///                                definition itself is varying.
    ///                         - -10: The definition is non-declarative, but at least one of the
    ///                                arguments is a declarative call.
    Sint32 set_call( Size parameter_index, const char* call_name);

    /// Sets an argument.
    ///
    /// \param parameter_name   The name of the argument in question.
    /// \param call_name        The name of the call to set.
    /// \return
    ///                         -   0: Success.
    ///                         -  -1: #is_valid() returns \c false, or \p parameter_name is
    ///                                \c nullptr.
    ///                         -  -2: No parameter with the name \p parameter_name exists.
    ///                         -  -3: The return type of \p call_name does not match the argument
    ///                                type.
    ///                         -  -4: The material instance or function call is immutable.
    ///                         -  -5: The parameter is uniform, but the return type of the
    ///                                call is varying.
    ///                         -  -6: \p call_name is invalid.
    ///                         -  -7: The call is in a more private DB scope than the edited
    ///                                material instance or function call.
    ///                         -  -8: The parameter is uniform, but the argument is a call
    ///                                expression and the return type of the called function
    ///                                definition is effectively varying since the function
    ///                                definition itself is varying.
    ///                         - -10: The definition is non-declarative, but at least one of the
    ///                                arguments is a declarative call.
    Sint32 set_call( const char* parameter_name, const char* call_name);

    ///@}
    /// \name Legacy overloads for compound values in constant expressions
    ///@{

    /// Returns a component of a compound argument by index.
    ///
    /// Equivalent to <tt>get_value({parameter_index,component_index},value)</tt>.
    /// See #get_value(const Argument_path&,T&)const for behavior and return codes.
    ///
    /// \note Cast a literal \c 0 index to #mi::Size to avoid ambiguity.
    template<class T>
    Sint32 get_value( Size parameter_index, Size component_index, T& value) const;

    /// Returns a component of a compound argument by index.
    ///
    /// Equivalent to <tt>get_value({parameter_name,component_index},value)</tt>.
    /// See #get_value(const Argument_path&,T&)const for behavior and return codes.
    ///
    /// \note Cast a literal \c 0 index to #mi::Size to avoid ambiguity.
    template<class T>
    Sint32 get_value( const char* parameter_name, Size component_index, T& value) const;

    /// Returns a struct field of an argument by name.
    ///
    /// Equivalent to <tt>get_value({parameter_index,field_name},value)</tt>.
    /// See #get_value(const Argument_path&,T&)const for behavior and return codes.
    ///
    /// \note Cast a literal \c 0 index to #mi::Size to avoid ambiguity.
    template<class T>
    Sint32 get_value( Size parameter_index, const char* field_name, T& value) const;

    /// Returns a struct field of an argument by name.
    ///
    /// Equivalent to <tt>get_value({parameter_name,field_name},value)</tt>.
    /// See #get_value(const Argument_path&,T&)const for behavior and return codes.
    template <class T>
    Sint32 get_value( const char* parameter_name, const char* field_name, T& value) const;

    /// Sets a component of a compound argument by index.
    ///
    /// Equivalent to <tt>set_value({parameter_index,component_index},value)</tt>.
    /// See #set_value(const Argument_path&,const T&) for behavior and return codes.
    ///
    /// \note Cast a literal \c 0 index to #mi::Size to avoid ambiguity.
    template<class T>
    Sint32 set_value( Size parameter_index, Size component_index, const T& value);

    /// Sets a component of a compound argument by index.
    ///
    /// Equivalent to <tt>set_value({parameter_name,component_index},value)</tt>.
    /// See #set_value(const Argument_path&,const T&) for behavior and return codes.
    ///
    /// \note Cast a literal \c 0 index to #mi::Size to avoid ambiguity.
    template <class T>
    Sint32 set_value( const char* parameter_name, Size component_index, const T& value);

    /// Sets a struct field of an argument by name.
    ///
    /// Equivalent to <tt>set_value({parameter_index,field_name},value)</tt>.
    /// See #set_value(const Argument_path&,const T&) for behavior and return codes.
    ///
    /// \note Cast a literal \c 0 index to #mi::Size to avoid ambiguity.
    template<class T>
    Sint32 set_value( Size parameter_index, const char* field_name, const T& value);

    /// Sets a struct field of an argument by name.
    ///
    /// Equivalent to <tt>set_value({parameter_name,field_name},value)</tt>.
    /// See #set_value(const Argument_path&,const T&) for behavior and return codes.
    template <class T>
    Sint32 set_value( const char* parameter_name, const char* field_name, const T& value);

    ///@}

private:
    void promote_to_edit_if_needed();

    /// Resolves the first path component to an index in the supplied argument list.
    ///
    /// Does not check editor validity, mutability, expression kind, or subsequent path components.
    ///
    /// \param path         The path whose first path component selects an argument by name or
    ///                     index.
    /// \param arguments    The argument list to search.
    /// \param[out] index   Receives the argument index on success; do not use it on failure.
    /// \return             0 on success, or -2 for an empty path or invalid argument name or index.
    Sint32 resolve_parameter_index(
        const Argument_path& path, const IExpression_list* arguments, Size& index) const;

    /// Traverses the path components after the first, updating the supplied value handle.
    ///
    /// A path of length 1 leaves the value handle unchanged. Subsequent indices select components
    /// of compound values (including struct fields); names select struct fields only. See
    /// #mi::neuraylib::Argument_path for the supported names and indices.
    ///
    /// \tparam V             #mi::neuraylib::IValue for editing, or
    ///                       \c const #mi::neuraylib::IValue for reading.
    /// \param path           The complete path, including the already resolved first path
    ///                       component.
    /// \param[inout] value   Initially the root value. Receives the selected value on
    ///                       success. Unspecified state in case of failure.
    /// \return
    ///     -  0: Success.
    ///     - -3: Invalid component index in a compound value, or invalid field name in a struct.
    ///     - -5: An index was applied to a non-compound, or a name to a non-struct.
    template<class V>
    Sint32 resolve_path( const Argument_path& path, base::Handle<V>& value) const;

    /// Returns the value selected by a path for a getter.
    ///
    /// Checks editor validity, resolves the root argument, requires a constant expression, and
    /// traverses the remaining path components. Calls are neither followed nor evaluated.
    ///
    /// \param path         The path to read.
    /// \param[out] value   The selected value in case of success, unspecified state otherwise.
    /// \return
    ///     -  0: Success.
    ///     - -1: Invalid editor.
    ///     - -2: Empty path or invalid root argument.
    ///     - -3: Invalid component index in a compound value, or invalid field name in a struct.
    ///     - -4: The root argument is not a constant.
    ///     - -5: Traversal encountered an unsuitable container type.
    Sint32 access_value( const Argument_path& path, base::Handle<const IValue>& value) const;

    /// Prepares a replacement root value and selects the value to modify within it.
    ///
    /// Checks editor validity, promotes to edit, rejects immutable defaults, and resolves the root
    /// argument. Calls are neither followed nor evaluated.
    ///
    /// Failure leaves the stored argument unchanged, although the editor may have been promoted to
    /// edit. The state of the output parameters is unspecified in case of failure.
    ///
    /// \param path           The path to modify.
    /// \param preserve_root  If \c true, clone an existing constant root. Otherwise, create a fresh
    ///                       value of the root type. Callers request preservation for nested edits
    ///                       and array resize. Non-constant roots always use a fresh value.
    /// \param[out] index     Receives the root argument index.
    /// \param[out] root      Receives the replacement for the entire argument.
    /// \param[out] value     Receives the selected value within root, or root itself for a path
    ///                       with one path component.
    /// \return
    ///     -  0: Success.
    ///     - -1: Invalid editor.
    ///     - -2: Empty path or invalid root argument.
    ///     - -3: Invalid component index in a compound value, or invalid field name in a struct.
    ///     - -4: The edited call or instance is an immutable default.
    ///     - -5: Root value creation failed, or traversal encountered an unsuitable container type.
    Sint32 edit_value(
        const Argument_path& path,
        bool preserve_root,
        Size& index,
        base::Handle<IValue>& root,
        base::Handle<IValue>& value);

    /// Wraps a value in a constant expression and sets it as the argument.
    ///
    /// Intended to be called after #edit_value() and all requested modifications have succeeded.
    /// The editor must already be mutable, and \p root must be non-null and compatible with the
    /// argument's type.
    ///
    /// \param index  The argument index (returned by #edit_value()).
    /// \param root   The new argument value (not just the selected nested value).
    /// \return       The result of #mi::neuraylib::IFunction_call::set_argument(). Success is also
    ///               asserted.
    Sint32 install_value( Size index, IValue* root);

    base::Handle<ITransaction> m_transaction;

    base::Handle<IMdl_factory> m_mdl_factory;
    base::Handle<IValue_factory> m_value_factory;
    base::Handle<IExpression_factory> m_expression_factory;

    base::Handle<const IFunction_call> m_access;
    base::Handle<const IFunction_call> m_old_access;
    base::Handle<IFunction_call> m_edit;

    Element_type m_type;
    std::string m_name;
};

/**@}*/ // end group mi_neuray_mdl_elements

inline Argument_editor::Argument_editor(
    ITransaction* transaction, const char* name, IMdl_factory* mdl_factory, bool intent_to_edit)
{
    mi_neuray_assert( transaction);
    mi_neuray_assert( name);

    m_transaction = make_handle_dup( transaction);
    m_name = name;
    m_mdl_factory = make_handle_dup( mdl_factory);
    m_value_factory
        = m_mdl_factory ? m_mdl_factory->create_value_factory( m_transaction.get()) : nullptr;
    m_expression_factory
        = m_mdl_factory ? m_mdl_factory->create_expression_factory( m_transaction.get()) : nullptr;

    if( intent_to_edit) {
        m_edit = transaction->edit<IFunction_call>( name);
        m_access = m_edit;
        m_old_access = m_edit;
        m_type = m_access ? m_access->get_element_type() : static_cast<Element_type>( 0);
    } else {
        m_access = transaction->access<IFunction_call>( name);
        m_type = m_access ? m_access->get_element_type() : static_cast<Element_type>( 0);
    }
}

inline bool Argument_editor::is_valid() const
{
    return m_access.is_valid_interface();
}

inline bool Argument_editor::is_valid_instance( IMdl_execution_context* context) const
{
    if( !is_valid())
        return false;

    return m_access->is_valid( context);
}

inline mi::Sint32 Argument_editor::repair( mi::Uint32 flags, IMdl_execution_context* context)
{
    if( !is_valid())
        return false;

    promote_to_edit_if_needed();

    return m_edit->repair( flags, context);
}

inline Element_type Argument_editor::get_type() const
{
    return m_type;
}

inline const char* Argument_editor::get_definition() const
{
    if( !is_valid())
        return nullptr;

    return m_access->get_function_definition();
}

inline const char* Argument_editor::get_mdl_definition() const
{
    if( !is_valid())
        return nullptr;

    return m_access->get_mdl_function_definition();
}

inline bool Argument_editor::is_array_constructor() const
{
    if( !is_valid())
        return false;

    return m_access->is_array_constructor();
}

inline bool Argument_editor::is_declarative() const
{
    if( !is_valid())
        return false;

    return m_access->is_declarative();
}

inline bool Argument_editor::is_material() const
{
    if( !is_valid())
        return false;

    return m_access->is_material();
}

inline const IType* Argument_editor::get_return_type() const
{
    if( !is_valid())
        return nullptr;

    return m_access->get_return_type();
}

inline Size Argument_editor::get_parameter_count() const
{
    if( !is_valid())
        return 0;

    return m_access->get_parameter_count();
}

inline const char* Argument_editor::get_parameter_name( Size parameter_index) const
{
    if( !is_valid())
        return nullptr;

    return m_access->get_parameter_name( parameter_index);
}

inline Size Argument_editor::get_parameter_index( const char* name) const
{
    if( !is_valid())
        return 0;

    return m_access->get_parameter_index( name);
}

inline const IType_list* Argument_editor::get_parameter_types() const
{
    if( !is_valid())
        return nullptr;

    return m_access->get_parameter_types();
}

inline bool Argument_editor::is_parameter_enabled( Size index, IMdl_evaluator_api* evaluator) const
{
    if( !evaluator)
        return true;

    if( !is_valid())
        return true;

    base::Handle<const IValue_bool> b( evaluator->is_function_parameter_enabled(
        m_transaction.get(), m_value_factory.get(), m_access.get(), index, /*errors*/ nullptr));
    if( !b)
        return true;
    return b->get_value();
}

inline const IExpression_list* Argument_editor::get_arguments() const
{
    if( !is_valid())
        return nullptr;

    return m_access->get_arguments();
}

inline IExpression::Kind Argument_editor::get_argument_kind( Size parameter_index) const
{
    if( !is_valid())
        return static_cast<IExpression::Kind>( 0);

    base::Handle<const IExpression_list> arguments( m_access->get_arguments());
    base::Handle<const IExpression> argument( arguments->get_expression( parameter_index));
    return argument ? argument->get_kind() : static_cast<IExpression::Kind>( 0);
}

inline IExpression::Kind Argument_editor::get_argument_kind( const char* parameter_name) const
{
    if( !is_valid())
        return static_cast<IExpression::Kind>( 0);

    base::Handle<const IExpression_list> arguments( m_access->get_arguments());
    base::Handle<const IExpression> argument( arguments->get_expression( parameter_name));
    return argument ? argument->get_kind() : static_cast<IExpression::Kind>( 0);
}

inline ITransaction* Argument_editor::get_transaction() const
{
    m_transaction->retain();
    return m_transaction.get();
}

inline IMdl_factory* Argument_editor::get_mdl_factory() const
{
    if( m_mdl_factory)
        m_mdl_factory->retain();
    return m_mdl_factory.get();
}

inline IValue_factory* Argument_editor::get_value_factory() const
{
    if( m_value_factory)
        m_value_factory->retain();
    return m_value_factory.get();
}

inline IExpression_factory* Argument_editor::get_expression_factory() const
{
    if( m_expression_factory)
        m_expression_factory->retain();
    return m_expression_factory.get();
}

inline const IFunction_call* Argument_editor::get_scene_element() const
{
    m_access->retain();
    return m_access.get();
}

inline IFunction_call* Argument_editor::get_scene_element() //-V659 PVS
{
    promote_to_edit_if_needed();

    m_edit->retain();
    return m_edit.get();
}

inline Element_type Argument_editor::get_element_type() const
{
    return m_type;
}

inline const std::string& Argument_editor::get_name() const
{
    return m_name;
}

inline Sint32 Argument_editor::reset_argument( Size index)
{
    if( !is_valid())
        return -1;

    promote_to_edit_if_needed();

    return m_edit->reset_argument( index);
}

inline Sint32 Argument_editor::reset_argument( const char* name)
{
    if( !is_valid())
        return -1;

    promote_to_edit_if_needed();

    return m_edit->reset_argument( name);
}

template<class T>
Sint32 Argument_editor::get_value( const Argument_path& path, T& value) const
{
    base::Handle<const IValue> target;
    Sint32 result = access_value( path, target);
    if( result != 0)
        return result;

    return neuraylib::get_value( target.get(), value) == 0 ? 0 : -5;
}

template<class T>
Sint32 Argument_editor::get_value( const Argument_path& path, T* value, Size n) const
{
    base::Handle<const IValue> target;
    Sint32 result = access_value( path, target);
    if( result != 0)
        return result;

    return neuraylib::get_value( target.get(), value, n) == 0 ? 0 : -5;
}

template<class T>
Sint32 Argument_editor::set_value( const Argument_path& path, const T& value)
{
    Size index = ~0U;
    base::Handle<IValue> root, target;
    Sint32 result = edit_value( path, /*preserve_root*/ path.size() > 1, index, root, target);
    if( result != 0)
        return result;

    if( neuraylib::set_value( target.get(), value) != 0)
        return -5;

    return install_value( index, root.get());
}

template<class T>
Sint32 Argument_editor::set_value( const Argument_path& path, const T* value, Size n)
{
    Size index = ~0U;
    base::Handle<IValue> root, target;
    Sint32 result = edit_value( path, /*preserve_root*/ path.size() > 1, index, root, target);
    if( result != 0)
        return result;

    base::Handle<IValue_array> array( target->get_interface<IValue_array>());
    if( !array)
        return -5;

    if( array->get_size() != n && array->set_size( n) != 0)
        return -5;

    if( neuraylib::set_value( array.get(), value, n) != 0)
        return -5;

    return install_value( index, root.get());
}

inline Sint32 Argument_editor::get_array_length( const Argument_path& path, Size& size) const
{
    base::Handle<const IValue> target;
    Sint32 result = access_value( path, target);
    if( result != 0)
        return result;

    base::Handle<const IValue_array> array( target->get_interface<IValue_array>());
    if( !array)
        return -5;

    size = array->get_size();
    return 0;
}

inline Sint32 Argument_editor::set_array_size( const Argument_path& path, Size size)
{
    Size index = ~0U;
    base::Handle<IValue> root, target;
    Sint32 result = edit_value( path, /*preserve_root*/ true, index, root, target);
    if( result != 0)
        return result;

    base::Handle<IValue_array> array( target->get_interface<IValue_array>());
    if( !array || array->set_size( size) != 0)
        return -5;

    return install_value( index, root.get());
}

inline const char* Argument_editor::get_call( Size parameter_index) const
{
    if( !is_valid())
        return nullptr;

    base::Handle<const IExpression_list> arguments( m_access->get_arguments());
    base::Handle<const IExpression_call> argument(
        arguments->get_expression<IExpression_call>( parameter_index));
    if( !argument)
        return nullptr;
    return argument->get_call();
}

inline const char* Argument_editor::get_call( const char* parameter_name) const
{
    if( !is_valid())
        return nullptr;

    base::Handle<const IExpression_list> arguments( m_access->get_arguments());
    base::Handle<const IExpression_call> argument(
        arguments->get_expression<IExpression_call>( parameter_name));
    if( !argument)
        return nullptr;
    return argument->get_call();
}

inline Sint32 Argument_editor::set_call( Size parameter_index, const char* call_name)
{
    if( !is_valid())
        return -1;

    promote_to_edit_if_needed();

    base::Handle<IExpression_call> new_argument( m_expression_factory->create_call( call_name));
    if( !new_argument)
        return -6;
    return m_edit->set_argument( parameter_index, new_argument.get());
}

inline Sint32 Argument_editor::set_call( const char* parameter_name, const char* call_name)
{
    if( !is_valid())
        return -1;

    promote_to_edit_if_needed();

    base::Handle<IExpression_call> new_argument( m_expression_factory->create_call( call_name));
    if( !new_argument)
        return -6;
    return m_edit->set_argument( parameter_name, new_argument.get());
}

template <class T>
Sint32 Argument_editor::get_value( Size parameter_index, Size component_index, T& value) const
{
    return get_value( Argument_path{parameter_index, component_index}, value);
}

template <class T>
Sint32 Argument_editor::get_value( const char* parameter_name, Size component_index, T& value) const
{
    return get_value( Argument_path{parameter_name, component_index}, value);
}

template <class T>
Sint32 Argument_editor::get_value(
    Size parameter_index, const char* field_name, T& value) const
{
    return get_value( Argument_path{parameter_index, field_name}, value);
}

template <class T>
Sint32 Argument_editor::get_value(
    const char* parameter_name, const char* field_name, T& value) const
{
    return get_value( Argument_path{parameter_name, field_name}, value);
}

template <class T>
Sint32 Argument_editor::set_value( Size parameter_index, Size component_index, const T& value)
{
    return set_value( Argument_path{parameter_index, component_index}, value);
}

template <class T>
Sint32 Argument_editor::set_value( const char* parameter_name, Size component_index, const T& value)
{
    return set_value( Argument_path{parameter_name, component_index}, value);
}

template <class T>
Sint32 Argument_editor::set_value(
    Size parameter_index, const char* field_name, const T& value)
{
    return set_value( Argument_path{parameter_index, field_name}, value);
}

template <class T>
Sint32 Argument_editor::set_value(
    const char* parameter_name, const char* field_name, const T& value)
{
    return set_value( Argument_path{parameter_name, field_name}, value);
}

inline void Argument_editor::promote_to_edit_if_needed()
{
    if( m_edit)
        return;

    m_edit = m_transaction->edit<IFunction_call>( m_name.c_str());
    mi_neuray_assert( m_edit);
    m_old_access = m_access;
    m_access = m_edit;
}

inline Sint32 Argument_editor::resolve_parameter_index(
    const Argument_path& path, const IExpression_list* arguments, Size& index) const
{
    if( path.size() == 0 || !path[0].is_valid())
        return -2;

    index = path[0].is_index() ? path[0].get_index() : arguments->get_index( path[0].get_name());
    return index < arguments->get_size() ? 0 : -2;
}

template<class V>
Sint32 Argument_editor::resolve_path( const Argument_path& path, base::Handle<V>& value) const
{
    using Struct = typename std::conditional<std::is_const<V>::value,
        const IValue_struct, IValue_struct>::type;
    using Compound = typename std::conditional<std::is_const<V>::value,
        const IValue_compound, IValue_compound>::type;

    for( Size i = 1; i < path.size(); ++i) {
        const Argument_path::Component& component = path[i];
        if( component.is_index()) {
            base::Handle<Compound> compound( value->template get_interface<Compound>());
            if( !compound)
                return -5;
            if( !component.is_valid())
                return -3;
            value = compound->get_value( component.get_index());
        } else {
            base::Handle<Struct> structure( value->template get_interface<Struct>());
            if( !structure)
                return -5;
            if( !component.is_valid())
                return -3;
            value = structure->get_field( component.get_name());
        }
        if( !value)
            return -3;
    }

    return 0;
}

inline Sint32 Argument_editor::access_value(
    const Argument_path& path, base::Handle<const IValue>& value) const
{
    if( !is_valid())
        return -1;

    base::Handle<const IExpression_list> arguments( m_access->get_arguments());
    Size index = ~0U;
    Sint32 result = resolve_parameter_index( path, arguments.get(), index);
    if( result != 0)
        return result;

    base::Handle<const IExpression_constant> argument(
        arguments->get_expression<IExpression_constant>( index));
    if( !argument)
        return -4;

    value = argument->get_value();
    return resolve_path( path, value);
}

inline Sint32 Argument_editor::edit_value(
    const Argument_path& path,
    bool preserve_root,
    Size& index,
    base::Handle<IValue>& root,
    base::Handle<IValue>& value)
{
    if( !is_valid())
        return -1;

    promote_to_edit_if_needed();
    if( m_edit->is_default())
        return -4;

    base::Handle<const IExpression_list> arguments( m_edit->get_arguments());
    Sint32 result = resolve_parameter_index( path, arguments.get(), index);
    if( result != 0)
        return result;

    base::Handle<const IExpression> argument( arguments->get_expression( index));
    base::Handle<const IExpression_constant> constant;
    if( preserve_root)
        constant = argument->get_interface<IExpression_constant>();

    if( constant) {
        base::Handle<const IValue> old_value( constant->get_value());
        root = m_value_factory->clone( old_value.get());
    } else {
        base::Handle<const IType> type( argument->get_type());
        root = m_value_factory->create( type.get());
    }

    if( !root)
        return -5;

    value = root;
    return resolve_path( path, value);
}

inline Sint32 Argument_editor::install_value( Size index, IValue* root)
{
    base::Handle<IExpression> expression( m_expression_factory->create_constant( root));
    Sint32 result = m_edit->set_argument( index, expression.get());
    mi_neuray_assert( result == 0);
    return result;
}

} // namespace neuraylib

} // namespace mi

#endif // MI_NEURAYLIB_ARGUMENT_EDITOR_H
