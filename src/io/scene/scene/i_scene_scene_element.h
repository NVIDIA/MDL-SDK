/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/// \file i_scene_scene_element.h
/// \brief The Scene_element definition.

#ifndef IO_SCENE_SCENE_I_SCENE_ELEMENT_H
#define IO_SCENE_SCENE_I_SCENE_ELEMENT_H

#include "i_scene_scene_element_base.h"

namespace MI
{
namespace SCENE
{

/// This template defines some functions for derived classes. This makes it
/// easier to define a new \c Scene_element class:
/// If the class shall directly derived from from \c Scene_element_base just do it
/// like this
/// \code
///     class Test_element : public Scene_element<Test_element, 1000>
///         ...
/// \endcode
/// If it is derived from some other class which is derived from
/// \c Scene_element_base, (e.g. \c Object) then do it like this
/// \code
///     class Test_element : public Scene_element<Test_element, 1000, Object>
///         ...
/// \endcode
/// Note that base classes (e.g. \c Object) do not have to be derived from
/// \c Scene_element but may be derived from \c Scene_element_base. This is because
/// they will not be instantiated directly. The class \c DB::Element is the
/// equivalent to \c Scene_element but without attributes. All database element
/// classes that do not have attribute-sets should be derived from \c DB::Element.
template<class T, SERIAL::Class_id ID = 0, class P = Scene_element_base>
class Scene_element: public P
{
  public:
    static const SERIAL::Class_id id = ID;              ///< class id for this

    /// Construct an instance of this class.
    /// \return an instance of this class
    static SERIAL::Serializable *factory();

    /// \name NetworkingFunctions
    /// Scene_element networking functions. See description header in i_db_element.h.
    //@{
    SERIAL::Class_id get_class_id() const;
    DB::Element_base *copy() const;
    size_t get_size() const;
    //@}

    /// Check, if this object is of the given type. This is true, if either the
    /// class id of this object equals the given class id \p id, or the class is
    /// derived from another class which has the given class id \p id.
    /// \param id the class id to check
    /// \return true, if this object IS-A \p id or derives from an \p id class
    bool is_type_of(
        SERIAL::Class_id id) const;
};

}
}

#include "scene_scene_element_inline.h"

#endif
