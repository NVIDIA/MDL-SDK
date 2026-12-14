/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/// \file
/// \brief The Scene_element inlined implementation.

namespace MI
{
namespace SCENE
{
//
// construct an instance of this class
//

template <class T, SERIAL::Class_id C, class P>
SERIAL::Serializable *Scene_element<T, C, P>::factory()
{
    return new T;
}


//
// get the class id of an instance of our class
//

template <class T, SERIAL::Class_id C, class P>
inline SERIAL::Class_id Scene_element<T, C, P>::get_class_id() const
{
    return id;
}


//
// make a copy of this instance
//

template <class T, SERIAL::Class_id C, class P>
inline DB::Element_base *Scene_element<T, C, P>::copy() const
{
    T *element = new T(*(T*)this);
    return element;
}


//
// Return the approximate size in bytes of the element including all its
// substructures. This is used to make decisions about garbage collection.
//

template <class T, SERIAL::Class_id C, class P>
inline size_t Scene_element<T, C, P>::get_size() const
{
    return sizeof(*this)
        + P::get_size() - sizeof(P);
}


// Check, if this object is of the given type. This is true, if either the
// class id of this object equals the given class id, or the class is
// derived from another class which has the given class id.
template <class T, SERIAL::Class_id C, class P>
inline bool Scene_element<T, C, P>::is_type_of(
    SERIAL::Class_id id) const          // the class id to check
{
    return id == C ? true : P::is_type_of(id);
}

}
}
