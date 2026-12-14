/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/
/// \file
/// \brief The Serializable definition.

#ifndef BASE_DATA_SERIAL_I_SERIAL_SERIALIZABLE_H
#define BASE_DATA_SERIAL_I_SERIAL_SERIALIZABLE_H

#include "i_serial_classid.h"

namespace MI
{
namespace SERIAL
{
// Forward declarations
class Serializer;
class Deserializer;

/// All serializable objects have to be derived from this.
class Serializable
{
  public:

    /// Virtual destructor for being able to delete a \c Serializable.
    virtual ~Serializable() = default;

    /// This will return the class id of the given object. This is needed by the serializer when it
    /// wants to write the class id in the stream. It is public because the smart pointers need to
    /// access it.
    /// \return class id of the given object
    virtual Class_id get_class_id() const = 0;

    /// This will serialize the object to the given serializer including all sub elements pointed to
    /// but serialized together with this object. The function must return a pointer behind itself
    /// (e.g. this + 1) to be able to serialize arrays.
    /// \param serializer serialize to this serializer
    /// \return pointer behind itself
    virtual const Serializable* serialize(
        Serializer* serializer) const = 0;

    /// This will deserialize the object from the given deserializer including all sub elements
    /// pointed to but serialized together with this object. The function must return a pointer
    /// behind itself (e.g. this + 1) to be able to serialize arrays.
    /// \param deserializer deserialize from here
    /// \return pointer behind itself
    virtual Serializable* deserialize(
        Deserializer* deserializer) = 0;

    /// Optional function to dump the contents of the element for debugging purposes to stdout.
    virtual void dump() const {}

};

/// The deserialization factory function returns an initialized object of a certain type which is
/// derived from Serializable.
typedef Serializable* Factory_function();

/// A generic factory method for objects that allow trivial construction.
/// \return the newly created \c Serializable
template <class T> inline Serializable * factory() { return new T; }

/// This is a base class for factories to create serializables.
class IDeserialization_factory
{
public:
    /// The deserialization factory function returns an initialized object of a certain type which 
    /// is derived from Serializable.
    /// \param class_id Class identifier of the class to be created
    virtual Serializable* serializable_factory(
        Class_id class_id) = 0;
};

}
}
#endif
