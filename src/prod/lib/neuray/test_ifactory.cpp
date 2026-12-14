/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

/** \file
 ** \brief
 **/

#include "pch.h"

#define MI_TEST_AUTO_SUITE_NAME "Regression Test Suite for prod/lib/neuray"
#define MI_TEST_IMPLEMENT_TEST_MAIN_INSTEAD_OF_MAIN

#include <base/system/test/i_test_auto_driver.h>
#include <base/system/test/i_test_auto_case.h>

#include <type_traits>

#include <mi/base/handle.h>
#include <mi/base/interface_implement.h>

#include <mi/neuraylib/factory.h>
#include <mi/neuraylib/iarray.h>
#include <mi/neuraylib/ibbox.h>
#include <mi/neuraylib/icolor.h>
#include <mi/neuraylib/icompound.h>
#include <mi/neuraylib/idata.h>
#include <mi/neuraylib/idatabase.h>
#include <mi/neuraylib/idebug_configuration.h>
#include <mi/neuraylib/idynamic_array.h>
#include <mi/neuraylib/ienum_decl.h>
#include <mi/neuraylib/ienum.h>
#include <mi/neuraylib/iextension_api.h>
#include <mi/neuraylib/ifactory.h>
#include <mi/neuraylib/imap.h>
#include <mi/neuraylib/imatrix.h>
#include <mi/neuraylib/ineuray.h>
#include <mi/neuraylib/inumber.h>
#include <mi/neuraylib/ipointer.h>
#include <mi/neuraylib/iref.h>
#include <mi/neuraylib/iscope.h>
#include <mi/neuraylib/ispectrum.h>
#include <mi/neuraylib/istring.h>
#include <mi/neuraylib/istructure_decl.h>
#include <mi/neuraylib/istructure.h>
#include <mi/neuraylib/itransaction.h>
#include <mi/neuraylib/ivector.h>
#include <mi/neuraylib/iuuid.h>

#include <mi/neuraylib/iimage.h>

#include "test_shared.h"

#define CHECK_ASSIGN( result, source, target) \
    MI_CHECK_EQUAL( result, factory->assign_from_to( source, target))
#define CHECK_ASSIGN_DEEP( result, source, target) \
    MI_CHECK_EQUAL( result, \
        factory->assign_from_to( source, target, IFactory::DEEP_ASSIGNMENT_OR_CLONE))
#define CHECK_ASSIGN_FIXED( result, source, target) \
    MI_CHECK_EQUAL( result, \
        factory->assign_from_to( source, target, IFactory::FIX_SET_OF_TARGET_KEYS))
#define CHECK_COMPARE( result, lhs, rhs) \
    MI_CHECK_EQUAL( result, factory->compare( lhs, rhs)); \
    MI_CHECK_EQUAL( -(result), factory->compare( rhs, lhs));

using mi::neuraylib::IFactory;

class Test_interface : public mi::base::Interface_implement<mi::base::IInterface>
{
};

// for test_structural_mismatch()
class Data_simple : public mi::base::Interface_implement<mi::IData_simple>
{
public:
    const char* get_type_name() const final { return "Data_simple"; }
};

// for test_structural_mismatch()
class Data_collection : public mi::base::Interface_implement<mi::IData_collection>
{
public:
    const char* get_type_name() const final { return "Data_collection"; }
    mi::Size get_length() const final { return 0; }
    const char* get_key( mi::Size index) const final { return nullptr; }
    bool has_key( const char* key) const final { return false; }
    const mi::base::IInterface* get_value( const char* key) const final { return nullptr; }
    mi::base::IInterface* get_value( const char* key) final { return nullptr; }
    const mi::base::IInterface* get_value( mi::Size index) const final { return nullptr; }
    mi::base::IInterface* get_value( mi::Size index) final { return nullptr; }
    mi::Sint32 set_value( const char* key, mi::base::IInterface* value) final { return 0; }
    mi::Sint32 set_value( mi::Size index, mi::base::IInterface* value) final { return 0; }
};

void test_null_pointer( mi::neuraylib::IFactory* factory)
{
    Data_simple simple;
    CHECK_ASSIGN( IFactory::NULL_POINTER, nullptr, &simple);
    CHECK_ASSIGN( IFactory::NULL_POINTER, &simple, nullptr);
    CHECK_ASSIGN( IFactory::NULL_POINTER, nullptr, nullptr);

    mi::base::Handle<mi::ISint32> sint32       ( factory->create<mi::ISint32>(  "Sint32"));
    mi::base::Handle<const mi::ISint32> csint32( factory->create<mi::ISint32>(  "Sint32"));
    mi::base::Handle<mi::IPointer> p_1(          factory->create<mi::IPointer>( "Pointer<Sint32>"));
    mi::base::Handle<mi::IPointer> p_2(          factory->create<mi::IPointer>( "Pointer<Sint32>"));
    mi::base::Handle<mi::IConst_pointer> cp_2(
        factory->create<mi::IConst_pointer>( "Const_pointer<Sint32>"));
    p_2->set_pointer( sint32.get());
    cp_2->set_pointer( csint32.get());

    CHECK_ASSIGN_DEEP( IFactory::NULL_POINTER, p_2.get() , p_1.get());
    CHECK_ASSIGN_DEEP( IFactory::NULL_POINTER, cp_2.get(), p_1.get());
}

void test_structural_mismatch( mi::neuraylib::IFactory* factory)
{
    Data_simple simple;
    Data_collection collection;
    CHECK_ASSIGN( IFactory::STRUCTURAL_MISMATCH, &collection, &simple);
    CHECK_ASSIGN( IFactory::STRUCTURAL_MISMATCH, &simple, &collection);
}

void test_no_conversion( mi::neuraylib::IFactory* factory, mi::neuraylib::ITransaction* transaction)
{
    mi::base::Handle<mi::ISint32> sint32( factory->create<mi::ISint32>( "Sint32"));
    mi::base::Handle<mi::IString> string( factory->create<mi::IString>( "String"));
    mi::base::Handle<mi::IRef> ref( transaction->create<mi::IRef>( "Ref"));
    mi::base::Handle<mi::IUuid> uuid( factory->create<mi::IUuid>( "Uuid"));
    mi::base::Handle<mi::IVoid> void_( factory->create<mi::IVoid>( "Void"));
    mi::base::Handle<mi::IPointer> pointer( factory->create<mi::IPointer>( "Pointer<Interface>"));
    mi::base::Handle<mi::IConst_pointer> cpointer(
       factory->create<mi::IConst_pointer>( "Const_pointer<Interface>"));
    mi::base::Handle<mi::IEnum> enum_( factory->create<mi::IEnum>( "Test_enum"));

    CHECK_ASSIGN( IFactory::NO_CONVERSION, sint32.get(),   string.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, sint32.get(),   ref.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, sint32.get(),   uuid.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, sint32.get(),   void_.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, sint32.get(),   pointer.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, sint32.get(),   cpointer.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, string.get(),   sint32.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, string.get(),   ref.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, string.get(),   uuid.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, string.get(),   void_.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, string.get(),   pointer.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, string.get(),   cpointer.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, ref.get(),      sint32.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, ref.get(),      string.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, ref.get(),      uuid.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, ref.get(),      void_.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, ref.get(),      pointer.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, ref.get(),      cpointer.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, uuid.get(),     sint32.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, uuid.get(),     string.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, uuid.get(),     ref.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, uuid.get(),     void_.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, uuid.get(),     pointer.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, uuid.get(),     cpointer.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, void_.get(),    sint32.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, void_.get(),    string.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, void_.get(),    ref.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, void_.get(),    uuid.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, void_.get(),    pointer.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, void_.get(),    cpointer.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, pointer.get(),  sint32.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, pointer.get(),  string.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, pointer.get(),  ref.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, pointer.get(),  uuid.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, pointer.get(),  void_.get());
    CHECK_ASSIGN( 0                      , pointer.get(),  cpointer.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, cpointer.get(), sint32.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, cpointer.get(), string.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, cpointer.get(), ref.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, cpointer.get(), uuid.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, cpointer.get(), void_.get());
    CHECK_ASSIGN( IFactory::INCOMPATIBLE_POINTER_TYPES, cpointer.get(), pointer.get());

    CHECK_ASSIGN( IFactory::NO_CONVERSION, sint32.get(),   enum_.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, string.get(),   enum_.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, ref.get(),      enum_.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, uuid.get(),     enum_.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, void_.get(),    enum_.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, pointer.get(),  enum_.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, cpointer.get(), enum_.get());
    CHECK_ASSIGN( 0                      , enum_.get(),    sint32.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, enum_.get(),    string.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, enum_.get(),    ref.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, enum_.get(),    uuid.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, enum_.get(),    void_.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, enum_.get(),    pointer.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, enum_.get(),    cpointer.get());
    CHECK_ASSIGN( IFactory::NO_CONVERSION, cpointer.get(), enum_.get());
}

void test_key_missing( mi::neuraylib::IFactory* factory)
{
    mi::base::Handle<mi::ISint32> dummy( factory->create<mi::ISint32>( "Sint32"));

    mi::base::Handle<mi::IMap> map( factory->create<mi::IMap>( "Map<Sint32>"));

    mi::base::Handle<mi::IMap> map_a( factory->create<mi::IMap>( "Map<Sint32>"));
    MI_CHECK_EQUAL( 0, map_a->insert( "a", dummy.get()));

    mi::base::Handle<mi::IMap> map_a_b( factory->create<mi::IMap>( "Map<Sint32>"));
    MI_CHECK_EQUAL( 0, map_a_b->insert( "a", dummy.get()));
    MI_CHECK_EQUAL( 0, map_a_b->insert( "a_b", dummy.get()));

    mi::base::Handle<mi::IMap> map_a_c( factory->create<mi::IMap>( "Map<Sint32>"));
    MI_CHECK_EQUAL( 0, map_a_c->insert( "a", dummy.get()));
    MI_CHECK_EQUAL( 0, map_a_c->insert( "a_c", dummy.get()));

    CHECK_ASSIGN_FIXED( IFactory::SOURCE_KEY_MISSING, map.get(), map_a.get());
    CHECK_ASSIGN_FIXED( IFactory::SOURCE_KEY_MISSING, map_a.get(), map_a_b.get());
    CHECK_ASSIGN_FIXED( IFactory::SOURCE_KEY_MISSING, map_a.get(), map_a_c.get());
    CHECK_ASSIGN_FIXED(
        IFactory::SOURCE_KEY_MISSING|IFactory::TARGET_KEY_MISSING, map_a_b.get(), map_a_c.get());

    CHECK_ASSIGN_FIXED( IFactory::TARGET_KEY_MISSING, map_a.get(), map.get());
    CHECK_ASSIGN_FIXED( IFactory::TARGET_KEY_MISSING, map_a_b.get(), map_a.get());
    CHECK_ASSIGN_FIXED( IFactory::TARGET_KEY_MISSING, map_a_c.get(), map_a.get());
    CHECK_ASSIGN_FIXED(
        IFactory::TARGET_KEY_MISSING|IFactory::SOURCE_KEY_MISSING, map_a_c.get(), map_a_b.get());

    CHECK_ASSIGN( 0, map_a.get(), map.get());
    MI_CHECK_EQUAL( 1, map->get_length());
    CHECK_ASSIGN( 0, map_a_b.get(), map_a.get());
    MI_CHECK_EQUAL( 2, map_a->get_length());
    CHECK_ASSIGN( 0, map_a_c.get(), map_a.get());
    MI_CHECK_EQUAL( 2, map_a->get_length());
    CHECK_ASSIGN( 0, map_a_c.get(), map_a_b.get());
    MI_CHECK_EQUAL( 2, map_a_b->get_length());

    mi::base::Handle<mi::IDynamic_array> dynamic_array1(
        factory->create<mi::IDynamic_array>( "Sint32[]"));
    mi::base::Handle<mi::IDynamic_array> dynamic_array2(
        factory->create<mi::IDynamic_array>( "Sint32[]"));
    dynamic_array1->set_length( 1);
    dynamic_array2->set_length( 2);

    CHECK_ASSIGN_FIXED( IFactory::SOURCE_KEY_MISSING, dynamic_array1.get(), dynamic_array2.get());

    CHECK_ASSIGN_FIXED( IFactory::TARGET_KEY_MISSING, dynamic_array2.get(), dynamic_array1.get());

    CHECK_ASSIGN( 0, dynamic_array2.get(), dynamic_array1.get());
    MI_CHECK_EQUAL( 2, dynamic_array1->get_length());
}

void test_different_collections( mi::neuraylib::IFactory* factory)
{
    mi::base::Handle<mi::ISint32> dummy( factory->create<mi::ISint32>( "Sint32"));

    mi::base::Handle<mi::IMap> map( factory->create<mi::IMap>( "Map<Sint32>"));
    mi::base::Handle<mi::IArray> array( factory->create<mi::IArray>( "Sint32[1]"));
    mi::base::Handle<mi::IDynamic_array> dynamic_array(
        factory->create<mi::IDynamic_array>( "Sint32[]"));
    mi::base::Handle<mi::ISint32_2> sint32_2( factory->create<mi::ISint32_2>( "Sint32<2>"));
    mi::base::Handle<mi::IStructure> structure( factory->create<mi::IStructure>( "s_empty"));

    CHECK_ASSIGN( IFactory::DIFFERENT_COLLECTIONS, map.get(), dynamic_array.get());
    CHECK_ASSIGN( IFactory::DIFFERENT_COLLECTIONS, dynamic_array.get(), map.get());
    CHECK_ASSIGN( IFactory::DIFFERENT_COLLECTIONS, dynamic_array.get(), structure.get());
    CHECK_ASSIGN( IFactory::DIFFERENT_COLLECTIONS, map.get(), structure.get());
    CHECK_ASSIGN( IFactory::DIFFERENT_COLLECTIONS, structure.get(), dynamic_array.get());
    CHECK_ASSIGN( IFactory::DIFFERENT_COLLECTIONS, structure.get(), map.get());
    MI_CHECK_EQUAL( 0, dynamic_array->push_back( dummy.get()));
    MI_CHECK_EQUAL( 0, map->insert( "0", dummy.get()));

    CHECK_ASSIGN( IFactory::DIFFERENT_COLLECTIONS, map.get(), array.get());
    CHECK_ASSIGN( IFactory::DIFFERENT_COLLECTIONS, map.get(), dynamic_array.get());
    CHECK_ASSIGN( IFactory::DIFFERENT_COLLECTIONS, dynamic_array.get(), map.get());
    CHECK_ASSIGN( IFactory::DIFFERENT_COLLECTIONS, dynamic_array.get(), array.get());
    CHECK_ASSIGN( IFactory::DIFFERENT_COLLECTIONS, array.get(), map.get());
    CHECK_ASSIGN( IFactory::DIFFERENT_COLLECTIONS, array.get(), dynamic_array.get());

    MI_CHECK_EQUAL( 0, map->erase( "0"));
    MI_CHECK_EQUAL( 0, map->insert( "x", dummy.get()));
    MI_CHECK_EQUAL( 0, map->insert( "y", dummy.get()));

    CHECK_ASSIGN( IFactory::DIFFERENT_COLLECTIONS, map.get(), sint32_2.get());
    CHECK_ASSIGN( IFactory::DIFFERENT_COLLECTIONS, sint32_2.get(), map.get());
}

void test_non_idata_values(
    mi::neuraylib::IFactory* factory, mi::neuraylib::ITransaction* transaction)
{
    mi::base::Handle<Test_interface> interface1( new Test_interface);
    mi::base::Handle<Test_interface> interface2( new Test_interface);
    mi::base::Handle<mi::IRef> ref( transaction->create<mi::IRef>( "Ref"));

    mi::base::Handle<mi::IMap> map1( factory->create<mi::IMap>( "Map<Interface>"));
    mi::base::Handle<mi::IMap> map2( factory->create<mi::IMap>( "Map<Interface>"));
    MI_CHECK_EQUAL( 0, map1->insert( "key", interface1.get()));
    MI_CHECK_EQUAL( 0, map2->insert( "key", interface2.get()));
    CHECK_ASSIGN( IFactory::NON_IDATA_VALUES, map1.get(), map2.get());

    mi::base::Handle<mi::IArray> array1( factory->create<mi::IArray>( "Interface[1]"));
    mi::base::Handle<mi::IArray> array2( factory->create<mi::IArray>( "Interface[1]"));
    MI_CHECK_EQUAL( 0, array1->set_element( 0, interface1.get()));
    MI_CHECK_EQUAL( 0, array2->set_element( 0, interface2.get()));
    CHECK_ASSIGN( IFactory::NON_IDATA_VALUES, array1.get(), array2.get());

    mi::base::Handle<mi::IDynamic_array> dynamic_array1(
        factory->create<mi::IDynamic_array>( "Interface[]"));
    mi::base::Handle<mi::IDynamic_array> dynamic_array2(
        factory->create<mi::IDynamic_array>( "Interface[]"));
    dynamic_array1->set_length( 1);
    dynamic_array2->set_length( 1);
    MI_CHECK_EQUAL( 0, dynamic_array1->set_element( 0, interface1.get()));
    MI_CHECK_EQUAL( 0, dynamic_array2->set_element( 0, interface2.get()));
    CHECK_ASSIGN( IFactory::NON_IDATA_VALUES, dynamic_array1.get(), dynamic_array2.get());

    mi::base::Handle<mi::IStructure> structure1( factory->create<mi::IStructure>( "s_interface"));
    mi::base::Handle<mi::IStructure> structure2( factory->create<mi::IStructure>( "s_interface"));
    MI_CHECK_EQUAL( 0, structure1->set_value( zero_size, interface1.get()));
    MI_CHECK_EQUAL( 0, structure2->set_value( zero_size, interface2.get()));
    CHECK_ASSIGN( IFactory::NON_IDATA_VALUES, structure1.get(), structure2.get());

    mi::base::Handle<mi::ISint32> sint32( factory->create<mi::ISint32>( "Sint32"));
    mi::base::Handle<const mi::ISint32> csint32( factory->create<mi::ISint32>( "Sint32"));
    mi::base::Handle<Test_interface> interface( new Test_interface);
    mi::base::Handle<const Test_interface> cinterface( new Test_interface);
    mi::base::Handle<mi::IPointer> p_1( factory->create<mi::IPointer>( "Pointer<Interface>"));
    mi::base::Handle<mi::IPointer> p_2( factory->create<mi::IPointer>( "Pointer<Interface>"));
    mi::base::Handle<mi::IConst_pointer> cp_2(
        factory->create<mi::IConst_pointer>( "Const_pointer<Interface>"));

    p_1->set_pointer( sint32.get());
    p_2->set_pointer( interface.get());
    cp_2->set_pointer( cinterface.get());
    CHECK_ASSIGN_DEEP( IFactory::NON_IDATA_VALUES, p_2.get() , p_1.get());
    CHECK_ASSIGN_DEEP( IFactory::NON_IDATA_VALUES, cp_2.get(), p_1.get());

    p_1->set_pointer( interface.get());
    p_2->set_pointer( sint32.get());
    cp_2->set_pointer( csint32.get());
    CHECK_ASSIGN_DEEP( IFactory::NON_IDATA_VALUES, p_2.get() , p_1.get());
    CHECK_ASSIGN_DEEP( IFactory::NON_IDATA_VALUES, cp_2.get(), p_1.get());

    // clone()
    mi::base::Handle<mi::IMap> map1_clone( factory->clone<mi::IMap>( map1.get()));
    MI_CHECK( !map1_clone);
    mi::base::Handle<mi::IArray> array1_clone( factory->clone<mi::IArray>( array1.get()));
    MI_CHECK( !array1_clone);
    mi::base::Handle<mi::IDynamic_array> dynamic_array1_clone(
        factory->clone<mi::IDynamic_array>( dynamic_array1.get()));
    mi::base::Handle<mi::IStructure> structure1_clone(
        factory->clone<mi::IStructure>( structure1.get()));
    MI_CHECK( !structure1_clone);

    // clone() with IRef, does work
    mi::base::Handle<mi::IMap> map3( transaction->create<mi::IMap>( "Map<Ref>"));
    mi::base::Handle<mi::IMap> map3_clone( factory->clone<mi::IMap>( map3.get()));
    MI_CHECK( map3_clone); // empty map
    map3->insert( "key", ref.get());
    map3_clone = factory->clone<mi::IMap>( map3.get());
    MI_CHECK( map3_clone); // non-empty map
    MI_CHECK_EQUAL( 1, map3_clone->get_length());
    mi::base::Handle<mi::IArray> array3( transaction->create<mi::IArray>( "Ref[1]"));
    mi::base::Handle<mi::IArray> array3_clone( factory->clone<mi::IArray>( array3.get()));
    MI_CHECK( array3_clone);
    MI_CHECK_EQUAL( 1, array3_clone->get_length());
    mi::base::Handle<mi::IDynamic_array> dynamic_array3(
        transaction->create<mi::IDynamic_array>( "Ref[]"));
    mi::base::Handle<mi::IDynamic_array> dynamic_array3_clone(
        factory->clone<mi::IDynamic_array>( dynamic_array3.get()));
    MI_CHECK( dynamic_array3_clone); // empty dynamic map
    dynamic_array3->push_back( ref.get());
    dynamic_array3_clone = factory->clone<mi::IDynamic_array>( dynamic_array3.get());
    MI_CHECK( dynamic_array3_clone); // non-empty dynamic map
    MI_CHECK_EQUAL( 1, dynamic_array3_clone->get_length());
    mi::base::Handle<mi::IStructure> structure3( transaction->create<mi::IStructure>( "s_ref"));
    mi::base::Handle<mi::IStructure> structure3_clone(
       factory->clone<mi::IStructure>( structure3.get()));
    MI_CHECK( structure3_clone);
    MI_CHECK_EQUAL( 1, structure3_clone->get_length());

    // clone() with "Interface[1]"
    mi::base::Handle<mi::IString> array4_string( transaction->create<mi::IString>( "String"));
    mi::base::Handle<mi::IArray> array4( transaction->create<mi::IArray>("Interface[1]"));
    MI_CHECK_EQUAL( 0, array4->set_element( 0, array4_string.get()));
    mi::base::Handle<mi::IArray> array4_clone( factory->clone<mi::IArray>( array4.get()));
    MI_CHECK( array4_clone);
    MI_CHECK_EQUAL( 1, array4_clone->get_length());
    array4_string = array4_clone->get_element<mi::IString>( 0);
    MI_CHECK( array4_string);

    // clone() with "Interface[]"
    mi::base::Handle<mi::IString> array5_string(
        transaction->create<mi::IString>( "String"));
    mi::base::Handle<mi::IDynamic_array> array5(
        transaction->create<mi::IDynamic_array>("Interface[]"));
    array5->set_length( 1);
    MI_CHECK_EQUAL( 0, array5->set_element( 0, array5_string.get()));
    mi::base::Handle<mi::IDynamic_array> array5_clone(
        factory->clone<mi::IDynamic_array>( array5.get()));
    MI_CHECK( array5_clone);
    MI_CHECK_EQUAL( 1, array5_clone->get_length());
    array5_string = array5_clone->get_element<mi::IString>( 0);
    MI_CHECK( array5_string);

    // clone() with map with "Interface[1]" (happens with im/exporter options)
    mi::base::Handle<mi::IString> map4_string( transaction->create<mi::IString>( "String"));
    mi::base::Handle<mi::IArray> map4_array( transaction->create<mi::IArray>("Interface[1]"));
    MI_CHECK_EQUAL( 0, map4_array->set_element( 0, map4_string.get()));
    mi::base::Handle<mi::IMap> map4( transaction->create<mi::IMap>( "Map<Interface>"));
    MI_CHECK_EQUAL( 0, map4->insert( "foo", map4_array.get()));
    mi::base::Handle<mi::IMap> map4_clone( factory->clone<mi::IMap>( map4.get()));
    MI_CHECK( map4_clone);
    MI_CHECK_EQUAL( 1, map4_clone->get_length());
    map4_array = map4_clone->get_value<mi::IArray>( "foo");
    MI_CHECK_EQUAL( 1, map4_array->get_length());
    map4_string = map4_array->get_element<mi::IString>( 0);
    MI_CHECK( map4_string);

    // clone() with map with "Interface[]" (happens with im/exporter options)
    mi::base::Handle<mi::IString> map5_string( transaction->create<mi::IString>( "String"));
    mi::base::Handle<mi::IDynamic_array> map5_array(
       transaction->create<mi::IDynamic_array>("Interface[]"));
    map5_array->set_length( 1);
    MI_CHECK_EQUAL( 0, map5_array->set_element( 0, map5_string.get()));
    mi::base::Handle<mi::IMap> map5( transaction->create<mi::IMap>( "Map<Interface>"));
    MI_CHECK_EQUAL( 0, map5->insert( "foo", map5_array.get()));
    mi::base::Handle<mi::IMap> map5_clone( factory->clone<mi::IMap>( map5.get()));
    MI_CHECK( map5_clone);
    MI_CHECK_EQUAL( 1, map5_clone->get_length());
    map5_array = map5_clone->get_value<mi::IDynamic_array>( "foo");
    MI_CHECK_EQUAL( 1, map5_array->get_length());
    map5_string = map5_array->get_element<mi::IString>( 0);
    MI_CHECK( map5_string);
}

void test_incompatible_pointer_types( mi::neuraylib::IFactory* factory)
{
    mi::base::Handle<mi::ISint32> sint32( factory->create<mi::ISint32>( "Sint32"));
    mi::base::Handle<mi::IUint32> uint32( factory->create<mi::IUint32>( "Uint32"));
    mi::base::Handle<Test_interface> interface( new Test_interface);
    mi::base::Handle<mi::IPointer> p_sint32( factory->create<mi::IPointer>( "Pointer<Sint32>"));
    mi::base::Handle<mi::IPointer> p_uint32( factory->create<mi::IPointer>( "Pointer<Uint32>"));
    mi::base::Handle<mi::IPointer> p_image(
        factory->create<mi::IPointer>( "Pointer<Interface>"));

    mi::base::Handle<const mi::ISint32> csint32( factory->create<mi::ISint32>( "Sint32"));
    mi::base::Handle<const mi::IUint32> cuint32( factory->create<mi::IUint32>( "Uint32"));
    mi::base::Handle<const Test_interface> cinterface( new Test_interface);
    mi::base::Handle<mi::IConst_pointer> cp_csint32(
        factory->create<mi::IConst_pointer>( "Const_pointer<Sint32>"));
    mi::base::Handle<mi::IConst_pointer> cp_cuint32(
       factory->create<mi::IConst_pointer>( "Const_pointer<Uint32>"));
    mi::base::Handle<mi::IConst_pointer> cp_cimage(
        factory->create<mi::IConst_pointer>( "Const_pointer<Interface>"));

    // from IPointer to IPointer, shallow
    MI_CHECK_EQUAL( 0, p_sint32->set_pointer( sint32.get()));
    MI_CHECK_EQUAL( 0, p_uint32->set_pointer( uint32.get()));
    MI_CHECK_EQUAL( 0, p_image->set_pointer( interface.get()));

    MI_CHECK_EQUAL( 0, cp_csint32->set_pointer( csint32.get()));
    MI_CHECK_EQUAL( 0, cp_cuint32->set_pointer( cuint32.get()));
    MI_CHECK_EQUAL( 0, cp_cimage->set_pointer( cinterface.get()));

    CHECK_ASSIGN( IFactory::INCOMPATIBLE_POINTER_TYPES, p_uint32.get(), p_sint32.get());
    CHECK_ASSIGN( IFactory::INCOMPATIBLE_POINTER_TYPES, p_image.get(), p_sint32.get());
    CHECK_ASSIGN( IFactory::INCOMPATIBLE_POINTER_TYPES, p_sint32.get(), p_uint32.get());
    CHECK_ASSIGN( IFactory::INCOMPATIBLE_POINTER_TYPES, p_image.get(), p_uint32.get());

    CHECK_ASSIGN( 0, p_sint32.get(), p_sint32.get());
    CHECK_ASSIGN( 0, p_uint32.get(), p_uint32.get());
    CHECK_ASSIGN( 0, p_image.get(), p_image.get());
    CHECK_ASSIGN( 0, p_sint32.get(), p_image.get());
    CHECK_ASSIGN( 0, p_uint32.get(), p_image.get());

    // from IConst_pointer to IPointer, shallow
    MI_CHECK_EQUAL( 0, p_sint32->set_pointer( sint32.get()));
    MI_CHECK_EQUAL( 0, p_uint32->set_pointer( uint32.get()));
    MI_CHECK_EQUAL( 0, p_image->set_pointer( interface.get()));

    MI_CHECK_EQUAL( 0, cp_csint32->set_pointer( csint32.get()));
    MI_CHECK_EQUAL( 0, cp_cuint32->set_pointer( cuint32.get()));
    MI_CHECK_EQUAL( 0, cp_cimage->set_pointer( cinterface.get()));

    CHECK_ASSIGN( IFactory::INCOMPATIBLE_POINTER_TYPES, cp_csint32.get(), p_sint32.get());
    CHECK_ASSIGN( IFactory::INCOMPATIBLE_POINTER_TYPES, cp_cuint32.get(), p_sint32.get());
    CHECK_ASSIGN( IFactory::INCOMPATIBLE_POINTER_TYPES, cp_cimage.get(), p_sint32.get());
    CHECK_ASSIGN( IFactory::INCOMPATIBLE_POINTER_TYPES, cp_csint32.get(), p_uint32.get());
    CHECK_ASSIGN( IFactory::INCOMPATIBLE_POINTER_TYPES, cp_cuint32.get(), p_uint32.get());
    CHECK_ASSIGN( IFactory::INCOMPATIBLE_POINTER_TYPES, cp_cimage.get(), p_uint32.get());
    CHECK_ASSIGN( IFactory::INCOMPATIBLE_POINTER_TYPES, cp_csint32.get(), p_image.get());
    CHECK_ASSIGN( IFactory::INCOMPATIBLE_POINTER_TYPES, cp_cuint32.get(), p_image.get());
    CHECK_ASSIGN( IFactory::INCOMPATIBLE_POINTER_TYPES, cp_cimage.get(), p_image.get());

    // to IConst_pointer, shallow
    CHECK_ASSIGN( IFactory::INCOMPATIBLE_POINTER_TYPES, cp_cuint32.get(), cp_csint32.get());
    CHECK_ASSIGN( IFactory::INCOMPATIBLE_POINTER_TYPES, cp_cimage.get(), cp_csint32.get());
    CHECK_ASSIGN( IFactory::INCOMPATIBLE_POINTER_TYPES, cp_csint32.get(), cp_cuint32.get());
    CHECK_ASSIGN( IFactory::INCOMPATIBLE_POINTER_TYPES, cp_cimage.get(), cp_cuint32.get());
    CHECK_ASSIGN( IFactory::INCOMPATIBLE_POINTER_TYPES,   p_uint32.get(), cp_csint32.get());
    CHECK_ASSIGN( IFactory::INCOMPATIBLE_POINTER_TYPES,   p_image.get(), cp_csint32.get());
    CHECK_ASSIGN( IFactory::INCOMPATIBLE_POINTER_TYPES,   p_sint32.get(), cp_cuint32.get());
    CHECK_ASSIGN( IFactory::INCOMPATIBLE_POINTER_TYPES,   p_image.get(), cp_cuint32.get());

    CHECK_ASSIGN( 0, cp_csint32.get(), cp_csint32.get());
    CHECK_ASSIGN( 0, cp_cuint32.get(), cp_cuint32.get());
    CHECK_ASSIGN( 0, cp_cimage.get(), cp_cimage.get());
    CHECK_ASSIGN( 0, cp_csint32.get(), cp_cimage.get());
    CHECK_ASSIGN( 0, cp_cuint32.get(), cp_cimage.get());
    CHECK_ASSIGN( 0,   p_sint32.get(), cp_csint32.get());
    CHECK_ASSIGN( 0,   p_uint32.get(), cp_cuint32.get());
    CHECK_ASSIGN( 0,   p_image.get(), cp_cimage.get());
    CHECK_ASSIGN( 0,   p_sint32.get(), cp_cimage.get());
    CHECK_ASSIGN( 0,   p_uint32.get(), cp_cimage.get());
}

void test_deep_assignment_to_const_pointer(
    mi::neuraylib::IFactory* factory, mi::neuraylib::ITransaction* transaction)
{
    mi::base::Handle<mi::IConst_pointer> cp_1(
        factory->create<mi::IConst_pointer>( "Const_pointer<Sint32>"));
    mi::base::Handle<mi::IConst_pointer> cp_2(
        factory->create<mi::IConst_pointer>( "Const_pointer<Sint32>"));
    CHECK_ASSIGN_DEEP( IFactory::DEEP_ASSIGNMENT_TO_CONST_POINTER, cp_1.get(), cp_2.get());
    CHECK_ASSIGN     ( 0,                                          cp_1.get(), cp_2.get());
}

void test_idata_simple( mi::neuraylib::IFactory* factory, mi::neuraylib::ITransaction* transaction)
{
    // ISint32
    mi::base::Handle<mi::ISint32> sint32_1( factory->create<mi::ISint32>( "Sint32"));
    mi::base::Handle<mi::ISint32> sint32_2( factory->create<mi::ISint32>( "Sint32"));
    sint32_1->set_value( 42);
    sint32_2->set_value( 43);
    MI_CHECK_NOT_EQUAL( sint32_1->get_value<mi::Sint32>(), sint32_2->get_value<mi::Sint32>());
    CHECK_COMPARE( -1, sint32_1.get(), sint32_2.get());
    CHECK_ASSIGN( 0, sint32_1.get(), sint32_2.get());
    MI_CHECK_EQUAL( sint32_1->get_value<mi::Sint32>(), sint32_2->get_value<mi::Sint32>());
    CHECK_COMPARE( 0, sint32_1.get(), sint32_2.get());

    // IString
    mi::base::Handle<mi::IString> string_1( factory->create<mi::IString>( "String"));
    mi::base::Handle<mi::IString> string_2( factory->create<mi::IString>( "String"));
    string_1->set_c_str( "42");
    string_2->set_c_str( "43");
    MI_CHECK_NOT_EQUAL_CSTR( string_1->get_c_str(), string_2->get_c_str());
    CHECK_COMPARE( -1, string_1.get(), string_2.get());
    CHECK_ASSIGN( 0, string_1.get(), string_2.get());
    MI_CHECK_EQUAL_CSTR( string_1->get_c_str(), string_2->get_c_str());
    CHECK_COMPARE( 0, string_1.get(), string_2.get());

    // IRef
    mi::base::Handle<mi::IRef> ref_1( transaction->create<mi::IRef>( "Ref"));
    mi::base::Handle<mi::IRef> ref_2( transaction->create<mi::IRef>( "Ref"));
    ref_1->set_reference( "image_1");
    ref_2->set_reference( "image_2");
    CHECK_COMPARE( -1, ref_1.get(), ref_2.get());
    CHECK_ASSIGN( 0, ref_1.get(), ref_2.get());
    MI_CHECK_EQUAL_CSTR( ref_2->get_reference_name(), "image_1");
    CHECK_COMPARE( 0, ref_1.get(), ref_2.get());
    ref_1->set_reference( zero_string);
    CHECK_COMPARE( -1, ref_1.get(), ref_2.get());

    // IUuid
    mi::base::Uuid uuid_small;
    uuid_small.m_id1 = 0x12345678;
    uuid_small.m_id2 = 0x87654321;
    uuid_small.m_id3 = 0x00000001;
    uuid_small.m_id4 = 0x10000000;
    mi::base::Uuid uuid_large = uuid_small;
    uuid_large.m_id1 = 0xffffffff;
    mi::base::Handle<mi::IUuid> uuid_1( factory->create<mi::IUuid>( "Uuid"));
    mi::base::Handle<mi::IUuid> uuid_2( factory->create<mi::IUuid>( "Uuid"));
    uuid_1->set_uuid( uuid_small);
    uuid_2->set_uuid( uuid_large);
    MI_CHECK( uuid_1->get_uuid() < uuid_2->get_uuid());
    CHECK_COMPARE( -1, uuid_1.get(), uuid_2.get());
    CHECK_ASSIGN( 0, uuid_1.get(), uuid_2.get());
    MI_CHECK( uuid_1->get_uuid() == uuid_2->get_uuid());
    CHECK_COMPARE( 0, uuid_1.get(), uuid_2.get());

    // IVoid
    mi::base::Handle<mi::IVoid> void_1( factory->create<mi::IVoid>( "Void"));
    mi::base::Handle<mi::IVoid> void_2( factory->create<mi::IVoid>( "Void"));
    CHECK_ASSIGN( 0, void_1.get(), void_2.get());
    CHECK_COMPARE( 0, void_1.get(), void_2.get());

    // IPointer
    sint32_1->set_value( 42);
    sint32_2->set_value( 43);
    mi::base::Handle<mi::IPointer> pointer_1( factory->create<mi::IPointer>( "Pointer<Sint32>"));
    mi::base::Handle<mi::IPointer> pointer_2( factory->create<mi::IPointer>( "Pointer<Sint32>"));
    mi::base::Handle<mi::ISint32> m_sint32( pointer_2->get_pointer<mi::ISint32>());
    MI_CHECK( !m_sint32);
    MI_CHECK_EQUAL( 0, pointer_1->set_pointer( sint32_1.get()));
    CHECK_COMPARE( 1, pointer_1.get(), pointer_2.get());
    CHECK_ASSIGN( 0, pointer_1.get(), pointer_2.get());
    m_sint32 = pointer_2->get_pointer<mi::ISint32>();
    MI_CHECK( m_sint32);
    CHECK_COMPARE( 0, pointer_1.get(), pointer_2.get());
    pointer_1->set_pointer( nullptr);
    CHECK_COMPARE( -1, pointer_1.get(), pointer_2.get());

    // IConst_pointer
    mi::base::Handle<mi::IConst_pointer> cpointer_1(
        factory->create<mi::IConst_pointer>( "Const_pointer<Sint32>"));
    mi::base::Handle<mi::IConst_pointer> cpointer_2(
        factory->create<mi::IConst_pointer>( "Const_pointer<Sint32>"));
    mi::base::Handle<const mi::ISint32> c_sint32( cpointer_2->get_pointer<mi::ISint32>());
    MI_CHECK( !c_sint32);
    MI_CHECK_EQUAL( 0, cpointer_1->set_pointer( sint32_1.get()));
    CHECK_COMPARE( 1, cpointer_1.get(), cpointer_2.get());
    CHECK_ASSIGN( 0, cpointer_1.get(), cpointer_2.get());
    c_sint32 = cpointer_2->get_pointer<mi::ISint32>();
    MI_CHECK( c_sint32);
    CHECK_COMPARE( 0, cpointer_1.get(), cpointer_2.get());
    cpointer_1->set_pointer( nullptr);
    CHECK_COMPARE( -1, cpointer_1.get(), cpointer_2.get());

    // IEnum
    mi::base::Handle<mi::IEnum> enum_1( factory->create<mi::IEnum>( "Test_enum"));
    mi::base::Handle<mi::IEnum> enum_2( factory->create<mi::IEnum>( "Test_enum"));
    enum_1->set_value_by_name( "EINS");
    enum_2->set_value_by_name( "TWO");
    MI_CHECK_NOT_EQUAL( enum_1->get_value(), enum_2->get_value());
    MI_CHECK_NOT_EQUAL_CSTR( enum_1->get_value_by_name(), enum_2->get_value_by_name());
    CHECK_COMPARE( -1, enum_1.get(), enum_2.get());
    CHECK_ASSIGN( 0, enum_1.get(), enum_2.get());
    MI_CHECK_EQUAL_CSTR( enum_2->get_value_by_name(), "EINS");
    MI_CHECK_EQUAL( enum_2->get_value(), 1);
    CHECK_COMPARE( 0, enum_1.get(), enum_2.get());
    // IFloat32 => ISint32 conversion
    mi::base::Handle<mi::IFloat32> float32( factory->create<mi::IFloat32>( "Float32"));
    float32->set_value( -42.42);
    MI_CHECK_NOT_EQUAL( sint32_1->get_value<mi::Sint32>(), float32->get_value<mi::Float32>());
    CHECK_ASSIGN( 0, sint32_1.get(), float32.get());
    MI_CHECK_EQUAL( sint32_1->get_value<mi::Sint32>(), float32->get_value<mi::Float32>());

    // clone()
    mi::base::Handle<mi::ISint32> sint32_1_clone( factory->clone<mi::ISint32>( sint32_1.get()));
    MI_CHECK( sint32_1_clone);
    mi::base::Handle<mi::IString> string_1_clone( factory->clone<mi::IString>( string_1.get()));
    MI_CHECK( string_1_clone);
    mi::base::Handle<mi::IRef> ref_1_clone( factory->clone<mi::IRef>( ref_1.get()));
    MI_CHECK( ref_1_clone);
    mi::base::Handle<mi::IUuid> uuid_1_clone( factory->clone<mi::IUuid>( uuid_1.get()));
    MI_CHECK( uuid_1_clone);
    mi::base::Handle<mi::IVoid> void_1_clone( factory->clone<mi::IVoid>( void_1.get()));
    MI_CHECK( void_1_clone);
    mi::base::Handle<mi::IPointer> pointer_1_clone( factory->clone<mi::IPointer>( pointer_1.get()));
    MI_CHECK( pointer_1_clone);
    mi::base::Handle<mi::IConst_pointer> cpointer_1_clone(
        factory->clone<mi::IConst_pointer>( cpointer_1.get()));
    MI_CHECK( cpointer_1_clone);
    mi::base::Handle<mi::IEnum> enum_1_clone( factory->clone<mi::IEnum>( enum_1.get()));
    MI_CHECK( enum_1_clone);
}

void test_idata_collection( mi::neuraylib::IFactory* factory)
{
    mi::base::Handle<mi::ISint32> sint32_1( factory->create<mi::ISint32>( "Sint32"));
    mi::base::Handle<mi::ISint32> sint32_2( factory->create<mi::ISint32>( "Sint32"));
    mi::base::Handle<mi::ISint32> tmp;

    // IArray
    sint32_1->set_value( 1);
    sint32_2->set_value( 2);
    mi::base::Handle<mi::IArray> array_1( factory->create<mi::IArray>( "Sint32[1]"));
    mi::base::Handle<mi::IArray> array_2( factory->create<mi::IArray>( "Sint32[1]"));
    array_1->set_element( 0, sint32_1.get());
    array_2->set_element( 0, sint32_2.get());
    tmp = array_2->get_element<mi::ISint32>( 0);
    MI_CHECK_NOT_EQUAL( tmp->get_value<mi::Sint32>(), sint32_1->get_value<mi::Sint32>());
    CHECK_COMPARE( -1, array_1.get(), array_2.get());
    CHECK_ASSIGN( 0, array_1.get(), array_2.get());
    tmp = array_2->get_element<mi::ISint32>( 0);
    MI_CHECK_EQUAL( tmp->get_value<mi::Sint32>(), sint32_1->get_value<mi::Sint32>());
    CHECK_COMPARE( 0, array_1.get(), array_2.get());

    // IDynamic_array
    sint32_1->set_value( 1);
    sint32_2->set_value( 2);
    mi::base::Handle<mi::IDynamic_array> dynamic_array_1(
        factory->create<mi::IDynamic_array>( "Sint32[]"));
    mi::base::Handle<mi::IDynamic_array> dynamic_array_2(
        factory->create<mi::IDynamic_array>( "Sint32[]"));
    dynamic_array_1->set_length( 1);
    dynamic_array_2->set_length( 1);
    dynamic_array_1->set_element( 0, sint32_1.get());
    dynamic_array_2->set_element( 0, sint32_2.get());
    tmp = dynamic_array_2->get_element<mi::ISint32>( 0);
    MI_CHECK_NOT_EQUAL( tmp->get_value<mi::Sint32>(), sint32_1->get_value<mi::Sint32>());
    CHECK_COMPARE( -1, dynamic_array_1.get(), dynamic_array_2.get());
    CHECK_ASSIGN( 0, dynamic_array_1.get(), dynamic_array_2.get());
    tmp = dynamic_array_2->get_element<mi::ISint32>( 0);
    MI_CHECK_EQUAL( tmp->get_value<mi::Sint32>(), sint32_1->get_value<mi::Sint32>());
    CHECK_COMPARE( 0, dynamic_array_1.get(), dynamic_array_2.get());

    // IMap
    sint32_1->set_value( 1);
    sint32_2->set_value( 2);
    mi::base::Handle<mi::IMap> map_1( factory->create<mi::IMap>( "Map<Sint32>"));
    mi::base::Handle<mi::IMap> map_2( factory->create<mi::IMap>( "Map<Sint32>"));
    map_1->insert( "key", sint32_1.get());
    map_2->insert( "key", sint32_2.get());
    tmp = map_2->get_value<mi::ISint32>( "key");
    MI_CHECK_NOT_EQUAL( tmp->get_value<mi::Sint32>(), sint32_1->get_value<mi::Sint32>());
    CHECK_COMPARE( -1, map_1.get(), map_2.get());
    CHECK_ASSIGN( 0, map_1.get(), map_2.get());
    tmp = map_2->get_value<mi::ISint32>( "key");
    MI_CHECK_EQUAL( tmp->get_value<mi::Sint32>(), sint32_1->get_value<mi::Sint32>());
    CHECK_COMPARE( 0, map_1.get(), map_2.get());

    // ISint32_2
    mi::base::Handle<mi::ISint32_2> vector_1( factory->create<mi::ISint32_2>( "Sint32<2>"));
    mi::base::Handle<mi::ISint32_2> vector_2( factory->create<mi::ISint32_2>( "Sint32<2>"));
    MI_CHECK( vector_1);
    MI_CHECK( vector_2);
    vector_1->set_value( 0, 0, 1);
    vector_2->set_value( 0, 0, 2);
    MI_CHECK_NOT_EQUAL(
        vector_2->get_value<mi::Sint32>( 0, 0), vector_1->get_value<mi::Sint32>( 0, 0));
    CHECK_COMPARE( -1, vector_1.get(), vector_2.get());
    CHECK_ASSIGN( 0, vector_1.get(), vector_2.get());
    MI_CHECK_EQUAL( vector_2->get_value<mi::Sint32>( 0, 0), vector_1->get_value<mi::Sint32>( 0, 0));
    CHECK_COMPARE( 0, vector_1.get(), vector_2.get());

    // IBbox3
    mi::base::Handle<mi::IBbox3> bbox_1( factory->create<mi::IBbox3>( "Bbox3"));
    mi::base::Handle<mi::IBbox3> bbox_2( factory->create<mi::IBbox3>( "Bbox3"));
    MI_CHECK( bbox_1);
    MI_CHECK( bbox_2);
    bbox_1->set_value( 1, 2, 1);
    bbox_2->set_value( 1, 2, 2);
    MI_CHECK_NOT_EQUAL( bbox_2->get_value<mi::Sint32>( 1, 2), bbox_1->get_value<mi::Sint32>( 1, 2));
    CHECK_COMPARE( -1, bbox_1.get(), bbox_2.get());
    CHECK_ASSIGN( 0, bbox_1.get(), bbox_2.get());
    MI_CHECK_EQUAL( bbox_2->get_value<mi::Sint32>( 1, 2), bbox_1->get_value<mi::Sint32>( 1, 2));
    CHECK_COMPARE( 0, bbox_1.get(), bbox_2.get());

    // IStructure
    sint32_1->set_value( 1);
    sint32_2->set_value( 2);
    mi::base::Handle<mi::IStructure> structure_1( factory->create<mi::IStructure>( "s_sint32"));
    mi::base::Handle<mi::IStructure> structure_2( factory->create<mi::IStructure>( "s_sint32"));
    structure_1->set_value( zero_size, sint32_1.get());
    structure_2->set_value( zero_size, sint32_2.get());
    tmp = structure_2->get_value<mi::ISint32>( zero_size);
    MI_CHECK_NOT_EQUAL( tmp->get_value<mi::Sint32>(), sint32_1->get_value<mi::Sint32>());
    CHECK_COMPARE( -1, structure_1.get(), structure_2.get());
    CHECK_ASSIGN( 0, structure_1.get(), structure_2.get());
    tmp = structure_2->get_value<mi::ISint32>( zero_size);
    MI_CHECK_EQUAL( tmp->get_value<mi::Sint32>(), sint32_1->get_value<mi::Sint32>());
    CHECK_COMPARE( 0, structure_1.get(), structure_2.get());
    // clone()
    mi::base::Handle<mi::IArray> array_1_clone( factory->clone<mi::IArray>( array_1.get()));
    MI_CHECK( array_1_clone);
    mi::base::Handle<mi::IDynamic_array> dynamic_array_1_clone(
        factory->clone<mi::IDynamic_array>( dynamic_array_1.get()));
    MI_CHECK( dynamic_array_1_clone);
    mi::base::Handle<mi::IMap> map_1_clone( factory->clone<mi::IMap>( map_1.get()));
    MI_CHECK( map_1_clone);
    mi::base::Handle<mi::ISint32_2> vector_1_clone( factory->clone<mi::ISint32_2>( vector_1.get()));
    MI_CHECK( vector_1_clone);
    mi::base::Handle<mi::IStructure> structure_1_clone(
        factory->clone<mi::IStructure>( structure_1.get()));
    MI_CHECK( structure_1_clone);
}

template<class I>
void test_type_traits_helper(
    mi::neuraylib::IFactory* factory,
    mi::neuraylib::ITransaction* transaction,
    const char* type_name)
{
    mi::base::Handle<mi::IData> data;
    std::string type_name_str( type_name);

    // check Type_traits
    std::string type_name_I = mi::Type_traits<I>::get_type_name();
    using P = typename mi::Type_traits<I>::Primitive_type;
    std::string type_name_P = mi::Type_traits<P>::get_type_name();
    using II = typename mi::Type_traits<P>::Interface_type;

    if( type_name_str.substr( 0, 3) == "Ref") {
        // the type traits map IRef to "Ref", and IRef/IString ambiguity for const char*
        MI_CHECK_EQUAL( type_name_I, "Ref");
        MI_CHECK_EQUAL( type_name_P, "String");
    } else if( type_name_str == "Size") {
        // Size/Uint64 ambiguity for mi::Uint64
        MI_CHECK_EQUAL( type_name_I, type_name_str);
        MI_CHECK_EQUAL( type_name_P, "Uint64");
    } else if( type_name_str == "Difference") {
        // Difference/Sint64 ambiguity for mi::Sint64
        MI_CHECK_EQUAL( type_name_I, type_name_str);
        MI_CHECK_EQUAL( type_name_P, "Sint64");
    } else if( type_name_str == "Color3") {
        // Color3/Color ambiguity for mi::math::Color
        MI_CHECK_EQUAL( type_name_I, type_name_str);
        MI_CHECK_EQUAL( type_name_P, "Color");
    } else {
        MI_CHECK_EQUAL( type_name_I, type_name_str);
        MI_CHECK_EQUAL( type_name_P, type_name_str);
        MI_CHECK( (std::is_same<II, I>::value));
    }

    // check IFactory::create<T>( const char*)
    data = factory->create<I>( type_name);
    if( type_name_str.substr( 0, 3) == "Ref") {
        // IFactory cannot handle IRef
        MI_CHECK( !data);
    } else {
        MI_CHECK( data);
        MI_CHECK( type_name_str == data->get_type_name());
    }

    // check IFactory::create<T>()
    data = factory->create<I>();
    if( type_name_str.substr( 0, 3) == "Ref") {
        // IFactory cannot handle IRef
        MI_CHECK( !data);
    } else {
        MI_CHECK( data);
        MI_CHECK( type_name_str == data->get_type_name());
    }

    // check ITransaction::create<T>( const char*)
    data = transaction->create<I>( type_name);
    MI_CHECK( data);
    MI_CHECK( type_name_str == data->get_type_name());

    // check ITransaction::create<T>()
    data = transaction->create<I>();
    MI_CHECK( data);
    MI_CHECK( type_name_str == data->get_type_name());
}

void test_type_traits( mi::neuraylib::IFactory* factory, mi::neuraylib::ITransaction* transaction)
{
    // IData_simple
    test_type_traits_helper<mi::IBoolean    >( factory, transaction, "Boolean");
    test_type_traits_helper<mi::ISint8      >( factory, transaction, "Sint8");
    test_type_traits_helper<mi::ISint16     >( factory, transaction, "Sint16");
    test_type_traits_helper<mi::ISint32     >( factory, transaction, "Sint32");
    test_type_traits_helper<mi::ISint64     >( factory, transaction, "Sint64");
    test_type_traits_helper<mi::IUint8      >( factory, transaction, "Uint8");
    test_type_traits_helper<mi::IUint16     >( factory, transaction, "Uint16");
    test_type_traits_helper<mi::IUint32     >( factory, transaction, "Uint32");
    test_type_traits_helper<mi::IUint64     >( factory, transaction, "Uint64");
    test_type_traits_helper<mi::IFloat32    >( factory, transaction, "Float32");
    test_type_traits_helper<mi::IFloat64    >( factory, transaction, "Float64");
    test_type_traits_helper<mi::ISize       >( factory, transaction, "Size");
    test_type_traits_helper<mi::IDifference >( factory, transaction, "Difference");
    test_type_traits_helper<mi::IString     >( factory, transaction, "String");
    test_type_traits_helper<mi::IUuid       >( factory, transaction, "Uuid");
    test_type_traits_helper<mi::IVoid       >( factory, transaction, "Void");
    test_type_traits_helper<mi::IRef        >( factory, transaction, "Ref");

    // IVector
    test_type_traits_helper<mi::IBoolean_2  >( factory, transaction, "Boolean<2>");
    test_type_traits_helper<mi::IBoolean_3  >( factory, transaction, "Boolean<3>");
    test_type_traits_helper<mi::IBoolean_4  >( factory, transaction, "Boolean<4>");
    test_type_traits_helper<mi::ISint32_2   >( factory, transaction, "Sint32<2>");
    test_type_traits_helper<mi::ISint32_3   >( factory, transaction, "Sint32<3>");
    test_type_traits_helper<mi::ISint32_4   >( factory, transaction, "Sint32<4>");
    test_type_traits_helper<mi::IUint32_2   >( factory, transaction, "Uint32<2>");
    test_type_traits_helper<mi::IUint32_3   >( factory, transaction, "Uint32<3>");
    test_type_traits_helper<mi::IUint32_4   >( factory, transaction, "Uint32<4>");
    test_type_traits_helper<mi::IFloat32_2  >( factory, transaction, "Float32<2>");
    test_type_traits_helper<mi::IFloat32_3  >( factory, transaction, "Float32<3>");
    test_type_traits_helper<mi::IFloat32_4  >( factory, transaction, "Float32<4>");
    test_type_traits_helper<mi::IFloat64_2  >( factory, transaction, "Float64<2>");
    test_type_traits_helper<mi::IFloat64_3  >( factory, transaction, "Float64<3>");
    test_type_traits_helper<mi::IFloat64_4  >( factory, transaction, "Float64<4>");

    // IMatrix
    test_type_traits_helper<mi::IBoolean_2_2>( factory, transaction, "Boolean<2,2>");
    test_type_traits_helper<mi::IBoolean_2_3>( factory, transaction, "Boolean<2,3>");
    test_type_traits_helper<mi::IBoolean_2_4>( factory, transaction, "Boolean<2,4>");
    test_type_traits_helper<mi::IBoolean_3_2>( factory, transaction, "Boolean<3,2>");
    test_type_traits_helper<mi::IBoolean_3_3>( factory, transaction, "Boolean<3,3>");
    test_type_traits_helper<mi::IBoolean_3_4>( factory, transaction, "Boolean<3,4>");
    test_type_traits_helper<mi::IBoolean_4_2>( factory, transaction, "Boolean<4,2>");
    test_type_traits_helper<mi::IBoolean_4_3>( factory, transaction, "Boolean<4,3>");
    test_type_traits_helper<mi::IBoolean_4_4>( factory, transaction, "Boolean<4,4>");
    test_type_traits_helper<mi::ISint32_2_2 >( factory, transaction, "Sint32<2,2>");
    test_type_traits_helper<mi::ISint32_2_3 >( factory, transaction, "Sint32<2,3>");
    test_type_traits_helper<mi::ISint32_2_4 >( factory, transaction, "Sint32<2,4>");
    test_type_traits_helper<mi::ISint32_3_2 >( factory, transaction, "Sint32<3,2>");
    test_type_traits_helper<mi::ISint32_3_3 >( factory, transaction, "Sint32<3,3>");
    test_type_traits_helper<mi::ISint32_3_4 >( factory, transaction, "Sint32<3,4>");
    test_type_traits_helper<mi::ISint32_4_2 >( factory, transaction, "Sint32<4,2>");
    test_type_traits_helper<mi::ISint32_4_3 >( factory, transaction, "Sint32<4,3>");
    test_type_traits_helper<mi::ISint32_4_4 >( factory, transaction, "Sint32<4,4>");
    test_type_traits_helper<mi::IUint32_2_2 >( factory, transaction, "Uint32<2,2>");
    test_type_traits_helper<mi::IUint32_2_3 >( factory, transaction, "Uint32<2,3>");
    test_type_traits_helper<mi::IUint32_2_4 >( factory, transaction, "Uint32<2,4>");
    test_type_traits_helper<mi::IUint32_3_2 >( factory, transaction, "Uint32<3,2>");
    test_type_traits_helper<mi::IUint32_3_3 >( factory, transaction, "Uint32<3,3>");
    test_type_traits_helper<mi::IUint32_3_4 >( factory, transaction, "Uint32<3,4>");
    test_type_traits_helper<mi::IUint32_4_2 >( factory, transaction, "Uint32<4,2>");
    test_type_traits_helper<mi::IUint32_4_3 >( factory, transaction, "Uint32<4,3>");
    test_type_traits_helper<mi::IUint32_4_4 >( factory, transaction, "Uint32<4,4>");
    test_type_traits_helper<mi::IFloat32_2_2>( factory, transaction, "Float32<2,2>");
    test_type_traits_helper<mi::IFloat32_2_3>( factory, transaction, "Float32<2,3>");
    test_type_traits_helper<mi::IFloat32_2_4>( factory, transaction, "Float32<2,4>");
    test_type_traits_helper<mi::IFloat32_3_2>( factory, transaction, "Float32<3,2>");
    test_type_traits_helper<mi::IFloat32_3_3>( factory, transaction, "Float32<3,3>");
    test_type_traits_helper<mi::IFloat32_3_4>( factory, transaction, "Float32<3,4>");
    test_type_traits_helper<mi::IFloat32_4_2>( factory, transaction, "Float32<4,2>");
    test_type_traits_helper<mi::IFloat32_4_3>( factory, transaction, "Float32<4,3>");
    test_type_traits_helper<mi::IFloat32_4_4>( factory, transaction, "Float32<4,4>");
    test_type_traits_helper<mi::IFloat64_2_2>( factory, transaction, "Float64<2,2>");
    test_type_traits_helper<mi::IFloat64_2_3>( factory, transaction, "Float64<2,3>");
    test_type_traits_helper<mi::IFloat64_2_4>( factory, transaction, "Float64<2,4>");
    test_type_traits_helper<mi::IFloat64_3_2>( factory, transaction, "Float64<3,2>");
    test_type_traits_helper<mi::IFloat64_3_3>( factory, transaction, "Float64<3,3>");
    test_type_traits_helper<mi::IFloat64_3_4>( factory, transaction, "Float64<3,4>");
    test_type_traits_helper<mi::IFloat64_4_2>( factory, transaction, "Float64<4,2>");
    test_type_traits_helper<mi::IFloat64_4_3>( factory, transaction, "Float64<4,3>");
    test_type_traits_helper<mi::IFloat64_4_4>( factory, transaction, "Float64<4,4>");

    // remaining ICompound interfaces
    test_type_traits_helper<mi::IColor    >( factory, transaction, "Color");
    test_type_traits_helper<mi::IColor3   >( factory, transaction, "Color3");
    test_type_traits_helper<mi::ISpectrum >( factory, transaction, "Spectrum");
    test_type_traits_helper<mi::IBbox3    >( factory, transaction, "Bbox3");
}

void run_tests( mi::neuraylib::INeuray* neuray)
{
    MI_CHECK_EQUAL( 0, neuray->start());

    {
        mi::base::Handle<mi::neuraylib::IDatabase> database(
            neuray->get_api_component<mi::neuraylib::IDatabase>());
        MI_CHECK( database);
        mi::base::Handle<mi::neuraylib::IScope> scope( database->get_global_scope());
        MI_CHECK( scope);
        mi::base::Handle<mi::neuraylib::ITransaction> transaction( scope->create_transaction());
        MI_CHECK( transaction);

        {
            // dummy objects to test IRef
            mi::base::Handle<mi::neuraylib::IImage> image_1(
                transaction->create<mi::neuraylib::IImage>( "Image"));
            MI_CHECK_EQUAL( 0, transaction->store( image_1.get(), "image_1"));
            mi::base::Handle<mi::neuraylib::IImage> image_2(
                transaction->create<mi::neuraylib::IImage>( "Image"));
            MI_CHECK_EQUAL( 0, transaction->store( image_2.get(), "image_2"));
        }

        mi::base::Handle<mi::neuraylib::IFactory> factory(
            neuray->get_api_component<mi::neuraylib::IFactory>());
        MI_CHECK( factory);

        // test assign() with non-zero result code, clone()
        test_null_pointer( factory.get());
        test_structural_mismatch( factory.get());
        test_no_conversion( factory.get(), transaction.get());
        test_key_missing( factory.get());
        test_different_collections( factory.get());
        test_non_idata_values( factory.get(), transaction.get());
        test_incompatible_pointer_types( factory.get());
        test_deep_assignment_to_const_pointer( factory.get(), transaction.get());

        // test assign() with zero result code, compare(), clone()
        test_idata_simple( factory.get(), transaction.get());
        test_idata_collection( factory.get());

        // test create() with type traits
        test_type_traits( factory.get(), transaction.get());

        MI_CHECK_EQUAL( 0, transaction->commit());
    }

    MI_CHECK_EQUAL( 0, neuray->shutdown());
}

MI_TEST_AUTO_FUNCTION( test_ifactory )
{
    mi::base::Handle<mi::neuraylib::INeuray> neuray( load_and_get_ineuray());
    MI_CHECK( neuray);

    {
        mi::base::Handle<mi::neuraylib::IDebug_configuration> debug_configuration(
            neuray->get_api_component<mi::neuraylib::IDebug_configuration>());
        MI_CHECK_EQUAL( 0, debug_configuration->set_option( "check_serializer_store=1"));
        MI_CHECK_EQUAL( 0, debug_configuration->set_option( "check_serializer_edit=1"));

        mi::base::Handle<mi::neuraylib::IFactory> factory(
            neuray->get_api_component<mi::neuraylib::IFactory>());
        MI_CHECK( factory);

        mi::base::Handle<mi::neuraylib::IExtension_api> extension_api(
            neuray->get_api_component<mi::neuraylib::IExtension_api>());
        MI_CHECK( extension_api);

        // register a few structure decls
        mi::base::Handle<mi::IStructure_decl> structure_decl;
        structure_decl = factory->create<mi::IStructure_decl>( "Structure_decl");
        MI_CHECK_EQUAL( 0,
            extension_api->register_structure_decl( "s_empty", structure_decl.get()));
        structure_decl = factory->create<mi::IStructure_decl>( "Structure_decl");
        structure_decl->add_member( "Interface", "m_1");
        MI_CHECK_EQUAL( 0,
            extension_api->register_structure_decl( "s_interface", structure_decl.get()));
        structure_decl = factory->create<mi::IStructure_decl>( "Structure_decl");
        structure_decl->add_member( "Ref", "m_1");
        MI_CHECK_EQUAL( 0,
            extension_api->register_structure_decl( "s_ref", structure_decl.get()));
        structure_decl = factory->create<mi::IStructure_decl>( "Structure_decl");
        structure_decl->add_member( "Sint32", "m_1");
        MI_CHECK_EQUAL( 0,
            extension_api->register_structure_decl( "s_sint32", structure_decl.get()));

        // register a few enum decls
        mi::base::Handle<mi::IEnum_decl> enum_decl;
        enum_decl = factory->create<mi::IEnum_decl>( "Enum_decl");
        MI_CHECK_EQUAL( -6, extension_api->register_enum_decl( "e_empty", enum_decl.get()));
        enum_decl = factory->create<mi::IEnum_decl>( "Enum_decl");
        enum_decl->add_enumerator( "ONE", 1);
        enum_decl->add_enumerator( "TWO", 2);
        enum_decl->add_enumerator( "EINS", 1);
        MI_CHECK_EQUAL( 0, extension_api->register_enum_decl( "Test_enum", enum_decl.get()));
        run_tests( neuray.get());
        run_tests( neuray.get());
    }

    neuray.reset();
    MI_CHECK( unload());
}

MI_TEST_MAIN_CALLING_TEST_MAIN();

