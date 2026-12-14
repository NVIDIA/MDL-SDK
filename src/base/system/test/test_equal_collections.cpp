/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"
#include "i_test_auto_case.h"
#include <vector>

MI_TEST_AUTO_FUNCTION( check_two_equal_collections )
{
    std::vector<int>          vec1( 100000u );
    std::generate(vec1.begin(), vec1.end(), ::rand);
    std::vector<int> const    vec2( vec1.begin(), vec1.end() );
    MI_CHECK_EQUAL_COLLECTIONS(vec1.begin(), vec1.end(), vec2.begin(), vec2.end());
}


template <class Container>
class two_equal_collections_test : public MI::TEST::Named_test_case
{
    Container vec1, vec2;

public:
    two_equal_collections_test(size_t collection_size = 100000u)
        : MI::TEST::Named_test_case( std::string("check the equal collection macro")
                                   + " (using " + MI::TEST::show(collection_size) + " elements)"
                                   )
        , vec1(collection_size), vec2(collection_size)
    {
        std::generate(vec1.begin(), vec1.end(), ::rand);
        std::copy(vec1.begin(), vec1.end(), vec2.begin());
    }

    void run()
    {
        MI_CHECK_EQUAL_COLLECTIONS(vec1.begin(), vec1.end(), vec2.begin(), vec2.end());
    }
};

MI_TEST_AUTO_CASE( new two_equal_collections_test< std::vector<int> >(1000u) );
MI_TEST_AUTO_CASE( new two_equal_collections_test< std::vector<int> >(2000u) );
