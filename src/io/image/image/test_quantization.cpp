/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/
/** \file
 ** \brief
 **/


#include "pch.h"
#include "i_image_pixel_conversion.h"

#define MI_TEST_AUTO_SUITE_NAME "color quantization test"

#include <base/system/test/i_test_auto_driver.h>

#include <vector>


namespace MI {
namespace IMAGE {

MI_TEST_AUTO_FUNCTION(test_quantization)
{
    // ensure that quantization preserves original values
    for (unsigned i=0; i<256; ++i) {
        MI_CHECK_EQUAL(i,quantize<unsigned char>(i/255.f));
    }
}

MI_TEST_AUTO_FUNCTION(test_sse_quantization3)
{
    // ensure that quantization preserves original values
    const unsigned components = 3;
    const unsigned count = 1000;
    std::vector<float> source(components*count);
    for (std::size_t i=0; i<source.size(); ++i) {
        source[i] = (i%256)/255.f;
    }

    std::vector<unsigned char> dest(source.size());
    Pixel_converter<PT_RGB_FP,PT_RGB>::convert(source.data(),dest.data(),count);

    for (std::size_t i=0; i<dest.size(); ++i) {
        MI_CHECK_EQUAL(i%256,(unsigned)dest[i]);
    }
}

MI_TEST_AUTO_FUNCTION(test_sse_quantization4)
{
    // ensure that quantization preserves original values
    const unsigned components = 4;
    const unsigned count = 1000;
    std::vector<float> source(components*count);
    for (std::size_t i=0; i<source.size(); ++i) {
        source[i] = (i%256)/255.f;
    }

    std::vector<unsigned char> dest(source.size());
    Pixel_converter<PT_COLOR,PT_RGBA>::convert(source.data(),dest.data(),count);

    for (std::size_t i=0; i<dest.size(); ++i) {
        MI_CHECK_EQUAL(i%256,(unsigned)dest[i]);
    }
}


}}
