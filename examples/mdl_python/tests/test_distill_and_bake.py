import unittest
import os

import ctypes
import numpy

try:  # pragma: no cover
    # testing from within a package or CI
    from .setup import SDK, BindingModule
    from .unittest_base import UnittestBase
    pymdlsdk = BindingModule
except ImportError:  # pragma: no cover
    # local testing
    from setup import SDK
    from unittest_base import UnittestBase
    import pymdlsdk


# Purpose is to perform a test coverage of the API for distilling and baking materials
class MainDistillAndBake(UnittestBase):
    sdk: SDK = None

    @classmethod
    def setUpClass(self):
        print(f"Running tests in {__file__} in process with id: {os.getpid()}")
        self.sdk = SDK()
        self.sdk.load(addExampleSearchPath=True, loadImagePlugins=True, loadDistillerPlugin=True)

    @classmethod
    def tearDownClass(self):
        self.sdk.unload()
        self.sdk = None
        print(f"\nFinished tests in {__file__}\n")

    def test_convert_color_space_array(self):
        image_api = self.sdk.neuray.get_api_component(pymdlsdk.IImage_api)
        source = image_api.create_color_space(2.0)
        target = image_api.create_color_space(1.0)
        for channels in (1, 2, 3):
            with self.subTest(channels=channels):
                pixels = numpy.array([[0.5, 0.25, 0.75, 0.8],
                                      [0.25, 0.5, 1.0, 0.6],
                                      [0.75, 1.0, 0.5, 0.4],
                                      [1.0, 0.75, 0.25, 0.2]], dtype=numpy.float32)
                expected = pixels.copy()
                expected[:, :channels] **= 2
                self.assertZero(image_api.convert_color_space_array(
                    pixels, 4, channels, 4, source, target))
                # The SDK uses approximate power functions for transfer conversion.
                numpy.testing.assert_allclose(pixels[:, :channels], expected[:, :channels],
                                              rtol=1e-3)
                numpy.testing.assert_array_equal(pixels[:, channels:], expected[:, channels:])

        pixels = numpy.array([0.5, 0.25, 0.75], dtype=numpy.float32)
        self.assertZero(image_api.convert_color_space_array(pixels, 0, 3, 3, source, target))
        numpy.testing.assert_array_equal(pixels, [0.5, 0.25, 0.75])
        for count, channels, stride in ((2, 3, 3), (1, 3, 4), (-1, 3, 3), (1, 0, 3), (1, 4, 4),
                                        (1, 3, 2)):
            with self.assertRaises(ValueError):
                image_api.convert_color_space_array(pixels, count, channels, stride, source, target)
        for invalid in (pixels.astype(numpy.float64), pixels.astype(numpy.dtype("f4").newbyteorder()),
                        pixels.tolist()):
            with self.assertRaises(TypeError):
                image_api.convert_color_space_array(invalid, 1, 3, 3, source, target)
        with self.assertRaises(ValueError):
            image_api.convert_color_space_array(pixels[::2], 1, 1, 1, source, target)
        pixels.flags.writeable = False
        with self.assertRaises(ValueError):
            image_api.convert_color_space_array(pixels, 1, 3, 3, source, target)

    def test_convert_color_space_without_white_point_adaptation(self):
        image_api = self.sdk.neuray.get_api_component(pymdlsdk.IImage_api)
        target = image_api.create_color_space("::color_space::cs_lin_ciexyzd65")
        source = image_api.clone_color_space(target)
        d60 = source.get_adaptation_white_point()
        d60.x = 0.32168
        d60.y = 0.33767
        source.set_adaptation_white_point(d60)

        original = numpy.array([0.2, 0.4, 0.6, 0.8], dtype=numpy.float32)
        unadapted = original.copy()
        adapted = original.copy()
        self.assertZero(image_api.convert_color_space_array(
            unadapted, 1, 3, 4, source, target, adapt_white_point=False))
        self.assertZero(image_api.convert_color_space_array(
            adapted, 1, 3, 4, source, target))
        numpy.testing.assert_array_equal(unadapted, original)
        self.assertGreater(numpy.max(numpy.abs(adapted[:3] - original[:3])), 0.001)
        self.assertEqual(adapted[3], original[3])

        pixel = pymdlsdk.Color_struct()
        pixel.r, pixel.g, pixel.b, pixel.a = [float(value) for value in original]
        tile = image_api.create_tile("Color", 1, 1)
        tile.set_pixel(0, 0, pixel)
        self.assertZero(image_api.convert_color_space(tile, source, target, False))
        result = tile.get_pixel(0, 0)
        numpy.testing.assert_array_equal(
            [result.r, result.g, result.b, result.a], original)

        canvas = image_api.create_canvas("Color", 1, 1)
        canvas_tile = canvas.get_tile(0)
        canvas_tile.set_pixel(0, 0, pixel)
        self.assertZero(image_api.convert_color_space(canvas, source, target, False))
        result = canvas_tile.get_pixel(0, 0)
        numpy.testing.assert_array_equal(
            [result.r, result.g, result.b, result.a], original)

        canvas_tile.set_pixel(0, 0, pixel)
        self.assertZero(canvas.set_color_space(source))
        self.assertZero(image_api.convert_color_space(canvas, target, False))
        result = canvas_tile.get_pixel(0, 0)
        numpy.testing.assert_array_equal(
            [result.r, result.g, result.b, result.a], original)

    def compileMaterialInstance(self, functionCall: pymdlsdk.IFunction_call, classCompilation: bool) -> pymdlsdk.ICompiled_material:
        context: pymdlsdk.IMdl_execution_context = self.sdk.mdlFactory.create_execution_context()
        if classCompilation:
            flags = pymdlsdk._pymdlsdk._IMaterial_instance_CLASS_COMPILATION
        else:
            flags = pymdlsdk._pymdlsdk._IMaterial_instance_DEFAULT_OPTIONS
        materialInstance: pymdlsdk.IMaterial_instance = functionCall.get_interface(pymdlsdk.IMaterial_instance)
        self.assertIsNotNone(materialInstance)
        self.assertTrue(materialInstance.is_valid_interface())
        compiledMaterial: pymdlsdk.ICompiled_material = materialInstance.create_compiled_material(flags, context)
        self.assertIsNotNone(compiledMaterial)
        self.assertTrue(compiledMaterial.is_valid_interface())
        return compiledMaterial

    def distillMaterial(self, compiledMaterial: pymdlsdk.ICompiled_material, targetModel: str) -> pymdlsdk.ICompiled_material:
        distillingApi: pymdlsdk.IMdl_distiller_api = self.sdk.neuray.get_api_component(pymdlsdk.IMdl_distiller_api)
        self.assertIsNotNone(distillingApi)
        self.assertTrue(distillingApi.is_valid_interface())
        res: pymdlsdk.ReturnCode = pymdlsdk.ReturnCode()
        distilledMaterial = distillingApi.distill_material(compiledMaterial, targetModel)
        distilledMaterial = distillingApi.distill_material(compiledMaterial, targetModel, None)
        distilledMaterial = distillingApi.distill_material(compiledMaterial, targetModel, None, res)
        distilledMaterial = distillingApi.distill_material(compiledMaterial, targetModel, errors=res)
        self.assertEqual(res.value, 0)
        self.assertIsNotNone(distilledMaterial)
        self.assertTrue(distilledMaterial.is_valid_interface())

        # Note: the following function is deprecated and this test will be removed when
        # the function is not available anymore.
        distilledMaterial_ignored = self.assertDeprecationWarning(
            lambda: distillingApi.distill_material_with_ret(compiledMaterial, targetModel))

        return distilledMaterial

    def assertPixelAlmostEqual(self, actual: float, expected: float):
        # The expected values of the texture lookup include the error of the approximate transfer
        # function used for the color space conversion (mi::math::fast_pow instead of std::pow,
        # up to about 0.4% here). Use a relative tolerance since the values are scaled below.
        self.assertAlmostEqual(actual, expected, delta=abs(expected) * 1e-4)

    def bakeMaterial(self, compiledMaterial: pymdlsdk.ICompiled_material, functionNameWithSignature: str):
        # not baking for now but at least create the bakers
        distillingApi: pymdlsdk.IMdl_distiller_api = self.sdk.neuray.get_api_component(pymdlsdk.IMdl_distiller_api)
        baker0: pymdlsdk.IBaker = distillingApi.create_baker(compiledMaterial, "geometry.normal")
        self.assertIsValidInterface(baker0)

        pt: str = baker0.get_pixel_type()
        self.assertEqual(pt, "Float32<3>")
        tn: str = baker0.get_type_name()
        self.assertEqual(tn, "Float32<3>")
        self.assertTrue(baker0.is_uniform())

        imageApi: pymdlsdk.IImage_api = self.sdk.neuray.get_api_component(pymdlsdk.IImage_api)
        self.assertIsValidInterface(imageApi)
        canvas: pymdlsdk.ICanvas = imageApi.create_canvas(pt, 32, 16)
        self.assertIsValidInterface(canvas)

        self.assertZero(self.assertDeprecationWarning(lambda: baker0.bake_texture(canvas)))
        self.assertZero(self.assertDeprecationWarning(lambda: baker0.bake_texture(canvas, 2)))  # try the other overload too
        self.assertZero(self.assertDeprecationWarning(lambda: baker0.bake_texture(canvas, samples=2)))  # and named
        self.assertException(TypeError, lambda: baker0.bake_texture(canvas, 0.0, 1.0, 0.0, 1.0, 1))  # wrong signature, anim time missing
        self.assertException(TypeError, lambda: baker0.bake_texture(canvas, samples=32.5))  # wrong signature, wrong type
        tile: pymdlsdk.ITile = canvas.get_tile()
        self.assertIsValidInterface(tile)
        pixelValue: pymdlsdk.Color_struct = tile.get_pixel(2, 3)
        self.assertEqual(pixelValue.r, 0)
        self.assertEqual(pixelValue.g, 0)
        self.assertEqual(pixelValue.b, 1)
        self.assertEqual(pixelValue.a, 1)

        canvas2: pymdlsdk.ICanvas = imageApi.create_canvas(pt, 16, 16)
        res: int = baker0.bake_texture(canvas2, 0.0, 1.0, 0.0, 1.0, 0.0, 1)
        self.assertZero(res)
        tile: pymdlsdk.ITile = canvas2.get_tile()
        self.assertIsValidInterface(tile)
        pixelValue: pymdlsdk.Color_struct = tile.get_pixel(2, 3)
        self.assertEqual(pixelValue.r, 0)
        self.assertEqual(pixelValue.g, 0)
        self.assertEqual(pixelValue.b, 1)
        self.assertEqual(pixelValue.a, 1)

        potentialConstant: pymdlsdk.IFloat32_3 = self.sdk.transaction.create_as(pymdlsdk.IFloat32_3, tn)
        self.assertIsValidInterface(potentialConstant)
        isConstant: pymdlsdk.OutBoolean = pymdlsdk.OutBoolean
        res: int = baker0.bake_texture_with_constant_detection(canvas, potentialConstant, isConstant)
        self.assertZero(res)
        self.assertEqual(potentialConstant.get_value().x, 0)
        self.assertEqual(potentialConstant.get_value().y, 0)
        self.assertEqual(potentialConstant.get_value().z, 1)

        bakerTint: pymdlsdk.IBaker = distillingApi.create_baker(compiledMaterial, "surface.scattering.tint")
        self.assertIsValidInterface(bakerTint)

        potentialConstantColor: pymdlsdk.IColor = self.sdk.transaction.create_as(pymdlsdk.IColor, bakerTint.get_type_name())
        self.assertIsValidInterface(potentialConstantColor)
        isConstant: pymdlsdk.OutBoolean = pymdlsdk.OutBoolean
        res: int = bakerTint.bake_texture_with_constant_detection(canvas, potentialConstantColor, isConstant)
        self.assertZero(res)

        # the is_uniform is conservative
        if (bakerTint.is_uniform()):
            self.assertTrue(isConstant.value)  # guaranteed
        else:
            # self.assertFalse(isConstant.value)  # NOT guaranteed
            pass

        if (functionNameWithSignature.startswith("example_material(")):
            self.assertTrue(isConstant.value)
            self.assertTrue(bakerTint.is_uniform())
            self.assertEqual(potentialConstantColor.get_value().r, 1)
            self.assertEqual(potentialConstantColor.get_value().g, 1)
            self.assertEqual(potentialConstantColor.get_value().b, 1)
        elif (functionNameWithSignature.startswith("example_texture_lookup_bsdf(")):
            self.assertFalse(isConstant.value)
            self.assertFalse(bakerTint.is_uniform())  # guaranteed
            tile: pymdlsdk.ITile = canvas.get_tile()
            self.assertIsValidInterface(tile)
            pixelValue: pymdlsdk.Color_struct = tile.get_pixel(2, 3)
            self.assertPixelAlmostEqual(pixelValue.r, 0.2832014262676239)
            self.assertPixelAlmostEqual(pixelValue.g, 0.2800678014755249)
            self.assertPixelAlmostEqual(pixelValue.b, 0.26156675815582275)
            self.assertEqual(pixelValue.a, 1)

            # test the native data pointer access
            channels: int = 3  # depends on the format, here Float32<3>s
            bytesPerChannel: int = 4  # since Float32 is 4 bytes

            byteBufferSize: int = tile.get_resolution_x() * tile.get_resolution_y() * channels * bytesPerChannel
            byteBuffer = ctypes.cast(tile.get_data(), ctypes.POINTER(ctypes.c_uint8 * byteBufferSize))

            floatBufferSize: int = tile.get_resolution_x() * tile.get_resolution_y() * channels
            floatBuffer = numpy.frombuffer(byteBuffer.contents, dtype=numpy.float32, count=floatBufferSize)

            # apply in-place operations
            floatBuffer += 1  # add 1 to all pixels on all channels

            # apply out-place operations
            floatBuffer[:] = floatBuffer + 1  # add 1 to all pixels on all channels

            floatBuffer = None  # (optional)

            pixelValue: pymdlsdk.Color_struct = tile.get_pixel(2, 3)
            self.assertPixelAlmostEqual(pixelValue.r, 2.2832014560699463)
            self.assertPixelAlmostEqual(pixelValue.g, 2.2800679206848145)
            self.assertPixelAlmostEqual(pixelValue.b, 2.2615666389465332)

            # try the same with the additional numpy
            imageData: numpy.ndarray = tile.get_data_numpy()
            self.assertEqual(imageData.size, floatBufferSize)
            self.assertEqual(imageData.shape[0], tile.get_resolution_y())
            self.assertEqual(imageData.shape[0], 16)
            self.assertEqual(imageData.shape[1], tile.get_resolution_x())
            self.assertEqual(imageData.shape[1], 32)
            self.assertEqual(imageData.shape[2], channels)

            # apply in-place operations (which are faster and more memory efficient)
            imageData *= 10

            pixelValue: pymdlsdk.Color_struct = tile.get_pixel(2, 3)
            self.assertPixelAlmostEqual(pixelValue.r, 22.832014083862305)
            self.assertPixelAlmostEqual(pixelValue.g, 22.800678253173828)
            self.assertPixelAlmostEqual(pixelValue.b, 22.615665435791016)

            # test the expected error if numpy is not available
            pymdlsdk._numpyAvailable = False  # DO NOT CHANGE in normal usage
            with self.assertWarns(RuntimeWarning):
                imageData = tile.get_data_numpy()
                self.assertIsNone(imageData)
            pymdlsdk._numpyAvailable = True



        # the baker expects the right data type, there is no compatibility between color and float3 (because of spectral for instance)
        a: pymdlsdk.IColor = self.sdk.transaction.create_as(pymdlsdk.IColor, "Color")
        self.assertIsValidInterface(a)
        res: int = baker0.bake_constant(a)
        self.assertEqual(res, -4) # expecting a float3 not color

        b: pymdlsdk.IFloat32_3 = self.sdk.transaction.create_as(pymdlsdk.IFloat32_3, "Float32<3>")
        res: int = baker0.bake_constant(b)
        self.assertEqual(res, 0)
        self.assertEqual(b.get_value().x, 0)
        self.assertEqual(b.get_value().y, 0)
        self.assertEqual(b.get_value().z, 1)

        baker1: pymdlsdk.IBaker = distillingApi.create_baker(compiledMaterial, "geometry.normal", pymdlsdk.Baker_resource.BAKE_ON_CPU)
        self.assertIsValidInterface(baker1)
        baker2: pymdlsdk.IBaker = distillingApi.create_baker(compiledMaterial, "geometry.normal", pymdlsdk.Baker_resource.BAKE_ON_CPU, 0)
        self.assertIsValidInterface(baker2)
        baker3: pymdlsdk.IBaker = distillingApi.create_baker(compiledMaterial, "thin_walled", pymdlsdk.Baker_resource.BAKE_ON_CPU)
        self.assertIsValidInterface(baker3)
        this_walled_baked: pymdlsdk.IBoolean = self.sdk.transaction.create_as(pymdlsdk.IBoolean, baker3.get_type_name())
        self.assertIsValidInterface(this_walled_baked)
        self.assertZero(baker3.bake_constant(this_walled_baked))
        self.assertFalse(this_walled_baked.get_value())


    def test_setupIsDone(self):
        self.assertIsNotNone(self.sdk)
        self.assertIsNotNone(self.sdk.neuray)
        self.assertIsNotNone(self.sdk.transaction)

    def _distillAndBake(self, qualifiedModuleName: str, functionNameWithSignature: str, targetModel: str, classCompilation: bool):
        qualifiedFunctionName: str = qualifiedModuleName + "::" + functionNameWithSignature
        # load and fetch
        moduleDbName: str = self.load_module(qualifiedModuleName)
        self.assertNotEqual(moduleDbName, "")
        functionDbName: pymdlsdk.IString = self.sdk.mdlFactory.get_db_definition_name(qualifiedFunctionName)
        fct_definition: pymdlsdk.IFunction_definition = self.sdk.transaction.access_as(pymdlsdk.IFunction_definition, functionDbName.get_c_str())
        self.assertTrue(fct_definition.is_valid_interface())
        # create instance (call)
        functionCall: pymdlsdk.IFunction_call
        res: pymdlsdk.ReturnCode = pymdlsdk.ReturnCode()
        functionCall = fct_definition.create_function_call(None)
        functionCall = fct_definition.create_function_call(None, res)
        self.assertEqual(res.value, 0)
        self.assertIsNotNone(functionCall)
        self.assertTrue(functionCall.is_valid_interface())
        # compile instance
        compiledMaterial: pymdlsdk.ICompiled_material = self.compileMaterialInstance(functionCall, classCompilation=classCompilation)
        # distill instance
        distilledMaterial: pymdlsdk.ICompiled_material = self.distillMaterial(compiledMaterial, targetModel=targetModel)
        self.assertTrue(distilledMaterial.is_valid_interface())
        # create baker
        self.bakeMaterial(compiledMaterial, functionNameWithSignature)

    def test_distillAndBake_example_material(self):
        self._distillAndBake("::nvidia::sdk_examples::tutorials", "example_material(color,float)", "transmissive_pbr", classCompilation=True)
        self._distillAndBake("::nvidia::sdk_examples::tutorials", "example_material(color,float)", "transmissive_pbr", classCompilation=False)
        self._distillAndBake("::nvidia::sdk_examples::tutorials", "example_material(color,float)", "ue4", classCompilation=True)
        self._distillAndBake("::nvidia::sdk_examples::tutorials", "example_material(color,float)", "ue4", classCompilation=False)
        self._distillAndBake("::nvidia::sdk_examples::tutorials", "example_texture_lookup_bsdf(texture_2d,texture_2d)", "transmissive_pbr", classCompilation=True)
        self._distillAndBake("::nvidia::sdk_examples::tutorials", "example_texture_lookup_bsdf(texture_2d,texture_2d)", "transmissive_pbr", classCompilation=False)

    def test_image_and_canvas(self):
        imageApi: pymdlsdk.IImage_api = self.sdk.neuray.get_api_component(pymdlsdk.IImage_api)
        self.assertIsValidInterface(imageApi)

        tile: pymdlsdk.ITile = imageApi.create_tile("Rgba", 16, 16)
        self.assertIsValidInterface(tile)
        self.assertEqual(tile.get_type(), "Rgba")
        self.assertEqual(tile.get_resolution_x(), 16)
        self.assertEqual(tile.get_resolution_y(), 16)
        pixelValue: pymdlsdk.Color_struct = tile.get_pixel(2, 3)
        self.assertEqual(pixelValue.r, 0)
        self.assertEqual(pixelValue.g, 0)
        self.assertEqual(pixelValue.b, 0)
        self.assertEqual(pixelValue.a, 0)
        pixelValue.r = 0.25
        pixelValue.g = 0.5
        pixelValue.b = 0.75
        pixelValue.a = 1.0
        tile.set_pixel(4, 5, pixelValue)
        pixelValue2: pymdlsdk.Color_struct = tile.get_pixel(4, 5)
        self.assertAlmostEqual(pixelValue2.r, 0.25, delta=0.01)  # 8bit
        self.assertAlmostEqual(pixelValue2.g, 0.5, delta=0.01)
        self.assertAlmostEqual(pixelValue2.b, 0.75, delta=0.01)
        self.assertAlmostEqual(pixelValue2.a, 1.0, delta=0.01)

        tile: pymdlsdk.ITile = imageApi.create_tile("Float32", 13, 17)
        self.assertIsValidInterface(tile)
        self.assertEqual(tile.get_type(), "Float32")
        self.assertEqual(tile.get_resolution_x(), 13)
        self.assertEqual(tile.get_resolution_y(), 17)
        pixelValue: pymdlsdk.Color_struct = tile.get_pixel(0, 1)
        pixelValue.r = 0.25
        tile.set_pixel(0, 1, pixelValue)
        pixelValue2: pymdlsdk.Color_struct = tile.get_pixel(0, 1)
        self.assertEqual(pixelValue2.r, 0.25)  # 32bit float
        self.assertEqual(pixelValue2.g, 0.25)  # same as r
        self.assertEqual(pixelValue2.b, 0.25)  # same as r
        self.assertEqual(pixelValue2.a, 1.0)  # alpha defaults to 1.0

        tile.set_pixel(1337, 1338, pixelValue)
        pixelValue3: pymdlsdk.Color_struct = tile.get_pixel(1337, 1338)
        self.assertIsNotNone(pixelValue3)  # returns garbage, but not None

        dataTile: pymdlsdk.ITile = imageApi.create_tile("Float32<3>", 2, 3)
        self.assertIsNotNone(dataTile.get_data())
        imageData: numpy.ndarray = dataTile.get_data_numpy()
        self.assertIsInstance(imageData, numpy.ndarray)
        self.assertEqual(imageData.shape, (3, 2, 3))

        numpyAvailable: bool = pymdlsdk._numpyAvailable
        try:
            pymdlsdk._numpyAvailable = False
            with self.assertWarns(RuntimeWarning):
                self.assertIsNone(dataTile.get_data_numpy())
        finally:
            pymdlsdk._numpyAvailable = numpyAvailable

        canvas: pymdlsdk.ICanvas = imageApi.create_canvas("Rgba", 16, 16)
        self.assertIsValidInterface(canvas)
        mdlImpExpApi: pymdlsdk.IMdl_impexp_api = self.sdk.neuray.get_api_component(pymdlsdk.IMdl_impexp_api)
        self.assertIsValidInterface(mdlImpExpApi)
        tile: pymdlsdk.ITile = canvas.get_tile()
        pixelValue.r = 0.25
        pixelValue.g = 0.5
        pixelValue.b = 0.75
        pixelValue.a = 1.0
        for x in range(16):
            for y in range(8):
                tile.set_pixel(x, y, pixelValue)
        pixelValue.b = 0.0
        for x in range(16):
            for y in range(8, 16):
                tile.set_pixel(x, y, pixelValue)

        export_options: pymdlsdk.IMap = self.sdk.transaction.create_as(pymdlsdk.IMap, "Map<Interface>")
        quality: pymdlsdk.IUint32 = self.sdk.transaction.create_as(pymdlsdk.IUint32, "Uint32")
        quality.set_value(100)
        export_options.insert('jpg:quality', quality)
        force_default_color_space: pymdlsdk.IBoolean = self.sdk.transaction.create_as(pymdlsdk.IBoolean, "Boolean")
        force_default_color_space.set_value(True)
        export_options.insert('force_default_color_space', force_default_color_space)

        # current, correct signatures
        self.assertZero(mdlImpExpApi.export_canvas("canvas_test.png", canvas, export_options))
        self.assertZero(mdlImpExpApi.export_canvas("canvas_test1.png", canvas, None))
        self.assertZero(mdlImpExpApi.export_canvas("canvas_test2.png", canvas))  # no optional

        # deprecated signatures
        self.assertEqual(self.assertDeprecationWarning(lambda: mdlImpExpApi.export_canvas("canvas_test3.png", canvas, 99)), 0)
        self.assertEqual(self.assertDeprecationWarning(lambda: mdlImpExpApi.export_canvas("canvas_test4.png", canvas, quality=96)), 0)
        self.assertEqual(self.assertDeprecationWarning(lambda: mdlImpExpApi.export_canvas("canvas_test5.png", canvas, 98, True)), 0)
        self.assertEqual(self.assertDeprecationWarning(lambda: mdlImpExpApi.export_canvas("canvas_test6.png", canvas, 97, force_default_color_space=True)), 0)
        self.assertEqual(self.assertDeprecationWarning(lambda: mdlImpExpApi.export_canvas("canvas_test7.png", canvas, force_default_color_space=True)), 0)
        self.assertEqual(self.assertDeprecationWarning(lambda: mdlImpExpApi.export_canvas("canvas_test8.png", canvas, force_default_color_space=True, quality=95)), 0)
        self.assertEqual(self.assertDeprecationWarning(lambda: mdlImpExpApi.export_canvas("canvas_test9.png", quality=94, force_default_color_space=True, canvas=canvas)), 0)

        canvas: pymdlsdk.ICanvas = imageApi.create_canvas("Rgba", 16, 16)
        self.assertIsValidInterface(canvas)
        self.assertEqual(canvas.get_layers_size(), 1)
        pt: str = canvas.get_type()
        self.assertEqual(pt, "Rgba")
        gamma: float = canvas.get_gamma()
        self.assertAlmostEqual(gamma, 2.2)
        canvas.set_gamma(gamma - 0.2)
        self.assertAlmostEqual(canvas.get_gamma(), gamma - 0.2)

    def test_buffer(self):
        imageApi: pymdlsdk.IImage_api = self.sdk.neuray.get_api_component(pymdlsdk.IImage_api)
        self.assertIsValidInterface(imageApi)
        canvas: pymdlsdk.ICanvas = imageApi.create_canvas("Rgba", 16, 16)

        buffer: pymdlsdk.IBuffer = imageApi.create_buffer_from_canvas(canvas, "jpg", "Rgba")
        self.assertIsValidInterface(buffer)
        data_size: int = buffer.get_data_size()
        # data_size may be different for different plugin versions
        self.assertTrue(data_size > 0)

        canvas2: pymdlsdk.ICanvas = imageApi.create_canvas_from_buffer(buffer, "jpg")
        self.assertIsValidInterface(canvas2)
        pass

    def encode_and_decode_png(self, canvas: pymdlsdk.ICanvas, pixel_type: str,
                              force_default_color_space: bool) -> pymdlsdk.ICanvas:
        # Encodes the canvas as PNG with the given export option, and decodes it again.
        imageApi: pymdlsdk.IImage_api = self.sdk.neuray.get_api_component(pymdlsdk.IImage_api)
        export_options: pymdlsdk.IMap = self.sdk.transaction.create_as(pymdlsdk.IMap, "Map<Interface>")
        force: pymdlsdk.IBoolean = self.sdk.transaction.create_as(pymdlsdk.IBoolean, "Boolean")
        force.set_value(force_default_color_space)
        export_options.insert('force_default_color_space', force)
        buffer: pymdlsdk.IBuffer = imageApi.create_buffer_from_canvas(
            canvas, "png", pixel_type, export_options)
        self.assertIsValidInterface(buffer)
        decoded: pymdlsdk.ICanvas = imageApi.create_canvas_from_buffer(buffer, "png")
        self.assertIsValidInterface(decoded)
        self.assertEqual(decoded.get_type(), pixel_type)
        return decoded

    def assertColorSpace(self, canvas: pymdlsdk.ICanvas, origin_identifier: str):
        imageApi: pymdlsdk.IImage_api = self.sdk.neuray.get_api_component(pymdlsdk.IImage_api)
        expected: pymdlsdk.IColor_space = imageApi.create_color_space(origin_identifier)
        actual: pymdlsdk.IColor_space = canvas.get_color_space()
        self.assertZero(imageApi.compare_color_spaces(actual, expected),
                        f"expected {origin_identifier}, got {actual.get_origin_identifier()}")

    def test_export_force_default_color_space(self):
        # Baked colors are linear (cs_lin_rec709, the default for float canvases). With
        # "force_default_color_space", LDR exports encode RGB into cs_srgb_rec709, while alpha
        # and canvases tagged as cs_data are exported unchanged. This is what the baking
        # examples rely on.
        imageApi: pymdlsdk.IImage_api = self.sdk.neuray.get_api_component(pymdlsdk.IImage_api)
        tolerance: float = 1.0 / 255.0  # one 8-bit quantization step

        color_canvas: pymdlsdk.ICanvas = imageApi.create_canvas("Color", 1, 1)
        self.assertColorSpace(color_canvas, "::color_space::cs_lin_rec709")
        pixel = pymdlsdk.Color_struct()
        pixel.r, pixel.g, pixel.b, pixel.a = 0.18, 0.5, 1.0, 0.5
        color_canvas.get_tile().set_pixel(0, 0, pixel)

        # Color, forced: RGB is sRGB-encoded (0.18 -> 118, 0.5 -> 188), alpha is not.
        with self.subTest("color, forced"):
            decoded = self.encode_and_decode_png(color_canvas, "Rgba", True)
            self.assertColorSpace(decoded, "::color_space::cs_srgb_rec709")
            result = decoded.get_tile().get_pixel(0, 0)
            numpy.testing.assert_allclose(
                [result.r, result.g, result.b, result.a],
                [118.0 / 255.0, 188.0 / 255.0, 1.0, 128.0 / 255.0], atol=tolerance)

        # Color, not forced: the values are written unchanged, and so is the color space.
        with self.subTest("color, not forced"):
            decoded = self.encode_and_decode_png(color_canvas, "Rgba", False)
            self.assertColorSpace(decoded, "::color_space::cs_lin_rec709")
            result = decoded.get_tile().get_pixel(0, 0)
            numpy.testing.assert_allclose(
                [result.r, result.g, result.b, result.a],
                [46.0 / 255.0, 128.0 / 255.0, 1.0, 128.0 / 255.0], atol=tolerance)

        # Data, forced: the values are written unchanged. PNG cannot represent cs_data, so the
        # decoded canvas gets the import default for LDR pixel types, not cs_data: the color
        # space of an exported file does not necessarily match the one of the canvas.
        with self.subTest("data, forced"):
            data_canvas: pymdlsdk.ICanvas = imageApi.create_canvas("Float32<3>", 1, 1)
            self.assertZero(data_canvas.set_color_space(
                imageApi.create_color_space("::color_space::cs_data")))
            pixel.r, pixel.g, pixel.b, pixel.a = 0.18, 0.5, 1.0, 1.0
            data_canvas.get_tile().set_pixel(0, 0, pixel)
            decoded = self.encode_and_decode_png(data_canvas, "Rgb", True)
            result = decoded.get_tile().get_pixel(0, 0)
            numpy.testing.assert_allclose(
                [result.r, result.g, result.b], [0.18, 0.5, 1.0], atol=tolerance)

    def test_image_api(self):
        imageApi: pymdlsdk.IImage_api = self.sdk.neuray.get_api_component(pymdlsdk.IImage_api)
        self.assertIsValidInterface(imageApi)

        canvas: pymdlsdk.ICanvas = imageApi.create_canvas("Rgba", 16, 16)
        self.assertIsValidInterface(canvas)

        # Explicit Python compatibility overload for the deprecated gamma parameter.
        gamma_canvas: pymdlsdk.ICanvas = imageApi.create_canvas(
            "Color", 1, 1, 1, False, 1.8)
        self.assertIsValidInterface(gamma_canvas)
        self.assertAlmostEqual(
            imageApi.project_to_gamma(gamma_canvas.get_color_space()), 1.8)

        self.assertEqual(imageApi.get_components_per_pixel("Rgba"), 4)
        self.assertEqual(imageApi.get_bytes_per_component("Rgba"), 1)
        self.assertEqual(imageApi.get_pixel_type_for_channel("Rgba", "A"), "Sint8")

        mipmap: pymdlsdk.IArray = imageApi.create_mipmap(canvas)
        self.assertIsValidInterface(mipmap)

        channel: pymdlsdk.ITile = imageApi.extract_channel(canvas, "A")
        self.assertIsValidInterface(channel)

        canvas2: pymdlsdk.ICanvas = imageApi.clone_canvas(canvas)
        self.assertIsValidInterface(canvas2)
        canvas_base: pymdlsdk.ICanvas_base = canvas2.get_interface(pymdlsdk.ICanvas_base)
        self.assertIsValidInterface(canvas_base)
        self.assertEqual(canvas_base.get_resolution_x(), 16)
        self.assertEqual(canvas_base.get_resolution_y(), 16)
        self.assertEqual(canvas_base.get_layers_size(), 1)
        self.assertEqual(canvas_base.get_type(), "Rgba")
        orgGamma: float = canvas_base.get_gamma()
        canvas_base.set_gamma(4.0)
        self.assertAlmostEqual(canvas_base.get_gamma(), 4.0)
        canvas_base.set_gamma(orgGamma)
        self.assertAlmostEqual(canvas_base.get_gamma(), orgGamma)

        imageApi.adjust_gamma(canvas2, 1.0)
        self.assertAlmostEqual(canvas2.get_gamma(), 1.0)

        canvas3: pymdlsdk.ICanvas = imageApi.convert_pixel_type(canvas, "Rgb")
        self.assertIsValidInterface(canvas3)

        tile: pymdlsdk.ITile = imageApi.create_tile("Float32", 16, 16)
        self.assertIsValidInterface(tile)
        tile2: pymdlsdk.ITile = imageApi.clone_tile(tile)
        self.assertIsValidInterface(tile)

        gamma_tile: pymdlsdk.ITile = imageApi.create_tile("Color", 1, 1)
        pixel: pymdlsdk.Color_struct = gamma_tile.get_pixel(0, 0)
        pixel.r = 0.25
        pixel.g = 0.25
        pixel.b = 0.25
        pixel.a = 1.0
        gamma_tile.set_pixel(0, 0, pixel)
        self.assertIsNone(imageApi.adjust_gamma(gamma_tile, 1.0, 2.0))
        adjusted_pixel: pymdlsdk.Color_struct = gamma_tile.get_pixel(0, 0)
        self.assertAlmostEqual(adjusted_pixel.r, 0.5)
        self.assertAlmostEqual(adjusted_pixel.g, 0.5)
        self.assertAlmostEqual(adjusted_pixel.b, 0.5)
        self.assertAlmostEqual(adjusted_pixel.a, 1.0)

        self.assertTrue(imageApi.supports_format_for_decoding("jpg"))
        self.assertFalse(imageApi.supports_format_for_decoding("fantasy"))

        self.assertTrue(imageApi.supports_format_for_encoding("jpg"))
        self.assertFalse(imageApi.supports_format_for_encoding("fantasy"))

    def test_convert_pixel_type_compatibility(self):
        image_api: pymdlsdk.IImage_api = self.sdk.neuray.get_api_component(pymdlsdk.IImage_api)
        canvas: pymdlsdk.ICanvas = image_api.create_canvas("Color", 1, 1)
        tile: pymdlsdk.ITile = canvas.get_tile()
        pixel: pymdlsdk.Color_struct = tile.get_pixel(0, 0)
        pixel.r, pixel.g, pixel.b, pixel.a = 0.25, 0.5, 0.75, 1.0
        tile.set_pixel(0, 0, pixel)

        for source in (tile, canvas):
            for method in (image_api.convert_pixel_type, image_api.convert):
                with self.subTest(source=type(source).__name__, method=method.__name__):
                    converted = method(source, "Rgb_fp")
                    self.assertIsValidInterface(converted)
                    self.assertEqual(converted.get_type(), "Rgb_fp")
                    if isinstance(source, pymdlsdk.ICanvas):
                        self.assertIsInstance(converted, pymdlsdk.ICanvas)
                        converted_tile = converted.get_tile()
                    else:
                        self.assertIsInstance(converted, pymdlsdk.ITile)
                        converted_tile = converted
                    result = converted_tile.get_pixel(0, 0)
                    self.assertAlmostEqual(result.r, pixel.r)
                    self.assertAlmostEqual(result.g, pixel.g)
                    self.assertAlmostEqual(result.b, pixel.b)
                    self.assertAlmostEqual(result.a, 1.0)

    def test_color_space_binding(self):
        imageApi: pymdlsdk.IImage_api = self.sdk.neuray.get_api_component(pymdlsdk.IImage_api)
        self.assertIsValidInterface(imageApi)

        color_space: pymdlsdk.IColor_space = imageApi.create_color_space(2.2)
        self.assertIsValidInterface(color_space)

        red_primary: pymdlsdk.Float32_2_struct = color_space.get_red_primary()
        green_primary: pymdlsdk.Float32_2_struct = color_space.get_green_primary()
        blue_primary: pymdlsdk.Float32_2_struct = color_space.get_blue_primary()
        white_point: pymdlsdk.Float32_2_struct = color_space.get_white_point()
        self.assertIsNone(color_space.set_red_primary(red_primary))
        self.assertIsNone(color_space.set_green_primary(green_primary))
        self.assertIsNone(color_space.set_blue_primary(blue_primary))
        self.assertIsNone(color_space.set_white_point(white_point))
        adaptation_white_point = pymdlsdk.Float32_2_struct()
        adaptation_white_point.x = 0.3457
        adaptation_white_point.y = 0.3585
        self.assertIsNone(color_space.set_adaptation_white_point(adaptation_white_point))
        self.assertAlmostEqual(color_space.get_adaptation_white_point().x, 0.3457)
        self.assertAlmostEqual(color_space.get_adaptation_white_point().y, 0.3585)
        self.assertAlmostEqual(color_space.get_white_point().x, white_point.x)
        self.assertAlmostEqual(color_space.get_white_point().y, white_point.y)
        self.assertIsNone(color_space.set_gamma(color_space.get_gamma()))
        self.assertIsNone(color_space.set_linear_bias(color_space.get_linear_bias()))
        self.assertIsNone(color_space.set_origin_identifier("::color_space::test"))
        self.assertIsInstance(color_space.get_origin_identifier(), str)
        self.assertIsNone(color_space.set_origin_identifier(None))

        explicit_color_space: pymdlsdk.IColor_space = imageApi.create_color_space(
            red_primary,
            green_primary,
            blue_primary,
            white_point,
            color_space.get_gamma(),
            color_space.get_linear_bias(),
            color_space.get_adaptation_white_point(),
            None)
        self.assertIsValidInterface(explicit_color_space)
        self.assertZero(imageApi.compare_color_spaces(color_space, explicit_color_space))
        self.assertIsInstance(imageApi.project_to_gamma(explicit_color_space), float)

        target: pymdlsdk.IColor_space = imageApi.create_color_space(1.0)
        self.assertZero(imageApi.assign_color_space_from_to(color_space, target))
        self.assertZero(imageApi.compare_color_spaces(color_space, target))
        clone: pymdlsdk.IColor_space = imageApi.clone_color_space(color_space)
        self.assertIsValidInterface(clone)
        self.assertZero(imageApi.compare_color_spaces(color_space, clone))
        self.assertAlmostEqual(clone.get_adaptation_white_point().x, 0.3457)
        self.assertAlmostEqual(clone.get_adaptation_white_point().y, 0.3585)
        dump: pymdlsdk.IString = imageApi.dump_color_space(color_space, "test", 1)
        self.assertIsValidInterface(dump)
        self.assertIn("adaptation_white_point = (0.3457, 0.3585)", dump.get_c_str())

        tile: pymdlsdk.ITile = imageApi.create_tile("Color", 1, 1)
        canvas: pymdlsdk.ICanvas = imageApi.create_canvas("Color", 1, 1)
        self.assertIsInstance(imageApi.convert_color_space(tile, color_space, clone), int)
        self.assertIsInstance(
            imageApi.convert_color_space(canvas, color_space, clone), int)
        self.assertIsInstance(imageApi.convert_color_space(canvas, clone), int)

        canvas_color_space: pymdlsdk.IColor_space = imageApi.create_color_space(1.8)
        self.assertZero(canvas.set_color_space(canvas_color_space))
        self.assertAlmostEqual(imageApi.project_to_gamma(canvas.get_color_space()), 1.8)

        canvas_base: pymdlsdk.ICanvas_base = canvas.get_interface(pymdlsdk.ICanvas_base)
        self.assertIsValidInterface(canvas_base)
        self.assertAlmostEqual(imageApi.project_to_gamma(canvas_base.get_color_space()), 1.8)
        linear_color_space: pymdlsdk.IColor_space = imageApi.create_color_space(1.0)
        self.assertZero(canvas_base.set_color_space(linear_color_space))
        self.assertAlmostEqual(imageApi.project_to_gamma(canvas_base.get_color_space()), 1.0)
        self.assertAlmostEqual(imageApi.project_to_gamma(canvas.get_color_space()), 1.0)

        texture: pymdlsdk.ITexture = self.sdk.transaction.create_as(pymdlsdk.ITexture, "Texture")
        self.assertIsValidInterface(texture)
        self.assertIsInstance(texture.set_color_space(color_space), int)
        self.assertIsValidInterface(texture.get_color_space())
        self.assertIsValidInterface(texture.get_effective_color_space(0, 0))

        impexpApi: pymdlsdk.IMdl_impexp_api = self.sdk.neuray.get_api_component(
            pymdlsdk.IMdl_impexp_api)
        impexpApi.load_module(self.sdk.transaction, "::color_space")
        valueFactory: pymdlsdk.IValue_factory = self.sdk.mdlFactory.create_value_factory(
            self.sdk.transaction)
        named_value: pymdlsdk.IValue_structure = valueFactory.create_color_space(
            "::color_space::cs_lin_rec709")
        self.assertIsValidInterface(named_value)
        self.assertIsInstance(named_value.get_origin_identifier(), str)
        converted_interface: pymdlsdk.IColor_space = valueFactory.convert_color_space(named_value)
        self.assertIsValidInterface(converted_interface)
        self.assertEqual(
            converted_interface.get_origin_identifier(), "::color_space::cs_lin_rec709")
        self.assertAlmostEqual(converted_interface.get_gamma(), 1.0)
        converted_value: pymdlsdk.IValue_structure = valueFactory.convert_color_space(
            converted_interface)
        self.assertIsValidInterface(converted_value)
        self.assertEqual(
            converted_value.get_origin_identifier(), "::color_space::cs_lin_rec709")
        self.assertAlmostEqual(valueFactory.project_to_gamma(converted_value), 1.0)
        anonymous_value: pymdlsdk.IValue_structure = valueFactory.create_color_space(
            red_primary,
            green_primary,
            blue_primary,
            white_point,
            color_space.get_gamma(),
            color_space.get_linear_bias(),
            color_space.get_adaptation_white_point())
        self.assertIsValidInterface(anonymous_value)
        anonymous_interface = valueFactory.convert_color_space(anonymous_value)
        self.assertIsValidInterface(anonymous_interface)
        self.assertZero(imageApi.compare_color_spaces(color_space, anonymous_interface))
        roundtrip_value = valueFactory.convert_color_space(anonymous_interface)
        self.assertIsValidInterface(roundtrip_value)
        self.assertZero(valueFactory.compare(anonymous_value, roundtrip_value))
        xyz_value = valueFactory.create_color_space("::color_space::cs_lin_ciexyzd65")
        self.assertIsValidInterface(xyz_value)
        xyz = valueFactory.convert_color_space(xyz_value)
        self.assertIsValidInterface(xyz)
        self.assertAlmostEqual(xyz.get_white_point().x, 1.0 / 3.0)
        self.assertAlmostEqual(xyz.get_white_point().y, 1.0 / 3.0)
        self.assertAlmostEqual(xyz.get_adaptation_white_point().x, 0.3127)
        self.assertAlmostEqual(xyz.get_adaptation_white_point().y, 0.3290)
        self.assertAlmostEqual(valueFactory.project_to_gamma(None), 0.0)
        self.assertAlmostEqual(valueFactory.project_to_gamma(named_value), 1.0)
        self.assertAlmostEqual(valueFactory.project_to_gamma(anonymous_value), 2.2)
        legacy_value: pymdlsdk.IValue_structure = valueFactory.create_color_space(0.0)
        self.assertIsValidInterface(legacy_value)
        self.assertAlmostEqual(valueFactory.project_to_gamma(legacy_value), 0.0)

        context: pymdlsdk.IMdl_execution_context = self.sdk.mdlFactory.create_execution_context()
        texture_value: pymdlsdk.IValue_texture = self.sdk.mdlFactory.create_texture(
            self.sdk.transaction,
            "/nvidia/sdk_examples/resources/metal_cast_iron_roughness.png",
            pymdlsdk.IType_texture.Shape.TS_2D,
            color_space,
            None,
            False,
            context)
        self.assertIsValidInterface(texture_value)
        self.assertIsValidInterface(texture_value.get_color_space())
        self.assertNotNullOrEmpty(texture_value.get_value())
        self.assertAlmostEqual(
            valueFactory.project_to_gamma(texture_value.get_color_space()),
            imageApi.project_to_gamma(color_space))
        self.assertEqual(texture_value.get_file_path(),
                         "/nvidia/sdk_examples/resources/metal_cast_iron_roughness.png")

        gamma_texture_value: pymdlsdk.IValue_texture = self.sdk.mdlFactory.create_texture(
            self.sdk.transaction,
            "/nvidia/sdk_examples/resources/metal_cast_iron_roughness.png",
            pymdlsdk.IType_texture.Shape.TS_2D,
            1.8,
            None,
            False,
            context)
        self.assertIsValidInterface(gamma_texture_value)
        self.assertAlmostEqual(gamma_texture_value.get_gamma(), 1.8)

        gamma_texture: pymdlsdk.ITexture = self.sdk.transaction.edit_as(
            pymdlsdk.ITexture, gamma_texture_value.get_value())
        self.assertIsValidInterface(gamma_texture)
        for source_gamma, expected_gamma in [(0.0, 0.0), (1.0, 1.0), (2.2, 2.2)]:
            projected_color_space: pymdlsdk.IColor_space = imageApi.create_color_space(
                source_gamma)
            self.assertZero(gamma_texture.set_color_space(projected_color_space))
            self.assertAlmostEqual(gamma_texture_value.get_gamma(), expected_gamma)

    def test_texture_image(self):
        context: pymdlsdk.IMdl_execution_context = self.sdk.mdlFactory.create_execution_context()
        resourcePath: str = "/nvidia/sdk_examples/resources/metal_cast_iron_roughness.png"
        texVal: pymdlsdk.ITexture = self.sdk.mdlFactory.create_texture(self.sdk.transaction,
            resourcePath, pymdlsdk.IType_texture.Shape.TS_2D, 2.2, None, True, context)
        self.assertContextNoErrors(context)
        self.assertIsValidInterface(texVal)
        textureDbName: str = texVal.get_value()
        tex: pymdlsdk.ITexture = self.sdk.transaction.edit_as(pymdlsdk.ITexture, textureDbName)
        imgDbName: str = tex.get_image()
        self.assertNotNullOrEmpty(imgDbName)
        self.assertZero(tex.set_image(imgDbName))

        vol: str = tex.get_volume()
        self.assertEqual(vol, None)
        self.assertEqual(tex.set_volume("nonexistent"), -2)

        gamma: float = tex.get_gamma()
        tex.set_gamma(gamma + 0.2)
        self.assertAlmostEqual(tex.get_gamma(), gamma + 0.2)
        tex.set_gamma(gamma)
        self.assertAlmostEqual(tex.get_gamma(), gamma)

        effGamma: float = tex.get_effective_gamma(0, 0)
        self.assertAlmostEqual(effGamma, 2.2)

        self.assertEqual(tex.get_selector(), None)

        cmp: pymdlsdk.Texture_compression = tex.get_compression()
        tex.set_compression(pymdlsdk.Texture_compression.TEXTURE_MEDIUM_COMPRESSION)
        self.assertEqual(tex.get_compression(), pymdlsdk.Texture_compression.TEXTURE_MEDIUM_COMPRESSION)
        tex.set_compression(cmp)
        self.assertEqual(tex.get_compression(), cmp)

        et: pymdlsdk.Element_type = tex.get_element_type()
        self.assertEqual(et, pymdlsdk.Element_type.ELEMENT_TYPE_TEXTURE)

        image: pymdlsdk.IImage = self.sdk.transaction.access_as(pymdlsdk.IImage, imgDbName)
        self.assertIsValidInterface(image)
        self.assertFalse(image.is_animated())
        self.assertFalse(image.is_uvtile())
        self.assertIsNone(image.get_selector())
        self.assertEqual(image.get_type(0, 0), "Rgb")
        self.assertEqual(image.get_levels(0, 0), 12)
        self.assertAlmostEqual(image.get_legacy_gamma(0, 0), 2.2)
        self.assertEqual(image.resolution_x(0, 0, 0), 2048)
        self.assertEqual(image.resolution_y(0, 0, 0), 2048)
        self.assertEqual(image.resolution_z(0, 0, 0), 1)
        self.assertEqual(image.get_element_type(), pymdlsdk.Element_type.ELEMENT_TYPE_IMAGE)
        fn: str = image.get_filename(0, 0)
        self.assertNotNullOrEmpty(fn)
        ofn: str = image.get_original_filename()
        self.assertIsNone(ofn)

        image: pymdlsdk.IImage = self.sdk.transaction.edit_as(pymdlsdk.IImage, imgDbName)
        res: int = image.reset_file(fn)
        self.assertZero(res)
        fn: str = image.get_filename(0, 0)
        self.assertNotNullOrEmpty(fn)
        ofn = image.get_original_filename()
        self.assertNotNullOrEmpty(ofn)

        config: pymdlsdk.IMdl_configuration = self.sdk.neuray.get_api_component(pymdlsdk.IMdl_configuration)
        self.assertIsValidInterface(config)
        er: pymdlsdk.IMdl_entity_resolver = config.get_builtin_entity_resolver()
        self.assertIsValidInterface(er)

        resource_path = "/nvidia/sdk_examples/resources/metal_cast_iron_mask.png"
        resolved_resource: pymdlsdk.IMdl_resolved_resource = er.resolve_resource(
            file_path=resourcePath, owner_file_path=None, owner_name=None, pos_line=0, pos_column=0, context=None)
        self.assertIsValidInterface(resolved_resource)
        resolved_resource_elem: pymdlsdk.IMdl_resolved_resource_element = resolved_resource.get_element(0)
        self.assertIsValidInterface(resolved_resource_elem)
        reader: pymdlsdk.IReader = resolved_resource_elem.create_reader(0)
        res = image.reset_reader(reader, "png")
        self.assertZero(res)
        fn: str = image.get_filename(0, 0)
        self.assertIsNone(fn)
        ofn = image.get_original_filename()
        self.assertIsNone(ofn)

    def test_light_profile(self):
        context: pymdlsdk.IMdl_execution_context = self.sdk.mdlFactory.create_execution_context()
        resourcePath: str = "/nvidia/sdk_examples/resources/example_modules.ies"
        lightProfileVal: pymdlsdk.IValue_Lightprofile = self.sdk.mdlFactory.create_light_profile(self.sdk.transaction,
            resourcePath, False, None)
        self.assertContextNoErrors(context)
        self.assertIsValidInterface(lightProfileVal)
        lightDbName: str = lightProfileVal.get_value()
        lightProfile: pymdlsdk.ILightprofile = self.sdk.transaction.edit_as(pymdlsdk.ILightprofile, lightDbName)
        self.assertIsValidInterface(lightProfile)

        et: pymdlsdk.Element_type = lightProfile.get_element_type()
        self.assertEqual(et, pymdlsdk.Element_type.ELEMENT_TYPE_LIGHTPROFILE)

        fn: str = lightProfile.get_filename()
        self.assertNotNullOrEmpty(fn)
        ofn: str = lightProfile.get_original_filename()
        self.assertIsNone(ofn)

        self.assertEqual(lightProfile.get_resolution_phi(), 2)
        self.assertEqual(lightProfile.get_resolution_theta(), 19)

        degree: pymdlsdk.Lightprofile_degree = lightProfile.get_degree()
        self.assertEqual(degree, pymdlsdk.Lightprofile_degree.LIGHTPROFILE_HERMITE_BASE_1)

        flags: pymdlsdk.Lightprofile_degree = lightProfile.get_flags()
        self.assertEqual(flags, pymdlsdk.Lightprofile_flags.LIGHTPROFILE_COUNTER_CLOCKWISE)

        self.assertAlmostEqual(lightProfile.get_phi(0), 0.0)
        self.assertAlmostEqual(lightProfile.get_phi(2), 0.0)
        self.assertAlmostEqual(lightProfile.get_theta(0), 0.0, places=3)
        self.assertAlmostEqual(lightProfile.get_theta(2), 0.34906587, places=3)
        self.assertAlmostEqual(lightProfile.get_candela_multiplier(), 10.0, places=3)

        d = lightProfile.get_data()
        self.assertIsNotNone(d)

        s: float = lightProfile.sample(0.1, 0.2, False)
        self.assertAlmostEqual(s, 0.0, places=3)

        lightProfile: pymdlsdk.IImage = self.sdk.transaction.edit_as(pymdlsdk.ILightprofile, lightDbName)
        res: int = lightProfile.reset_file(fn)
        self.assertZero(res)
        fn: str = lightProfile.get_filename()
        self.assertNotNullOrEmpty(fn)
        ofn = lightProfile.get_original_filename()
        self.assertNotNullOrEmpty(ofn)
        res = lightProfile.reset_file(fn, 0, 0, pymdlsdk.Lightprofile_degree.LIGHTPROFILE_HERMITE_BASE_1,
            pymdlsdk.Lightprofile_flags.LIGHTPROFILE_COUNTER_CLOCKWISE)
        self.assertZero(res)
        res = lightProfile.reset_file(fn, 0, 0, pymdlsdk.Lightprofile_degree.LIGHTPROFILE_HERMITE_BASE_1)
        self.assertZero(res)
        res = lightProfile.reset_file(fn, 0, 0)
        self.assertZero(res)
        res = lightProfile.reset_file(fn, 0)
        self.assertZero(res)

        config: pymdlsdk.IMdl_configuration = self.sdk.neuray.get_api_component(pymdlsdk.IMdl_configuration)
        self.assertIsValidInterface(config)
        er: pymdlsdk.IMdl_entity_resolver = config.get_builtin_entity_resolver()
        self.assertIsValidInterface(er)

        resolved_resource: pymdlsdk.IMdl_resolved_resource = er.resolve_resource(
            file_path=resourcePath, owner_file_path=None, owner_name=None, pos_line=0, pos_column=0, context=None)
        self.assertIsValidInterface(resolved_resource)
        resolved_resource_elem: pymdlsdk.IMdl_resolved_resource_element = resolved_resource.get_element(0)
        self.assertIsValidInterface(resolved_resource_elem)
        reader: pymdlsdk.IReader = resolved_resource_elem.create_reader(0)
        res = lightProfile.reset_reader(reader)
        self.assertZero(res)
        fn: str = lightProfile.get_filename()
        self.assertIsNone(fn)
        ofn = lightProfile.get_original_filename()
        self.assertIsNone(ofn)
        reader = resolved_resource_elem.create_reader(0)
        res = lightProfile.reset_reader(reader, 0, 0, pymdlsdk.Lightprofile_degree.LIGHTPROFILE_HERMITE_BASE_1,
            pymdlsdk.Lightprofile_flags.LIGHTPROFILE_COUNTER_CLOCKWISE)
        self.assertZero(res)
        reader = resolved_resource_elem.create_reader(0)
        res = lightProfile.reset_reader(reader, 0, 0, pymdlsdk.Lightprofile_degree.LIGHTPROFILE_HERMITE_BASE_1)
        self.assertZero(res)
        reader = resolved_resource_elem.create_reader(0)
        res = lightProfile.reset_reader(reader, 0, 0)
        self.assertZero(res)
        reader = resolved_resource_elem.create_reader(0)
        res = lightProfile.reset_reader(reader, 0)
        self.assertZero(res)

    def test_distiller_api(self):
        distillingApi: pymdlsdk.IMdl_distiller_api = self.sdk.neuray.get_api_component(pymdlsdk.IMdl_distiller_api)
        self.assertIsValidInterface(distillingApi)
        target_count: int = distillingApi.get_target_count()
        self.assertTrue(target_count > 0)
        for i in range(target_count):
            target_name: str = distillingApi.get_target_name(i)
            self.assertNotNullOrEmpty(target_name)
            # Note: we do not have a distilling target that makes use of required modules.
            req_mod_count: int = distillingApi.get_required_module_count(target_name)
            # until then:
            self.assertZero(req_mod_count)
            req_mod_name: str = distillingApi.get_required_module_name(target_name, 42)
            self.assertIsNone(req_mod_name)
            req_mod_code: str = distillingApi.get_required_module_code(target_name, 42)
            self.assertIsNone(req_mod_code)
            # self.assertTrue(req_mod_count >= 0)
            # for j in range(req_mod_count):
            #     req_mod_name: str = distillingApi.get_required_module_count(target_name, j)
            #     self.assertNotNullOrEmpty(req_mod_name)
            #     req_mod_code: str = distillingApi.get_required_module_code(target_name, j)
            #     self.assertNotNullOrEmpty(req_mod_code)

    def test_impexp_api(self):
        mdlImpExpApi: pymdlsdk.IMdl_impexp_api = self.sdk.neuray.get_api_component(pymdlsdk.IMdl_impexp_api)
        self.assertIsValidInterface(mdlImpExpApi)
        context: pymdlsdk.IMdl_execution_context = self.sdk.mdlFactory.create_execution_context()
        module_source: str = "mdl 1.8; export const int PI = 3;"
        res: int = mdlImpExpApi.load_module_from_string(self.sdk.transaction, "::mod1", module_source, context)
        self.assertTrue(res == 0 or res == -1)
        self.assertContextNoErrors(context)

        dbModName: pymdlsdk.IString = self.sdk.mdlFactory.get_db_module_name("::mod1")
        expSrc: pymdlsdk.IString = self.sdk.transaction.create_as(pymdlsdk.IString, "String")
        self.assertIsValidInterface(expSrc)
        res = mdlImpExpApi.export_module_to_string(self.sdk.transaction, dbModName.get_c_str(), expSrc, context)
        self.assertZero(res)
        self.assertContextNoErrors(context)
        self.assertNotNullOrEmpty(expSrc.get_c_str())

        exSp: str = self.sdk.get_examples_search_path()
        mdlModuleName: pymdlsdk.IString = mdlImpExpApi.get_mdl_module_name(exSp + "/nvidia/sdk_examples/tutorials.mdl")
        self.assertEqual(mdlModuleName.get_c_str(), "::nvidia::sdk_examples::tutorials")

        lightProfileVal: pymdlsdk.IValue_Lightprofile = self.sdk.mdlFactory.create_light_profile(self.sdk.transaction,
            "/nvidia/sdk_examples/resources/example_modules.ies", False, None)
        self.assertContextNoErrors(context)
        self.assertIsValidInterface(lightProfileVal)
        lightDbName: str = lightProfileVal.get_value()
        lightProfile: pymdlsdk.ILightprofile = self.sdk.transaction.edit_as(pymdlsdk.ILightprofile, lightDbName)
        self.assertIsValidInterface(lightProfile)
        mdlImpExpApi.export_lightprofile("light_test0.ies", lightProfile)

        fname: pymdlsdk.IString = mdlImpExpApi.frame_uvtile_marker_to_string("tiled_resource.<##>.<UDIM>.png", 23, 0, 1)
        self.assertEqual(fname.get_c_str(), "tiled_resource.23.1011.png")

        self.assertException(TypeError, lambda: mdlImpExpApi.deserialize_function_name())

        vMbsdf1: pymdlsdk.IValue_bsdf_measurement = self.sdk.mdlFactory.create_bsdf_measurement(
            self.sdk.transaction, "/nvidia/sdk_examples/resources/example_modules.mbsdf", False, None)
        self.assertIsValidInterface(vMbsdf1)
        bsdfMeasurement: pymdlsdk.IBsdf_measurement = self.sdk.transaction.access_as(pymdlsdk.IBsdf_measurement, vMbsdf1.get_value())
        self.assertIsValidInterface(bsdfMeasurement)

        refl: pymdlsdk.IInterface = bsdfMeasurement.get_reflection()
        trans: pymdlsdk.IInterface = bsdfMeasurement.get_transmission()
        self.assertIsNotValidInterface(trans)  # mbsdf file does not contain transmission
        reflIso: pymdlsdk.IBsdf_isotropic_data = refl.get_interface(pymdlsdk.IBsdf_isotropic_data)
        transIso: pymdlsdk.IBsdf_isotropic_data = trans.get_interface(pymdlsdk.IBsdf_isotropic_data)
        self.assertIsNotValidInterface(transIso)  # still invalid after casting
        self.assertIsValidInterface(reflIso)

        res = mdlImpExpApi.export_bsdf_data("bsdf_data0.mbsdf", reflIso, transIso)
        self.assertZero(res)
        pass

# run all tests of this file
if __name__ == '__main__':
    unittest.main()  # pragma: no cover
