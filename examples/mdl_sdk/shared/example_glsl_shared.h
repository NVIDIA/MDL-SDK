/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

// Code shared by glsl MDL SDK examples

#ifndef EXAMPLE_GLSL_SHARED_H
#define EXAMPLE_GLSL_SHARED_H

#include <string>
#include <sstream>
#include <iostream>
#include <fstream>
#include <vector>

#include <GL/glew.h>
#include <GLFW/glfw3.h>

#include "example_shared.h"

// Shut down OpenGL and terminate the application.
#define terminate()           \
    do {                      \
        glfwTerminate();      \
        headless_gl_end();    \
        exit_failure();       \
    } while (0)

// Helper macro. Checks whether an OpenGL error occurred and if so prints a message and exits.
#define check_gl_success()                                                  \
    do {                                                                    \
        GLenum err = glGetError();                                          \
        if (err != GL_NO_ERROR) {                                           \
            fprintf(stderr, "OpenGL error 0x%.4X in file %s, line %u.\n",   \
                err, __FILE__, __LINE__);                                   \
            terminate();                                                    \
        }                                                                   \
    } while (false)

// Linux headless rendering uses an EGL pbuffer and the examples' own FBOs. GLFW
// only supplies a context-less Null window, so no display server is needed.
// Load EGL at runtime to keep the examples buildable without EGL development files.
#if defined(__linux__) && defined(GLFW_PLATFORM_NULL)
#include <dlfcn.h>

namespace headless_gl {

// The subset of EGL's Linux ABI needed here (from EGL/egl.h and EGL/eglext.h).
using EGLDisplay = void*;
using EGLConfig = void*;
using EGLContext = void*;
using EGLSurface = void*;
using EGLDeviceEXT = void*;
using EGLint = int;
using EGLBoolean = unsigned int;
using EGLenum = unsigned int;
using EGLProc = void (*)();

enum {
    EGL_SURFACE_TYPE = 0x3033, EGL_PBUFFER_BIT = 0x0001,
    EGL_RENDERABLE_TYPE = 0x3040, EGL_OPENGL_BIT = 0x0008,
    EGL_RED_SIZE = 0x3024, EGL_GREEN_SIZE = 0x3023,
    EGL_BLUE_SIZE = 0x3022, EGL_ALPHA_SIZE = 0x3021, EGL_DEPTH_SIZE = 0x3025,
    EGL_NONE = 0x3038, EGL_WIDTH = 0x3057, EGL_HEIGHT = 0x3056,
    EGL_OPENGL_API = 0x30A2, EGL_EXTENSIONS = 0x3055,
    EGL_CONTEXT_MAJOR_VERSION = 0x3098, EGL_CONTEXT_MINOR_VERSION = 0x30FB,
    EGL_CONTEXT_OPENGL_PROFILE_MASK = 0x30FD,
    EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT = 0x0001,
    EGL_CONTEXT_OPENGL_FORWARD_COMPATIBLE = 0x31B1,
    EGL_PLATFORM_DEVICE_EXT = 0x313F
};

struct State {
    void* library = nullptr;
    EGLDisplay display = nullptr;
    EGLSurface surface = nullptr;
    EGLContext context = nullptr;

    EGLDisplay (*GetDisplay)(void*) = nullptr;
    EGLBoolean (*Initialize)(EGLDisplay, EGLint*, EGLint*) = nullptr;
    EGLBoolean (*BindAPI)(EGLenum) = nullptr;
    EGLBoolean (*ChooseConfig)(EGLDisplay, const EGLint*, EGLConfig*, EGLint, EGLint*)
        = nullptr;
    EGLSurface (*CreatePbufferSurface)(EGLDisplay, EGLConfig, const EGLint*) = nullptr;
    EGLContext (*CreateContext)(EGLDisplay, EGLConfig, EGLContext, const EGLint*) = nullptr;
    EGLBoolean (*MakeCurrent)(EGLDisplay, EGLSurface, EGLSurface, EGLContext) = nullptr;
    EGLBoolean (*DestroyContext)(EGLDisplay, EGLContext) = nullptr;
    EGLBoolean (*DestroySurface)(EGLDisplay, EGLSurface) = nullptr;
    EGLBoolean (*Terminate)(EGLDisplay) = nullptr;
    EGLint (*GetError)() = nullptr;
    const char* (*QueryString)(EGLDisplay, EGLint) = nullptr;
    EGLProc (*GetProcAddress)(const char*) = nullptr;

    template <typename F>
    bool load(F& fn, const char* name)
    {
        fn = reinterpret_cast<F>(dlsym(library, name));
        return fn != nullptr;
    }

    // Only initialized displays are stored. All entry points have been loaded
    // before any display or context is acquired.
    void release_context()
    {
        if (display) {
            if (context) {
                MakeCurrent(display, nullptr, nullptr, nullptr);
                DestroyContext(display, context);
            }
            if (surface)
                DestroySurface(display, surface);
            Terminate(display);
        }
        display = surface = context = nullptr;
    }

    bool report_error(const char* operation)
    {
        std::cerr << "Headless OpenGL: " << operation << " failed";
        if (GetError)
            std::cerr << " (EGL error 0x" << std::hex << GetError() << std::dec << ")";
        std::cerr << std::endl;
        release_context();
        return false;
    }

    bool create_context(EGLDisplay candidate, int gl_major, int gl_minor)
    {
        if (!candidate)
            return report_error("getting an EGL display");
        EGLint major = 0, minor = 0;
        if (!Initialize(candidate, &major, &minor))
            return report_error("eglInitialize");
        display = candidate;
        // The core-profile and forward-compatible attributes below use EGL 1.5.
        if (major < 1 || (major == 1 && minor < 5)) {
            std::cerr << "Headless OpenGL: EGL 1.5 is required." << std::endl;
            release_context();
            return false;
        }
        if (!BindAPI(EGL_OPENGL_API))
            return report_error("eglBindAPI(EGL_OPENGL_API)");

        const EGLint config_attribs[] = {
            EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
            EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT,
            EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8,
            EGL_DEPTH_SIZE, 24, EGL_NONE
        };
        EGLConfig config = nullptr;
        EGLint count = 0;
        if (!ChooseConfig(display, config_attribs, &config, 1, &count) || count == 0)
            return report_error("choosing an OpenGL pbuffer config");

        const EGLint surface_attribs[] = { EGL_WIDTH, 1, EGL_HEIGHT, 1, EGL_NONE };
        surface = CreatePbufferSurface(display, config, surface_attribs);
        if (!surface)
            return report_error("eglCreatePbufferSurface");

        const EGLint context_attribs[] = {
            EGL_CONTEXT_MAJOR_VERSION, gl_major,
            EGL_CONTEXT_MINOR_VERSION, gl_minor,
            EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
            EGL_CONTEXT_OPENGL_FORWARD_COMPATIBLE, 1, EGL_NONE
        };
        context = CreateContext(display, config, nullptr, context_attribs);
        if (!context)
            return report_error("eglCreateContext");
        if (!MakeCurrent(display, surface, surface, context))
            return report_error("eglMakeCurrent");
        return true;
    }
};

static State state;

static bool has_extension(const char* extensions, const char* name)
{
    std::istringstream stream(extensions ? extensions : "");
    std::string extension;
    while (stream >> extension)
        if (extension == name)
            return true;
    return false;
}

} // namespace headless_gl

// Call after glfwTerminate(), while all GL resources have already been released.
static void headless_gl_end()
{
    auto& state = headless_gl::state;
    state.release_context();
    if (state.library)
        dlclose(state.library);
    // Clear the entry points as well, so failed initialization can be retried safely.
    state = headless_gl::State{};
}

static bool headless_gl_begin(int gl_major, int gl_minor)
{
    using namespace headless_gl;
    state.library = dlopen("libEGL.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!state.library) {
        std::cerr << "Headless OpenGL: could not load libEGL.so.1: " << dlerror()
                  << "; falling back to a hidden window." << std::endl;
        return false;
    }
    if (!state.load(state.GetDisplay, "eglGetDisplay") ||
        !state.load(state.Initialize, "eglInitialize") ||
        !state.load(state.BindAPI, "eglBindAPI") ||
        !state.load(state.ChooseConfig, "eglChooseConfig") ||
        !state.load(state.CreatePbufferSurface, "eglCreatePbufferSurface") ||
        !state.load(state.CreateContext, "eglCreateContext") ||
        !state.load(state.MakeCurrent, "eglMakeCurrent") ||
        !state.load(state.DestroyContext, "eglDestroyContext") ||
        !state.load(state.DestroySurface, "eglDestroySurface") ||
        !state.load(state.Terminate, "eglTerminate") ||
        !state.load(state.GetError, "eglGetError") ||
        !state.load(state.QueryString, "eglQueryString") ||
        !state.load(state.GetProcAddress, "eglGetProcAddress")) {
        std::cerr << "Headless OpenGL: missing EGL entry points; "
                     "falling back to a hidden window." << std::endl;
        headless_gl_end();
        return false;
    }

    // Prefer device displays: unlike the default display they do not depend on
    // DISPLAY or WAYLAND_DISPLAY. Try the entire context setup on each device.
    const char* extensions = state.QueryString(nullptr, EGL_EXTENSIONS);
    if (has_extension(extensions, "EGL_EXT_platform_device") &&
        (has_extension(extensions, "EGL_EXT_device_enumeration") ||
         has_extension(extensions, "EGL_EXT_device_base"))) {
        auto query_devices = reinterpret_cast<EGLBoolean (*)(EGLint, EGLDeviceEXT*, EGLint*)>(
            state.GetProcAddress("eglQueryDevicesEXT"));
        auto get_platform_display =
            reinterpret_cast<EGLDisplay (*)(EGLenum, void*, const EGLint*)>(
                state.GetProcAddress("eglGetPlatformDisplayEXT"));
        EGLint count = 0;
        if (query_devices && get_platform_display &&
            query_devices(0, nullptr, &count) && count > 0) {
            std::vector<EGLDeviceEXT> devices(count);
            if (query_devices(count, devices.data(), &count)) {
                for (EGLint i = 0; i < count; ++i) {
                    std::cerr << "Headless OpenGL: trying EGL device " << i << "." << std::endl;
                    if (state.create_context(
                            get_platform_display(EGL_PLATFORM_DEVICE_EXT, devices[i], nullptr),
                            gl_major, gl_minor))
                        break;
                }
            }
        }
    }
    if (!state.context) {
        std::cerr << "Headless OpenGL: trying the default EGL display." << std::endl;
        if (!state.create_context(state.GetDisplay(nullptr), gl_major, gl_minor)) {
            std::cerr << "Headless OpenGL unavailable; falling back to a hidden window."
                      << std::endl;
            headless_gl_end();
            return false;
        }
    }

    glfwInitHint(GLFW_PLATFORM, GLFW_PLATFORM_NULL);
    const bool initialized = glfwInit() == GLFW_TRUE;
    // Initialization hints survive glfwTerminate(). Restore the normal default
    // for a later interactive run or a fallback after an initialization failure.
    glfwInitHint(GLFW_PLATFORM, GLFW_ANY_PLATFORM);
    if (!initialized) {
        std::cerr << "Headless OpenGL: GLFW Null initialization failed; "
                     "falling back to a hidden window." << std::endl;
        headless_gl_end();
        return false;
    }
    std::cerr << "Headless OpenGL: " << glGetString(GL_VENDOR) << ", "
              << glGetString(GL_RENDERER) << ", " << glGetString(GL_VERSION) << std::endl;
    return true;
}

#else // Other platforms and GLFW versions before 3.4 retain the native context path.

static bool headless_gl_begin(int, int) { return false; }
static void headless_gl_end() {}

#endif

static void init_glew(bool headless)
{
    GLenum result = glewInit();
#if defined(__linux__) && defined(GLEW_ERROR_NO_GLX_DISPLAY)
    // GL initialization succeeded before GLEW tried to initialize GLX. Our EGL
    // context uses no GLX functions, so only this specific error is harmless.
    if (headless && result == GLEW_ERROR_NO_GLX_DISPLAY)
        result = GLEW_OK;
#endif
    if (result != GLEW_OK) {
        std::cerr << "GLEW error: " << glewGetErrorString(result) << std::endl;
        terminate();
    }
}

// Return a textual representation of the given value.
template <typename T>
static std::string to_string(T val)
{
    std::ostringstream stream;
    stream << val;
    return stream.str();
}

// Dump information of shader compilation to the console.
static void dump_shader_info(GLuint shader, const char* text)
{
    GLint length = 0;
    glGetShaderiv(shader, GL_INFO_LOG_LENGTH, &length);
    if (length > 0) {
        GLchar *log = new GLchar[length + 1];
        glGetShaderInfoLog(shader, length + 1, nullptr, log);
        std::cerr << text << log << std::endl;
        delete [] log;
    } else {
        std::cerr << text << std::endl;
    }
}

// Dump information of program linking/validation to the console.
static void dump_program_info(GLuint program, const char* text)
{
    GLint length = 0;
    glGetProgramiv(program, GL_INFO_LOG_LENGTH, &length);
    if (length > 0) {
        GLchar *log = new GLchar[length + 1];
        glGetProgramInfoLog(program, length + 1, nullptr, log);
        std::cerr << text << log << std::endl;
        delete [] log;
    } else {
        std::cerr << text << std::endl;
    }
}

// Add a shader to the given program
static void add_shader(GLenum shader_type, const std::string& source_code, GLuint program)
{
    const GLchar* src_buffers[1] = { source_code.c_str() };
    GLuint shader = glCreateShader(shader_type);
    check_success(shader);
    glShaderSource(shader, 1, src_buffers, nullptr);
    glCompileShader(shader);

    GLint success;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &success);
    if (!success) {
        dump_shader_info(
            shader,
            shader_type == GL_VERTEX_SHADER ?
                "Error compiling the vertex shader: " :
                "Error compiling the fragment shader: ");
        terminate();
    }
    glAttachShader(program, shader);
    check_gl_success();
}

#endif // EXAMPLE_GLSL_SHARED_H
