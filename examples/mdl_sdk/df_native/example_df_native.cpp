/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

// examples/mdl_sdk/df_native/example_df_native.cpp
//
// Simple CPU renderer using compiled BSDFs with a material parameter editor GUI.

#include <iomanip>
#include <iostream>
#define _USE_MATH_DEFINES
#include <math.h>
#include <cmath>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include <list>

#include "example_shared.h"
#include "example_color_space_shared.h"
#include "texture_support_native.h"

#if MI_PLATFORM_MACOSX
#include <sys/types.h>
#include <sys/sysctl.h>
#endif

#include <imgui.h>
#include <imgui_impl_glfw.h>

#define GL_DISPLAY_NATIVE
#include "utils/gl_display.h"
#include "utils/profiling.h"

using mi::examples::io::parse_number;
using namespace mi::examples::profiling;

#define terminate()          \
    do {                     \
        glfwTerminate();     \
        exit_failure();      \
    } while (0)

#define WINDOW_TITLE "MDL SDK df_native Example"

//#define ADD_EXTRA_TIMERS

///////////////////////////////////////////////////////////////////////////////
// Global Constants
///////////////////////////////////////////////////////////////////////////////

static struct
{
    const float DIRAC = -1.f;
    const float PI = static_cast<float>(M_PI);
    const mi::Float32_3_struct tangent_u[1] = { {1.0f, 0.0f, 0.0f} };
    const mi::Float32_3_struct tangent_v[1] = { { 0.0f, 1.0f, 0.0f} };
    const mi::neuraylib::tct_float4_a16 identity[3] = {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f
        // The last row is always implied to be (0, 0, 0, 1).
    };
} Constants;

///////////////////////////////////////////////////////////////////////////////
// Random Number Generator
///////////////////////////////////////////////////////////////////////////////

inline unsigned tea(unsigned N, unsigned val0, unsigned val1)
{
    unsigned v0 = val0;
    unsigned v1 = val1;
    unsigned s0 = 0;

    for (unsigned n = 0; n < N; n++)
    {
        s0 += 0x9e3779b9;
        v0 += ((v1 << 4) + 0xa341316c) ^ (v1 + s0) ^ ((v1 >> 5) + 0xc8013ea4);
        v1 += ((v0 << 4) + 0xad90777d) ^ (v0 + s0) ^ ((v0 >> 5) + 0x7e95761e);
    }

    return v0;
}

// Generate random uint in [0, 2^24)
inline unsigned lcg(unsigned &prev)
{
    const unsigned LCG_A = 1664525u;
    const unsigned LCG_C = 1013904223u;
    prev = (LCG_A * prev + LCG_C);
    return prev & 0x00FFFFFF;
}

// Generate random float in [0, 1)
inline float rnd(unsigned &prev)
{
    const unsigned next = lcg(prev);
    return ((float)next / (float)0x01000000);
}

///////////////////////////////////////////////////////////////////////////////
// Window Handling
///////////////////////////////////////////////////////////////////////////////

// Window context structure for window keys/mouse event callback functions.
struct Window_context
{
    bool mouse_event, key_event;

    // for environment
    float env_intensity;

    // for omni light movement
    float omni_theta;
    float omni_phi;
    float omni_intensity;

    // for camera movement
    int mouse_button;            // button from callback event plus one (0 = no event)
    int mouse_button_action;     // action from mouse button callback event
    int mouse_wheel_delta;
    bool moving;
    double move_start_x, move_start_y;
    double move_dx, move_dy;
    int zoom;

    // image output
    bool save_sreenshot;

    Window_context()
        : mouse_event(false)
        , key_event(false)
        , env_intensity(0.0f)
        , omni_theta(0.0f)
        , omni_phi(0.0f)
        , omni_intensity(0.0f)
        , mouse_button(0)
        , mouse_button_action(0)
        , mouse_wheel_delta(0)
        , moving(false)
        , move_start_x(0.0)
        , move_start_y(0.0)
        , move_dx(0.0)
        , move_dy(0.0)
        , zoom(0)
        , save_sreenshot(false)
    {}

    // GLFW keyboard callback
    static void handle_key(GLFWwindow *window, int key, int scancode, int action, int mods)
    {
        // Handle key press events
        if (action == GLFW_PRESS)
        {
            Window_context *ctx = static_cast<Window_context*>(glfwGetWindowUserPointer(window));

            if (mods&GLFW_MOD_CONTROL)
            {
                switch (key)
                {
                case GLFW_KEY_MINUS:
                case GLFW_KEY_KP_SUBTRACT:
                    ctx->env_intensity -= 0.05f;
                    if (ctx->env_intensity < 0.f) ctx->env_intensity = 0.f;
                    ctx->key_event = true;
                    break;
                case GLFW_KEY_KP_ADD:
                case GLFW_KEY_EQUAL:
                    ctx->env_intensity += 0.05f;
                    ctx->key_event = true;
                    break;
                }
            }
            else
            {
                switch (key)
                {
                    // Escape closes the window
                case GLFW_KEY_ESCAPE:
                    glfwSetWindowShouldClose(window, GLFW_TRUE);
                    break;
                case GLFW_KEY_DOWN:
                    ctx->omni_theta += 0.05f*Constants.PI;
                    ctx->key_event = true;
                    break;
                case GLFW_KEY_UP:
                    ctx->omni_theta -= 0.05f*Constants.PI;
                    ctx->key_event = true;
                    break;
                case GLFW_KEY_LEFT:
                    ctx->omni_phi -= 0.05f*Constants.PI;
                    ctx->key_event = true;
                    break;
                case GLFW_KEY_RIGHT:
                    ctx->omni_phi += 0.05f*Constants.PI;
                    ctx->key_event = true;
                    break;
                case GLFW_KEY_MINUS:
                case GLFW_KEY_KP_SUBTRACT:
                    ctx->omni_intensity -= 1000.f;
                    if (ctx->omni_intensity < 0.f) ctx->omni_intensity = 0.f;
                    ctx->key_event = true;
                    break;
                case GLFW_KEY_KP_ADD:
                case GLFW_KEY_EQUAL:
                    ctx->omni_intensity += 1000.f;
                    ctx->key_event = true;
                    break;
                case GLFW_KEY_ENTER:
                    ctx->save_sreenshot = true;
                    break;
                default:
                    break;
                }
            }
        }

        ImGui_ImplGlfw_KeyCallback(window, key, scancode, action, mods);
    }

    // GLFW mouse button callback
    static void handle_mouse_button(GLFWwindow *window, int button, int action, int mods)
    {
        Window_context *ctx = static_cast<Window_context*>(glfwGetWindowUserPointer(window));
        ctx->mouse_button = button + 1;
        ctx->mouse_button_action = action;

        ImGui_ImplGlfw_MouseButtonCallback(window, button, action, mods);
    }

    // GLFW mouse position callback
    static void handle_mouse_pos(GLFWwindow *window, double xpos, double ypos)
    {
        Window_context *ctx = static_cast<Window_context*>(glfwGetWindowUserPointer(window));
        if (ctx->moving)
        {
            ctx->move_dx += xpos - ctx->move_start_x;
            ctx->move_dy += ypos - ctx->move_start_y;
            ctx->move_start_x = xpos;
            ctx->move_start_y = ypos;
            ctx->mouse_event = true;
        }
    }

    // GLFW scroll callback
    static void handle_scroll(GLFWwindow *window, double xoffset, double yoffset)
    {
        Window_context *ctx = static_cast<Window_context*>(glfwGetWindowUserPointer(window));
        if (yoffset > 0.0)
        {
            ctx->mouse_wheel_delta = 1;
            ctx->mouse_event = true;
        }
        else if (yoffset < 0.0)
        {
            ctx->mouse_wheel_delta = -1;
            ctx->mouse_event = true;
        }

        ImGui_ImplGlfw_ScrollCallback(window, xoffset, yoffset);
    }
};

// Possible enum values if any.
struct Enum_value
{
    std::string name;
    int         value;

    Enum_value(const std::string& name, int value)
        : name(name), value(value)
    {
    }
};

///////////////////////////////////////////////////////////////////////////////
// Material arguments information
///////////////////////////////////////////////////////////////////////////////

// Info for an enum type.
struct Enum_type_info
{
    std::vector<Enum_value> values;

    // Adds a enum value and its integer value to the enum type info.
    void add(const std::string& name, int value)
    {
        values.push_back(Enum_value(name, value));
    }
};

// Material parameter information structure.
class Param_info
{
public:
    enum Param_kind
    {
        PK_UNKNOWN,
        PK_FLOAT,
        PK_FLOAT2,
        PK_FLOAT3,
        PK_COLOR,
        PK_ARRAY,
        PK_BOOL,
        PK_INT,
        PK_ENUM,
        PK_STRING,
        PK_TEXTURE,
        PK_LIGHT_PROFILE,
        PK_BSDF_MEASUREMENT
    };

    Param_info(
        mi::Size index,
        char const* name,
        char const* display_name,
        char const* group_name,
        Param_kind kind,
        Param_kind array_elem_kind,
        mi::Size   array_size,
        mi::Size   array_pitch,
        char* data_ptr,
        const Enum_type_info* enum_info = nullptr)
        : m_index(index)
        , m_name(name)
        , m_display_name(display_name)
        , m_group_name(group_name)
        , m_kind(kind)
        , m_array_elem_kind(array_elem_kind)
        , m_array_size(array_size)
        , m_array_pitch(array_pitch)
        , m_data_ptr(data_ptr)
        , m_range_min(-100), m_range_max(100)
        , m_enum_info(enum_info)
    {
    }

    // Get data as T&.
    template<typename T>
    T& data() { return *reinterpret_cast<T*>(m_data_ptr); }

    // Get data as const T&.
    template<typename T>
    const T& data() const { return *reinterpret_cast<const T*>(m_data_ptr); }

    const char*& display_name() { return m_display_name; }
    const char* display_name() const { return m_display_name; }

    const char*& group_name() { return m_group_name; }
    const char* group_name() const { return m_group_name; }

    Param_kind kind() const { return m_kind; }

    Param_kind array_elem_kind() const { return m_array_elem_kind; }
    mi::Size array_size() const { return m_array_size; }
    mi::Size array_pitch() const { return m_array_pitch; }

    float& range_min() { return m_range_min; }
    float range_min() const { return m_range_min; }
    float& range_max() { return m_range_max; }
    float range_max() const { return m_range_max; }

    const Enum_type_info* enum_info() const { return m_enum_info; }

private:
    mi::Size             m_index;
    char const* m_name;
    char const* m_display_name;
    char const* m_group_name;
    Param_kind           m_kind;
    Param_kind           m_array_elem_kind;
    mi::Size             m_array_size;
    mi::Size             m_array_pitch;   // the distance between two array elements
    char* m_data_ptr;
    float                m_range_min, m_range_max;
    const Enum_type_info* m_enum_info;
};

// Material information structure.
class Material_info
{
public:
    Material_info()
    {}

    // Add the parameter information as last entry of the corresponding group, or to the
    // end of the list, if no group name is available.
    void add_sorted_by_group(const Param_info& info)
    {
        bool group_found = false;
        if (info.group_name() != nullptr)
        {
            for (std::list<Param_info>::iterator it = params().begin(); it != params().end(); ++it)
            {
                const bool same_group =
                    it->group_name() != nullptr && strcmp(it->group_name(), info.group_name()) == 0;
                if (group_found && !same_group)
                {
                    m_params.insert(it, info);
                    return;
                }
                if (same_group)
                    group_found = true;
            }
        }
        m_params.push_back(info);
    }

    // Add a new enum type to the list of used enum types.
    void add_enum_type(const std::string name, std::shared_ptr<Enum_type_info> enum_info)
    {
        enum_types[name] = enum_info;
    }

    // Lookup enum type info for a given enum type absolute MDL name.
    const Enum_type_info* get_enum_type(const std::string name)
    {
        Enum_type_map::const_iterator it = enum_types.find(name);
        if (it != enum_types.end())
            return it->second.get();
        return nullptr;
    }

    // Get the name of the material.
    char const* get_name() const { return m_name.c_str(); }

    // Set the name of the material.
    void set_name(char const* name) { m_name = name; }

    // Get the parameters of this material.
    std::list<Param_info>& params() { return m_params; }

private:
    // name of the material
    std::string m_name;

    // parameters of the material
    std::list<Param_info> m_params;

    typedef std::map<std::string, std::shared_ptr<Enum_type_info> > Enum_type_map;

    // used enum types of the material
    Enum_type_map enum_types;
};

///////////////////////////////////////////////////////////////////////////////
// Target Code Resource Handling
///////////////////////////////////////////////////////////////////////////////

// Helper class to handle the string table of a target code.
class String_constant_table
{
    typedef std::map<std::string, unsigned> String_map;
public:
    // Constructor.
    String_constant_table(mi::base::Handle<mi::neuraylib::ITarget_code const> target_code)
    {
        get_all_strings(target_code);
    }

    // Get the ID for a given string, return 0 if the string does not exist in the table.
    unsigned get_id_for_string(const char* name)
    {
        String_map::const_iterator it(m_string_constants_map.find(name));
        if (it != m_string_constants_map.end())
            return it->second;

        // the user adds a string that is NOT in the code and we have not seen so far, add it
        // and assign a new id
        unsigned n_id = unsigned(m_string_constants_map.size() + 1);

        m_string_constants_map[name] = n_id;
        m_strings.reserve((n_id + 63) & ~63);
        m_strings.push_back(name);

        size_t l = strlen(name);
        if (l > m_max_len)
            m_max_len = l;
        return n_id;
    }

    // Get the length of the longest string in the string constant table.
    size_t get_max_length() const { return m_max_len; }

    // Get the string for a given ID, or nullptr if this ID does not exist.
    const char* get_string(unsigned id)
    {
        if (id == 0 || id - 1 >= m_strings.size())
            return nullptr;
        return m_strings[id - 1].c_str();
    }

private:
    // Get all string constants used inside a target code and their maximum length.
    void get_all_strings(
        mi::base::Handle<mi::neuraylib::ITarget_code const> target_code)
    {
        m_max_len = 0;
        // ignore the 0, it is the "Not-a-known-string" entry
        m_strings.reserve(target_code->get_string_constant_count());
        for (mi::Size i = 1, n = target_code->get_string_constant_count(); i < n; ++i)
        {
            const char* s = target_code->get_string_constant(i);
            size_t l = strlen(s);
            if (l > m_max_len)
                m_max_len = l;
            m_string_constants_map[s] = (unsigned)i;
            m_strings.push_back(s);
        }
    }

private:
    String_map               m_string_constants_map;
    std::vector<std::string> m_strings;
    size_t                   m_max_len;
};

// Helper class to handle Resource tables of the target code.
class Resource_table
{
    typedef std::map<std::string, unsigned> Resource_id_map;
public:
    enum Kind
    {
        RESOURCE_TEXTURE,
        RESOURCE_LIGHT_PROFILE,
        RESOURCE_BSDF_MEASUREMENT
    };

    // Constructor.
    Resource_table(
        mi::base::Handle<mi::neuraylib::ITarget_code const> target_code,
        mi::base::Handle<mi::neuraylib::ITransaction>       transaction,
        Kind                                                kind)
        : m_max_len(0u)
    {
        read_resources(target_code, transaction, kind);
    }

    // Get the length of the longest URL in the resource table.
    size_t get_max_length() const { return m_max_len; }

    // Get all urls.
    std::vector<std::string> const& get_urls() const { return m_urls; }

private:
    void read_resources(
        mi::base::Handle<mi::neuraylib::ITarget_code const> target_code,
        mi::base::Handle<mi::neuraylib::ITransaction>       transaction,
        Kind                                                kind)
    {
        m_urls.push_back("<unset>");
        switch (kind)
        {
        case RESOURCE_TEXTURE:
            for (mi::Size i = 1, n = target_code->get_texture_count(); i < n; ++i)
            {
                const char* s = target_code->get_texture(i);
                mi::base::Handle<mi::neuraylib::ITexture const> tex(
                    transaction->access<mi::neuraylib::ITexture>(s));
                char const* url = nullptr;
                if (char const* img = tex->get_image())
                {
                    mi::base::Handle<mi::neuraylib::IImage const> image(
                        transaction->access<mi::neuraylib::IImage>(img));
                    url = image->get_filename(0, 0);
                }
                if (url == nullptr)
                    url = s;
                size_t l = strlen(url);
                if (l > m_max_len)
                    m_max_len = l;
                m_resource_map[s] = (unsigned)i;
                m_urls.push_back(url);
            }
            break;
        case RESOURCE_LIGHT_PROFILE:
            for (mi::Size i = 1, n = target_code->get_light_profile_count(); i < n; ++i)
            {
                const char* s = target_code->get_light_profile(i);
                mi::base::Handle<mi::neuraylib::ILightprofile const> lp(
                    transaction->access<mi::neuraylib::ILightprofile>(s));
                char const* url = lp->get_filename();
                if (url == nullptr)
                    url = s;
                size_t l = strlen(url);
                if (l > m_max_len)
                    m_max_len = l;
                m_resource_map[s] = (unsigned)i;
                m_urls.push_back(url);
            }
            break;
        case RESOURCE_BSDF_MEASUREMENT:
            for (mi::Size i = 1, n = target_code->get_bsdf_measurement_count(); i < n; ++i)
            {
                const char* s = target_code->get_bsdf_measurement(i);
                mi::base::Handle<mi::neuraylib::IBsdf_measurement const> bm(
                    transaction->access<mi::neuraylib::IBsdf_measurement>(s));
                char const* url = bm->get_filename();
                if (url == nullptr)
                    url = s;
                size_t l = strlen(url);
                if (l > m_max_len)
                    m_max_len = l;
                m_resource_map[s] = (unsigned)i;
                m_urls.push_back(url);
            }
            break;
        }
    }

private:
    Resource_id_map          m_resource_map;
    std::vector<std::string> m_urls;
    size_t                   m_max_len;
};

// Add a combobox for the given resource parameter to the GUI
static bool handle_resource(
    Param_info& param,
    Resource_table const& res_table)
{
    bool changed = false;
    std::vector<std::string> const& urls = res_table.get_urls();
    int id = param.data<int>();
    std::string cur_url = urls[id];

    if (ImGui::BeginCombo(param.display_name(), cur_url.c_str()))
    {
        for (size_t i = 0, n = urls.size(); i < n; ++i)
        {
            const std::string& name = urls[i];
            bool is_selected = (cur_url == name);
            if (ImGui::Selectable(name.c_str(), is_selected))
            {
                param.data<int>() = int(i);
                changed = true;
            }
            if (is_selected)
                ImGui::SetItemDefaultFocus();
        }
        ImGui::EndCombo();
    }
    return changed;
}

///////////////////////////////////////////////////////////////////////////////
// Vector Helper Functions
///////////////////////////////////////////////////////////////////////////////
static inline float int_as_float(uint32_t v)
{
    union
    {
        uint32_t bit;
        float    value;
    } temp;

    temp.bit = v;
    return temp.value;
}

static inline uint32_t float_as_int(float v)
{
    union
    {
        uint32_t bit;
        float    value;
    } temp;

    temp.value = v;
    return temp.bit;
}

inline void clamp(mi::Float32_3 &d, float min = 0.f, float max = 1.f)
{
    for (int i = 0; i < 3; ++i)
    {
        if (d[i] < min)
            d[i] = min;
        else if (d[i] > max)
            d[i] = max;
    }
}

inline float length(const mi::Float32_3 &d)
{
    return sqrtf(d.x * d.x + d.y * d.y + d.z * d.z);
}

inline float dot(const mi::Float32_3 &a, const mi::Float32_3 &b)
{
    return (a.x * b.x + a.y * b.y + a.z * b.z);
}

inline mi::Float32_3 normalize(const mi::Float32_3 &d)
{
    const float dotprod = dot(d, d);

    if (dotprod > 0.f)
    {
        const float inv_len = 1.0f / sqrtf(dotprod);
        return mi::Float32_3(d.x * inv_len, d.y * inv_len, d.z * inv_len);
    }
    else
    {
        return d;
    }
}

inline mi::Float32_3 operator+(const mi::Float32_3& a, const mi::Float32_3& b)
{
    return mi::Float32_3(a.x + b.x, a.y + b.y, a.z + b.z);
}

inline mi::Float32_3 operator-(const mi::Float32_3& a, const mi::Float32_3& b)
{
    return mi::Float32_3(a.x - b.x, a.y - b.y, a.z - b.z);
}

inline mi::Float32_3 operator*(const mi::Float32_3& a, const mi::Float32_3& b)
{
    return mi::Float32_3(a.x * b.x, a.y * b.y, a.z * b.z);
}

inline mi::Float32_3 operator*(const mi::Float32_3& d, float s)
{
    return mi::Float32_3(d.x * s, d.y * s, d.z * s);
}

inline mi::Float32_3 operator/(const mi::Float32_3& d, float s)
{
    const float inv_s = 1.0f / s;
    return mi::Float32_3(d.x * inv_s, d.y * inv_s, d.z * inv_s);
}

///////////////////////////////////////////////////////////////////////////////
// Spectral Sample Helper Functions
///////////////////////////////////////////////////////////////////////////////

tct_spectral_sample make_spectral_sample(float value)
{
    tct_spectral_sample ss;
    for (int i = 0; i < MDL_DF_SPECTRAL_SAMPLES; ++i)
        ss.values[i] = value;

    return ss;
}

inline tct_spectral_sample operator+(const tct_spectral_sample& a, const tct_spectral_sample& b)
{
    tct_spectral_sample ss;
    for (int i = 0; i < MDL_DF_SPECTRAL_SAMPLES; ++i)
        ss.values[i] = a.values[i] + b.values[i];
    return ss;
}

inline tct_spectral_sample operator*(const tct_spectral_sample& a, const tct_spectral_sample& b)
{
    tct_spectral_sample ss;
    for (int i = 0; i < MDL_DF_SPECTRAL_SAMPLES; ++i)
        ss.values[i] = a.values[i] * b.values[i];
    return ss;
}

inline tct_spectral_sample operator*(const tct_spectral_sample& s, float scalar)
{
    tct_spectral_sample ss;
    for (int i = 0; i < MDL_DF_SPECTRAL_SAMPLES; ++i)
        ss.values[i] = s.values[i] * scalar;
    return ss;
}

inline tct_spectral_sample operator*(float scalar, const tct_spectral_sample& s)
{
    tct_spectral_sample ss;
    for (int i = 0; i < MDL_DF_SPECTRAL_SAMPLES; ++i)
        ss.values[i] = scalar * s.values[i];
    return ss;
}

inline tct_spectral_sample& operator*=(tct_spectral_sample& a, const tct_spectral_sample& b)
{
    for (int i = 0; i < MDL_DF_SPECTRAL_SAMPLES; ++i)
        a.values[i] *= b.values[i];
    return a;
}

inline tct_spectral_sample& operator*=(tct_spectral_sample& s, float scalar)
{
    for (int i = 0; i < MDL_DF_SPECTRAL_SAMPLES; ++i)
        s.values[i] *= scalar;
    return s;
}

///////////////////////////////////////////////////////////////////////////////
// Command Line Options
///////////////////////////////////////////////////////////////////////////////

// Command line options structure.
struct Options
{
    // Don't open OpenGL GUI
    bool no_gui;

    // Number of iterations for output images
    size_t iterations;

    // A result output file name.
    std::string outputfile;
    bool output_auxiliary; // output albedo and normal auxiliary buffers.

    // The resolution of the display / image.
    unsigned res_x, res_y;

    // Path-tracer max ray-length
    int max_ray_length;

    // Environment map filename and scale
    std::string env_map;
    float env_scale;

    // Camera position and FOV
    mi::Float32_3 cam_pos;
    float cam_fov;

    // Light position and intensity
    mi::Float32_3 light_pos;
    mi::Float32_3 light_intensity;

    // BSDF flags
    bool enable_bsdf_flags;
    mi::neuraylib::Df_flags allowed_scatter_mode;

    // Whether class compilation should be used for the materials.
    bool use_class_compilation;

    // Whether the custom texture runtime should be used.
    bool use_custom_tex_runtime;

    // Whether normals should be adapted.
    bool use_adapt_normal;

    // Whether derivative support should be enabled.
    // This example does not support derivatives in combination with the custom texture runtime.
    bool enable_derivatives;

    // If true, render on one thread only.
    bool single_threaded;

    // Whether spectral rendering should be enabled.
    bool enable_spectral;
    // Wavelengths range
    float spectral_min_wavelength; // min spectral wavelength in [nm]
    float spectral_max_wavelength; // max spectral wavelength in [nm]

    // Whether the native back-end should arm floating-point exception traps
    // around every call into JIT-compiled material code.
    bool trap_fp_exceptions;

    // Whether to dump the disassembly of the JIT-compiled native target
    // code to stdout after the link unit has been translated.
    bool dump_disasm;

    // Material to use.
    std::string material_name;

    Options()
        : no_gui(false)
        , iterations(100)
        , outputfile("example_df_native.png")
        , output_auxiliary(false)
        , res_x(1024)
        , res_y(1024)
        , max_ray_length(6)
        , env_map("nvidia/sdk_examples/resources/environment.hdr")
        , env_scale(1.f)
        , cam_pos(0.f, 0.f, 3.f)
        , cam_fov(86.f)
        , light_pos(10.f, 5.f, 0.f)
        , light_intensity(1.0f, 0.902f, 0.502f)
        , enable_bsdf_flags(false)
        , allowed_scatter_mode(mi::neuraylib::DF_FLAGS_ALLOW_REFLECT_AND_TRANSMIT)
        , use_class_compilation(true)
        , use_custom_tex_runtime(false)
        , use_adapt_normal(false)
        , enable_derivatives(false)
        , single_threaded(false)
        , enable_spectral(false)
        , spectral_min_wavelength(400.0f)
        , spectral_max_wavelength(700.0f)
        , trap_fp_exceptions(false)
        , dump_disasm(false)
    {}
};

///////////////////////////////////////////////////////////////////////////////
// Scene Render Context
///////////////////////////////////////////////////////////////////////////////

// Viewport buffers for progressive rendering
enum VP_channel
{
    VPCH_ILLUM = 0,
    VPCH_ALBEDO,
    VPCH_NORMAL,
    VPCH_NB_CHANNELS
};

struct VP_buffers
{
    mi::Float32_3 *accum_buffer;
    mi::Float32_3 *albedo_buffer;
    mi::Float32_3 *normal_buffer;
    mi::Uint32    *aux_count;

    VP_buffers()
        : accum_buffer(nullptr)
        , albedo_buffer(nullptr)
        , normal_buffer(nullptr)
        , aux_count(nullptr)
    {}

    ~VP_buffers()
    {
        if (accum_buffer)
            delete[] accum_buffer;
        if (albedo_buffer)
            delete[] albedo_buffer;
        if (normal_buffer)
            delete[] normal_buffer;
        if (aux_count)
            delete[] aux_count;
    }
};


// Surface intersection info
struct Isect_info
{
    mi::Float32_3 pos;    // surface position
    mi::Float32_3 normal; // surface normal
    mi::Float32_3 uvw;    // uvw coordinates
    mi::Float32_3 tan_u;  // tangent vector in u direction
    mi::Float32_3 tan_v;  // tangent vector in v direction
};

// Scene shape for the single object rendering; material-driven selection.
enum class Scene_geometry_type
{
    Sphere,
    Hair
};

// Render context
struct Render_context
{
    // render options
    int max_ray_length;
    bool render_auxiliary;
    bool use_derivatives;
    bool enable_spectral;
    mi::neuraylib::Df_flags bsdf_data_flags;

    // scene data
    // environment color
    struct Environment
    {
        mi::Float32_3 color; // used when no environment map is set
        float intensity;
        mi::base::Handle<const mi::neuraylib::ICanvas> map;
        struct Alias_map
        {
            unsigned int alias;
            float        q;
        } *alias_map;

        float inv_integral;
        mi::Uint32_2 map_size;
        const float *map_pixels;
    }env;

    // Perspective camera
    struct Camera
    {
        float focal;
        float aspect;
        float zoom;
        mi::Float32_2 inv_res;
        mi::Float32_3 pos;
        mi::Float32_3 dir;
        mi::Float32_3 right;
        mi::Float32_3 up;
    } cam;

    // Omni light
    struct Omni
    {
        mi::Float32_3 color;
        mi::Float32_3 dir;
        float distance;
        float intensity;
    } omni_light;

    // sphere object
    struct Sphere
    {
        mi::Float32_3 center;
        float   radius;
    } sphere;

    // Hair strand as open tube
    struct Hair
    {
        mi::Float32_3 center;
        float radius;
        float half_height;
    } hair;

    Scene_geometry_type scene_geometry;

    // spectral
    struct Spectral
    {
        float min_wavelength;
        float max_wavelength;
    } spectral;

    // MDL cutout opacity
    struct Cutout
    {
        bool is_constant;
        float constant_opacity;
    } cutout;

    // MDL thin_walled
    struct Thin_walled
    {
        bool is_constant;
        bool is_thin_walled;
    } thin_walled;


    // single raytracing ray
    struct Ray
    {
        mi::Float32_3 p0;
        mi::Float32_3 dir;
        mi::Float32_3 weight;
        tct_spectral_sample weight_spectral;
        int level;
        float last_pdf;
        bool is_inside;
        bool is_inside_cutout;

        Ray()
            : weight(1.f)
            , level(0)
            , last_pdf(-1.f)
            , is_inside(false)
            , is_inside_cutout(false)
        {};

        //-------------------------------------------------------------------------------------------------
        // Avoiding self intersections (see Ray Tracing Gems, Ch. 6)
        //-------------------------------------------------------------------------------------------------
        inline void offset_ray(const mi::Float32_3 &n)
        {
            const float origin = 1.0f / 32.0f;
            const float float_scale = 1.0f / 65536.0f;
            const float int_scale = 256.0f;

            const mi::Sint32_3 of_i(
                static_cast<int>(int_scale * n.x),
                static_cast<int>(int_scale * n.y),
                static_cast<int>(int_scale * n.z));

            mi::Float32_3 p_i(
                int_as_float(float_as_int(p0.x) + ((p0.x < 0.0f) ? -of_i.x : of_i.x)),
                int_as_float(float_as_int(p0.y) + ((p0.y < 0.0f) ? -of_i.y : of_i.y)),
                int_as_float(float_as_int(p0.z) + ((p0.z < 0.0f) ? -of_i.z : of_i.z)));

            p0.x = abs(p0.x) < origin ? p0.x + float_scale * n.x : p_i.x;
            p0.y = abs(p0.y) < origin ? p0.y + float_scale * n.y : p_i.y;
            p0.z = abs(p0.z) < origin ? p0.z + float_scale * n.z : p_i.z;
        }
    };

    // MDL Backend execution

    // The non-spectral variants: mi::neuraylib::Shading_state_material and
    // mi::neuraylib::Shading_state_material_with_derivs can be used instead if
    // no spectral rendering is required
    mi::neuraylib::Shading_state_material_spectral shading_state;
    mi::neuraylib::Shading_state_material_spectral_with_derivs shading_state_derivs;
    mi::base::Handle<const mi::neuraylib::ITarget_code> target_code;
    mi::base::Handle<mi::neuraylib::ITarget_argument_block> argument_block;
    Texture_handler *tex_handler;
    Texture_handler_deriv *tex_handler_deriv;
    mi::Size argument_block_index;
    mi::Size init_function_index;
    mi::Size surface_bsdf_function_index;
    mi::Size surface_edf_function_index;
    mi::Size surface_emission_intensity_function_index;
    mi::Size backface_bsdf_function_index;
    mi::Size backface_edf_function_index;
    mi::Size backface_emission_intensity_function_index;
    mi::Size cutout_opacity_function_index;
    mi::Size thin_walled_function_index;
    mi::Size cutout_opacity_standalone_function_index;

    // state for multiple importance sampling for spectral rendering
    float spectral_pdf_ratios[MDL_DF_SPECTRAL_SAMPLES];

    Render_context(bool use_derivatives)
        : use_derivatives(use_derivatives)
        , enable_spectral(false)
        , bsdf_data_flags(mi::neuraylib::DF_FLAGS_ALLOW_REFLECT_AND_TRANSMIT)
        , target_code(nullptr)
        , tex_handler(nullptr)
        , tex_handler_deriv(nullptr)
    {
        max_ray_length = 6;
        render_auxiliary = false;
        env.color = mi::Float32_3(0.53f, 0.81f, 0.92f);
        env.intensity = 1.0f;
        env.alias_map = nullptr;

        omni_light.color = mi::Float32_3(1.0f, 0.902f, 0.502f);
        omni_light.dir = normalize(mi::Float32_3(1.f, 1.f, 1.f));
        omni_light.distance = 11.18f;
        omni_light.intensity = 0.0f;

        sphere.center = mi::Float32_3(0.f); // sphere in the origin
        sphere.radius = 1.f;

        hair.center = mi::Float32_3(0.f);
        hair.radius = 0.35f;
        hair.half_height = 1.5f;

        scene_geometry = Scene_geometry_type::Sphere;

        cutout.is_constant = false;
        cutout.constant_opacity = 1.f;

        thin_walled.is_constant = true;
        thin_walled.is_thin_walled = false;

        // init constant parameters of spectral material shader state
        shading_state.animation_time = 0.f;
        shading_state.text_coords = nullptr;
        shading_state.tangent_u = Constants.tangent_u;
        shading_state.tangent_v = Constants.tangent_v;
        shading_state.text_results = nullptr;
        shading_state.ro_data_segment = nullptr;
        shading_state.world_to_object = &Constants.identity[0];
        shading_state.object_to_world = &Constants.identity[0];
        shading_state.object_id = 0;
        shading_state.meters_per_scene_unit = 1.f;

        shading_state_derivs.animation_time = 0.f;
        shading_state_derivs.text_coords = nullptr;
        shading_state_derivs.tangent_u = Constants.tangent_u;
        shading_state_derivs.tangent_v = Constants.tangent_v;
        shading_state_derivs.text_results = nullptr;
        shading_state_derivs.ro_data_segment = nullptr;
        shading_state_derivs.world_to_object = &Constants.identity[0];
        shading_state_derivs.object_to_world = &Constants.identity[0];
        shading_state_derivs.object_id = 0;
        shading_state_derivs.meters_per_scene_unit = 1.f;
    }

    // Free resources owned by the render context.
    void uninit()
    {
        if (env.alias_map)
        {
            free(env.alias_map);
            env.alias_map = nullptr;
        }
        env.map = nullptr;
        target_code = nullptr;
        argument_block = nullptr;
    }

    inline void update_light(
        float phi,
        float theta,
        float intensity)
    {
        omni_light.dir.x = sinf(theta) * sinf(phi);
        omni_light.dir.y = cosf(theta);
        omni_light.dir.z = sinf(theta) * cosf(phi);

        omni_light.intensity = intensity;
    }

    inline void update_camera(
        float phi,
        float theta,
        float base_dist,
        int zoom)
    {
        cam.dir.x = -sinf(phi) * sinf(theta);
        cam.dir.y = -cosf(theta);
        cam.dir.z = -cosf(phi) * sinf(theta);

        cam.right.x = cosf(phi);
        cam.right.y = 0.0f;
        cam.right.z = -sinf(phi);

        cam.up.x = -sinf(phi) * cosf(theta);
        cam.up.y = sinf(theta);
        cam.up.z = -cosf(phi) * cosf(theta);

        const float dist = base_dist * powf(0.95f, static_cast<float>(zoom));
        cam.pos.x = -cam.dir.x * dist;
        cam.pos.y = -cam.dir.y * dist;
        cam.pos.z = -cam.dir.z * dist;
    }


    tct_spectral_sample get_wavelengths() const
    {
        return use_derivatives ? shading_state_derivs.spectral_wavelengths : shading_state.spectral_wavelengths;
    }

    // spectral sample to RGB conversion
    mi::Float32_3 spectral_to_rgb(const tct_spectral_sample &intensities, const bool is_reflectivity = false) const
    {
        mi::Float32_3 xyz(0.0f, 0.0f, 0.0f);
        // weight by CIE XYZ color matching functions
        // (using Wyman et al - "Simple Analytic Approximations to the CIE XYZ Color Matching Functions")
        const tct_spectral_sample lambdas = get_wavelengths();
        for (unsigned int i = 0; i < MDL_DF_SPECTRAL_SAMPLES; ++i)
        {
            const float lambda = lambdas.values[i];
            if (lambda < 360.0f || lambda > 830.0f)
                continue;

            // for reflectivity values we need to multiply by the spectral whitepoint of the RGB color space (normalized to luminance 1)
            const float factor = is_reflectivity ? ::lookup_d65(lambda) : 1.0f;
            {
                const float p1 = (lambda - 442.0f) * ((lambda < 442.0f) ? 0.0624f : 0.0374f);
                const float p2 = (lambda - 599.8f) * ((lambda < 599.8f) ? 0.0264f : 0.0323f);
                const float p3 = (lambda - 501.1f) * ((lambda < 501.1f) ? 0.0490f : 0.0382f);
                xyz.x +=
                    (0.362f * expf(-0.5f * p1 * p1) + 1.056f * expf(-0.5f * p2 * p2) - 0.065f * expf(-0.5f * p3 * p3)) * intensities.values[i] * factor;
            }
            {
                const float p1 = (lambda - 568.8f) * ((lambda < 568.8f) ? 0.0213f : 0.0247f);
                const float p2 = (lambda - 530.9f) * ((lambda < 530.9f) ? 0.0613f : 0.0322f);
                xyz.y +=
                    (0.821f * expf(-0.5f * p1 * p1) + 0.286f * expf(-0.5f * p2 * p2)) * intensities.values[i] * factor;
            }
            {
                const float p1 = (lambda - 437.0f) * ((lambda < 437.0f) ? 0.0845f : 0.0278f);
                const float p2 = (lambda - 459.0f) * ((lambda < 459.0f) ? 0.0385f : 0.0725f);
                xyz.z +=
                    (1.217f * expf(-0.5f * p1 * p1) + 0.681f * expf(-0.5f * p2 * p2)) * intensities.values[i] * factor;
            }
        }

        // apply scaling from radiometric to photometric units
        xyz *= 683.002f;

        // MDL_DF_SPECTRAL_SAMPLES samples uniformly on wavelength range
        if (spectral.max_wavelength != spectral.min_wavelength) {
            xyz *= (spectral.max_wavelength - spectral.min_wavelength) / (float) MDL_DF_SPECTRAL_SAMPLES;
        }

        // convert to linear sRGB
        return mi::Float32_3(
            dot(xyz, mi::Float32_3( 3.240600f, -1.537200f, -0.498600f)),
            dot(xyz, mi::Float32_3(-0.968900f,  1.875800f,  0.041500f)),
            dot(xyz, mi::Float32_3( 0.055700f, -0.204000f,  1.057000f)));
    }

    tct_spectral_sample rgb_to_spectral(const mi::Float32_3 &rgb, const bool is_emission)
    {
        if (is_emission)
            return ::rgb_to_spectral<true>(get_wavelengths(), &rgb.x);
        else
            return ::rgb_to_spectral<false>(get_wavelengths(), &rgb.x);
    }

    float update_spectral_pdf_ratios(const tct_spectral_sample pdfs, const bool specular, const bool specular_dispersion)
    {
        // main wavelength has been used for sampling, so MIS weight is
        // w = p[0] / sum(p) = 1 / (sum(p) / p[0])
        // for pdf p up to this point in the path

        // here we:
        // - update the pdf ratios
        // - compute the new weight
        // - return factor that changes from old to new weight

        if (specular && !specular_dispersion) // specular without dispersion: nothing to do
            return 1.0f;

        if (!specular_dispersion && pdfs.values[0] <= 0.0f) // this really has zero probablity
            return 0.0f;

        float inv_w_old = 1.0f;
        float inv_w_new = 1.0f;
        const float inv_p0 = specular_dispersion ? 0.0f : (1.0f / pdfs.values[0]);
        for (unsigned int i = 1; i < MDL_DF_SPECTRAL_SAMPLES; ++i)
        {
            inv_w_old += spectral_pdf_ratios[i - 1];
            spectral_pdf_ratios[i - 1] *= pdfs.values[i] * inv_p0;
            inv_w_new += spectral_pdf_ratios[i - 1];
        }

        return inv_w_old / inv_w_new;
    }

    // Ray to sphere intersection
    inline bool isect(const Ray &ray, const Sphere &sphere, Isect_info& isect_info) const
    {
        mi::Float32_3 oc = ray.p0 - sphere.center;
        float b = 2.f * dot(oc, ray.dir);
        float c = dot(oc, oc) - sphere.radius * sphere.radius;
        float disc = b * b - 4.f * c;

        // no intersection
        if (disc <= 0.f)
            return false;

        disc = sqrtf(disc);

        //first hit
        float t = (-b - disc) * 0.5f;
        if (t <= 0.f)
        {
            //try second hit
            t = (-b + disc) * 0.5f;
            //sphere behind ray?
            if (t <= 0.f)
                return false;
        }

        isect_info.pos = ray.p0 + ray.dir*t;
        isect_info.normal = normalize(isect_info.pos - sphere.center);

        // compute uvw coordinates
        const float phi = atan2f(isect_info.normal.x, isect_info.normal.z);
        const float theta = acosf(isect_info.normal.y);

        isect_info.uvw.x = phi / Constants.PI + 1.f;
        isect_info.uvw.y = 1.f - theta / Constants.PI;
        isect_info.uvw.z = 0.f;

        // compute surface derivatives
        const float pi_rad = Constants.PI*sphere.radius;
        const float sp = sinf(phi);
        const float cp = cosf(phi);
        const float st = sinf(theta);

        isect_info.tan_u.x = cp * st * pi_rad;
        isect_info.tan_u.y = 0.f;
        isect_info.tan_u.z = -sp * st * pi_rad;
        isect_info.tan_u = normalize(isect_info.tan_u);

        isect_info.tan_v.x = -sp * isect_info.normal.y * pi_rad;
        isect_info.tan_v.y = st * pi_rad;
        isect_info.tan_v.z = -cp * isect_info.normal.y * pi_rad;
        isect_info.tan_v = normalize(isect_info.tan_v);

        return true;
    }

    // Ray to hair intersection
    inline bool isect(const Ray &ray, const Hair &hair, Isect_info &isect_info) const
    {
        const float a = ray.dir.x * ray.dir.x + ray.dir.z * ray.dir.z;
        const float b = 2.0f * (ray.dir.x * ray.p0.x + ray.dir.z * ray.p0.z);
        const float c = ray.p0.x * ray.p0.x + ray.p0.z * ray.p0.z - hair.radius * hair.radius;

        float tmp = b * b - 4.0f * a * c;
        if (tmp < 0.0f)
            return false;

        tmp = sqrtf(tmp);
        const float q = (((b < 0.0f) ? -tmp : tmp) - b) * 0.5f;
        const float t0 = q / a;
        const float t1 = c / q;

        const float m = fminf(t0, t1);
        const float distance = m > 0.0f ? m : fmaxf(t0, t1);
        if (distance < 0.0f)
            return false;

        // compute geometry state
        isect_info.pos = ray.p0 + ray.dir * distance;

        isect_info.normal = normalize(mi::Float32_3(isect_info.pos.x, 0.0f, isect_info.pos.z));

        if (fabsf(isect_info.pos.y) > hair.half_height)
            return false;

        const float phi = atan2f(isect_info.pos.z, isect_info.pos.x);

        isect_info.uvw = mi::Float32_3(
            (isect_info.pos.y + hair.half_height) / (2.0f * hair.half_height), // position along the hair
            phi * (float)(0.5f / M_PI) + 0.5f, // position around the hair in the range [0, 1]
            2.0f * hair.radius); // thickness of the hair

        // compute surface derivatives
        isect_info.tan_u = mi::Float32_3(0.0, 1.0, 0.0);
        isect_info.tan_v = cross(isect_info.normal, isect_info.tan_u);

        return true;

    }

    inline bool intersect_scene(const Ray &ray, Isect_info &isect_info) const
    {
        switch (scene_geometry)
        {
        case Scene_geometry_type::Hair:
            return isect(ray, hair, isect_info);
        case Scene_geometry_type::Sphere:
        default:
            return isect(ray, sphere, isect_info);
        }
    }

    // build environment importance sampling data
    void build_alias_map()
    {
        const mi::Uint32 rx = env.map_size.x;
        const mi::Uint32 ry = env.map_size.y;
        env.alias_map = static_cast<Render_context::Environment::Alias_map *>(
            malloc(rx * ry * sizeof(Render_context::Environment::Alias_map)));
        float *importance_data = static_cast<float *>(malloc(rx * ry * sizeof(float)));
        float cos_theta0 = 1.0f;
        const float step_phi = 2.f * Constants.PI / static_cast<float>(rx);
        const float step_theta = Constants.PI / static_cast<float>(ry);
        for (unsigned int y = 0; y < ry; ++y)
        {
            const float theta1 = static_cast<float>(y + 1) * step_theta;
            const float cos_theta1 = std::cos(theta1);
            const float area = (cos_theta0 - cos_theta1) * step_phi;
            cos_theta0 = cos_theta1;

            for (unsigned int x = 0; x < rx; ++x)
            {
                const unsigned int idx = y * rx + x;
                const unsigned int idx4 = idx * 4;
                importance_data[idx] =
                    area * std::max(env.map_pixels[idx4], std::max(env.map_pixels[idx4 + 1], env.map_pixels[idx4 + 2]));
            }
        }

        // build alias map
        // create qs (normalized)
        size_t size = rx * ry;
        float sum = 0.0f;
        for (unsigned int i = 0; i < size; ++i)
            sum += importance_data[i];

        for (unsigned int i = 0; i < size; ++i)
            env.alias_map[i].q = (static_cast<float>(size) * importance_data[i] / sum);

        // create partition table
        unsigned int *partition_table = static_cast<unsigned int *>(
            malloc(size * sizeof(unsigned int)));
        unsigned int s = 0u, large = size;
        for (unsigned int i = 0; i < size; ++i)
            partition_table[(env.alias_map[i].q < 1.0f) ? (s++) : (--large)] = env.alias_map[i].alias = i;

        // create alias map
        for (s = 0; s < large && large < size; ++s)
        {
            const unsigned int j = partition_table[s], k = partition_table[large];
            env.alias_map[j].alias = k;
            env.alias_map[k].q += env.alias_map[j].q - 1.0f;
            large = (env.alias_map[k].q < 1.0f) ? (large + 1u) : large;
        }

        free(partition_table);

        env.inv_integral = 1.0f / sum;
        free(importance_data);
    }

    // evaluate the environment map for a given ray direction
    inline mi::Float32_3 evaluate_environment(float& pdf, const mi::Float32_3& dir)
    {
        // use environment map?
        if (env.map.is_valid_interface())
        {
            const float u = atan2f(dir.z, dir.x) * (0.5f / Constants.PI) + 0.5f;
            const float v = acosf(fmax(fminf(-dir.y, 1.0f), -1.0f)) / Constants.PI;

            size_t x = mi::math::min(static_cast<mi::Uint32>(u * env.map_size.x), env.map_size.x - 1u);
            size_t y = mi::math::min(static_cast<mi::Uint32>(v * env.map_size.y), env.map_size.y - 1u);

            const float *pixel = env.map_pixels + ((y*env.map_size.x + x) * 4);

            pdf = std::max(pixel[0], std::max(pixel[1], pixel[2])) * env.inv_integral;

            return mi::Float32_3(pixel[0], pixel[1], pixel[2])*env.intensity;
        }
        else
        {
            pdf = 1.f;
            return env.color*env.intensity;
        }
    }

    // importance sampling the environment map
    mi::Float32_3 sample_environment(mi::Float32_3& light_dir, float &light_pdf, unsigned &seed)
    {
        mi::Float32_3 xi;
        xi.x = rnd(seed);
        xi.y = rnd(seed);
        xi.z = rnd(seed);

        // importance sample the environment using an alias map
        const unsigned int size = env.map_size.x * env.map_size.y;
        const unsigned int idx =
            mi::math::min(static_cast<unsigned>(xi.x * static_cast<float>(size)), size - 1);
        unsigned int env_idx;
        float xi_y = xi.y;
        if (xi_y < env.alias_map[idx].q)
        {
            env_idx = idx;
            xi_y /= env.alias_map[idx].q;
        }
        else
        {
            env_idx = env.alias_map[idx].alias;
            xi_y = (xi_y - env.alias_map[idx].q) / (1.0f - env.alias_map[idx].q);
        }

        const unsigned int py = env_idx / env.map_size.x;
        const unsigned int px = env_idx % env.map_size.x;

        // uniformly sample spherical area of pixel
        const float u = static_cast<float>(px + xi_y) / static_cast<float>(env.map_size.x);
        const float phi = u * 2.0f * Constants.PI - Constants.PI;
        const float sin_phi = sinf(phi);
        const float cos_phi = cosf(phi);
        const float step_theta = Constants.PI / static_cast<float>(env.map_size.y);
        const float theta0 = static_cast<float>(py)* step_theta;
        const float cos_theta = cosf(theta0) * (1.0f - xi.z) + cosf(theta0 + step_theta) * xi.z;
        const float theta = acosf(cos_theta);
        const float sin_theta = sinf(theta);
        light_dir = mi::Float32_3(cos_phi * sin_theta, -cos_theta, sin_phi * sin_theta);

        // lookup filtered beauty
        const float v = theta / Constants.PI;

        size_t x = mi::math::min(static_cast<mi::Uint32>(u * env.map_size.x), env.map_size.x - 1u);
        size_t y = mi::math::min(static_cast<mi::Uint32>(v * env.map_size.y), env.map_size.y - 1u);

        const float *pix = env.map_pixels + ((y*env.map_size.x + x) * 4);
        light_pdf = mi::math::max(pix[0], mi::math::max(pix[1], pix[2])) * env.inv_integral;
        return mi::Float32_3(pix[0], pix[1], pix[2])*env.intensity;
    }

    // sample scene lights (omni + environment map)
    mi::Float32_3 sample_lights(const mi::Float32_3 &pos, mi::Float32_3& light_dir, float& light_pdf, unsigned &seed)
    {
        float p_select_light = 1.0f;
        if (omni_light.intensity > 0.f)
        {
            // keep it simple and use either point light or environment light, each with the same
            // probability. If the environment factor is zero, we always use the point light
            // Note: see also miss shader
            p_select_light = env.intensity > 0.0f ? 0.5f : 1.0f;

            // in general, you would select the light depending on the importance of it
            // e.g. by incorporating their luminance

            // randomly select one of the lights
            if (rnd(seed) <= p_select_light)
            {
                light_pdf = Constants.DIRAC; // infinity

                // compute light direction and distance
                light_dir = omni_light.dir*omni_light.distance - pos;

                const float inv_distance2 = 1.0f / dot(light_dir, light_dir);
                light_dir *= sqrtf(inv_distance2);

                return omni_light.color *
                    (omni_light.intensity * inv_distance2 * 0.25f / (Constants.PI * p_select_light));
            }

            // probability to select the environment instead
            p_select_light = (1.0f - p_select_light);
        }

        // light from the environment map
        mi::Float32_3 radiance = sample_environment(light_dir, light_pdf, seed);

        // return radiance over pdf
        light_pdf *= p_select_light;
        return radiance / light_pdf;
    }

};

///////////////////////////////////////////////////////////////////////////////
// MDL Material Helper Functions
///////////////////////////////////////////////////////////////////////////////

// Creates an instance of the given material.
void create_material_instance(
    mi::neuraylib::IMdl_factory* mdl_factory,
    mi::neuraylib::ITransaction* transaction,
    mi::neuraylib::IMdl_impexp_api* mdl_impexp_api,
    mi::neuraylib::IMdl_execution_context* context,
    const char* material_name,
    const char* instance_name,
    mi::base::Handle<const mi::neuraylib::IAnnotation_list>& material_parameter_annotations,
    std::string& mdl_name)
{
    // split module and material name
    std::string module_name, material_simple_name;
    if (!mi::examples::mdl::parse_cmd_argument_material_name(
        material_name, module_name, material_simple_name, true))
        exit_failure();

    // Load the module.
    mdl_impexp_api->load_module(transaction, module_name.c_str(), context);
    if (!print_messages(context))
        exit_failure("Loading module '%s' failed.", module_name.c_str());

    // Get the database name for the module we loaded
    mi::base::Handle<const mi::IString> module_db_name(
        mdl_factory->get_db_module_name(module_name.c_str()));
    mi::base::Handle<const mi::neuraylib::IModule> module(
        transaction->access<mi::neuraylib::IModule>(module_db_name->get_c_str()));
    if (!module)
        exit_failure("Failed to access the loaded module.");

    // Attach the material name
    std::string material_db_name
        = std::string(module_db_name->get_c_str()) + "::" + material_simple_name;
    material_db_name = mi::examples::mdl::add_missing_material_signature(
        module.get(), material_db_name);
    if (material_db_name.empty())
        exit_failure("Failed to find the material %s in the module %s.",
            material_simple_name.c_str(), module_name.c_str());

    // Get the material definition from the database
    mi::base::Handle<const mi::neuraylib::IFunction_definition> material_definition(
        transaction->access<mi::neuraylib::IFunction_definition>(material_db_name.c_str()));
    if (!material_definition)
        exit_failure("Accessing definition '%s' failed.", material_db_name.c_str());

    mdl_name = std::string(material_definition->get_mdl_name());

    // Create a material instance from the material definition with the default arguments.
    // Assuming the material has defaults for all parameters.
    mi::Sint32 result;
    mi::base::Handle<mi::neuraylib::IFunction_call> material_instance(
        material_definition->create_function_call(0, &result));
    if (result != 0)
        exit_failure("Instantiating '%s' failed.", material_db_name.c_str());

    material_parameter_annotations = material_definition->get_parameter_annotations();

    transaction->store(material_instance.get(), instance_name);
}

// Compiles the given material instance in the given compilation modes and stores it in the DB.
void compile_material_instance(
    mi::neuraylib::IMdl_factory *mdl_factory,
    mi::neuraylib::ITransaction* transaction,
    mi::neuraylib::IMdl_execution_context* context,
    const char* instance_name,
    const char* compiled_material_name,
    bool class_compilation)
{
#ifdef ADD_EXTRA_TIMERS
    std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();
#endif

    mi::base::Handle<const mi::neuraylib::IMaterial_instance> material_instance(
        transaction->access<mi::neuraylib::IMaterial_instance>(instance_name));
    mi::Uint32 flags = class_compilation
        ? mi::neuraylib::IMaterial_instance::CLASS_COMPILATION
        : mi::neuraylib::IMaterial_instance::DEFAULT_OPTIONS;

    // convert to target type SID_MATERIAL
    mi::base::Handle<mi::neuraylib::IType_factory> tf(
        mdl_factory->create_type_factory(transaction));
    mi::base::Handle<const mi::neuraylib::IType> standard_material_type(
        tf->get_predefined_struct(mi::neuraylib::IType_struct::SID_MATERIAL));
    context->set_option("target_type", standard_material_type.get());

    mi::base::Handle<mi::neuraylib::ICompiled_material> compiled_material(
        material_instance->create_compiled_material(flags, context));
    check_success(print_messages(context));

    transaction->store(compiled_material.get(), compiled_material_name);

#ifdef ADD_EXTRA_TIMERS
    std::chrono::steady_clock::time_point t2 = std::chrono::steady_clock::now();
    std::chrono::duration<double> et = t2 - t1;

    if(class_compilation)
        printf("Material Class Compilation: %f seconds.\n", et.count());
    else
        printf("Material Instance Compilation: %f seconds.\n", et.count());
#endif

}

// checks if a compiled material contains none-invalid hair BSDF
bool contains_hair_bsdf(const mi::neuraylib::ICompiled_material* compiled_material)
{
    mi::base::Handle<const mi::neuraylib::IExpression_direct_call> body(
        compiled_material->get_body());

    mi::base::Handle<const mi::neuraylib::IExpression_list> body_args(body->get_arguments());
    for (mi::Size i = 0, n = body_args->get_size(); i < n; ++i)
    {
        const char* name = body_args->get_name(i);
        if (strcmp(name, "hair") == 0)
        {
            mi::base::Handle<const mi::neuraylib::IExpression> hair_exp(
                body_args->get_expression(i));

            if (hair_exp->get_kind() != mi::neuraylib::IExpression::EK_CONSTANT)
                return true;

            mi::base::Handle<const mi::neuraylib::IExpression_constant> hair_exp_const(
                hair_exp->get_interface<const mi::neuraylib::IExpression_constant>());

            mi::base::Handle<const mi::neuraylib::IValue> hair_exp_const_value(
                hair_exp_const->get_value());

            return hair_exp_const_value->get_kind() != mi::neuraylib::IValue::VK_INVALID_DF;
        }
    }
    return true;
}

// Generate and execute native CPU code for a subexpression of a given compiled material.
void generate_native(
    Render_context& render_context,
    mi::neuraylib::ITransaction* transaction,
    mi::neuraylib::IMdl_backend_api* mdl_backend_api,
    mi::neuraylib::IMdl_execution_context* context,
    const char* compiled_material_name,
    bool use_custom_tex_runtime,
    bool use_adapt_normal,
    bool enable_derivatives,
    bool enable_bsdf_flags,
    bool enable_spectral,
    bool trap_fp_exceptions)
{
    Timing timing("generate target code");

#ifdef ADD_EXTRA_TIMERS
    std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();
#endif

    mi::base::Handle<const mi::neuraylib::ICompiled_material> compiled_material(
        transaction->access<mi::neuraylib::ICompiled_material>(compiled_material_name));

#ifdef ADD_EXTRA_TIMERS
    std::chrono::steady_clock::time_point t2 = std::chrono::steady_clock::now();
#endif

    // has material a constant cutout opacity?
    render_context.cutout.is_constant =
        compiled_material->get_cutout_opacity(&render_context.cutout.constant_opacity);

    // has material a constant thin_walled property?
    mi::base::Handle<mi::neuraylib::IExpression const> thin_walled(
        compiled_material->lookup_sub_expression("thin_walled"));

    render_context.thin_walled.is_constant = false;
    render_context.thin_walled.is_thin_walled = false;
    if (thin_walled->get_kind() == mi::neuraylib::IExpression::EK_CONSTANT)
    {
        mi::base::Handle<mi::neuraylib::IExpression_constant const> thin_walled_const(
            thin_walled->get_interface<mi::neuraylib::IExpression_constant const>());
        mi::base::Handle<mi::neuraylib::IValue_bool const> thin_walled_bool(
            thin_walled_const->get_value<mi::neuraylib::IValue_bool>());

        render_context.thin_walled.is_constant = true;
        render_context.thin_walled.is_thin_walled = thin_walled_bool->get_value();
    }

    // contains the material a hair bsdf?
    bool has_hair_bsdf = contains_hair_bsdf(compiled_material.get());
    if (has_hair_bsdf)
        render_context.scene_geometry = Scene_geometry_type::Hair;

    // back faces could be different for thin walled materials
    bool need_backface_bsdf = false;
    bool need_backface_edf = false;
    bool need_backface_emission_intensity = false;

    if (!render_context.thin_walled.is_constant || render_context.thin_walled.is_thin_walled)
    {
        // first, backfaces dfs are only considered for thin_walled materials

        // second, we only need to generate new code if surface and backface are different
        need_backface_bsdf =
            compiled_material->get_slot_hash(mi::neuraylib::SLOT_SURFACE_SCATTERING) !=
            compiled_material->get_slot_hash(mi::neuraylib::SLOT_BACKFACE_SCATTERING);
        need_backface_edf =
            compiled_material->get_slot_hash(mi::neuraylib::SLOT_SURFACE_EMISSION_EDF_EMISSION) !=
            compiled_material->get_slot_hash(mi::neuraylib::SLOT_BACKFACE_EMISSION_EDF_EMISSION);
        need_backface_emission_intensity =
            compiled_material->get_slot_hash(mi::neuraylib::SLOT_SURFACE_EMISSION_INTENSITY) !=
            compiled_material->get_slot_hash(mi::neuraylib::SLOT_BACKFACE_EMISSION_INTENSITY);

        // third, either the bsdf or the edf need to be non-default (black)
        mi::base::Handle<mi::neuraylib::IExpression const> scattering_expr(
            compiled_material->lookup_sub_expression("backface.scattering"));
        mi::base::Handle<mi::neuraylib::IExpression const> emission_expr(
            compiled_material->lookup_sub_expression("backface.emission.emission"));

        if (scattering_expr->get_kind() == mi::neuraylib::IExpression::EK_CONSTANT &&
            emission_expr->get_kind() == mi::neuraylib::IExpression::EK_CONSTANT)
        {
            mi::base::Handle<mi::neuraylib::IExpression_constant const> scattering_expr_constant(
                scattering_expr->get_interface<mi::neuraylib::IExpression_constant>());
            mi::base::Handle<mi::neuraylib::IValue const> scattering_value(
                scattering_expr_constant->get_value());

            mi::base::Handle<mi::neuraylib::IExpression_constant const> emission_expr_constant(
                emission_expr->get_interface<mi::neuraylib::IExpression_constant>());
            mi::base::Handle<mi::neuraylib::IValue const> emission_value(
                emission_expr_constant->get_value());

            if (scattering_value->get_kind() == mi::neuraylib::IValue::VK_INVALID_DF &&
                emission_value->get_kind() == mi::neuraylib::IValue::VK_INVALID_DF)
            {
                need_backface_bsdf = false;
                need_backface_edf = false;
                need_backface_emission_intensity = false;
            }
        }
    }


#ifdef ADD_EXTRA_TIMERS
    std::chrono::steady_clock::time_point t3 = std::chrono::steady_clock::now();
#endif

    mi::base::Handle<mi::neuraylib::IMdl_backend> be_native(
        mdl_backend_api->get_backend(mi::neuraylib::IMdl_backend_api::MB_NATIVE));

#ifdef ADD_EXTRA_TIMERS
    std::chrono::steady_clock::time_point t4 = std::chrono::steady_clock::now();
#endif

    check_success(be_native->set_option("num_texture_spaces", "1") == 0);
    check_success(be_native->set_option("num_texture_results", "128") == 0);

    if (render_context.render_auxiliary)
        check_success(be_native->set_option("enable_auxiliary", "on") == 0);

    if (use_custom_tex_runtime)
        check_success(be_native->set_option("use_builtin_resource_handler", "off") == 0);

    if (enable_derivatives)
        check_success(be_native->set_option("texture_runtime_with_derivs", "on") == 0);

    if (use_adapt_normal)
        check_success(be_native->set_option("use_renderer_adapt_normal", "on") == 0);

    // if enabled, the generated code will use the optional "flags" field in the BSDF data structs
    if (enable_bsdf_flags)
        check_success(be_native->set_option("libbsdf_flags_in_bsdf_data", "on") == 0);

    // enable spectral rendering
    if (enable_spectral)
        check_success(be_native->set_option("libbsdf_enable_spectral", "on") == 0);

    // Arm FP-exception traps around every call into JIT code.
    if (trap_fp_exceptions)
        check_success(be_native->set_option("trap_fp_exceptions", "on") == 0);

#ifdef ADD_EXTRA_TIMERS
    std::chrono::steady_clock::time_point t5 = std::chrono::steady_clock::now();
#endif

    mi::base::Handle<mi::neuraylib::ILink_unit> link_unit(
        be_native->create_link_unit(transaction, context));
    check_success(print_messages(context));

#ifdef ADD_EXTRA_TIMERS
    std::chrono::steady_clock::time_point t6 = std::chrono::steady_clock::now();
#endif

    // select expressions to generate code for
    size_t backface_scattering_index = ~0;
    size_t backface_edf_index = ~0;
    size_t backface_emission_intensity_index = ~0;
    size_t cutout_opacity_desc_index = ~0;
    size_t thin_walled_desc_index = ~0;
    size_t hair_desc_index = ~0;

    std::vector<mi::neuraylib::Target_function_description> descs;
    descs.push_back(mi::neuraylib::Target_function_description("init"));


    descs.push_back(mi::neuraylib::Target_function_description("surface.scattering"));
    descs.push_back(mi::neuraylib::Target_function_description("surface.emission.emission"));
    descs.push_back(mi::neuraylib::Target_function_description("surface.emission.intensity"));

    if (need_backface_bsdf)
    {
        backface_scattering_index = descs.size();
        descs.push_back(mi::neuraylib::Target_function_description("backface.scattering"));
    }

    if (need_backface_edf)
    {
        backface_edf_index = descs.size();
        descs.push_back(mi::neuraylib::Target_function_description("backface.emission.emission"));
    }

    if (need_backface_emission_intensity)
    {
        backface_emission_intensity_index = descs.size();
        descs.push_back(mi::neuraylib::Target_function_description("backface.emission.intensity"));
    }

    if (!render_context.cutout.is_constant)
    {
        cutout_opacity_desc_index = descs.size();
        descs.push_back(mi::neuraylib::Target_function_description("geometry.cutout_opacity"));
    }

    if (!render_context.thin_walled.is_constant)
    {
        thin_walled_desc_index = descs.size();
        descs.push_back(mi::neuraylib::Target_function_description("thin_walled"));
    }

    if (has_hair_bsdf)
    {
        hair_desc_index = descs.size();
        descs.push_back(mi::neuraylib::Target_function_description("hair"));
    }


#ifdef ADD_EXTRA_TIMERS
    std::chrono::steady_clock::time_point t7 = std::chrono::steady_clock::now();
#endif

    // add the material to the link unit
    link_unit->add_material(
        compiled_material.get(),
        descs.data(), descs.size(),
        context);
    check_success(print_messages(context));

    // add standalone version of cutout_opacity to be used in trace_shadow
    mi::neuraylib::Target_function_description cutout_opacity_func_desc(
        "geometry.cutout_opacity", "mdl_standalone_cutout_opacity");
    link_unit->add_material(
        compiled_material.get(), &cutout_opacity_func_desc, 1, context);
    check_success(print_messages(context));

    mi::Size argument_block_index = descs[0].argument_block_index;

#ifdef ADD_EXTRA_TIMERS
    std::chrono::steady_clock::time_point t8 = std::chrono::steady_clock::now();
#endif

    // translate link unit
    mi::base::Handle<const mi::neuraylib::ITarget_code> code_native(
        be_native->translate_link_unit(link_unit.get(), context));
    check_success(print_messages(context));
    check_success(code_native);

#ifdef ADD_EXTRA_TIMERS
    std::chrono::steady_clock::time_point t9 = std::chrono::steady_clock::now();
#endif

    // update render context
    render_context.target_code = code_native;

    if (argument_block_index != mi::Size(-1))
    {
        // We create our own copy of the argument data block, so we can modify the material parameters
        mi::base::Handle<const mi::neuraylib::ITarget_argument_block> readonly_argument_block(
            code_native->get_argument_block(argument_block_index));

        render_context.argument_block = readonly_argument_block->clone();
        render_context.argument_block_index = argument_block_index;
    }

    render_context.init_function_index = descs[0].function_index;

    render_context.surface_bsdf_function_index =
        has_hair_bsdf ? descs[hair_desc_index].function_index : descs[1].function_index;

    render_context.surface_edf_function_index = descs[2].function_index;
    render_context.surface_emission_intensity_function_index = descs[3].function_index;

    render_context.backface_bsdf_function_index = need_backface_bsdf
        ? descs[backface_scattering_index].function_index : descs[1].function_index;

    render_context.backface_edf_function_index = need_backface_edf
        ? descs[backface_edf_index].function_index : descs[2].function_index;

    render_context.backface_emission_intensity_function_index = need_backface_emission_intensity
        ? descs[backface_emission_intensity_index].function_index : descs[3].function_index;

    render_context.cutout_opacity_function_index = !render_context.cutout.is_constant
        ? descs[cutout_opacity_desc_index].function_index : ~0;

    render_context.thin_walled_function_index = !render_context.thin_walled.is_constant
        ? descs[thin_walled_desc_index].function_index : ~0;

    render_context.cutout_opacity_standalone_function_index = !render_context.cutout.is_constant
        ? cutout_opacity_func_desc.function_index : ~0;

#ifdef ADD_EXTRA_TIMERS
    std::chrono::steady_clock::time_point t10 = std::chrono::steady_clock::now();
#endif

#ifdef ADD_EXTRA_TIMERS
    std::chrono::duration<double> et = t10 - t1;
    printf("GTC |||| Total time                 : %f seconds.\n", et.count());

    et = t2 - t1;
    printf("GTC | Compiled material DB          : %f seconds.\n", et.count());

    et = t3 - t2;
    printf("GTC | Mateial properties inspection : %f seconds.\n", et.count());

    et = t4 - t3;
    printf("GTC | Native backend                : %f seconds.\n", et.count());

    et = t5 - t4;
    printf("GTC | Material flags                : %f seconds.\n", et.count());

    et = t6 - t5;
    printf("GTC | Create link unit              : %f seconds.\n", et.count());

    et = t7 - t6;
    printf("GTC | Material expressions selection: %f seconds.\n", et.count());

    et = t8 - t7;
    printf("GTC | Add material to link unit     : %f seconds.\n", et.count());

    et = t9 - t8;
    printf("GTC | Translate link unit           : %f seconds.\n", et.count());

    et = t10 - t9;
    printf("GTC | RC update                     : %f seconds.\n", et.count());
#endif
}

// Collect information about the arguments of the compiled material
void collect_material_arguments_info(
    Material_info& mat_info,
    Render_context& rc,
    mi::neuraylib::ITransaction* transaction,
    const char* compiled_material_name,
    const mi::neuraylib::IAnnotation_list* material_parameter_annotations)
{
    // Get the compiled material and the parameter annotations
    mi::base::Handle<const mi::neuraylib::ICompiled_material> cur_mat(
        transaction->access<mi::neuraylib::ICompiled_material>(compiled_material_name));

    // Get the target argument block and its layout
    mi::base::Handle<mi::neuraylib::ITarget_value_layout const> layout(
        rc.target_code->get_argument_block_layout(rc.argument_block_index));
    mi::base::Handle<mi::neuraylib::ITarget_argument_block> arg_block(
        rc.argument_block);
    char* arg_block_data = arg_block != nullptr ? arg_block->get_data() : nullptr;

    for (mi::Size j = 0, num_params = cur_mat->get_parameter_count(); j < num_params; ++j)
    {
        const char* name = cur_mat->get_parameter_name(j);
        if (name == nullptr) continue;

        // Determine the type of the argument
        mi::base::Handle<mi::neuraylib::IValue const> arg(cur_mat->get_argument(j));
        mi::neuraylib::IValue::Kind kind = arg->get_kind();

        Param_info::Param_kind param_kind = Param_info::PK_UNKNOWN;
        Param_info::Param_kind param_array_elem_kind = Param_info::PK_UNKNOWN;
        mi::Size               param_array_size = 0;
        mi::Size               param_array_pitch = 0;
        const Enum_type_info* enum_type = nullptr;

        switch (kind)
        {
        case mi::neuraylib::IValue::VK_FLOAT:
            param_kind = Param_info::PK_FLOAT;
            break;
        case mi::neuraylib::IValue::VK_COLOR:
            param_kind = Param_info::PK_COLOR;
            break;
        case mi::neuraylib::IValue::VK_BOOL:
            param_kind = Param_info::PK_BOOL;
            break;
        case mi::neuraylib::IValue::VK_INT:
            param_kind = Param_info::PK_INT;
            break;
        case mi::neuraylib::IValue::VK_VECTOR:
        {
            mi::base::Handle<mi::neuraylib::IValue_vector const> val(
                arg.get_interface<mi::neuraylib::IValue_vector const>());
            mi::base::Handle<mi::neuraylib::IType_vector const> val_type(
                val->get_type());
            mi::base::Handle<mi::neuraylib::IType_atomic const> elem_type(
                val_type->get_element_type());
            if (elem_type->get_kind() == mi::neuraylib::IType::TK_FLOAT)
            {
                switch (val_type->get_size())
                {
                case 2: param_kind = Param_info::PK_FLOAT2; break;
                case 3: param_kind = Param_info::PK_FLOAT3; break;
                default: assert(false && "Vector Size invalid or unhandled.");
                }
            }
        }
        break;
        case mi::neuraylib::IValue::VK_ARRAY:
        {
            mi::base::Handle<mi::neuraylib::IValue_array const> val(
                arg.get_interface<mi::neuraylib::IValue_array const>());
            mi::base::Handle<mi::neuraylib::IType_array const> val_type(
                val->get_type());
            mi::base::Handle<mi::neuraylib::IType const> elem_type(
                val_type->get_element_type());

            // we currently only support arrays of some values
            switch (elem_type->get_kind())
            {
            case mi::neuraylib::IType::TK_FLOAT:
                param_array_elem_kind = Param_info::PK_FLOAT;
                break;
            case mi::neuraylib::IType::TK_COLOR:
                param_array_elem_kind = Param_info::PK_COLOR;
                break;
            case mi::neuraylib::IType::TK_BOOL:
                param_array_elem_kind = Param_info::PK_BOOL;
                break;
            case mi::neuraylib::IType::TK_INT:
                param_array_elem_kind = Param_info::PK_INT;
                break;
            case mi::neuraylib::IType::TK_VECTOR:
            {
                mi::base::Handle<mi::neuraylib::IType_vector const> val_type(
                    elem_type.get_interface<
                    mi::neuraylib::IType_vector const>());
                mi::base::Handle<mi::neuraylib::IType_atomic const> velem_type(
                    val_type->get_element_type());
                if (velem_type->get_kind() == mi::neuraylib::IType::TK_FLOAT)
                {
                    switch (val_type->get_size())
                    {
                    case 2:
                        param_array_elem_kind = Param_info::PK_FLOAT2;
                        break;
                    case 3:
                        param_array_elem_kind = Param_info::PK_FLOAT3;
                        break;
                    default:
                        assert(false && "Vector Size invalid or unhandled.");
                    }
                }
            }
            break;
            default:
                assert(false && "Array element type invalid or unhandled.");
            }
            if (param_array_elem_kind != Param_info::PK_UNKNOWN)
            {
                param_kind = Param_info::PK_ARRAY;
                param_array_size = val_type->get_size();

                // determine pitch of array if there are at least two elements
                if (param_array_size > 1)
                {
                    mi::neuraylib::Target_value_layout_state array(
                        layout->get_nested_state(j));
                    mi::neuraylib::Target_value_layout_state next_elem_state(
                        layout->get_nested_state(1, array));

                    mi::neuraylib::IValue::Kind kind;
                    mi::Size param_size;
                    mi::Size start_offset = layout->get_layout(
                        kind, param_size, array);
                    mi::Size next_offset = layout->get_layout(
                        kind, param_size, next_elem_state);
                    param_array_pitch = next_offset - start_offset;
                }
            }
        }
        break;
        case mi::neuraylib::IValue::VK_ENUM:
        {
            mi::base::Handle<mi::neuraylib::IValue_enum const> val(
                arg.get_interface<mi::neuraylib::IValue_enum const>());
            mi::base::Handle<mi::neuraylib::IType_enum const> val_type(
                val->get_type());

            // prepare info for this enum type if not seen so far
            const Enum_type_info* info = mat_info.get_enum_type(val_type->get_symbol());
            if (info == nullptr)
            {
                std::shared_ptr<Enum_type_info> p(new Enum_type_info());

                for (mi::Size i = 0, n = val_type->get_size(); i < n; ++i)
                    p->add(val_type->get_value_name(i), val_type->get_value_code(i));

                mat_info.add_enum_type(val_type->get_symbol(), p);
                info = p.get();
            }
            enum_type = info;

            param_kind = Param_info::PK_ENUM;
        }
        break;
        case mi::neuraylib::IValue::VK_STRING:
            param_kind = Param_info::PK_STRING;
            break;
        case mi::neuraylib::IValue::VK_TEXTURE:
            param_kind = Param_info::PK_TEXTURE;
            break;
        case mi::neuraylib::IValue::VK_LIGHT_PROFILE:
            param_kind = Param_info::PK_LIGHT_PROFILE;
            break;
        case mi::neuraylib::IValue::VK_BSDF_MEASUREMENT:
            param_kind = Param_info::PK_BSDF_MEASUREMENT;
            break;
        default:
            // Unsupported? -> skip
            continue;
        }

        // Get the offset of the argument within the target argument block
        mi::neuraylib::Target_value_layout_state state(layout->get_nested_state(j));
        mi::neuraylib::IValue::Kind kind2;
        mi::Size param_size;
        mi::Size offset = layout->get_layout(kind2, param_size, state);
        check_success(kind == kind2);

        Param_info param_info(
            j,
            name,
            name,
            /*group_name=*/ nullptr,
            param_kind,
            param_array_elem_kind,
            param_array_size,
            param_array_pitch,
            arg_block_data + offset,
            enum_type);

        // Check for annotation info
        mi::base::Handle<mi::neuraylib::IAnnotation_block const> anno_block(
            material_parameter_annotations->get_annotation_block(name));
        if (anno_block)
        {
            mi::neuraylib::Annotation_wrapper annos(anno_block.get());
            mi::Size anno_index =
                annos.get_annotation_index("::anno::soft_range(float,float)");
            if (anno_index == mi::Size(-1))
            {
                anno_index = annos.get_annotation_index("::anno::hard_range(float,float)");
            }
            if (anno_index != mi::Size(-1))
            {
                annos.get_annotation_param_value(anno_index, 0, param_info.range_min());
                annos.get_annotation_param_value(anno_index, 1, param_info.range_max());
            }
            anno_index = annos.get_annotation_index("::anno::display_name(string)");
            if (anno_index != mi::Size(-1))
            {
                annos.get_annotation_param_value(anno_index, 0, param_info.display_name());
            }
            anno_index = annos.get_annotation_index("::anno::in_group(string)");
            if (anno_index != mi::Size(-1))
            {
                annos.get_annotation_param_value(anno_index, 0, param_info.group_name());
            }
        }

        mat_info.add_sorted_by_group(param_info);
    }

}

// Prepare the textures for our own texture runtime.
bool prepare_textures(
    std::vector<Texture>& textures,
    mi::neuraylib::ITransaction* transaction,
    mi::neuraylib::IImage_api* image_api,
    const mi::neuraylib::ITarget_code* target_code)
{
    for (mi::Size i = 1 /*skip invalid texture*/; i < target_code->get_texture_count(); ++i)
    {
        mi::base::Handle<const mi::neuraylib::ITexture> texture(
            transaction->access<const mi::neuraylib::ITexture>(
                target_code->get_texture(i)));
        mi::base::Handle<const mi::neuraylib::IImage> image(
            transaction->access<mi::neuraylib::IImage>(texture->get_image()));
        mi::base::Handle<const mi::neuraylib::ICanvas> canvas(image->get_canvas(0, 0, 0));

        if (image->is_uvtile() || image->is_animated())
        {
            std::cerr << "The example does not support uvtile and/or animated textures!" << std::endl;
            return false;
        }

        // For simplicity, the texture access functions are only implemented for float4, so the
        // texture data is converted into the operating color space and to "Color" here.
        const char* texture_name = target_code->get_texture(i);
        if (mi::examples::color_space::convert_to_operating_color_space(
                image_api, texture.get(), /*frame_id*/ 0, /*uvtile_id*/ 0, "Color",
                canvas, texture_name) != 0)
            return false;

        textures.push_back(Texture(canvas));
    }
    return true;
}

///////////////////////////////////////////////////////////////////////////////
// Trace shadow ray
///////////////////////////////////////////////////////////////////////////////
bool trace_shadow(Render_context& rc, Render_context::Ray& shadow_ray, unsigned &seed)
{
    Isect_info isect_info;

    if (rc.intersect_scene(shadow_ray, isect_info))
    {
        mi::neuraylib::Shading_state_material_spectral shading_state;
        shading_state.position = isect_info.pos;
        shading_state.normal = shadow_ray.is_inside ? -isect_info.normal : isect_info.normal;
        shading_state.geom_normal = shading_state.normal;
        shading_state.text_coords = &isect_info.uvw;
        shading_state.tangent_u = &isect_info.tan_u;
        shading_state.tangent_v = &isect_info.tan_v;
        shading_state.text_results = nullptr;  // no init function used
        if (rc.enable_spectral)
            shading_state.spectral_wavelengths = rc.get_wavelengths();

        // evaluate material cutout opacity
        float cutout_opacity = rc.cutout.constant_opacity;
        if (!rc.cutout.is_constant)
        {
            [[maybe_unused]] mi::Sint32 ret_code = rc.target_code->execute(
                rc.cutout_opacity_standalone_function_index,
                shading_state,
                rc.tex_handler,
                rc.argument_block.get(),
                &cutout_opacity);
            assert(ret_code == 0 && "execute opacity function failed");
        }

        // is the surface cut out?.
        return (cutout_opacity >= rnd(seed));
    }
    else
    {
        return false;
    }
}

///////////////////////////////////////////////////////////////////////////////
// Recursive raytracing
///////////////////////////////////////////////////////////////////////////////
bool trace_ray(mi::Float32_3 vp_sample[3], Render_context &rc, Render_context::Ray &ray, unsigned &seed)
{
    if (ray.level >= rc.max_ray_length)
        return false;

    ray.level++;

    Isect_info isect_info;

    if (rc.intersect_scene(ray, isect_info))
    {
        mi::neuraylib::Shading_state_material *shading_state = nullptr;
        mi::neuraylib::Texture_handler_base   *tex_handler   = nullptr;
        mi::neuraylib::tct_float4_a16 text_results[128];

        // update material shader state
        if (rc.use_derivatives)
        {
            // FIXME: compute dx, dy
            mi::neuraylib::tct_deriv_float3 position =
            {
                isect_info.pos,     // value component
                { 0.0f, 0.0f, 0.0f },   // dx component
                { 0.0f, 0.0f, 0.0f }    // dy component
            };

            // FIXME: compute dx, dy
            mi::neuraylib::tct_deriv_float3 texture_coords[1] =
            {
                {
                    isect_info.uvw,     // value component
                    { 0.0f, 0.0f, 0.0f },   // dx component
                    { 0.0f, 0.0f, 0.0f }    // dy component
                }
            };

            rc.shading_state_derivs.position = position;
            rc.shading_state_derivs.normal = ray.is_inside ? -isect_info.normal : isect_info.normal;
            rc.shading_state_derivs.geom_normal = rc.shading_state_derivs.normal;
            rc.shading_state_derivs.text_coords = texture_coords;
            rc.shading_state_derivs.tangent_u = &isect_info.tan_u;
            rc.shading_state_derivs.tangent_v = &isect_info.tan_v;
            rc.shading_state_derivs.text_results = text_results;

            shading_state =
                reinterpret_cast<mi::neuraylib::Shading_state_material*>(&rc.shading_state_derivs);
            tex_handler =
                reinterpret_cast<mi::neuraylib::Texture_handler_base*>(rc.tex_handler_deriv);
        }
        else
        {
            rc.shading_state.position = isect_info.pos;
            rc.shading_state.normal = ray.is_inside ? -isect_info.normal : isect_info.normal;
            rc.shading_state.geom_normal = rc.shading_state.normal;
            rc.shading_state.text_coords = &isect_info.uvw;
            rc.shading_state.tangent_u = &isect_info.tan_u;
            rc.shading_state.tangent_v = &isect_info.tan_v;
            rc.shading_state.text_results = text_results;

            shading_state = &rc.shading_state;
            tex_handler   = rc.tex_handler;
        }

        // Beware: the layout of the structs *is different*
        mi::neuraylib::tct_float3 &normal =
            rc.use_derivatives ? rc.shading_state_derivs.normal : rc.shading_state.normal;
        mi::neuraylib::tct_float3 &geom_normal =
            rc.use_derivatives ? rc.shading_state_derivs.geom_normal : rc.shading_state.geom_normal;

        // return code to check if the code execution succeeded
        mi::Sint32 ret_code;

        // shader initialization for the current hit point
        ret_code = rc.target_code->execute_init(
            rc.init_function_index,
            *shading_state,
            tex_handler,
            rc.argument_block.get());
        assert(ret_code == 0 && "execute_bsdf_init failed");

        // evaluate material cutout opacity
        float cutout_opacity = rc.cutout.constant_opacity;
        if (!rc.cutout.is_constant)
        {
            ret_code = rc.target_code->execute(
                rc.cutout_opacity_function_index,
                *shading_state,
                tex_handler,
                rc.argument_block.get(),
                &cutout_opacity);
            assert(ret_code == 0 && "execute opacity function failed");
        }

        // is the surface cut out? Then skip the surface and send a ray through
        if (cutout_opacity < rnd(seed))
        {
            ray.p0 = isect_info.pos;
            ray.offset_ray(ray.is_inside_cutout ? isect_info.normal : -isect_info.normal);
            ray.is_inside = !ray.is_inside;
            ray.is_inside_cutout = !ray.is_inside_cutout;
            ray.level--;
            return trace_ray(vp_sample, rc, ray, seed);
        }
        else
        {
            // evaluate thin_walled state
            bool is_thin_walled = rc.thin_walled.is_thin_walled;
            if (!rc.thin_walled.is_constant)
            {
                ret_code = rc.target_code->execute(
                    rc.thin_walled_function_index,
                    *shading_state,
                    tex_handler,
                    rc.argument_block.get(),
                    &is_thin_walled);
                assert(ret_code == 0 && "execute thin_walled function failed");
            }

            // evaluate material surface emission contribution
            {
                uint64_t edf_function_index = (is_thin_walled && ray.is_inside) ?
                    rc.backface_edf_function_index : rc.surface_edf_function_index;

                // Lambda to handle emission evaluation for both spectral and non-spectral paths
                auto evaluate_emission = [&](auto& eval_data, auto& intensity_default)
                {
                    eval_data.k1 = -ray.dir;

                    // evaluate material surface edf
                    ret_code = rc.target_code->execute_edf_evaluate(
                        edf_function_index + 1,  // edf_function_index corresponds to 'sample'
                                                 // edf_function_index+1 to 'evaluate'
                        &eval_data,
                        *shading_state,
                        tex_handler,
                        rc.argument_block.get());
                    assert(ret_code == 0 && "execute_edf_evaluate failed");

                    // emission contribution is only valid for positive pdf
                    bool valid_emission = false;
                    if constexpr (std::is_same_v<decltype(eval_data.pdf), tct_spectral_sample>) {
                        for (unsigned int i = 1; i < MDL_DF_SPECTRAL_SAMPLES && !valid_emission; ++i) {
                            valid_emission =  (eval_data.pdf.values[i] > 1.e-6f);
                        }
                    } else {
                        valid_emission = (eval_data.pdf > 1.e-6f);
                    }
                    if (valid_emission)
                    {
                        uint64_t emission_intensity_function_index = (is_thin_walled && ray.is_inside)
                            ? rc.backface_emission_intensity_function_index
                            : rc.surface_emission_intensity_function_index;

                        auto intensity = intensity_default;
                        ret_code = rc.target_code->execute(
                            emission_intensity_function_index,
                            *shading_state,
                            tex_handler,
                            rc.argument_block.get(),
                            &intensity);
                        assert(ret_code == 0 && "execute emission intensity function failed");

                        if constexpr (std::is_same_v<decltype(intensity), tct_spectral_sample>) {
                            // Spectral rendering path
                            vp_sample[VPCH_ILLUM] += rc.spectral_to_rgb(eval_data.edf*intensity*ray.weight_spectral);
                        } else {
                            // Non-spectral rendering path
                            vp_sample[VPCH_ILLUM] += static_cast<mi::Float32_3>(eval_data.edf)*intensity*ray.weight;
                        }
                    }
                };

                if (rc.enable_spectral)
                {
                    mi::neuraylib::Edf_evaluate_data<mi::neuraylib::DF_HSM_NONE, mi::neuraylib::TCCM_SPECTRAL_SAMPLING> eval_data;
                    tct_spectral_sample intensity_default = make_spectral_sample(1.f);
                    evaluate_emission(eval_data, intensity_default);
                }
                else
                {
                    mi::neuraylib::Edf_evaluate_data<mi::neuraylib::DF_HSM_NONE> eval_data;
                    mi::Float32_3 intensity_default(1.f);
                    evaluate_emission(eval_data, intensity_default);
                }
            }

            uint64_t surface_bsdf_function_index = (is_thin_walled && ray.is_inside)
                ? rc.backface_bsdf_function_index : rc.surface_bsdf_function_index;

            // get auxiliary data
            if (rc.render_auxiliary && ray.level == 1)
            {
                // Lambda to handle auxiliary evaluation for both spectral and non-spectral paths
                auto evaluate_auxiliary = [&](auto& aux_data, auto& ior_one, auto& ior_mat)
                {

                    if (ray.is_inside && !is_thin_walled)
                    {
                        aux_data.ior1 = ior_mat;
                        aux_data.ior2 = ior_one;
                    }
                    else
                    {
                        aux_data.ior1 = ior_one;
                        aux_data.ior2 = ior_mat;
                    }
                    aux_data.k1 = -ray.dir;
                    aux_data.flags = rc.bsdf_data_flags;

                    ret_code = rc.target_code->execute_bsdf_auxiliary(
                        surface_bsdf_function_index + 3,    // bsdf_function_index corresponds to 'sample'
                                                            // bsdf_function_index+3 to 'auxiliary'
                        &aux_data,
                        *shading_state,
                        tex_handler,
                        nullptr);
                    assert(ret_code == 0 && "execute_bsdf_auxiliary failed");

                    if constexpr (std::is_same_v<decltype(aux_data.albedo_diffuse), tct_spectral_sample>)
                        vp_sample[VPCH_ALBEDO] = rc.spectral_to_rgb(aux_data.albedo_diffuse + aux_data.albedo_glossy, true);
                    else
                        vp_sample[VPCH_ALBEDO] = aux_data.albedo_diffuse + aux_data.albedo_glossy;

                    vp_sample[VPCH_NORMAL] = aux_data.normal;
                };

                if (rc.enable_spectral)
                {
                    mi::neuraylib::Bsdf_auxiliary_data<mi::neuraylib::DF_HSM_NONE, mi::neuraylib::TCCM_SPECTRAL_SAMPLING> aux_data;
                    tct_spectral_sample ior_one = make_spectral_sample(1.f);
                    tct_spectral_sample ior_mat = make_spectral_sample(MI_NEURAYLIB_BSDF_USE_MATERIAL_IOR);
                    evaluate_auxiliary(aux_data, ior_one, ior_mat);
                }
                else
                {
                    mi::neuraylib::Bsdf_auxiliary_data<mi::neuraylib::DF_HSM_NONE> aux_data;
                    mi::Float32_3 ior_one(1.f);
                    mi::Float32_3 ior_mat(MI_NEURAYLIB_BSDF_USE_MATERIAL_IOR);
                    evaluate_auxiliary(aux_data, ior_one, ior_mat);
                }

            }

            // evaluate scene lights contribution
            {
                mi::Float32_3 light_dir;
                float light_pdf = 0.f;
                mi::Float32_3 radiance_over_pdf = rc.sample_lights(isect_info.pos, light_dir, light_pdf, seed);

                // Match df_cuda: sphere uses hemisphere cull; hair skips hemisphere for env (see
                // cull_env_light GT_HAIR) and uses xz cylinder test for point light (cull_point_light GT_HAIR).
                bool light_culled = !((ray.level < rc.max_ray_length) && (light_pdf != 0.0f));
                if (!light_culled && rc.scene_geometry != Scene_geometry_type::Hair)
                {
                    light_culled = !(
                        (dot(normal, light_dir) > 0.f) != (ray.is_inside && !ray.is_inside_cutout));
                }
                if (!light_culled && rc.scene_geometry == Scene_geometry_type::Hair
                    && light_pdf == Constants.DIRAC)
                {
                    const mi::Float32_3 lp = rc.omni_light.dir * rc.omni_light.distance;
                    const float xz2 = lp.x * lp.x + lp.z * lp.z;
                    const float r = rc.sphere.radius; // same as df_cuda GT_SPHERE_RADIUS for this test
                    light_culled = xz2 < r * r;
                }

                // check if light is visible from inside a cutout by checking if a shadow ray can leave the object.
                if (!light_culled && ray.is_inside_cutout)
                {
                    Render_context::Ray shadow_ray = ray;
                    shadow_ray.p0 = isect_info.pos;
                    shadow_ray.offset_ray(-isect_info.normal);
                    shadow_ray.dir = normalize(light_dir);
                    light_culled = trace_shadow(rc, shadow_ray, seed);
                }

                if (!light_culled)
                {
                    // Lambda to handle bsdf evaluation for both spectral and non-spectral paths
                    auto evaluate_bsdf = [&](auto& eval_data, auto& ior_one, auto& ior_mat)
                    {
                        if (ray.is_inside && !is_thin_walled)
                        {
                            eval_data.ior1 = ior_mat;
                            eval_data.ior2 = ior_one;
                        }
                        else
                        {
                            eval_data.ior1 = ior_one;
                            eval_data.ior2 = ior_mat;
                        }

                        eval_data.k1 = -ray.dir;
                        eval_data.k2 = light_dir;
                        eval_data.flags = rc.bsdf_data_flags;

                        // evaluate material surface bsdf
                        ret_code = rc.target_code->execute_bsdf_evaluate(
                            surface_bsdf_function_index + 1,    // bsdf_function_index corresponds to 'sample'
                                                                // bsdf_function_index+1 to 'evaluate'
                            &eval_data,
                            *shading_state,
                            tex_handler,
                            rc.argument_block.get());
                        assert(ret_code == 0 && "execute_bsdf_evaluate failed");

                        if constexpr (std::is_same_v<decltype(eval_data.bsdf_diffuse), tct_spectral_sample>)
                        {
                            if (eval_data.pdf.values[0] > 1.e-6f)
                            {
                                const float mis_weight = (light_pdf == Constants.DIRAC)
                                    ? 1.0f : light_pdf / (light_pdf + eval_data.pdf.values[0]);

                                const tct_spectral_sample radiance_over_pdf_spectral = rc.rgb_to_spectral(radiance_over_pdf, true);
                                vp_sample[VPCH_ILLUM] += rc.spectral_to_rgb(
                                    (eval_data.bsdf_diffuse + eval_data.bsdf_glossy) * (radiance_over_pdf_spectral * ray.weight_spectral) * mis_weight);
                            }
                        }
                        else
                        {
                            if (eval_data.pdf > 1.e-6f)
                            {
                                const float mis_weight = (light_pdf == Constants.DIRAC)
                                    ? 1.0f : light_pdf / (light_pdf + eval_data.pdf);

                                vp_sample[VPCH_ILLUM] +=
                                    (eval_data.bsdf_diffuse + eval_data.bsdf_glossy) * (radiance_over_pdf * ray.weight) * mis_weight;
                            }
                        }
                    };

                    if (rc.enable_spectral)
                    {
                        mi::neuraylib::Bsdf_evaluate_data<mi::neuraylib::DF_HSM_NONE, mi::neuraylib::TCCM_SPECTRAL_SAMPLING> eval_data;
                        eval_data.bsdf_diffuse = make_spectral_sample(0.f);
                        eval_data.bsdf_glossy = make_spectral_sample(0.f);

                        tct_spectral_sample ior_one = make_spectral_sample(1.0f);
                        tct_spectral_sample ior_mat = make_spectral_sample(MI_NEURAYLIB_BSDF_USE_MATERIAL_IOR);
                        evaluate_bsdf(eval_data, ior_one, ior_mat);
                    }
                    else
                    {
                        mi::neuraylib::Bsdf_evaluate_data<mi::neuraylib::DF_HSM_NONE> eval_data;
                        eval_data.bsdf_diffuse = mi::Float32_3(0.f);
                        eval_data.bsdf_glossy = mi::Float32_3(0.f);

                        mi::Float32_3 ior_one(1.f);
                        mi::Float32_3 ior_mat(MI_NEURAYLIB_BSDF_USE_MATERIAL_IOR);
                        evaluate_bsdf(eval_data, ior_one, ior_mat);
                    }
                }
            }

            // sample material bsdf contribution
            {
                // Lambda to handle bsdf sampling for both spectral and non-spectral paths
                auto sample_bsdf = [&](auto& sample_data, auto& ior_one, auto& ior_mat)
                {
                    if (ray.is_inside && !is_thin_walled)
                    {
                        sample_data.ior1 = ior_mat;
                        sample_data.ior2 = ior_one;
                    }
                    else
                    {
                        sample_data.ior1 = ior_one;
                        sample_data.ior2 = ior_mat;
                    }
                    sample_data.k1 = -ray.dir;                    // outgoing direction
                    sample_data.xi.x = rnd(seed);
                    sample_data.xi.y = rnd(seed);
                    sample_data.xi.z = rnd(seed);
                    sample_data.xi.w = rnd(seed);
                    sample_data.flags = rc.bsdf_data_flags;

                    ret_code = rc.target_code->execute_bsdf_sample(
                        surface_bsdf_function_index,      // bsdf_function_index corresponds to 'sample'
                        &sample_data,                     // input/output
                        *shading_state,
                        tex_handler,
                        rc.argument_block.get());
                    assert(ret_code == 0 && "execute_bsdf_sample failed");

                    if (sample_data.event_type != mi::neuraylib::BSDF_EVENT_ABSORB)
                    {
                        if constexpr (std::is_same_v<decltype(sample_data.bsdf_over_pdf), tct_spectral_sample>)
                        {
                            bool specular = false;
                            bool specular_dispersion = false;
                            if ((sample_data.event_type & mi::neuraylib::BSDF_EVENT_SPECULAR) != 0)
                            {
                                specular = true;
                                ray.last_pdf = -1.0f;
                                if (!is_thin_walled && (sample_data.event_type & mi::neuraylib::BSDF_EVENT_TRANSMISSION) != 0)
                                {
                                    for (unsigned int i = 1; i < MDL_DF_SPECTRAL_SAMPLES; ++i)
                                    {
                                        if (sample_data.ior1.values[i] != sample_data.ior1.values[0] ||
                                            sample_data.ior2.values[i] != sample_data.ior2.values[0])
                                        {
                                            specular_dispersion = true;
                                            break;
                                        }
                                    }
                                }
                            }
                            else
                                ray.last_pdf = sample_data.pdf.values[0];

                            ray.weight_spectral *= sample_data.bsdf_over_pdf;
                            ray.weight_spectral *= rc.update_spectral_pdf_ratios(sample_data.pdf, specular, specular_dispersion);
                        }
                        else
                        {
                            if ((sample_data.event_type & mi::neuraylib::BSDF_EVENT_SPECULAR) != 0)
                                ray.last_pdf = -1.0f;
                            else
                                ray.last_pdf = sample_data.pdf;

                            ray.weight *= static_cast<mi::Float32_3>(sample_data.bsdf_over_pdf);
                        }

                        // there is a scattering event, trace either the reflection or transmission ray
                        ray.p0 = isect_info.pos;
                        ray.dir = normalize(sample_data.k2);

                        // medium change?
                        if (sample_data.event_type & mi::neuraylib::BSDF_EVENT_TRANSMISSION)
                        {
                            ray.offset_ray(-mi::Float32_3(geom_normal));
                            ray.is_inside = !ray.is_inside;
                            // Match df_cuda continue_ray for GT_HAIR + glossy transmission
                            if (rc.scene_geometry == Scene_geometry_type::Hair
                                && sample_data.event_type == mi::neuraylib::BSDF_EVENT_GLOSSY_TRANSMISSION)
                            {
                                ray.p0 += ray.dir * (2.0f * rc.hair.radius);
                                ray.is_inside = false;
                            }
                        }
                        else
                        {
                            ray.offset_ray(geom_normal);
                        }

                        // df_cuda trace_scene: after BSDF sample, if !inside && !inside_cutout the kernel
                        // evaluates the environment for k2 and returns (no further geometry trace). Recursive
                        // trace_ray here would re-intersect the open hair cylinder and diverge from CUDA.
                        const bool hair_escape = (rc.scene_geometry == Scene_geometry_type::Hair
                            && !ray.is_inside && !ray.is_inside_cutout);

                        if (hair_escape)
                        {
                            float env_pdf = 0.f;
                            const mi::Float32_3 env_rgb = rc.evaluate_environment(env_pdf, ray.dir);
                            const bool is_specular =
                                (sample_data.event_type & mi::neuraylib::BSDF_EVENT_SPECULAR) != 0;
                            float bsdf_pdf_val = 0.f;
                            if (!is_specular)
                            {
                                if constexpr (std::is_same_v<decltype(sample_data.pdf), tct_spectral_sample>)
                                    bsdf_pdf_val = sample_data.pdf.values[0];
                                else
                                    bsdf_pdf_val = sample_data.pdf;
                            }
                            if (is_specular || bsdf_pdf_val > 0.f)
                            {
                                const float mis_weight = is_specular ? 1.0f
                                    : ((env_pdf + bsdf_pdf_val > 0.f)
                                        ? (bsdf_pdf_val / (env_pdf + bsdf_pdf_val))
                                        : 0.f);
                                if constexpr (std::is_same_v<decltype(sample_data.bsdf_over_pdf), tct_spectral_sample>)
                                {
                                    const tct_spectral_sample env_spec = rc.rgb_to_spectral(env_rgb, true);
                                    vp_sample[VPCH_ILLUM] +=
                                        rc.spectral_to_rgb(env_spec * ray.weight_spectral * mis_weight);
                                }
                                else
                                    vp_sample[VPCH_ILLUM] += env_rgb * ray.weight * mis_weight;
                            }
                        }
                        else
                        {
                            mi::Float32_3 scat_color[3] = { mi::Float32_3(0.f) };
                            trace_ray(scat_color, rc, ray, seed);
                            vp_sample[VPCH_ILLUM] += scat_color[VPCH_ILLUM];
                        }
                    }
                };

                if (rc.enable_spectral)
                {
                    mi::neuraylib::Bsdf_sample_data<mi::neuraylib::TCCM_SPECTRAL_SAMPLING> sample_data;  // input/output data for sample
                    tct_spectral_sample ior_one = make_spectral_sample(1.0f);
                    tct_spectral_sample ior_mat = make_spectral_sample(MI_NEURAYLIB_BSDF_USE_MATERIAL_IOR);
                    sample_bsdf(sample_data, ior_one, ior_mat);

                }
                else
                {
                    mi::neuraylib::Bsdf_sample_data sample_data;  // input/output data for sample
                    mi::Float32_3 ior_one(1.f);
                    mi::Float32_3 ior_mat(MI_NEURAYLIB_BSDF_USE_MATERIAL_IOR);
                    sample_bsdf(sample_data, ior_one, ior_mat);
                }
            }
            return true;
        }

    }
    // ray hits environment
    else
    {
        float pdf = 1.f;
        const mi::Float32_3 env_val = rc.evaluate_environment(pdf, ray.dir);
        if (rc.enable_spectral)
        {
            const tct_spectral_sample s = rc.rgb_to_spectral(env_val, true) * ray.weight_spectral;
            vp_sample[VPCH_ILLUM] = rc.spectral_to_rgb(s);
        }
        else
            vp_sample[VPCH_ILLUM] = env_val * ray.weight;

        // account multi importance sampling for environment
        if (ray.level > 1 && ray.last_pdf > 0.f)
        {
            // point light selection probability
            if (rc.omni_light.intensity > 0.f)
                pdf *= 0.5f;

            vp_sample[VPCH_ILLUM] *= ray.last_pdf / (ray.last_pdf + pdf);
        }

        return false;
    }
}

///////////////////////////////////////////////////////////////////////////////
// Scene Rendering
///////////////////////////////////////////////////////////////////////////////

void render_scene(
    Render_context rc,
    size_t frame_nb,
    VP_buffers *vp_buffers,
    unsigned char* dst,
    size_t ymin,
    size_t ymax,
    size_t width,
    size_t height,
    unsigned char channels)
{
    if (ymax > height)
        ymax = height;

    Render_context::Ray ray;
    size_t pixel_offset = ymin * width * channels;
    size_t vp_idx = ymin * width;

    for (size_t y = ymin; y < ymax; ++y)
    {
        // random sequence initialization
        unsigned seed = tea(16, y*width, frame_nb);

        for (size_t x = 0; x < width; ++x, ++vp_idx)
        {
            mi::Float32_3 vp_sample[3] =
                { mi::Float32_3(0.f), mi::Float32_3(0.f), mi::Float32_3(0.f) };

            float x_rnd = rnd(seed);
            float y_rnd = rnd(seed);

            mi::Float32_2 screen_pos(
                (x + x_rnd)*rc.cam.inv_res.x,
                (y + y_rnd)*rc.cam.inv_res.y);

            float r = (2.0f * screen_pos.x - 1.0f);
            float u = (2.0f * screen_pos.y - 1.0f);

            ray.p0 = rc.cam.pos;
            ray.dir = normalize(rc.cam.dir * rc.cam.focal +
                rc.cam.right * r + rc.cam.up * (rc.cam.aspect * u));
            ray.weight = 1.f;
            ray.weight_spectral = make_spectral_sample(1.f);
            ray.is_inside = false;
            ray.is_inside_cutout = false;
            ray.level = 0;
            ray.last_pdf = -1.f;

            if (rc.enable_spectral)
            {
                // sample wavelengths for this path
                tct_spectral_sample lambdas;
                float xi = rnd(seed);
                for (unsigned int i = 0; i < MDL_DF_SPECTRAL_SAMPLES; ++i)
                {
                    xi += 1.0f / float(MDL_DF_SPECTRAL_SAMPLES);
                    if (xi > 1.0f)
                        xi -= 1.0f;
                    lambdas.values[i] = rc.spectral.min_wavelength + (rc.spectral.max_wavelength - rc.spectral.min_wavelength) * xi;
                }
                if (rc.use_derivatives)
                    rc.shading_state_derivs.spectral_wavelengths = lambdas;
                else
                    rc.shading_state.spectral_wavelengths = lambdas;

                for (unsigned int i = 0; i < MDL_DF_SPECTRAL_SAMPLES - 1; ++i)
                    rc.spectral_pdf_ratios[i] = 1.0f;
            }

            //trace camera ray
            bool ray_hit = trace_ray(vp_sample, rc, ray, seed);

            // discard non-finite path contributions
            if (!std::isfinite(vp_sample[VPCH_ILLUM].x) ||
                !std::isfinite(vp_sample[VPCH_ILLUM].y) ||
                !std::isfinite(vp_sample[VPCH_ILLUM].z))
                vp_sample[VPCH_ILLUM] = mi::Float32_3(0.f);

            // update progressive rendering viewport buffer
            if (frame_nb == 1)
            {
                vp_buffers->accum_buffer[vp_idx] = vp_sample[VPCH_ILLUM];

                if(rc.render_auxiliary)
                {
                    vp_buffers->aux_count[vp_idx] = 0;

                    if (ray_hit)
                    {
                        vp_buffers->aux_count[vp_idx]++;
                        vp_buffers->albedo_buffer[vp_idx] = vp_sample[VPCH_ALBEDO];
                        vp_buffers->normal_buffer[vp_idx] = vp_sample[VPCH_NORMAL];
                    }
                    else
                    {
                        vp_buffers->albedo_buffer[vp_idx] = mi::Float32_3(0.f);
                        vp_buffers->normal_buffer[vp_idx] = mi::Float32_3(0.f);
                    }
                }
            }
            else
            {
                vp_buffers->accum_buffer[vp_idx] =
                    (vp_buffers->accum_buffer[vp_idx] * static_cast<float>(frame_nb - 1) + vp_sample[VPCH_ILLUM]) * (1.f / frame_nb);
                vp_sample[VPCH_ILLUM] = vp_buffers->accum_buffer[vp_idx];

                if (ray_hit && rc.render_auxiliary)
                {
                    vp_buffers->aux_count[vp_idx]++;
                    vp_buffers->albedo_buffer[vp_idx] =
                        (vp_buffers->albedo_buffer[vp_idx] * static_cast<float>(vp_buffers->aux_count[vp_idx] - 1) + vp_sample[VPCH_ALBEDO]) * (1.f / vp_buffers->aux_count[vp_idx]);
                    vp_sample[VPCH_ALBEDO] = vp_buffers->albedo_buffer[vp_idx];

                    vp_buffers->normal_buffer[vp_idx] =
                        (vp_buffers->normal_buffer[vp_idx] * static_cast<float>(vp_buffers->aux_count[vp_idx] - 1) + vp_sample[VPCH_NORMAL]) * (1.f / vp_buffers->aux_count[vp_idx]);
                    vp_sample[VPCH_NORMAL] = normalize(vp_buffers->normal_buffer[vp_idx]);
                }
            }

            if (dst)
            {
                // apply gamma correction (clamp to 0 first; powf of a negative
                // base with a non-integer exponent is NaN, and illumination
                // samples can dip below 0 due to MC/MIS variance)
                vp_sample[VPCH_ILLUM].x = powf(fmaxf(vp_sample[VPCH_ILLUM].x, 0.f), 1.f / 2.2f);
                vp_sample[VPCH_ILLUM].y = powf(fmaxf(vp_sample[VPCH_ILLUM].y, 0.f), 1.f / 2.2f);
                vp_sample[VPCH_ILLUM].z = powf(fmaxf(vp_sample[VPCH_ILLUM].z, 0.f), 1.f / 2.2f);

                // write final pixel
                vp_sample[VPCH_ILLUM] *= 255.f;
                clamp(vp_sample[VPCH_ILLUM], 0.f, 255.f);
                dst[pixel_offset++] = static_cast<unsigned char>(vp_sample[VPCH_ILLUM].x);
                dst[pixel_offset++] = static_cast<unsigned char>(vp_sample[VPCH_ILLUM].y);
                dst[pixel_offset++] = static_cast<unsigned char>(vp_sample[VPCH_ILLUM].z);
                dst[pixel_offset++] = 255u;
            }
        }
    }
}

// Save current result image to disk
static void save_screenshot(
    const mi::Float32_3* image_buffer,
    const unsigned int width,
    const unsigned int height,
    const std::string &filename,
    mi::base::Handle<mi::neuraylib::IFactory> factory,
    mi::base::Handle<mi::neuraylib::IImage_api> image_api,
    mi::base::Handle<mi::neuraylib::IMdl_impexp_api> mdl_impexp_api)
{
    mi::base::Handle<mi::neuraylib::ICanvas> canvas(
        image_api->create_canvas("Float32<3>", width, height));
    mi::base::Handle<mi::neuraylib::ITile> tile(canvas->get_tile());
    memcpy(tile->get_data(), image_buffer, width*height * sizeof(mi::Float32_3));

    // Let the exporter pick the color space matching the exported pixel type
    mi::base::Handle<mi::IBoolean> option_force_default_color_space(
        factory->create<mi::IBoolean>());
    option_force_default_color_space->set_value(true);

    mi::base::Handle<mi::IMap> export_options(factory->create<mi::IMap>("Map<Interface>"));
    export_options->insert(
        "force_default_color_space", option_force_default_color_space.get());

    mdl_impexp_api->export_canvas(filename.c_str(), canvas.get(), export_options.get());
}

///////////////////////////////////////////////////////////////////////////////
// Main Function
///////////////////////////////////////////////////////////////////////////////

// Print command line usage to console and terminate the application.
void usage(char const *prog_name, int exit_code = EXIT_FAILURE)
{
    std::cout
        << "Usage: " << prog_name << " [options] [<material_name>]\n"
        << "Options:\n"
        << "  -h|--help                  print this text and exit\n"
        << "  -v|--version               print the MDL SDK version string and exit\n"
        << "  --no_window                don't open interactive display\n"
        << "  --nocc                     don't compile the material using class compilation\n"
        << "  --cr                       use custom texture runtime\n"
        << "  --an                       use adapt normal function\n"
        << "  --res <x> <y>              resolution (default: 1024x1024)\n"
        << "  --hdr <filename>           environment map\n"
        << "                             (default: nvidia/sdk_examples/resources/environment.hdr)\n"
        << "  --hdr_scale <scale>        environment intensity scale (default: 1.0)\n"
        << "  -d                         enable use of derivatives\n"
        << "  --spp <count>              samples per pixel (default: 100) for output image when\n"
        << "                             --no_window is used\n"
        << "  -o <outputfile>            image file to write result to\n"
        << "                             (default: example_df_native.png)\n"
        << "  -oaux                      output albedo and normal auxiliary buffers\n"
        << "  -f <fov>                   camera field of view in degrees (default: 86.0)\n"
        << "  --pos <x> <y> <z>          set the camera position (default 0 0 3).\n"
        << "                             The camera will always look towards (0, 0, 0).\n"
        << "  -l <x> <y> <z> <r> <g> <b> add an isotropic point light with given coordinates and "
        "intensity (flux)\n"
        << "  -p|--mdl_path <path>       mdl search path, can occur multiple times\n"
        << "  --max_path_length <num>    maximum path length (default: 6, range: 2..100)\n"
        << "  --allowed_scatter_mode <m> limits the allowed scatter mode to \"none\", \"reflect\", "
        << "\"transmit\" or \"reflect_and_transmit\" (default: restriction disabled)\n"
        << "  --single_threaded          render on one thread only\n"
        << "  --spectral                 enable spectral rendering\n"
        << "  --spectral_min_wavelength <nm> min spectral wavelength (default: 400 nm)\n"
        << "  --spectral_max_wavelength <nm> max spectral wavelength (default: 700 nm)\n"
        << "  --trap_fp_exceptions       arm FP-exception traps around JIT calls\n"
        << "  --disasm                   dump the disassembly of the JIT-compiled native\n"
        << "                             target code to stdout after code generation\n"
        << "\n"
        << "Viewport controls:\n"
        << "  Mouse               Camera rotation, zoom\n"
        << "  Arrow keys, (+/-)   Omni-light rotation, intensity\n"
        << "  CTRL + (+/-)        Environment intensity\n"
        << "  ENTER               Screenshot\n"
        << std::endl;

    if (exit_code == EXIT_SUCCESS)
        exit(EXIT_SUCCESS);
    exit_failure();
}

int MAIN_UTF8(int argc, char *argv[])
{
    // Parse command line options
    Options options;
    mi::examples::mdl::Configure_options configure_options;

    bool print_version_and_exit = false;

    for (int i = 1; i < argc; ++i)
    {
        char const *opt = argv[i];
        if (opt[0] == '-')
        {
            if (strcmp(opt, "-h") == 0 || strcmp(opt, "--help") == 0)
                usage(argv[0], EXIT_SUCCESS);
            else if (strcmp(opt, "--no_window") == 0)
            {
                options.no_gui = true;
            }
            else if (strcmp(opt, "--spp") == 0 && i < argc - 1)
            {
                options.iterations = parse_number<int>(argv[++i], "--spp", 1);
            }
            else if (strcmp(opt, "-o") == 0 && i < argc - 1)
            {
                options.outputfile = argv[++i];
            }
            else if (strcmp(opt, "-oaux") == 0)
            {
                options.output_auxiliary = true;
            }
            else if (strcmp(opt, "--res") == 0 && i < argc - 2)
            {
                options.res_x = parse_number<int>(argv[++i], "--res", 1);
                options.res_y = parse_number<int>(argv[++i], "--res", 1);
            }
            else if (strcmp(opt, "--max_path_length") == 0 && i < argc - 1)
            {
                options.max_ray_length = parse_number<int>(argv[++i], "--max_path_length", 2, 100);
            }
            else if (strcmp(opt, "--hdr") == 0 && i < argc - 1)
            {
                options.env_map = argv[++i];
            }
            else if (strcmp(opt, "--hdr_scale") == 0 && i < argc - 1)
            {
                options.env_scale = parse_number<float>(argv[++i], "--hdr_scale", 0.0f);
            }
            else if (strcmp(opt, "-f") == 0 && i < argc - 1)
            {
                options.cam_fov = parse_number<float>(
                    argv[++i], "-f", (std::numeric_limits<float>::min)(), std::nextafter(180.0f, 0.0f));
            }
            else if (strcmp(opt, "--pos") == 0 && i < argc - 3)
            {
                options.cam_pos.x = parse_number<float>(argv[++i], "--pos");
                options.cam_pos.y = parse_number<float>(argv[++i], "--pos");
                options.cam_pos.z = parse_number<float>(argv[++i], "--pos");
            }
            else if (strcmp(opt, "-l") == 0 && i < argc - 6)
            {
                options.light_pos.x = parse_number<float>(argv[++i], "-l");
                options.light_pos.y = parse_number<float>(argv[++i], "-l");
                options.light_pos.z = parse_number<float>(argv[++i], "-l");
                options.light_intensity.x = parse_number<float>(argv[++i], "-l", 0.0f);
                options.light_intensity.y = parse_number<float>(argv[++i], "-l", 0.0f);
                options.light_intensity.z = parse_number<float>(argv[++i], "-l", 0.0f);
            }
            else if (strcmp(opt, "--nocc") == 0)
            {
                options.use_class_compilation = false;
            }
            else if (strcmp(opt, "--cr") == 0)
            {
                options.use_custom_tex_runtime = true;
            }
            else if (strcmp(opt, "--allowed_scatter_mode") == 0 && i < argc - 1)
            {
                options.enable_bsdf_flags = true;
                char const *mode = argv[++i];
                if (strcmp(mode, "none") == 0) {
                    options.allowed_scatter_mode = mi::neuraylib::DF_FLAGS_NONE;
                } else if (strcmp(mode, "reflect") == 0) {
                    options.allowed_scatter_mode = mi::neuraylib::DF_FLAGS_ALLOW_REFLECT;
                } else if (strcmp(mode, "transmit") == 0) {
                    options.allowed_scatter_mode = mi::neuraylib::DF_FLAGS_ALLOW_TRANSMIT;
                } else if (strcmp(mode, "reflect_and_transmit") == 0) {
                    options.allowed_scatter_mode =
                        mi::neuraylib::DF_FLAGS_ALLOW_REFLECT_AND_TRANSMIT;
                } else {
                    std::cout << "Unknown allowed_scatter_mode: \"" << mode << "\"" << std::endl;
                    usage(argv[0]);
                }
            }
            else if (strcmp(opt, "--an") == 0)
            {
                options.use_adapt_normal = true;
            }
            else if (strcmp(opt, "-d") == 0)
            {
                options.enable_derivatives = true;
            }
            else if ((strcmp(opt, "--mdl_path") == 0 || strcmp(opt, "-p") == 0) &&
                i < argc - 1)
            {
                configure_options.additional_mdl_paths.push_back(argv[++i]);
            }
            else if (strcmp(opt, "--single_threaded") == 0)
            {
                configure_options.single_threaded = true;
            }
            else if (strcmp(opt, "--spectral") == 0)
            {
                options.enable_spectral = true;
            }
            else if (strcmp(opt, "--spectral_min_wavelength") == 0 && i < argc - 1)
            {
                options.spectral_min_wavelength = parse_number<float>(argv[++i], "--spectral_min_wavelength", 380.0f, 780.0f);;
            }
            else if (strcmp(opt, "--spectral_max_wavelength") == 0 && i < argc - 1)
            {
                options.spectral_max_wavelength = parse_number<float>(argv[++i], "--spectral_max_wavelength", 380.0f, 780.0f);;
            }
            else if (strcmp(opt, "--trap_fp_exceptions") == 0)
            {
                options.trap_fp_exceptions = true;
            }
            else if (strcmp(opt, "--disasm") == 0)
            {
                options.dump_disasm = true;
            }
            else if (strcmp(opt, "-v") == 0 || strcmp(opt, "--version") == 0)
            {
                print_version_and_exit = true;
            }
            else
            {
                std::cout << "Unknown option: \"" << opt << "\"" << std::endl;
                usage(argv[0]);
            }
        }
        else
        {
            options.material_name = opt;
        }
    }

    // Create render context
    Render_context rc(options.enable_derivatives);

    // Use default material, if none was provided via command line
    if (options.material_name.empty())
        options.material_name = "::nvidia::sdk_examples::tutorials::example_df";

    // Access the MDL SDK
    mi::base::Handle<mi::neuraylib::INeuray> neuray(mi::examples::mdl::load_and_get_ineuray());
    if (!neuray.is_valid_interface())
        exit_failure("Failed to load the SDK.");

    // Handle the --version flag
    if (print_version_and_exit)
    {
        // print library version information.
        mi::base::Handle<const mi::neuraylib::IVersion> version(
            neuray->get_api_component<const mi::neuraylib::IVersion>());
        fprintf(stdout, "%s\n", version->get_string());

        // free the handles and unload the MDL SDK
        version = nullptr;
        neuray = nullptr;
        if (!mi::examples::mdl::unload())
            exit_failure("Failed to unload the SDK.");

        exit_success();
    }

    // Configure the MDL SDK
    if (!mi::examples::mdl::configure(neuray.get(), configure_options))
        exit_failure("Failed to initialize the SDK.");

    // Start the MDL SDK
    mi::Sint32 ret = neuray->start();
    if (ret != 0)
        exit_failure("Failed to initialize the SDK. Result code: %d", ret);

    // Set some render flags
    rc.render_auxiliary = options.output_auxiliary;
    rc.bsdf_data_flags = options.allowed_scatter_mode;
    rc.enable_spectral = options.enable_spectral;

    if (rc.enable_spectral)
    {
        std::cout << "Spectral rendering enabled. Rendering with "
            << MDL_DF_SPECTRAL_SAMPLES << " spectral samples.\n";

        rc.spectral.min_wavelength = options.spectral_min_wavelength;
        rc.spectral.max_wavelength = options.spectral_max_wavelength;
    }

    {
        // Compiled material arguments information
        Material_info mat_info;

        // Create a transaction
        mi::base::Handle<mi::neuraylib::IDatabase> database(
            neuray->get_api_component<mi::neuraylib::IDatabase>());
        mi::base::Handle<mi::neuraylib::IScope> scope(database->get_global_scope());
        mi::base::Handle<mi::neuraylib::ITransaction> transaction(scope->create_transaction());

        mi::base::Handle<mi::neuraylib::IFactory> factory(
            neuray->get_api_component<mi::neuraylib::IFactory>());

        // Acquire image API needed to prepare the textures
        mi::base::Handle<mi::neuraylib::IImage_api> image_api(
            neuray->get_api_component<mi::neuraylib::IImage_api>());

        mi::base::Handle<mi::neuraylib::IMdl_impexp_api> mdl_impexp_api(
            neuray->get_api_component<mi::neuraylib::IMdl_impexp_api>());

        {
            mi::base::Handle<mi::neuraylib::IMdl_factory> mdl_factory(
                neuray->get_api_component<mi::neuraylib::IMdl_factory>());

            mi::base::Handle<mi::neuraylib::IMdl_backend_api> mdl_backend_api(
                neuray->get_api_component<mi::neuraylib::IMdl_backend_api>());

            mi::base::Handle<mi::neuraylib::IMdl_execution_context> context(
                mdl_factory->create_execution_context());

            // Load the MDL module and create a material instance
            mi::base::Handle<const mi::neuraylib::IAnnotation_list> material_parameter_annotations;
            std::string mdl_name;

            std::string instance_name = "material instance";
            create_material_instance(
                mdl_factory.get(),
                transaction.get(),
                mdl_impexp_api.get(),
                context.get(),
                options.material_name.c_str(),
                instance_name.c_str(),
                material_parameter_annotations,
                mdl_name);

            // Compile the material instance in instance compilation mode
            std::string instance_compilation_name
                = std::string("instance compilation of ") + instance_name;
            // Compile the material instance
            std::string compilation_name
                = std::string("compilation of ") + instance_name;
            compile_material_instance(
                mdl_factory.get(),
                transaction.get(),
                context.get(),
                instance_name.c_str(),
                compilation_name.c_str(),
                options.use_class_compilation);

            // Generate target code for some material expression and update render context
            generate_native(
                rc,
                transaction.get(),
                mdl_backend_api.get(),
                context.get(),
                compilation_name.c_str(),
                options.use_custom_tex_runtime,
                options.use_adapt_normal,
                options.enable_derivatives,
                options.enable_bsdf_flags,
                options.enable_spectral,
                options.trap_fp_exceptions);

            // Dump the JIT-compiled native target-code disassembly. The
            // string is generated lazily on first call to get_code() by
            // the native backend, so this is the only place we pay the
            // disassembly cost.
            if (options.dump_disasm && rc.target_code)
            {
                char const *disasm = rc.target_code->get_code();
                std::cout
                    << "\n========== JIT disassembly =========="
                    << "==================================\n"
                    << (disasm != nullptr ? disasm : "")
                    << "====================================="
                    << "==================================\n"
                    << std::endl;
            }

            // Collect arguments information for the compiled material
            mat_info.set_name(mdl_name.c_str());
            collect_material_arguments_info(
                mat_info,
                rc,
                transaction.get(),
                compilation_name.c_str(),
                material_parameter_annotations.get());
        }

        // Collect target code resources information
        String_constant_table constant_table(rc.target_code);
        Resource_table texture_table(rc.target_code, transaction, Resource_table::RESOURCE_TEXTURE);
        Resource_table lp_table(rc.target_code, transaction, Resource_table::RESOURCE_LIGHT_PROFILE);
        Resource_table bm_table(rc.target_code, transaction, Resource_table::RESOURCE_BSDF_MEASUREMENT);

        // Setup custom texture handler, if requested
        std::vector<Texture>                            textures;
        Texture_handler                                 tex_handler = { 0, 0, 0 };
        Texture_handler_deriv                           tex_handler_deriv = { 0, 0, 0 };
        mi::neuraylib::Texture_handler_vtable           tex_only_adapt_normal_vtable { };
        mi::neuraylib::Texture_handler_deriv_vtable     tex_only_adapt_normal_vtable_deriv { };

        if (options.enable_derivatives)
        {
            if (options.use_custom_tex_runtime)
            {
                check_success(prepare_textures(
                    textures, transaction.get(), image_api.get(), rc.target_code.get()));

                tex_handler_deriv.vtable = &tex_deriv_vtable;
                tex_handler_deriv.num_textures = rc.target_code->get_texture_count() - 1;
                tex_handler_deriv.textures = textures.data();

                rc.tex_handler_deriv = &tex_handler_deriv;
            }
            else if (options.use_adapt_normal)
            {
                // only set the m_adapt_normal entry in the vtable of the texture handler object
                tex_only_adapt_normal_vtable_deriv.m_adapt_normal = adapt_normal_deriv;
                tex_handler_deriv.vtable = &tex_only_adapt_normal_vtable_deriv;
                rc.tex_handler_deriv = &tex_handler_deriv;
            }
        }
        else
        {
            if (options.use_custom_tex_runtime)
            {
                check_success(prepare_textures(
                    textures, transaction.get(), image_api.get(), rc.target_code.get()));

                tex_handler.vtable = &tex_vtable;
                tex_handler.num_textures = rc.target_code->get_texture_count() - 1;
                tex_handler.textures = textures.data();

                rc.tex_handler = &tex_handler;
            }
            else if (options.use_adapt_normal)
            {
                // only set the m_adapt_normal entry in the vtable of the texture handler object
                tex_only_adapt_normal_vtable.m_adapt_normal = adapt_normal;
                tex_handler.vtable = &tex_only_adapt_normal_vtable;
                rc.tex_handler = &tex_handler;
            }
        }

        // create window context
        Window_context window_context;

        // setup render data
        // ------------------------------------------------------------------------
        size_t window_width = -1, window_height = -1;
        size_t frame_nb = 0; // frame counter

        // Viewport buffers for progressive rendering
        VP_buffers vp_buffers;

        // Setup file name for nogl mode
        std::string filename_base, filename_ext;
        size_t dot_pos = options.outputfile.rfind('.');
        if (dot_pos == std::string::npos)
        {
            filename_base = options.outputfile;
        }
        else
        {
            filename_base = options.outputfile.substr(0, dot_pos);
            filename_ext = options.outputfile.substr(dot_pos);
        }

        int num_threads = 1;
        if (configure_options.single_threaded)
        {
            std::cout << "Rendering on single thread.\n";
        }
        else
        {
            // get number of physical/virtual threads available.
#ifdef MI_PLATFORM_WINDOWS
            SYSTEM_INFO sysinfo;
            GetSystemInfo(&sysinfo);
            num_threads = sysinfo.dwNumberOfProcessors;
#elif MI_PLATFORM_MACOSX
            size_t len = sizeof(num_threads);
            sysctlbyname("hw.logicalcpu", &num_threads, &len, NULL, 0);
#else // LINUX // ARCH_64BIT
            num_threads = sysconf(_SC_NPROCESSORS_ONLN);
#endif
            std::cout << "Rendering on " << num_threads << " threads.\n";
        }

        // render options
        rc.max_ray_length = options.max_ray_length;

        // load/setup environment map
        window_context.env_intensity = rc.env.intensity = options.env_scale;

        mi::base::Handle<mi::neuraylib::IImage> image(
            transaction->create<mi::neuraylib::IImage>("Image"));
        check_success(image->reset_file(options.env_map.c_str()) == 0);

        rc.env.map = image->get_canvas(0, 0, 0);
        rc.env.map_size.x = rc.env.map->get_resolution_x();
        rc.env.map_size.y = rc.env.map->get_resolution_y();

        // The environment map is a DB image rather than a DB texture, so the
        // source color space is the one the image file reader tagged the canvas with.
        check_success(mi::examples::color_space::convert_to_operating_color_space(
            image_api.get(), "Color", rc.env.map, options.env_map.c_str()) == 0);

        rc.env.map_pixels = reinterpret_cast<const float*>(
                mi::base::make_handle(rc.env.map->get_tile())->get_data());
        rc.build_alias_map();

        // setup omni light
        rc.omni_light.intensity = std::max(std::max(options.light_intensity.x, options.light_intensity.y), options.light_intensity.y);
        if (rc.omni_light.intensity > 0.f)
            rc.omni_light.color = options.light_intensity / rc.omni_light.intensity;
        else
            rc.omni_light.color = options.light_intensity;
        rc.omni_light.distance = length(options.light_pos);
        rc.omni_light.dir = normalize(options.light_pos);

        window_context.omni_phi = atan2f(rc.omni_light.dir.x, rc.omni_light.dir.z);
        window_context.omni_theta = acosf(rc.omni_light.dir.y);
        window_context.omni_intensity = rc.omni_light.intensity;

        rc.update_light(window_context.omni_phi, window_context.omni_theta, window_context.omni_intensity);

        // setup initial camera
        float base_dist = length(options.cam_pos);
        float theta, phi;

        const mi::Float32_3 inv_dir = normalize(options.cam_pos);
        phi = atan2f(inv_dir.x, inv_dir.z);
        theta = acosf(inv_dir.y);

        rc.cam.focal = 1.0f / tanf(options.cam_fov * Constants.PI / 360.f);
        rc.update_camera(phi, theta, base_dist, window_context.zoom);

        // render to image?
        if (options.no_gui)
        {
            window_width = options.res_x;
            window_height = options.res_y;

            frame_nb = 0;
            if (vp_buffers.accum_buffer)
                delete[] vp_buffers.accum_buffer;

            vp_buffers.accum_buffer = new mi::Float32_3[window_width*window_height];

            if(options.output_auxiliary)
            {
                if (vp_buffers.albedo_buffer)
                    delete[] vp_buffers.albedo_buffer;
                if (vp_buffers.normal_buffer)
                    delete[] vp_buffers.normal_buffer;
                if (vp_buffers.aux_count)
                    delete[] vp_buffers.aux_count;

                vp_buffers.albedo_buffer = new mi::Float32_3[window_width*window_height];
                vp_buffers.normal_buffer = new mi::Float32_3[window_width*window_height];
                vp_buffers.aux_count = new mi::Uint32[window_width * window_height];
            }

            // update camera parameters
            rc.cam.inv_res.x = 1.0f / static_cast<float>(window_width);
            rc.cam.inv_res.y = 1.0f / static_cast<float>(window_height);
            rc.cam.aspect = static_cast<float>(window_height)
                / static_cast<float>(window_width);

            {
                Timing timing("rendering");

                //render loop
                while (frame_nb < options.iterations)
                {
                    frame_nb++;
                    if (configure_options.single_threaded)
                    {
                        render_scene(rc, frame_nb, &vp_buffers,
                            nullptr, 0, window_height, window_width, window_height, 4);
                    }
                    else
                    {
                        // preparing render threads
                        std::vector<std::thread> threads;

                        // window lines per thread
                        size_t lpt = window_height / num_threads + (window_height % num_threads != 0 ? 1 : 0);

                        // Launch render threads
                        for (int i = 0; i < num_threads; ++i)
                            threads.emplace_back(std::thread(render_scene, rc, frame_nb, &vp_buffers,
                                nullptr, lpt * i, lpt * (i + 1), window_width, window_height, 4));

                        // wait for threads to finish
                        for (auto& th : threads)
                            if(th.joinable())
                                th.join();
                    }
                }
            }

            // save screenshot
            save_screenshot(vp_buffers.accum_buffer, window_width, window_height,
                filename_base + filename_ext, factory, image_api, mdl_impexp_api);

            if (options.output_auxiliary)
            {
                save_screenshot(vp_buffers.albedo_buffer, window_width, window_height,
                    filename_base + "_albedo" + filename_ext, factory, image_api, mdl_impexp_api);
                save_screenshot(vp_buffers.normal_buffer, window_width, window_height,
                    filename_base + "_normal" + filename_ext, factory, image_api, mdl_impexp_api);
            }
        }
        else // interactive rendering on OpenGL window
        {
            // Init OpenGL window
            std::string version_string;

            // Initialize GLFW
            check_success(glfwInit());
            glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
            glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
            glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
            glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);
            version_string = "#version 330 core"; // see top comments in 'imgui_impl_opengl3.cpp'

            // Create an OpenGL window and a context
            GLFWwindow* window = glfwCreateWindow(options.res_x, options.res_y, WINDOW_TITLE, nullptr, nullptr);
            if (!window)
            {
                std::cerr << "Error creating OpenGL window!" << std::endl;
                terminate();
            }

            // Attach context to window
            glfwMakeContextCurrent(window);

            // Initialize GLEW to get OpenGL extensions
            GLenum res = glewInit();
            if (res != GLEW_OK)
            {
                std::cerr << "GLEW error: " << glewGetErrorString(res) << std::endl;
                terminate();
            }

            // Disable VSync
            glfwSwapInterval(0);
            check_success(glGetError() == GL_NO_ERROR);

            glfwSetWindowUserPointer(window, &window_context);
            glfwSetKeyCallback(window, Window_context::handle_key);
            glfwSetScrollCallback(window, Window_context::handle_scroll);
            glfwSetCursorPosCallback(window, Window_context::handle_mouse_pos);
            glfwSetMouseButtonCallback(window, Window_context::handle_mouse_button);
            glfwSetCharCallback(window, ImGui_ImplGlfw_CharCallback);

            IMGUI_CHECKVERSION();
            ImGui::CreateContext();

            ImGui_ImplGlfw_InitForOpenGL(window, false);
            ImGui_ImplOpenGL3_Init(version_string.c_str());
            ImGui::GetIO().IniFilename = nullptr;       // disable creating imgui.ini
            ImGui::StyleColorsDark();
            ImGui::GetStyle().Alpha = 0.7f;
            ImGui::GetStyle().ScaleAllSizes(/*options.gui_scale*/1.f);

            mi::examples::mdl::GL_display* gl_display = new mi::examples::mdl::GL_display(options.res_x, options.res_y);

            std::chrono::duration<double> state_update_time(0.0);
            std::chrono::duration<double> render_time(0.0);
            std::chrono::duration<double> display_time(0.0);
            char stats_text[128];
            int last_update_frames = -1;
            auto last_update_time = std::chrono::steady_clock::now();
            const std::chrono::duration<double> update_min_interval(0.5);

            // render loop
            while (true)
            {
                std::chrono::time_point<std::chrono::steady_clock> t0 =
                    std::chrono::steady_clock::now();

                // Check for termination
                if (glfwWindowShouldClose(window))
                    break;

                // Poll for events and process them
                glfwPollEvents();

                // Check if buffers need to be resized
                int nwidth, nheight;
                glfwGetFramebufferSize(window, &nwidth, &nheight);

                // get the window size and resize the image if necessary
                if (window_width != nwidth || window_height != nheight)
                {
                    window_width = nwidth;
                    window_height = nheight;

                    gl_display->resize(window_width, window_height);

                    frame_nb = 0;
                    if (vp_buffers.accum_buffer)
                        delete[] vp_buffers.accum_buffer;

                    vp_buffers.accum_buffer = new mi::Float32_3[window_width*window_height];

                    if (options.output_auxiliary)
                    {
                        if (vp_buffers.albedo_buffer)
                            delete[] vp_buffers.albedo_buffer;
                        if (vp_buffers.normal_buffer)
                            delete[] vp_buffers.normal_buffer;
                        if (vp_buffers.aux_count)
                            delete[] vp_buffers.aux_count;

                        vp_buffers.albedo_buffer = new mi::Float32_3[window_width*window_height];
                        vp_buffers.normal_buffer = new mi::Float32_3[window_width*window_height];
                        vp_buffers.aux_count = new mi::Uint32[window_width * window_height];
                    }

                    // update camera parameters
                    rc.cam.inv_res.x = 1.0f / static_cast<float>(window_width);
                    rc.cam.inv_res.y = 1.0f / static_cast<float>(window_height);
                    rc.cam.aspect = static_cast<float>(window_height)
                        / static_cast<float>(window_width);
                }

                // Don't render anything, if minimized
                if (window_width == 0 || window_height == 0)
                {
                    // Wait until something happens
                    glfwWaitEvents();
                    continue;
                }

                ImGui_ImplOpenGL3_NewFrame();
                ImGui_ImplGlfw_NewFrame();
                ImGui::NewFrame();

                // Create material parameter editor window

                ImGui::SetNextWindowPos(ImVec2(10, 100), ImGuiCond_FirstUseEver);
                ImGui::SetNextWindowSize(
                    ImVec2(360.f, 600.f),
                    ImGuiCond_FirstUseEver);
                ImGui::Begin("Settings");
                ImGui::SetWindowFontScale(1.f);
                ImGui::PushItemWidth(150.f);
                if (options.use_class_compilation)
                    ImGui::Text("CTRL + Click to manually enter numbers");
                else
                    ImGui::Text("Parameter editing requires class compilation.");

                ImGui::Dummy(ImVec2(0.0f, 3.0f));
                ImGui::Text("Material parameters");
                ImGui::Separator();

                // Print material name
                ImGui::Text("%s", mat_info.get_name());

                bool changed = false;
                const char* group_name = nullptr;
                int id = 0;

                for (std::list<Param_info>::iterator it = mat_info.params().begin(),
                    end = mat_info.params().end(); it != end; ++it, ++id)
                {
                    Param_info& param = *it;

                    // Ensure unique ID even for parameters with same display names
                    ImGui::PushID(id);

                    // Group name changed? -> Start new group with new header
                    if ((!param.group_name() != !group_name) ||
                        (param.group_name() &&
                            (!group_name || strcmp(group_name, param.group_name()) != 0)))
                    {
                        ImGui::Separator();
                        if (param.group_name() != nullptr)
                            ImGui::Text("%s", param.group_name());
                        group_name = param.group_name();
                    }

                    // Choose proper edit control depending on the parameter kind
                    switch (param.kind())
                    {
                    case Param_info::PK_FLOAT:
                        changed |= ImGui::SliderFloat(
                            param.display_name(),
                            &param.data<float>(),
                            param.range_min(),
                            param.range_max());
                        break;
                    case Param_info::PK_FLOAT2:
                        changed |= ImGui::SliderFloat2(
                            param.display_name(),
                            &param.data<float>(),
                            param.range_min(),
                            param.range_max());
                        break;
                    case Param_info::PK_FLOAT3:
                        changed |= ImGui::SliderFloat3(
                            param.display_name(),
                            &param.data<float>(),
                            param.range_min(),
                            param.range_max());
                        break;
                    case Param_info::PK_COLOR:
                        changed |= ImGui::ColorEdit3(
                            param.display_name(),
                            &param.data<float>());
                        break;
                    case Param_info::PK_BOOL:
                        changed |= ImGui::Checkbox(
                            param.display_name(),
                            &param.data<bool>());
                        break;
                    case Param_info::PK_INT:
                        changed |= ImGui::SliderInt(
                            param.display_name(),
                            &param.data<int>(),
                            int(param.range_min()),
                            int(param.range_max()));
                        break;
                    case Param_info::PK_ARRAY:
                    {
                        ImGui::Text("%s", param.display_name());
                        ImGui::Indent(16.0f);
                        char* ptr = &param.data<char>();
                        for (mi::Size i = 0, n = param.array_size(); i < n; ++i)
                        {
                            std::string idx_str = std::to_string(i);
                            switch (param.array_elem_kind())
                            {
                            case Param_info::PK_FLOAT:
                                changed |= ImGui::SliderFloat(
                                    idx_str.c_str(),
                                    reinterpret_cast<float*>(ptr),
                                    param.range_min(),
                                    param.range_max());
                                break;
                            case Param_info::PK_FLOAT2:
                                changed |= ImGui::SliderFloat2(
                                    idx_str.c_str(),
                                    reinterpret_cast<float*>(ptr),
                                    param.range_min(),
                                    param.range_max());
                                break;
                            case Param_info::PK_FLOAT3:
                                changed |= ImGui::SliderFloat3(
                                    idx_str.c_str(),
                                    reinterpret_cast<float*>(ptr),
                                    param.range_min(),
                                    param.range_max());
                                break;
                            case Param_info::PK_COLOR:
                                changed |= ImGui::ColorEdit3(
                                    idx_str.c_str(),
                                    reinterpret_cast<float*>(ptr));
                                break;
                            case Param_info::PK_BOOL:
                                changed |= ImGui::Checkbox(
                                    param.display_name(),
                                    reinterpret_cast<bool*>(ptr));
                                break;
                            case Param_info::PK_INT:
                                changed |= ImGui::SliderInt(
                                    param.display_name(),
                                    reinterpret_cast<int*>(ptr),
                                    int(param.range_min()),
                                    int(param.range_max()));
                                break;
                            default:
                                assert(false && "Array element type invalid or unhandled.");
                            }
                            ptr += param.array_pitch();
                        }
                        ImGui::Unindent(16.0f);
                    }
                    break;
                    case Param_info::PK_ENUM:
                    {
                        int value = param.data<int>();
                        std::string curr_value;

                        const Enum_type_info* info = param.enum_info();
                        for (size_t i = 0, n = info->values.size(); i < n; ++i)
                        {
                            if (info->values[i].value == value)
                            {
                                curr_value = info->values[i].name;
                                break;
                            }
                        }

                        if (ImGui::BeginCombo(param.display_name(), curr_value.c_str()))
                        {
                            for (size_t i = 0, n = info->values.size(); i < n; ++i)
                            {
                                const std::string& name = info->values[i].name;
                                bool is_selected = (curr_value == name);
                                if (ImGui::Selectable(info->values[i].name.c_str(), is_selected))
                                {
                                    param.data<int>() = info->values[i].value;
                                    changed = true;
                                }
                                if (is_selected)
                                    ImGui::SetItemDefaultFocus();
                            }
                            ImGui::EndCombo();
                        }
                    }
                    break;
                    case Param_info::PK_STRING:
                    {
                        std::vector<char> buf;

                        size_t max_len = constant_table.get_max_length();
                        max_len = max_len > 63 ? max_len + 1 : 64;

                        buf.resize(max_len);

                        // fill the current value
                        unsigned curr_index = param.data<unsigned>();
                        const char* opt = constant_table.get_string(curr_index);
                        strcpy(buf.data(), opt != nullptr ? opt : "");

                        if (ImGui::InputText(
                            param.display_name(),
                            buf.data(), buf.size(),
                            ImGuiInputTextFlags_EnterReturnsTrue))
                        {
                            unsigned id = constant_table.get_id_for_string(buf.data());

                            param.data<unsigned>() = id;
                            changed = true;
                        }
                    }
                    break;
                    case Param_info::PK_TEXTURE:
                        changed |= handle_resource(param, texture_table);
                        break;
                    case Param_info::PK_LIGHT_PROFILE:
                        changed |= handle_resource(param, lp_table);
                        break;
                    case Param_info::PK_BSDF_MEASUREMENT:
                        changed |= handle_resource(param, bm_table);
                        break;
                    case Param_info::PK_UNKNOWN:
                        break;
                    }

                    ImGui::PopID();
                }

                // Spectral rendering controls
                if (options.enable_spectral)
                {
                    ImGui::Separator();
                    ImGui::Dummy(ImVec2(0.0f, 3.0f));
                    ImGui::Text("Spectral Rendering");
                    ImGui::Separator();

                    if (ImGui::SliderFloat(
                        "Min Wavelength (nm)",
                        &rc.spectral.min_wavelength,
                        380.0f,  // UV start
                        780.0f)) // IR end
                    {
                        changed = true;
                        if (rc.spectral.max_wavelength < rc.spectral.min_wavelength) {
                            rc.spectral.max_wavelength = rc.spectral.min_wavelength;
                        }
                    }

                    if (ImGui::SliderFloat(
                        "Max Wavelength (nm)",
                        &rc.spectral.max_wavelength,
                        380.0f,  // UV start
                        780.0f)) // IR end
                    {
                        changed = true;
                        if (rc.spectral.min_wavelength > rc.spectral.max_wavelength) {
                            rc.spectral.min_wavelength = rc.spectral.max_wavelength;
                        }
                    }
                }

                ImGui::PopItemWidth();
                ImGui::End();

                // handle key input events
                if (window_context.key_event && !ImGui::GetIO().WantCaptureMouse)
                {
                    // update environment
                    rc.env.intensity = window_context.env_intensity;

                    // Update light
                    rc.update_light(window_context.omni_phi, window_context.omni_theta, window_context.omni_intensity);
                }

                // handle save screenshot event
                if (window_context.save_sreenshot && !ImGui::GetIO().WantCaptureMouse)
                {
                    save_screenshot(vp_buffers.accum_buffer, window_width, window_height,
                        filename_base + filename_ext, factory, image_api, mdl_impexp_api);

                    if (options.output_auxiliary)
                    {
                        save_screenshot(vp_buffers.albedo_buffer, window_width, window_height,
                            filename_base + "_albedo" + filename_ext, factory, image_api,
                            mdl_impexp_api);
                        save_screenshot(vp_buffers.normal_buffer, window_width, window_height,
                            filename_base + "_normal" + filename_ext, factory, image_api,
                            mdl_impexp_api);
                    }
                }

                // handle mouse input events
                if (window_context.mouse_button - 1 == GLFW_MOUSE_BUTTON_LEFT)
                {
                    // Only accept button press when not hovering GUI window
                    if (window_context.mouse_button_action == GLFW_PRESS &&
                        !ImGui::GetIO().WantCaptureMouse)
                    {
                        window_context.moving = true;
                        glfwGetCursorPos(window, &window_context.move_start_x, &window_context.move_start_y);
                    }
                    else
                    {
                        window_context.moving = false;
                    }
                }

                if (window_context.mouse_wheel_delta && !ImGui::GetIO().WantCaptureMouse)
                {
                    window_context.zoom += window_context.mouse_wheel_delta;
                }

                if (window_context.mouse_event && !ImGui::GetIO().WantCaptureMouse)
                {
                    // Update camera
                    phi -= static_cast<float>(window_context.move_dx) * 0.001f * Constants.PI;
                    theta -= static_cast<float>(window_context.move_dy) * 0.001f * Constants.PI;

                    if (theta < 0.f)
                        theta = 0.f;
                    else if (theta > Constants.PI)
                        theta = Constants.PI;

                    window_context.move_dx = window_context.move_dy = 0.0;

                    rc.update_camera(phi, theta, base_dist, window_context.zoom);
                }

                if (window_context.key_event || window_context.mouse_event || changed)
                    frame_nb = 0;

                // Clear all events
                window_context.key_event = false;
                window_context.mouse_event = false;
                window_context.mouse_wheel_delta = 0;
                window_context.mouse_button = 0;
                window_context.save_sreenshot = false;

                ++frame_nb;

                auto t1 = std::chrono::steady_clock::now();
                state_update_time += t1 - t0;
                t0 = t1;

                // map the buffer, update the image data and un-map afterwards
                // make sure this is as fast as possible
                unsigned char* dst_image_data = gl_display->map();

                if (configure_options.single_threaded)
                {
                    render_scene(rc, frame_nb, &vp_buffers,
                        dst_image_data, 0, window_height, window_width, window_height, 4);
                }
                else
                {
                    // preparing render threads
                    std::vector<std::thread> threads;

                    // window lines per thread
                    size_t lpt = window_height / num_threads + (window_height % num_threads != 0 ? 1 : 0);

                    // launch render threads
                    for (int i = 0; i < num_threads; ++i)
                        threads.push_back(std::thread(render_scene, rc, frame_nb, &vp_buffers,
                            dst_image_data, lpt * i, lpt * (i + 1), window_width, window_height, 4));

                    // wait for threads to finish
                    for (auto& th : threads)
                        if(th.joinable())
                            th.join();
                }

                t1 = std::chrono::steady_clock::now();
                render_time += t1 - t0;
                t0 = t1;

                gl_display->unmap();

                // render the updated image to screen
                gl_display->update_display();

                t1 = std::chrono::steady_clock::now();
                display_time += t1 - t0;

                // Render stats window
                ImGui::SetNextWindowPos(ImVec2(10, 10));
                ImGui::Begin("##notitle", nullptr,
                    ImGuiWindowFlags_NoDecoration |
                    ImGuiWindowFlags_AlwaysAutoResize |
                    ImGuiWindowFlags_NoSavedSettings |
                    ImGuiWindowFlags_NoFocusOnAppearing |
                    ImGuiWindowFlags_NoNav);

                // Update stats only every 0.5s
                ++last_update_frames;
                if (t1 - last_update_time > update_min_interval || last_update_frames == 0)
                {
                    typedef std::chrono::duration<double, std::milli> durationMs;

                    snprintf(stats_text, sizeof(stats_text),
                        "%5.1f fps\n\n"
                        "state update: %8.1f ms\n"
                        "render:       %8.1f ms\n"
                        "display:      %8.1f ms\n",
                        last_update_frames / std::chrono::duration<double>(
                            t1 - last_update_time).count(),
                        (durationMs(state_update_time) / last_update_frames).count(),
                        (durationMs(render_time) / last_update_frames).count(),
                        (durationMs(display_time) / last_update_frames).count());

                    last_update_time = t1;
                    last_update_frames = 0;
                    state_update_time = render_time = display_time =
                        std::chrono::duration<double>::zero();
                }

                ImGui::TextUnformatted(stats_text);
                ImGui::End();

                ImGui::Render();
                ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

                // Swap front and back buffers
                glfwSwapBuffers(window);

            }

            delete gl_display;
            gl_display = nullptr;
            ImGui_ImplOpenGL3_Shutdown();
            ImGui_ImplGlfw_Shutdown();
            ImGui::DestroyContext();
            glfwDestroyWindow(window);
            glfwTerminate();

        }
        // free environment image
        image = nullptr;

        // Uninitialize the render context
        rc.uninit();

        transaction->commit();
    }

    // Shut down the MDL SDK
    if (neuray->shutdown() != 0)
        exit_failure("Failed to shutdown the SDK.");

    // Unload the MDL SDK
    neuray = nullptr;
    if (!mi::examples::mdl::unload())
        exit_failure("Failed to unload the SDK.");

    exit_success();
}

// Convert command line arguments to UTF8 on Windows
COMMANDLINE_TO_UTF8
