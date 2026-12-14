/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

// examples/mdl_core/shared/example_lightprofile.h
//
// Minimal Type-C IES light-profile loader for MDL Core examples.
// Mirrors the Bsdf_measurement_data pattern: resolve via IEntity_resolver,
// parse the resource manually (libmdl_core has no ILightprofile).
//
// Scope (intentionally smaller than io/scene/lightprofile):
//   - Photometric Type C only (IESNA type code 1). Types B/A print an error.
//   - Linear (Hermite base-1) resampling onto a regular grid.
//   - TILT=NONE only.
//   - Default neuray flags: counter-clockwise sample order.
//
// Output layout matches mi::neuraylib::ILightprofile / SDK df_vulkan:
//   data[phi_index * resolution_theta + theta_index], normalized to max 1,
//   with candela_multiplier = former max and power integrated over the sphere.

#ifndef EXAMPLE_LIGHTPROFILE_H
#define EXAMPLE_LIGHTPROFILE_H

#include <algorithm>
#include <cmath>
#include <cctype>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <mi/base.h>
#include <mi/math/function.h>
#include <mi/mdl/mdl.h>

/// Representation of a light_profile, holding the parsed Type-C IES grid.
class Lightprofile_data
{
public:
    /// Constructor for an invalid light profile.
    Lightprofile_data()
        : m_path()
        , m_resolution_theta(0)
        , m_resolution_phi(0)
        , m_start_theta(0.0f)
        , m_start_phi(0.0f)
        , m_delta_theta(0.0f)
        , m_delta_phi(0.0f)
        , m_candela_multiplier(0.0f)
        , m_power(0.0f)
        , m_valid(false)
    {
    }

    /// Constructor from an MDL IValue_light_profile.
    Lightprofile_data(
        mi::mdl::IValue_light_profile const* lp,
        mi::mdl::IEntity_resolver* resolver)
        : m_path(lp->get_string_value() ? lp->get_string_value() : "")
        , m_resolution_theta(0)
        , m_resolution_phi(0)
        , m_start_theta(0.0f)
        , m_start_phi(0.0f)
        , m_delta_theta(0.0f)
        , m_delta_phi(0.0f)
        , m_candela_multiplier(0.0f)
        , m_power(0.0f)
        , m_valid(false)
    {
        if (!m_path.empty())
            load(resolver);
    }

    bool is_valid() const { return m_valid; }

    char const* get_url() const { return m_path.c_str(); }

    mi::Uint32 get_resolution_theta() const { return m_resolution_theta; }
    mi::Uint32 get_resolution_phi() const { return m_resolution_phi; }

    float get_start_theta() const { return m_start_theta; }
    float get_start_phi() const { return m_start_phi; }
    float get_delta_theta() const { return m_delta_theta; }
    float get_delta_phi() const { return m_delta_phi; }

    /// Maximum candela value before normalization (ILightprofile::get_candela_multiplier /
    /// get_maximum).
    float get_candela_multiplier() const { return m_candela_multiplier; }

    /// Integrated power (ILightprofile::get_power), used by map_lp_resource.
    float get_power() const { return m_power; }

    /// Normalized intensity grid, size resolution_phi * resolution_theta,
    /// layout data[phi * resolution_theta + theta].
    std::vector<float> const& get_data() const { return m_data; }

private:
    typedef float Scalar;

    static constexpr Scalar PI = Scalar(MI_PI);
    static constexpr Scalar TWO_PI = Scalar(2.0 * MI_PI);

    static bool read_all(mi::mdl::IMDL_resource_reader* reader, std::string& out)
    {
        out.clear();
        char buf[4096];
        for (;;) {
            mi::Uint64 n = reader->read(buf, sizeof(buf));
            if (n == 0)
                break;
            out.append(buf, size_t(n));
        }
        return true;
    }

    static void tokenize(std::string const& text, std::vector<std::string>& tokens)
    {
        tokens.clear();
        std::string cur;
        for (char c : text) {
            if (c == ',' || c == ';' || std::isspace(static_cast<unsigned char>(c))) {
                if (!cur.empty()) {
                    tokens.push_back(cur);
                    cur.clear();
                }
            } else {
                cur.push_back(c);
            }
        }
        if (!cur.empty())
            tokens.push_back(cur);
    }

    static bool parse_float(std::string const& s, float& out)
    {
        char* end = nullptr;
        out = std::strtof(s.c_str(), &end);
        return end != s.c_str() && end && *end == '\0';
    }

    static bool parse_uint(std::string const& s, unsigned& out)
    {
        char* end = nullptr;
        unsigned long v = std::strtoul(s.c_str(), &end, 10);
        if (end == s.c_str() || !end || *end != '\0')
            return false;
        out = static_cast<unsigned>(v);
        return true;
    }

    /// Resolve Type-C horizontal symmetries (IESNA 3.18). Candela columns are
    /// vertically reversed into north-pole-first order and scaled by ratio.
    static bool resolve_type_c_symmetry(
        std::vector<Scalar> const& horizontal_deg,
        unsigned nb_vertical,
        Scalar ratio,
        std::vector<std::vector<Scalar> > const& candela_in,
        std::vector<Scalar>& horizontal_rad_out,
        std::vector<std::vector<Scalar> >& candela_out,
        std::string const& path)
    {
        if (horizontal_deg.empty())
            return false;

        Scalar const first = horizontal_deg.front();
        Scalar const last = horizontal_deg.back();
        unsigned const n0 = unsigned(horizontal_deg.size());

        auto push_reversed = [nb_vertical, ratio](
            std::vector<Scalar> const& src,
            std::vector<Scalar>& dst)
        {
            dst.clear();
            dst.reserve(nb_vertical);
            for (unsigned j = 0; j < nb_vertical; ++j)
                dst.push_back(src[nb_vertical - 1 - j] * ratio);
        };

        if (first == 0.f && (last == 360.f || last == 0.f)) {
            // no symmetry
            horizontal_rad_out.resize(n0);
            candela_out.resize(n0);
            for (unsigned i = 0; i < n0; ++i) {
                horizontal_rad_out[i] = mi::math::radians(horizontal_deg[i]);
                push_reversed(candela_in[i], candela_out[i]);
            }
            if (first == 0.f && last == 0.f) {
                // vertical symmetry special case: duplicate at 2*pi
                horizontal_rad_out = { horizontal_rad_out[0], TWO_PI };
                std::vector<Scalar> col = candela_out[0];
                candela_out = { col, col };
            }
            return true;
        }

        if (first == 0.f && last == 180.f) {
            unsigned const n = 2 * n0 - 1;
            horizontal_rad_out.resize(n);
            candela_out.resize(n);
            for (unsigned i = 0; i < n0; ++i) {
                horizontal_rad_out[i] = mi::math::radians(horizontal_deg[i]);
                push_reversed(candela_in[i], candela_out[i]);
            }
            for (unsigned i = n0; i < n; ++i) {
                horizontal_rad_out[i] =
                    TWO_PI - mi::math::radians(horizontal_deg[n - i - 1]);
                push_reversed(candela_in[n - i - 1], candela_out[i]);
            }
            return true;
        }

        if (first == 90.f && last == 270.f) {
            unsigned const n = 2 * n0 - 1;
            horizontal_rad_out.resize(n);
            candela_out.resize(n);
            for (unsigned i = 0; i < n0; ++i) {
                horizontal_rad_out[i] = mi::math::radians(horizontal_deg[i]);
                push_reversed(candela_in[i], candela_out[i]);
            }
            for (unsigned i = n0; i < n; ++i) {
                horizontal_rad_out[i] =
                    Scalar(3.0 * MI_PI) - mi::math::radians(horizontal_deg[n - i - 1]);
                push_reversed(candela_in[n - i - 1], candela_out[i]);
            }
            return true;
        }

        if (first == 0.f && last == 90.f) {
            // 0-90 octant symmetry (used by MDL-1886 IFM IES)
            unsigned const n2 = 2 * n0 - 1;
            unsigned const n4 = 2 * n2 - 1;
            horizontal_rad_out.resize(n4);
            candela_out.resize(n4);
            for (unsigned i = 0; i < n0; ++i) {
                horizontal_rad_out[i] = mi::math::radians(horizontal_deg[i]);
                push_reversed(candela_in[i], candela_out[i]);
            }
            for (unsigned i = n0; i < n2; ++i) {
                horizontal_rad_out[i] =
                    PI - mi::math::radians(horizontal_deg[n2 - i - 1]);
                push_reversed(candela_in[n2 - i - 1], candela_out[i]);
            }
            for (unsigned i = n2; i < n4; ++i) {
                horizontal_rad_out[i] =
                    TWO_PI - horizontal_rad_out[n4 - i - 1];
                candela_out[i] = candela_out[n4 - i - 1];
            }
            return true;
        }

        if (first == 0.f) {
            // Incomplete no-symmetry files: assume full turn and close at 360.
            std::cerr << "warning: Light profile \"" << path
                      << "\" has unusual Type-C horizontal range ["
                      << first << ", " << last
                      << "]; assuming no symmetry and closing at 360 deg.\n";
            horizontal_rad_out.resize(n0 + 1);
            candela_out.resize(n0 + 1);
            for (unsigned i = 0; i < n0; ++i) {
                horizontal_rad_out[i] = mi::math::radians(horizontal_deg[i]);
                push_reversed(candela_in[i], candela_out[i]);
            }
            horizontal_rad_out[n0] = TWO_PI;
            push_reversed(candela_in[0], candela_out[n0]);
            return true;
        }

        std::cerr << "error: Light profile \"" << path
                  << "\": unsupported Type-C horizontal symmetry ["
                  << first << ", " << last << "] deg.\n";
        return false;
    }

    /// Convert IES clockwise ordering to counter-clockwise (neuray default).
    static void horizontal_flip_ccw(
        unsigned nb_vertical,
        std::vector<Scalar>& horizontal,
        std::vector<std::vector<Scalar> >& candela)
    {
        unsigned const n = unsigned(horizontal.size());
        if (n == 0)
            return;

        Scalar const max_angle = horizontal[n - 1];
        Scalar const add = (max_angle > PI) ? TWO_PI : 0.f;

        for (unsigned i = 0, j = n - 1; i < j; ++i, --j) {
            Scalar const swap = horizontal[i];
            horizontal[i] = -horizontal[j] + add;
            horizontal[j] = -swap + add;
        }
        if ((n % 2) == 1)
            horizontal[n / 2] = -horizontal[n / 2] + add;

        for (unsigned i = 0, j = n - 1; i < j; ++i, --j) {
            for (unsigned k = 0; k < nb_vertical; ++k)
                std::swap(candela[i][k], candela[j][k]);
        }
    }

    static void add_boundary(
        std::vector<Scalar>& vertical,
        std::vector<Scalar>& horizontal,
        std::vector<std::vector<Scalar> >& grid)
    {
        unsigned const nv = unsigned(vertical.size());
        unsigned const nh = unsigned(horizontal.size());

        if (nh > 1) {
            Scalar const last = horizontal[nh - 1];
            Scalar const last_m1 = horizontal[nh - 2];
            horizontal.insert(horizontal.begin(), 2.f * horizontal[0] - horizontal[1]);
            horizontal.push_back(2.f * last - last_m1);
        } else if (nh == 1) {
            Scalar a = horizontal[0];
            horizontal = { a - 0.125f, a, a + 0.125f };
        }

        if (nv > 1) {
            Scalar const last = vertical[nv - 1];
            Scalar const last_m1 = vertical[nv - 2];
            vertical.insert(vertical.begin(), 2.f * vertical[0] - vertical[1]);
            vertical.push_back(2.f * last - last_m1);
        } else if (nv == 1) {
            Scalar a = vertical[0];
            vertical = { a - 0.125f, a, a + 0.125f };
        }

        if (nv > 1) {
            for (unsigned i = 0; i < nh; ++i) {
                std::vector<Scalar>& col = grid[i];
                Scalar const last = col[nv - 1];
                Scalar const last_m1 = col[nv - 2];
                col.insert(col.begin(), 2.f * col[0] - col[1]);
                col.push_back(2.f * last - last_m1);
            }
        } else if (nv == 1) {
            for (unsigned i = 0; i < nh; ++i) {
                std::vector<Scalar>& col = grid[i];
                Scalar v = col[0];
                col = { v, v, v };
            }
        }

        // horizontal[] already includes the two new boundary samples.
        Scalar delta = std::fabs(horizontal[nh + 1 - 1] - horizontal[1]);
        while (delta >= TWO_PI)
            delta -= TWO_PI;

        grid.insert(grid.begin(), std::vector<Scalar>(nv + 2, -1.0f));
        grid.emplace_back(nv + 2, -1.0f);

        std::vector<Scalar>& col_left = grid[0];
        std::vector<Scalar>& col_left_plus_two = grid[2];
        std::vector<Scalar>& col_right = grid[nh + 1];
        std::vector<Scalar>& col_right_minus_two = grid[nh - 1];

        if (std::fabs(delta) < 0.0001f) {
            for (unsigned i = 0; i < nv + 2; ++i) {
                col_left[i] = col_right_minus_two[i];
                col_right[i] = col_left_plus_two[i];
            }
        } else {
            std::vector<Scalar>& col_left_plus_one = grid[1];
            std::vector<Scalar>& col_right_minus_one = grid[nh];
            for (unsigned i = 0; i < nv + 2; ++i) {
                col_left[i] = 2.f * col_left_plus_one[i] - col_left_plus_two[i];
                col_right[i] = 2.f * col_right_minus_one[i] - col_right_minus_two[i];
            }
        }
    }

    static void remap_angles(
        std::vector<Scalar>& vertical,
        std::vector<Scalar>& horizontal,
        unsigned vertical_resolution,
        unsigned horizontal_resolution,
        Scalar& theta,
        Scalar& phi,
        Scalar& d_theta,
        Scalar& d_phi)
    {
        theta = vertical[1];
        for (size_t i = 0; i < vertical.size(); ++i)
            vertical[i] -= theta;
        if (theta < 0.0f)
            theta = 0.0f;
        else if (theta > PI)
            theta = PI;
        d_theta = vertical[vertical.size() - 2] / Scalar(vertical_resolution - 1);

        phi = horizontal[1];
        for (size_t i = 0; i < horizontal.size(); ++i)
            horizontal[i] -= phi;
        while (phi >= TWO_PI)
            phi -= TWO_PI;
        while (phi < 0.0f)
            phi += TWO_PI;
        d_phi = horizontal[horizontal.size() - 2] / Scalar(horizontal_resolution - 1);
    }

    static void compute_linear_interpolation(
        std::vector<Scalar> const& vertical,
        std::vector<Scalar> const& horizontal,
        unsigned vertical_resolution,
        unsigned horizontal_resolution,
        std::vector<std::vector<Scalar> > const& candela,
        Scalar d_theta,
        Scalar d_phi,
        std::vector<Scalar>& grid_values)
    {
        unsigned const nv = unsigned(vertical.size());
        unsigned const nh = unsigned(horizontal.size());
        grid_values.assign(size_t(horizontal_resolution) * size_t(vertical_resolution), 0.f);

        unsigned idx = 0;
        unsigned q = 0;
        for (unsigned j = 0; j < horizontal_resolution; ++j) {
            Scalar const t_phi = j * d_phi;
            while (q + 1 < nh && t_phi >= horizontal[q + 1])
                ++q;
            if (q + 1 >= nh)
                q = nh - 2;

            Scalar const denom_h = horizontal[q + 1] - horizontal[q];
            Scalar const t = (denom_h != 0.f) ? (t_phi - horizontal[q]) / denom_h : 0.f;

            unsigned p = 0;
            for (unsigned i = 0; i < vertical_resolution; ++i) {
                Scalar const s_theta = i * d_theta;
                while (p + 1 < nv && s_theta >= vertical[p + 1])
                    ++p;
                if (p + 1 >= nv)
                    p = nv - 2;

                Scalar const denom_v = vertical[p + 1] - vertical[p];
                Scalar const s = (denom_v != 0.f) ? (s_theta - vertical[p]) / denom_v : 0.f;

                std::vector<Scalar> const& c0 = candela[q];
                std::vector<Scalar> const& c1 = candela[q + 1];
                Scalar const u =
                    (1.f - s) * std::max(c0[p], 0.f) + s * std::max(c0[p + 1], 0.f);
                Scalar const v =
                    (1.f - s) * std::max(c1[p], 0.f) + s * std::max(c1[p + 1], 0.f);
                grid_values[idx++] = (1.f - t) * u + t * v;
            }
        }
    }

    static void normalize_and_compute_power(
        std::vector<float>& data,
        unsigned resolution_phi,
        unsigned resolution_theta,
        float start_theta,
        float delta_theta,
        float delta_phi,
        float& candela_multiplier,
        float& power)
    {
        candela_multiplier = 0.0f;
        for (float f : data) {
            if (f > candela_multiplier)
                candela_multiplier = f;
        }
        if (candela_multiplier > 0.0f) {
            float const recipr = 1.0f / candela_multiplier;
            for (float& f : data)
                f *= recipr;
        }

        // Same integration as Lightprofile_impl (io/scene/lightprofile).
        power = 0.0f;
        for (unsigned p = 0; p + 1 < resolution_phi; ++p) {
            float cos_theta0 = std::cos(start_theta);
            size_t offs0 = size_t(p) * resolution_theta;
            size_t offs1 = size_t(p + 1) * resolution_theta;
            for (unsigned t = 0; t + 1 < resolution_theta; ++t, ++offs0, ++offs1) {
                float const cos_theta1 =
                    std::cos(start_theta + float(t + 1) * delta_theta);
                float const mu_theta = cos_theta0 - cos_theta1;
                float const value =
                    data[offs0] + data[offs0 + 1] + data[offs1] + data[offs1 + 1];
                power += value * mu_theta;
                cos_theta0 = cos_theta1;
            }
        }
        power *= candela_multiplier * delta_phi * 0.25f;
    }

    void load(mi::mdl::IEntity_resolver* resolver)
    {
        mi::base::Handle<mi::mdl::IMDL_resource_set> resource_set(
            resolver->resolve_resource_file_name(
                m_path.c_str(),
                /*owner_file_path=*/ nullptr,
                /*owner_name=*/ nullptr,
                /*pos=*/ nullptr,
                /*ctx=*/ nullptr));
        if (!resource_set) {
            std::cerr << "error: Failed to resolve light profile \"" << m_path << "\".\n";
            return;
        }
        if (resource_set->get_udim_mode() != mi::mdl::NO_UDIM || resource_set->get_count() != 1) {
            std::cerr << "error: Light profile \"" << m_path
                      << "\" must resolve to a single non-UDIM file.\n";
            return;
        }

        mi::base::Handle<mi::mdl::IMDL_resource_element const> elem(resource_set->get_element(0));
        if (!elem || elem->get_count() != 1) {
            std::cerr << "error: Light profile \"" << m_path << "\": invalid resource element.\n";
            return;
        }

        mi::base::Handle<mi::mdl::IMDL_resource_reader> reader(elem->open_reader(0));
        if (!reader) {
            std::cerr << "error: Failed to open light profile \"" << m_path << "\".\n";
            return;
        }

        std::string text;
        read_all(reader.get(), text);

        // Drop keyword labels; keep a stream starting at TILT=.
        std::istringstream in(text);
        std::string line;
        bool found_tilt = false;
        std::string rest;
        while (std::getline(in, line)) {
            // trim leading spaces
            size_t p = 0;
            while (p < line.size() && std::isspace(static_cast<unsigned char>(line[p])))
                ++p;
            std::string trimmed = line.substr(p);

            if (!found_tilt) {
                if (trimmed.size() >= 5 &&
                    (trimmed.compare(0, 5, "TILT=") == 0 ||
                     trimmed.compare(0, 5, "tilt=") == 0))
                {
                    found_tilt = true;
                    if (trimmed.size() >= 9 &&
                        (trimmed.compare(5, 4, "NONE") == 0 ||
                         trimmed.compare(5, 4, "none") == 0))
                    {
                        // ok
                    } else {
                        std::cerr << "error: Light profile \"" << m_path
                                  << "\": only TILT=NONE is supported by this example loader"
                                  << " (got \"" << trimmed << "\").\n";
                        return;
                    }
                    // remainder of file after this line
                    rest.assign(
                        std::istreambuf_iterator<char>(in),
                        std::istreambuf_iterator<char>());
                    break;
                }
                // skip version / [LABEL] lines
                continue;
            }
        }
        if (!found_tilt) {
            std::cerr << "error: Light profile \"" << m_path
                      << "\": missing TILT= line.\n";
            return;
        }

        std::vector<std::string> tokens;
        tokenize(rest, tokens);

        // 10 lamp values + 3 additional + angles + candela
        if (tokens.size() < 13) {
            std::cerr << "error: Light profile \"" << m_path
                      << "\": truncated lamp / header data.\n";
            return;
        }

        unsigned nb_vertical = 0;
        unsigned nb_horizontal = 0;
        unsigned photometric_type = 0;
        float candela_file_multiplier = 0.f;
        float ballast_factor = 0.f;
        float ballast_lamp_factor = 0.f;

        if (!parse_uint(tokens[3], nb_vertical) ||
            !parse_uint(tokens[4], nb_horizontal) ||
            !parse_uint(tokens[5], photometric_type) ||
            !parse_float(tokens[2], candela_file_multiplier) ||
            !parse_float(tokens[10], ballast_factor) ||
            !parse_float(tokens[11], ballast_lamp_factor))
        {
            std::cerr << "error: Light profile \"" << m_path
                      << "\": failed to parse lamp header numbers.\n";
            return;
        }

        // IESNA: 1 = Type C, 2 = Type B, 3 = Type A
        if (photometric_type != 1) {
            char const* name =
                (photometric_type == 2) ? "B" :
                (photometric_type == 3) ? "A" : "?";
            std::cerr << "error: Light profile \"" << m_path
                      << "\": photometric type " << photometric_type
                      << " (Type " << name << ") is not supported by this example loader."
                      << " Only Type C (1) is supported.\n";
            return;
        }

        size_t need = 13 + size_t(nb_vertical) + size_t(nb_horizontal)
            + size_t(nb_vertical) * size_t(nb_horizontal);
        if (tokens.size() < need) {
            std::cerr << "error: Light profile \"" << m_path
                      << "\": truncated angle / candela data"
                      << " (have " << tokens.size() << " tokens, need " << need << ").\n";
            return;
        }
        if (nb_vertical < 2 || nb_horizontal < 1) {
            std::cerr << "error: Light profile \"" << m_path
                      << "\": invalid angular resolution "
                      << nb_vertical << " x " << nb_horizontal << ".\n";
            return;
        }

        size_t tok = 13;
        std::vector<Scalar> vertical_deg(nb_vertical);
        std::vector<Scalar> horizontal_deg(nb_horizontal);
        for (unsigned i = 0; i < nb_vertical; ++i) {
            if (!parse_float(tokens[tok++], vertical_deg[i])) {
                std::cerr << "error: Light profile \"" << m_path
                          << "\": bad vertical angle.\n";
                return;
            }
        }
        for (unsigned i = 0; i < nb_horizontal; ++i) {
            if (!parse_float(tokens[tok++], horizontal_deg[i])) {
                std::cerr << "error: Light profile \"" << m_path
                          << "\": bad horizontal angle.\n";
                return;
            }
        }

        std::vector<std::vector<Scalar> > candela_in(nb_horizontal);
        for (unsigned h = 0; h < nb_horizontal; ++h) {
            candela_in[h].resize(nb_vertical);
            for (unsigned v = 0; v < nb_vertical; ++v) {
                if (!parse_float(tokens[tok++], candela_in[h][v])) {
                    std::cerr << "error: Light profile \"" << m_path
                              << "\": bad candela value.\n";
                    return;
                }
            }
        }

        // Type C: theta from north pole; reverse vertical angles into [0, pi].
        std::vector<Scalar> vertical_rad(nb_vertical);
        for (unsigned i = 0; i < nb_vertical; ++i)
            vertical_rad[nb_vertical - 1 - i] =
                PI - mi::math::radians(vertical_deg[i]);

        Scalar ratio = candela_file_multiplier * ballast_factor;
        // Older IES versions multiply ballast lamp factor; apply always — for
        // LM-63-1995+ files the factor is typically 1.
        if (ballast_lamp_factor > 0.0f)
            ratio *= ballast_lamp_factor;

        std::vector<Scalar> horizontal_rad;
        std::vector<std::vector<Scalar> > candela;
        if (!resolve_type_c_symmetry(
                horizontal_deg, nb_vertical, ratio, candela_in,
                horizontal_rad, candela, m_path))
        {
            return;
        }

        horizontal_flip_ccw(nb_vertical, horizontal_rad, candela);

        // Smaller loader: keep native resolution after unfolding (equidistant
        // Type-C grids such as MDL-1886 stay exact; non-equidistant may be coarser
        // than neuray's compute_resolution()).
        unsigned resolution_theta = unsigned(vertical_rad.size());
        unsigned resolution_phi = unsigned(horizontal_rad.size());
        if (resolution_theta < 2 || resolution_phi < 2) {
            std::cerr << "error: Light profile \"" << m_path
                      << "\": grid too small after symmetry expand.\n";
            return;
        }

        add_boundary(vertical_rad, horizontal_rad, candela);

        Scalar start_theta = 0.f;
        Scalar start_phi = 0.f;
        Scalar delta_theta = 0.f;
        Scalar delta_phi = 0.f;
        remap_angles(
            vertical_rad, horizontal_rad,
            resolution_theta, resolution_phi,
            start_theta, start_phi, delta_theta, delta_phi);

        std::vector<Scalar> grid;
        compute_linear_interpolation(
            vertical_rad, horizontal_rad,
            resolution_theta, resolution_phi,
            candela, delta_theta, delta_phi, grid);

        normalize_and_compute_power(
            grid, resolution_phi, resolution_theta,
            start_theta, delta_theta, delta_phi,
            m_candela_multiplier, m_power);

        m_resolution_theta = resolution_theta;
        m_resolution_phi = resolution_phi;
        m_start_theta = start_theta;
        m_start_phi = start_phi;
        m_delta_theta = delta_theta;
        m_delta_phi = delta_phi;
        m_data = std::move(grid);
        m_valid = true;
    }

private:
    std::string        m_path;
    mi::Uint32         m_resolution_theta;
    mi::Uint32         m_resolution_phi;
    float              m_start_theta;
    float              m_start_phi;
    float              m_delta_theta;
    float              m_delta_phi;
    float              m_candela_multiplier;
    float              m_power;
    std::vector<float> m_data;
    bool               m_valid;
};

#endif // EXAMPLE_LIGHTPROFILE_H
