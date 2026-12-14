/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/
/// \file condition_checker.h
/// \brief Helper functions to check certain distill conditions (test mode only)

#pragma once

#include <string>

/// Reads distilling material marker from test material file
///
/// \param path             The path to the material
///
/// \param material_name    The material to be distilled
///
/// \return                 The material marker
///
std::string get_distill_marker(const char *path, const char *material_name);


/// Check if distill success target name appears in distilled material
///
/// \param path             The dumped distilled material file
///
/// \param distill_marker   The expected distill material name
///
/// \return        true if the marker is found is defined, false if not
///
bool check_distilled_material(const char *file, const char *distill_marker);

/// Empties an ruid file if it exists
///
/// \param path   The path to the rule_matches.txt file
///
void init_ruid_file(std::string path);
