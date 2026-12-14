/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"

#include <cstring>

#include "compilercore_levenshtein_matcher.h"

namespace mi {
namespace mdl {

namespace {

/// Return the minimum of three values.
size_t min3(size_t a, size_t b, size_t c)
{
    if (a < b) {
        return a < c ? a : c;
    } else {
        return b < c ? b : c;
    }
}

}  // anonymous

// Constructor.
Levenshtein_matcher::Levenshtein_matcher(
    IAllocator *alloc,
    char const *src,
    size_t     src_length,
    Ambiguity  ambiguity)
: m_src(src)
, m_src_length(src_length)
, m_ambiguity(ambiguity)
, m_best_distance(size_t(-1))
, m_best_count(0)
, m_buffer(alloc)
{
}

// Evaluate a candidate.
bool Levenshtein_matcher::eval_candidate(char const *candidate)
{
    size_t const candidate_length = strlen(candidate);

    // at best we must add/remove this number of characters
    size_t const min_distance = candidate_length > m_src_length ?
        candidate_length - m_src_length : m_src_length - candidate_length;

    // this candidate cannot be as close as the best one so far
    if (min_distance > m_best_distance) {
        return false;
    }

    // limit the possible best match: we do not want that "abc" is a substitute for "def".
    // If more than half of the letters were misspelled, ignore the suggestion.
    size_t const threshold =
        (candidate_length > m_src_length ? candidate_length : m_src_length) >> 1;

    if (min_distance > threshold) {
        return false;
    }

    size_t const distance = edit_distance(candidate, candidate_length);
    if (distance > threshold) {
        return false;
    }

    if (distance < m_best_distance) {
        // found a better match
        m_best_distance = distance;
        m_best_count    = 1;
        return true;
    }

    if (distance == m_best_distance) {
        // as good as the best one
        ++m_best_count;
    }
    return false;
}

// Returns true if there is a match.
bool Levenshtein_matcher::has_match() const
{
    if (m_best_count == 0) {
        return false;
    }
    return m_best_count == 1 || m_ambiguity == AM_ACCEPT_FIRST;
}

// Compute the Levenshtein distance of the searched name to a candidate.
size_t Levenshtein_matcher::edit_distance(char const *candidate, size_t candidate_length)
{
    size_t const s_len = m_src_length;
    char const   *s    = m_src;
    char const   *t    = candidate;
    size_t const t_len = candidate_length;

    // should not happen ...
    if (s_len == 0) {
        return t_len;
    }
    if (t_len == 0) {
        return s_len;
    }

    m_buffer.resize(2 * (s_len + 1));

    // The original alrorithm computes a matrix (t_len + 1) * (s_len + 1)
    // where every (i, j) contains the Levenshtein distance between the
    // prefixes s[0:j] and t[0:i].
    // However, for the computation itself only the previous row and the current
    // row are needed.
    size_t *prev_row = &m_buffer[0];
    size_t *curr_row = &m_buffer[s_len + 1];

    // the distance of any first string (s) to an empty second string (t)
    // (transforming the string of the first i characters of s into
    // the empty string requires i deletions)
    for (size_t i = 0; i < s_len + 1; ++i) {
        prev_row[i] = i;
    }

    // compute other rows
    for (size_t j = 1; j < t_len + 1; ++j) {
        // the distance of any second string to an empty first string
        curr_row[0] = j;

        for (size_t i = 1; i < s_len + 1; ++i) {
            if (s[i - 1] == t[j - 1]) {
                curr_row[i] = prev_row[i - 1]; // no operation required
            } else {
                curr_row[i] = min3(
                    curr_row[i - 1], // a deletion
                    prev_row[i    ], // an insertion
                    prev_row[i - 1]  // a substitution
                ) + 1;
            }
        }

        // switch rows
        size_t *tmp = curr_row;
        curr_row = prev_row;
        prev_row = tmp;
    }

    // the result is in M(t_len, s_len) now, but we have already switched the rows
    return prev_row[s_len];
}

}  // mdl
}  // mi
