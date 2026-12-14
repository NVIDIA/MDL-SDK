/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef MDL_COMPILERCORE_LEVENSHTEIN_MATCHER_H
#define MDL_COMPILERCORE_LEVENSHTEIN_MATCHER_H 1

#include <cstddef>

#include "compilercore_allocator.h"
#include "compilercore_cc_conf.h"

namespace mi {
namespace mdl {

/// Helper class to evaluate a set of candidates for finding one with the minimum Levenshtein
/// distance to the searched one. This is the base of all "did you mean" hints.
///
/// A candidate is only accepted if it is similar enough: if more than half of the letters of the
/// longer of the two names were misspelled, ignore the suggestion. So "abc" is no substitute for
/// "def".
///
/// The class does not know the candidates, its user does. The usage is:
/// \code
///   Levenshtein_matcher matcher(alloc, name, name_length, Levenshtein_matcher::AM_ACCEPT_FIRST);
///   for (each candidate) {
///       if (matcher.eval_candidate(candidate_name)) {
///           best = candidate;
///       }
///   }
///   if (matcher.has_match()) {
///       // best is the match
///   }
/// \endcode
///
/// A candidate that has the same name as the searched one has the distance zero and is the best
/// one. It is up to the user to leave it out.
class Levenshtein_matcher {
public:
    /// What to do if several candidates are equally close to the searched name.
    enum Ambiguity {
        AM_ACCEPT_FIRST,  ///< The first of the closest candidates is the match.
        AM_REJECT         ///< There is no match.
    };

    /// Constructor.
    ///
    /// \param alloc       the allocator
    /// \param src         the searched name, NOT copied, must stay valid as long as the matcher
    /// \param src_length  the length of the searched name
    /// \param ambiguity   what to do if several candidates are equally close
    Levenshtein_matcher(
        IAllocator  *alloc,
        char const  *src,
        size_t      src_length,
        Ambiguity   ambiguity);

    /// Evaluate a candidate.
    ///
    /// \param candidate  the name of the candidate, zero terminated
    ///
    /// \return true if this candidate is closer to the searched name than all earlier candidates
    ///         and similar enough, i.e. if it is the best one so far
    bool eval_candidate(char const *candidate);

    /// Returns true if there is a match: the best candidate, see eval_candidate(), is the match,
    /// unless it is not unique and the matcher rejects that.
    bool has_match() const;

private:
    /// Compute the Levenshtein distance of the searched name to a candidate, using the
    /// Wagner-Fischer algorithm.
    ///
    /// \param candidate         the candidate
    /// \param candidate_length  the length of the candidate
    size_t edit_distance(char const *candidate, size_t candidate_length);

private:
    // non copyable
    Levenshtein_matcher(Levenshtein_matcher const &) MDL_DELETED_FUNCTION;
    Levenshtein_matcher &operator=(Levenshtein_matcher const &) MDL_DELETED_FUNCTION;

private:
    /// The searched name.
    char const *m_src;

    /// The length of the searched name.
    size_t m_src_length;

    /// What to do if several candidates are equally close.
    Ambiguity m_ambiguity;

    /// The distance of the best candidate so far, size_t(-1) if there is none.
    size_t m_best_distance;

    /// The number of candidates that have the distance m_best_distance.
    size_t m_best_count;

    /// Two rows of the matrix of the algorithm.
    vector<size_t>::Type m_buffer;
};

}  // mdl
}  // mi

#endif
