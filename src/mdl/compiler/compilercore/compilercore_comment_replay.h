/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef MDL_COMPILERCORE_COMMENT_REPLAY_H
#define MDL_COMPILERCORE_COMMENT_REPLAY_H 1

#include <cstddef>

#include "compilercore_cc_conf.h"

namespace mi {
namespace mdl {

class Comment;
class Module;
class Position;

/// A point of the source text, given by a line and a column (both 1-based, like the positions of
/// the AST nodes and of the comments).
///
/// A point with line 0 is invalid: it does not exist in the source text, as the nodes that were
/// added by the compiler have no position.
///
/// A point is a small value that is passed around, so it can be copied.
class Source_point {
public:
    /// Constructor.
    ///
    /// \param line    the line of the point, 0 for an invalid point
    /// \param column  the column of the point
    Source_point(
        int line,
        int column)
    : m_line(line)
    , m_column(column)
    {
    }

    /// Get the point where a node begins (its first character).
    ///
    /// \param position  the position of the node, a position without a line gives an invalid point
    static Source_point get_start(Position const &position);

    /// Get the point where a node ends (its last character).
    ///
    /// \param position  the position of the node, a position without a line gives an invalid point
    static Source_point get_end(Position const &position);

    /// Get the point where a comment begins (its first character).
    ///
    /// \param comment  the comment
    static Source_point get_start(Comment const &comment);

    /// Get the line of the point.
    int get_line() const { return m_line; }

    /// Get the column of the point.
    int get_column() const { return m_column; }

    /// Check if the point is a point of the source text.
    bool is_valid() const { return m_line > 0; }

    /// Check if this point is in front of another one.
    ///
    /// \param other  the other point
    bool is_before(Source_point const &other) const
    {
        if (m_line != other.m_line) {
            return m_line < other.m_line;
        }
        return m_column < other.m_column;
    }

private:
    int m_line;
    int m_column;
};

/// Hands out the comments of a module again, in the order of the source text, to a client that
/// writes the module as text and wants to put every comment at the place where it was.
///
/// The comments of a module are not part of its AST. A printer that goes through the AST in
/// source order asks the replay at the places where it can start a new line (before a declaration,
/// before a member of a struct, ...): which comments are in front of this node, which comment
/// follows the node on the same line, which comments are left in front of the end of the
/// enclosing node. A comment is handed out at most once, in the order of the source text. A
/// comment that is inside a node, where the printer has no place for it, is skipped, see
/// skip_before().
///
/// Only the comments that the module has are used, see Module::has_comments().
class Comment_replay {
public:
    /// Constructor.
    ///
    /// \param module  the module whose comments are handed out, must stay alive
    explicit Comment_replay(Module const &module);

    // Not copyable, the replay has a state.
    Comment_replay(Comment_replay const &) = delete;
    // Not assignable.
    Comment_replay &operator=(Comment_replay const &) = delete;

    /// Check if there are comments that were not handed out yet.
    bool has_pending() const;

    /// Look at the next comment without handing it out.
    ///
    /// \return the comment, NULL if there is none
    Comment const *peek_next() const;

    /// Hand out the next comment if it begins in front of a point.
    ///
    /// \param point  the point, an invalid point is in front of nothing
    ///
    /// \return the comment, NULL if the next comment does not begin in front of the point or if
    ///         there is none
    Comment const *take_before(Source_point const &point);

    /// Hand out the next comment if it follows a node on the same line.
    ///
    /// The comment follows the node if it begins behind the end of the node, on the line where
    /// the node ends, and in front of the begin of the next node, if that is on this line.
    ///
    /// \param end         the end of the node (its last character), an invalid point has no
    ///                    trailing comment
    /// \param next_begin  the begin of the node that follows the node, or an invalid point if
    ///                    there is none
    ///
    /// \return the comment, NULL if the next comment is no trailing comment of the node
    Comment const *take_trailing(
        Source_point const &end,
        Source_point const &next_begin);

    /// Skip the comments that begin in front of a point: they are not handed out.
    ///
    /// The client uses this for the comments that are inside a node, when it has no place for them
    /// (for example inside an expression, which it may print in another form than the source has).
    /// Printing them at some other place would be worse than not printing them: a comment inside
    /// an expression is often bound to the expression next to it, like the "/*count=*/" in
    /// "f(/*count=*/ 3)", and at another place it says something wrong. The comments are not
    /// lost, the module still has them.
    ///
    /// \param point  the point, an invalid point is in front of nothing
    ///
    /// \return the number of comments that were skipped
    size_t skip_before(Source_point const &point);

    /// Hand out the next comment, whatever its position is.
    ///
    /// \return the comment, NULL if all comments were handed out
    Comment const *take_next();

private:
    /// The module whose comments are handed out.
    Module const &m_module;

    /// The number of comments of the module.
    size_t const m_comment_count;

    /// The index of the next comment that is handed out.
    size_t m_next_index;
};

}  // mdl
}  // mi

#endif
