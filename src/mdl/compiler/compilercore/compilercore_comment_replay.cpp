/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"

#include "compilercore_comment.h"
#include "compilercore_comment_replay.h"
#include "compilercore_modules.h"

namespace mi {
namespace mdl {

// Get the point where a node begins.
Source_point Source_point::get_start(Position const &position)
{
    return Source_point(position.get_start_line(), position.get_start_column());
}

// Get the point where a node ends.
Source_point Source_point::get_end(Position const &position)
{
    return Source_point(position.get_end_line(), position.get_end_column());
}

// Get the point where a comment begins.
Source_point Source_point::get_start(Comment const &comment)
{
    return Source_point(comment.get_begin_line(), comment.get_begin_column());
}

// Constructor.
Comment_replay::Comment_replay(Module const &module)
: m_module(module)
, m_comment_count(module.get_comment_count())
, m_next_index(0)
{
}

// Check if there are comments that were not handed out yet.
bool Comment_replay::has_pending() const
{
    return m_next_index < m_comment_count;
}

// Look at the next comment without handing it out.
Comment const *Comment_replay::peek_next() const
{
    if (!has_pending()) {
        return NULL;
    }
    return m_module.get_comment(m_next_index);
}

// Hand out the next comment if it begins in front of a point.
Comment const *Comment_replay::take_before(Source_point const &point)
{
    if (!has_pending()) {
        return NULL;
    }

    Comment const *comment = m_module.get_comment(m_next_index);
    if (!Source_point::get_start(*comment).is_before(point)) {
        return NULL;
    }
    ++m_next_index;
    return comment;
}

// Hand out the next comment if it follows a node on the same line.
Comment const *Comment_replay::take_trailing(
    Source_point const &end,
    Source_point const &next_begin)
{
    if (!has_pending() || !end.is_valid()) {
        return NULL;
    }

    Comment const *comment = m_module.get_comment(m_next_index);
    Source_point const begin = Source_point::get_start(*comment);

    if (begin.get_line() != end.get_line() || !end.is_before(begin)) {
        // not behind the node, or not on its last line
        return NULL;
    }
    if (next_begin.is_valid() && next_begin.is_before(begin)) {
        // the comment is behind the next node, it belongs to that node
        return NULL;
    }
    ++m_next_index;
    return comment;
}

// Skip the comments that begin in front of a point.
size_t Comment_replay::skip_before(Source_point const &point)
{
    size_t skipped = 0;
    while (has_pending() &&
        Source_point::get_start(*m_module.get_comment(m_next_index)).is_before(point))
    {
        ++m_next_index;
        ++skipped;
    }
    return skipped;
}

// Hand out the next comment, whatever its position is.
Comment const *Comment_replay::take_next()
{
    if (!has_pending()) {
        return NULL;
    }

    Comment const *comment = m_module.get_comment(m_next_index);
    ++m_next_index;
    return comment;
}

}  // mdl
}  // mi
