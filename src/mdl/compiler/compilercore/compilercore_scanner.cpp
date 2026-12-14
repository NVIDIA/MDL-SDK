/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"

// include the generated scanner from compilercore_parser.atg
#include "Scanner.cpp"

namespace mi {
namespace mdl {

void Scanner::ReportBufferDecoderError()
{
    errors->Error(line, col + 1, UTF8_DECODER_ERROR, Error_params(arena.get_allocator()));
}

void Scanner::set_comment_handler(IComment_handler *handler)
{
    comment_handler = handler;
}

void Scanner::CommentFound(
    int  pos0,
    int  line0,
    int  col0,
    int  charPos0,
    bool terminatorInComment)
{
    if (comment_handler == NULL) {
        return;
    }

    // MDL has exactly two kinds of comments: a block comment ("/* ... */") contains its
    // terminator, a line comment ("// ...") does not contain its newline.
    Comment::Kind kind = terminatorInComment ? Comment::CK_BLOCK : Comment::CK_LINE;

    int end_offset;
    int end_line;
    int end_column;

    if (terminatorInComment) {
        // 'ch' is the last character of the terminator, it belongs to the comment
        end_offset = pos + 1;
        end_line   = line;
        end_column = col;
    } else {
        // 'ch' is the terminator behind the comment (a newline or the end of the file).
        // Reading a newline already moved line/col to the next line. But such a comment starts
        // and ends in the same line, so its end can be computed from the characters it consists of.
        end_offset = pos;
        end_line   = line0;
        end_column = col0 + (charPos - charPos0) - 1;
    }

    // The comment is part of the text that was read, so it is in the buffer. The text is only
    // valid during the call, see IComment_handler.
    char const *text = buffer->GetText(pos0, end_offset);
    size_t      text_length = size_t(end_offset - pos0);
    if (text == NULL) {
        // cannot happen, but do not hand out a wrong text
        text        = "";
        text_length = 0;
    }

    comment_handler->handle_comment(Comment(
        kind, pos0, end_offset, line0, col0, end_line, end_column, text, text_length));
}

int UTF8Buffer::Read() {
    int ch;
    int pos    = 0;
    bool error = false;

    do {
        ch = Buffer::Read();
        // until we find a utf8 start (0xxxxxxx or 11xxxxxx)
    } while ((ch >= 0x80) && ((ch & 0xC0) != 0xC0) && (ch != EoF));

    if (ch <= 0x7F || ch == EoF) {
        // nothing to do, first 127 chars are the same in ascii and utf8
        // 0xxxxxxx or end of file character
    } else if ((ch & 0xF8) == 0xF0) {
        // 11110xxx 10xxxxxx 10xxxxxx 10xxxxxx
        int c1 = ch & 0x07;

        pos = Buffer::GetPos();
        ch  = Buffer::Read();
        if ((ch & 0xC0) != 0x80) {
            error = true;
        } else {
            int c2 = ch & 0x3F;

            pos = Buffer::GetPos();
            ch = Buffer::Read();
            if ((ch & 0xC0) != 0x80) {
                error = true;
            } else {
                int c3 = ch & 0x3F;

                pos = Buffer::GetPos();
                ch = Buffer::Read();
                error |= (ch & 0xC0) != 0x80;

                int c4 = ch & 0x3F;
                ch = (c1 << 18) | (c2 << 12) | (c3 << 6) | c4;

                // must be U+10000 .. U+10FFFF
                error |= (ch < 0x1000) || (ch > 0x10FFFF);

                // Because surrogate code points are not Unicode scalar values, any UTF-8 byte
                // sequence that would otherwise map to code points U+D800..U+DFFF is illformed
                error |= (0xD800 <= ch) && (ch <= 0xDFFF);
            }
        }
    } else if ((ch & 0xF0) == 0xE0) {
        // 1110xxxx 10xxxxxx 10xxxxxx
        int c1 = ch & 0x0F;

        pos = Buffer::GetPos();
        ch  = Buffer::Read();
        if ((ch & 0xC0) != 0x80) {
            error = true;
        } else {
            int c2 = ch & 0x3F;

            pos = Buffer::GetPos();
            ch  = Buffer::Read();

            error |= (ch & 0xC0) != 0x80;

            int c3 = ch & 0x3F;
            ch = (c1 << 12) | (c2 << 6) | c3;

            // must be U+0800 .. U+FFFF
            error |= ch < 0x0800;

            // Because surrogate code points are not Unicode scalar values, any UTF-8 byte
            // sequence that would otherwise map to code points U+D800..U+DFFF is illformed
            error |= (0xD800 <= ch) && (ch <= 0xDFFF);
        }
    } else if ((ch & 0xE0) == 0xC0) {
        // 110xxxxx 10xxxxxx
        int c1 = ch & 0x1F;

        pos = Buffer::GetPos();
        ch  = Buffer::Read();

        error |= (ch & 0xC0) != 0x80;

        int c2 = ch & 0x3F;
        ch = (c1 << 6) | c2;

        // must be U+0080 .. U+07FF
        error |= ch < 0x80;
    } else {
        // error
        pos = Buffer::GetPos();
        error = true;
    }
    if (error) {
        ch = 0xFFFD;  // replacement character
        Buffer::SetPos(pos);

        owner->ReportBufferDecoderError();
    }
    return ch;
}

} // mdl
} // mi
