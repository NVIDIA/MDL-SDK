/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"

#include "mdltlc_expr_walker.h"

void Expr_walker::walk(Expr *expr) {
    switch (expr->get_kind()) {
    case Expr::EK_INVALID:
    {
        Expr_invalid *e = cast<Expr_invalid>(expr);
        m_visitor.visit(e);
        break;
    }

    case Expr::EK_LITERAL:
    {
        Expr_literal *e = cast<Expr_literal>(expr);
        m_visitor.visit(e);
        break;
    }

    case Expr::EK_REFERENCE:
    {
        Expr_ref *e = cast<Expr_ref>(expr);
        m_visitor.visit(e);
        break;
    }

    case Expr::EK_TYPE_ANNOTATION:
    {
        Expr_type_annotation *e = cast<Expr_type_annotation>(expr);
        m_visitor.visit(e);

        walk(e->get_argument());
        break;
    }

    case Expr::EK_BINARY:
    {
        Expr_binary *e = cast<Expr_binary>(expr);
        m_visitor.visit(e);

        walk(e->get_left_argument());
        walk(e->get_right_argument());
        break;
    }

    case Expr::EK_UNARY:
    {
        Expr_unary *e = cast<Expr_unary>(expr);
        m_visitor.visit(e);

        walk(e->get_argument());
        break;
    }

    case Expr::EK_CONDITIONAL:
    {
        Expr_conditional *e = cast<Expr_conditional>(expr);
        m_visitor.visit(e);

        walk(e->get_condition());
        walk(e->get_true());
        walk(e->get_false());
        break;
    }

    case Expr::EK_CALL:
    {
        Expr_call *e = cast<Expr_call>(expr);
        m_visitor.visit(e);

        // Not going down the callee, because it is always a reference.

        for (int i = 0; i < e->get_argument_count(); i++) {
            walk(e->get_argument(i));
        }
        break;
    }

    case Expr::EK_ATTRIBUTE:
    {
        Expr_attribute *e = cast<Expr_attribute>(expr);
        m_visitor.visit(e);

        walk(e->get_argument());

        Expr_attribute::Expr_attribute_vector &attrs = e->get_attributes();
        for (size_t i = 0; i < attrs.size(); i++) {
            Expr_attribute::Expr_attribute_entry &attr = attrs[i];
            if (attr.expr)
                walk(attr.expr);
        }
        break;
    }
    }
}

void Const_expr_walker::walk(Expr const *expr) {
    switch (expr->get_kind()) {
    case Expr::EK_INVALID:
    {
        Expr_invalid const *e = cast<Expr_invalid>(expr);
        m_visitor.visit(e);
        break;
    }

    case Expr::EK_LITERAL:
    {
        Expr_literal const *e = cast<Expr_literal>(expr);
        m_visitor.visit(e);
        break;
    }

    case Expr::EK_REFERENCE:
    {
        Expr_ref const *e = cast<Expr_ref>(expr);
        m_visitor.visit(e);
        break;
    }

    case Expr::EK_TYPE_ANNOTATION:
    {
        Expr_type_annotation const *e = cast<Expr_type_annotation>(expr);
        m_visitor.visit(e);

        walk(e->get_argument());
        break;
    }

    case Expr::EK_BINARY:
    {
        Expr_binary const *e = cast<Expr_binary>(expr);
        m_visitor.visit(e);

        walk(e->get_left_argument());
        walk(e->get_right_argument());
        break;
    }

    case Expr::EK_UNARY:
    {
        Expr_unary const *e = cast<Expr_unary>(expr);
        m_visitor.visit(e);

        walk(e->get_argument());
        break;
    }

    case Expr::EK_CONDITIONAL:
    {
        Expr_conditional const *e = cast<Expr_conditional>(expr);
        m_visitor.visit(e);

        walk(e->get_condition());
        walk(e->get_true());
        walk(e->get_false());
        break;
    }

    case Expr::EK_CALL:
    {
        Expr_call const *e = cast<Expr_call>(expr);
        m_visitor.visit(e);

        // Not going down the callee, because it is always a reference.

        for (int i = 0; i < e->get_argument_count(); i++) {
            walk(e->get_argument(i));
        }
        break;
    }

    case Expr::EK_ATTRIBUTE:
    {
        Expr_attribute const *e = cast<Expr_attribute>(expr);
        m_visitor.visit(e);

        walk(e->get_argument());

        Expr_attribute::Expr_attribute_vector const &attrs = e->get_attributes();
        for (size_t i = 0; i < attrs.size(); i++) {
            Expr_attribute::Expr_attribute_entry const &attr = attrs[i];
            if (attr.expr) {
                walk(attr.expr);
            }
        }
        break;
    }
    }
}

