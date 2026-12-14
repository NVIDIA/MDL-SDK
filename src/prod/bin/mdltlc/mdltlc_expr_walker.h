/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef MDLTLC_EXPR_WALKER_H
#define MDLTLC_EXPR_WALKER_H 1

#include "mdltlc_exprs.h"

class Expr_visitor {
public:
    virtual void visit(Expr_invalid *expr) {}
    virtual void visit(Expr_literal *expr) {}
    virtual void visit(Expr_ref *expr) {}
    virtual void visit(Expr_unary *expr) {}
    virtual void visit(Expr_binary *expr) {}
    virtual void visit(Expr_conditional *expr) {}
    virtual void visit(Expr_call *expr) {}
    virtual void visit(Expr_type_annotation *expr) {}
    virtual void visit(Expr_attribute *expr) {}
};

class Const_expr_visitor {
public:
    virtual void visit(Expr_invalid const *expr) {}
    virtual void visit(Expr_literal const *expr) {}
    virtual void visit(Expr_ref const *expr) {}
    virtual void visit(Expr_unary const *expr) {}
    virtual void visit(Expr_binary const *expr) {}
    virtual void visit(Expr_conditional const *expr) {}
    virtual void visit(Expr_call const *expr) {}
    virtual void visit(Expr_type_annotation const *expr) {}
    virtual void visit(Expr_attribute const *expr) {}
};

class Expr_walker {
public:
    Expr_walker(Expr_visitor &visitor)
        : m_visitor(visitor) {}

    void walk(Expr *expr);

private:
    Expr_visitor &m_visitor;
};

class Const_expr_walker {
public:
    Const_expr_walker(Const_expr_visitor &visitor)
        : m_visitor(visitor) {}

    void walk(Expr const *expr);

private:
    Const_expr_visitor &m_visitor;
};


#endif
