/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"

#include "mdltlc_analysis.h"
#include "mdltlc_compilation_unit.h"

void defined_vars(Expr const *expr, Var_set &def_vars) {
    Defined_vars_visitor visitor(def_vars);
    Const_expr_walker walker(visitor);
    walker.walk(expr);
}

void used_vars(Expr const *expr, Var_set &u_vars) {
    Used_vars_visitor visitor(u_vars);
    Const_expr_walker walker(visitor);
    walker.walk(expr);
}

void lhs_used_vars(Expr const *expr, Var_set &u_vars) {
    Lhs_used_vars_visitor visitor(u_vars);
    Const_expr_walker walker(visitor);
    walker.walk(expr);
}

void Check_attr_types_visitor::visit(Expr_attribute const *expr) {
    Expr_attribute::Expr_attribute_vector const &attrs = expr->get_attributes();
    for (size_t i = 0; i < attrs.size(); i++) {
        Expr_attribute::Expr_attribute_entry const &attr = attrs[i];
        if (is<Type_var>(deref(attr.type))) {
            mi::mdl::string s_msg(m_unit->get_allocator());
            s_msg = "type not determined for attribute: ";
            s_msg += attr.name->get_name();
            m_unit->error(expr->get_location(), s_msg.c_str());
        }
    }
}

void check_attr_types_determined(Compilation_unit *unit, Expr const *expr) {
    Check_attr_types_visitor visitor(unit);
    Const_expr_walker walker(visitor);
    walker.walk(expr);
}

void Check_topdown_attr_visitor::visit(Expr_attribute const *expr) {
    Expr_attribute::Expr_attribute_vector const &attrs = expr->get_attributes();
    if (attrs.size() > 0) {
        m_unit->error(expr->get_location(),
                      "attribute creation not allowed for top-down rulesets");
    }
}

void check_topdown_attrs(Compilation_unit *unit, Expr const *expr) {
    Check_topdown_attr_visitor visitor(unit);
    Const_expr_walker walker(visitor);
    walker.walk(expr);
}

void used_target_materials(Expr const *expr, Var_set &u_vars) {
    Used_target_material_visitor visitor( u_vars);
    Const_expr_walker walker(visitor);
    walker.walk(expr);
}

