/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 ******************************************************************************/
#pragma once

#include <mi/mdl_sdk.h>

namespace i18n
{
    // A base class to gather information about annotations when traversing MDL elements
    class Traversal_context
    {
    public:
        virtual void push_annotation(const char* name, const char* value, const char* note = NULL)
        {}
        virtual void push_qualified_name(const char* name)
        {}
        virtual void pop_qualified_name()
        {}
        virtual const char* top_qualified_name() const
        {
            return NULL;
        }
    };

    // A helper class to traverse MDL elements
    class Annotation_traversal
    {
        mi::base::Handle<mi::neuraylib::ITransaction> m_transaction;
        Traversal_context * m_context;
    public:
        Annotation_traversal(mi::neuraylib::ITransaction * transaction)
            : m_transaction(mi::base::make_handle_dup(transaction))
            , m_context(NULL)
        {}
        void set_context(Traversal_context * context)
        {
            m_context = context;
        }
        void handle_module(const mi::neuraylib::IModule* module);
        void handle_material_definition(const mi::neuraylib::IFunction_definition* o);
        void handle_function_definition(const mi::neuraylib::IFunction_definition* o);
        void handle_annotation_block(const mi::neuraylib::IAnnotation_block* ablock);
        void handle_annotation_list(const mi::neuraylib::IAnnotation_list* o);
        void handle_annotation(const mi::neuraylib::IAnnotation* anno);
        void handle_type(const mi::neuraylib::IType* o, const char * name);

    };

} // namespace i18n
