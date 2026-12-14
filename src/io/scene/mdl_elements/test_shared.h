/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef IO_SCENE_MDL_ELEMENTS_TEST_SHARED_H
#define IO_SCENE_MDL_ELEMENTS_TEST_SHARED_H

#include <base/system/main/access_module.h>
#include <base/lib/mem/mem.h>
#include <base/lib/log/i_log_module.h>
#include <base/data/db/i_db_database.h>
#include <base/data/db/i_db_transaction.h>
#include <mdl/integration/mdlnr/i_mdlnr.h>

#include <base/data/dblight/i_dblight.h>
#include <io/scene/scene/i_scene_mdl_sdk.h>

namespace MI {

class Unified_database_access
{
public:
    Unified_database_access();
    ~Unified_database_access();
    DB::Database* get_database() { return m_database; }
private:
    DB::Database* m_database;

    SYSTEM::Access_module<LOG::Log_module> m_log_module;
    SYSTEM::Access_module<MDLC::Mdlc_module> m_mdlc_module;
    SYSTEM::Access_module<SCENE::Scene_module> m_scene_module;
};

Unified_database_access::Unified_database_access()
{
    m_log_module.set();
    // For IMDL::is_valid_mdl_identifier() in IType_factory::create_deferred_sized_array().
    m_mdlc_module.set();
    m_database = MI::DBLIGHT::factory(
        /*thread_pool*/ nullptr, /*deserialization_manager*/ nullptr, /*enable_journal*/ false);
    m_scene_module.set();
    m_scene_module->register_db_elements( m_database);
}

Unified_database_access::~Unified_database_access()
{
    m_database->prepare_close();
    m_database->close();
    m_database = nullptr;
}

} // namespace MI

#endif // IO_SCENE_MDL_ELEMENTS_TEST_SHARED_H

