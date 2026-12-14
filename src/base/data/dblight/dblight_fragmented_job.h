/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

#ifndef BASE_DATA_DBLIGHT_DBLIGHT_FRAGMENTED_JOB_H
#define BASE_DATA_DBLIGHT_DBLIGHT_FRAGMENTED_JOB_H

#include <base/data/db/i_db_fragmented_job.h>
#include <base/data/thread_pool/i_thread_pool_ijob.h>

#include <boost/intrusive/list.hpp>

namespace MI {

namespace DB { class Fragmented_job; class IExecution_listener; class Transaction; }

namespace DBLIGHT {

namespace bi = boost::intrusive;

/// Adapts DB::Fragmented_job to THREAD_POOL::Fragmented_job.
class Fragmented_job : public THREAD_POOL::Fragmented_job
{
public:
    /// Constructor.
    ///
    /// Note that \p transaction and \p listener might be \c nullptr.
    Fragmented_job(
        DB::Transaction* transaction,
        size_t count,
        DB::Fragmented_job* job,
        DB::IExecution_listener* listener)
      : THREAD_POOL::Fragmented_job( transaction, count),
        m_transaction( transaction),
        m_fragmented_job( job),
        m_listener( listener),
        m_cpu_load( job->get_cpu_load()),
        m_gpu_load( job->get_gpu_load()),
        m_priority( job->get_priority()),
        m_thread_limit( job->get_thread_limit())
    {
    }

    // methods of THREAD_POOL::Fragmented_job

    mi::Float32 get_cpu_load() const final { return m_cpu_load; }

    mi::Float32 get_gpu_load() const final { return m_gpu_load; }

    mi::Sint8 get_priority() const final { return m_priority; }

    size_t get_thread_limit() const final { return m_thread_limit; }

    void execute_fragment(
        DB::Transaction* transaction,
        size_t index,
        size_t count,
        const mi::neuraylib::IJob_execution_context* context) final
    {
        m_fragmented_job->execute_fragment( transaction, index, count, context);
    }

    void job_finished() final;

    /// Expose cancel() of the wrapped job.
    void cancel() { m_fragmented_job->cancel(); }

    /// Hook for Transaction_impl::m_fragmented_jobs.
    bi::list_member_hook<> m_fragmented_jobs_hook;

private:
    DB::Transaction* m_transaction;
    DB::Fragmented_job* m_fragmented_job;
    DB::IExecution_listener* m_listener;
    float m_cpu_load;
    float m_gpu_load;
    mi::Sint8 m_priority;
    size_t m_thread_limit;
};

} // namespace DBLIGHT

} // namespace MI

#endif // BASE_DATA_DBLIGHT_DBLIGHT_FRAGMENTED_JOB_H
