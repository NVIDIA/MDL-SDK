/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/
/// \file
/// \brief Block guard for locks.
///

#ifndef BASE_HAL_THREAD_I_THREAD_BLOCK_H
#define BASE_HAL_THREAD_I_THREAD_BLOCK_H

#ifndef NULL
#define NULL (0)
#endif

namespace MI {

namespace THREAD {

/// This class uses the guard pattern to acquire a lock within the scope of its lifetime.
/// The class is templated to work on either Lock, Shared_lock, or Spin_lock.
template<typename T>
class Block
{
public:

    explicit Block(T& lock);

    // Can be constructed with NULL to delay setting the lock.
    explicit Block(T* lock = NULL);

    ~Block();

    // Replace the lock held by this block (first unlocks the current lock).
    // Calling with NULL is the same as calling release().
    //
    // This method does nothing if the passed lock is already acquired by this class.
    void set(T* lock);

    // Release the lock prematurely
    void release();

    // Tries to acquire the lock, returns whether success. If success, unlocking happens in
    // destructor as usual.
    //
    // This method does nothing if the passed lock is already acquired by this class.
    bool try_set(T* lock);

    // Returns the lock currently owned by this block.
    T* get_lock() const;

private:

    // Disallow copy
    Block(const Block&);
    Block& operator=(const Block&);

    T* m_lock;
};

template<typename T>
inline Block<T>::Block(T& lock)
: m_lock(&lock)
{
    m_lock->lock();
}

template<typename T>
inline Block<T>::Block(T* lock)
: m_lock(lock)
{
    if(m_lock != NULL)
        m_lock->lock();
}

template<typename T>
inline Block<T>::~Block()
{
    if(m_lock != NULL)
        m_lock->unlock();
}

template<typename T>
inline void Block<T>::set(T* lock)
{
    if(m_lock == lock)
        return;

    // Unlock current lock
    if(m_lock != NULL)
        m_lock->unlock();

    // Acquire new lock
    m_lock = lock;
    if(m_lock != NULL)
        m_lock->lock();
}

template<typename T>
inline void Block<T>::release()
{
    if(m_lock != NULL)
    {
        m_lock->unlock();
        m_lock = NULL;
    }
}

template<typename T>
inline bool Block<T>::try_set(T* lock)
{
    if(m_lock == lock)
        return true;

    release();
    if(lock && lock->try_lock())
    {
        m_lock = lock;
        return true;
    }
    else
    {
        return false;
    }
}

template<typename T>
inline T* Block<T>::get_lock() const
{
    return m_lock;
}

}
}

#endif
