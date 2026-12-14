/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/
/** \file
 ** \brief
 **/

#ifndef BASE_HAL_CUDA_DEVICE_ID_H
#define BASE_HAL_CUDA_DEVICE_ID_H


namespace MI {
namespace CUDA {


/** \brief A Physical CUDA device ID.

 The purpose of this class is to avoid confusion between device indices
 and physical IDs.
 */
class Device_id
{
public:
    static const int INVALID = -42;
    static const int CPU = -1;

    Device_id() = default;
    explicit Device_id(int id) : m_id(id) {}
    int get_id() const { return m_id; }
    bool operator==(const Device_id& o) const { return m_id == o.m_id; }
    bool operator!=(const Device_id& o) const { return m_id != o.m_id; }
    bool operator<(const Device_id& o) const { return m_id < o.m_id; }
    bool is_valid() const { return INVALID != m_id; }
    bool is_cpu() const { return CPU == m_id; }
    bool is_cuda_device() const { return m_id >= 0; }

    /// IDs for other uses, valid but neither CPU nor a CUDA device.
    bool is_other() const { return is_valid() && !(is_cpu() || is_cuda_device()); }

    static Device_id cpu() { return Device_id{CPU}; }
private:
    int m_id = INVALID;
};


}}


#endif //BASE_HAL_CUDA_DEVICE_ID_H
