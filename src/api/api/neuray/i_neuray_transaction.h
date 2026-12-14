/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/** \file
 ** \brief Header for the NEURAY::ITransaction declaration.
 **/

#ifndef API_API_NEURAY_I_NEURAY_TRANSACTION_H
#define API_API_NEURAY_I_NEURAY_TRANSACTION_H

#include <mi/neuraylib/itransaction.h>

namespace MI {

namespace DB { class Transaction; }

namespace NEURAY {

/// Internal extension of the public mi::neuraylib::ITransaction interface.
///
/// This interface adds one additional method that allows to retrieve the wrapped DB::Transaction
/// pointer without the need to know the implementation class. This interface allows to pass a
/// DB::Transaction pointer around where a mi::neuraylib::ITransaction pointer is expected.
class ITransaction : public
    mi::base::Interface_declare<0xb440b146,0x64a9,0x4d7f,0xbd,0x3c,0x6a,0x68,0x79,0x01,0xd5,0xb5,
                                mi::neuraylib::ITransaction>
{
public:
    /// Returns the wrapped DB::Transaction pointer.
    virtual DB::Transaction* get_db_transaction() const = 0;
};

} // namespace NEURAY

} // namespace MI

#endif // API_API_NEURAY_I_NEURAY_TRANSACTION_H
