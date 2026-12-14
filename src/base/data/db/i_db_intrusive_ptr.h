/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

#ifndef BASE_DATA_DB_I_DB_INTRUSIVE_PTR_H
#define BASE_DATA_DB_I_DB_INTRUSIVE_PTR_H

#include <boost/intrusive_ptr.hpp>

namespace MI {

namespace DB {

class Info;
class Transaction;

/// Intrusive pointer for Info.
using Info_ptr = boost::intrusive_ptr<Info>;

/// Intrusive pointer for Transaction.
using Transaction_ptr = boost::intrusive_ptr<Transaction>;

} // namespace DB

} // namespace MI

#endif // BASE_DATA_DB_I_DB_INTRUSIVE_PTR_H
