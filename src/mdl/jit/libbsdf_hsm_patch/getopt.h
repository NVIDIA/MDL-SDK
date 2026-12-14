/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 ******************************************************************************/
#ifndef GETOPT_H
#define GETOPT_H

namespace mi {
namespace getopt {

enum {
    NO_ARGUMENT       = 0,
    REQUIRED_ARGUMENT = 1
};

struct option {
    char const *name;
    int         has_arg;
    int        *flag;
    int         val;
};

extern char const *optarg;
extern int optind, opterr, optopt;

int getopt_long(
    int                 argc,
    char * const        argv[],
    char const          *optstring,
    struct option const *longopts,
    int                 *longindex);

}  // getopt
}  // mi

#endif
