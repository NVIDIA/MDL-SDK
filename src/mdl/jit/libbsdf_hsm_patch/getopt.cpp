/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include <cstdlib>
#include <cstring>
#include <cstdio>

#include "getopt.h"

namespace mi {
namespace getopt {

char const *optarg = NULL;
int optind = 0;
int opterr = 1;
int optopt = 0;

static char *next = NULL;

static int handle_long(
    int                 argc,
    char * const        argv[],
    struct option const *longopts,
    char const          *opt,
    int                 *longindex)
{
    char const *e = strchr(opt, '=');
    size_t l = e == NULL ? strlen(opt) : e - opt;

    ++optind;
    for (int i = 0; longopts[i].name != NULL; ++i) {
        struct option const &o = longopts[i];

        if (strncmp(o.name, opt, l) == 0 && o.name[l] == '\0') {
            // found
            if (o.has_arg) {
                if (e != NULL) {
                    optarg = e + 1;
                } else if (optind < argc) {
                    optarg = argv[optind];
                    ++optind;
                } else {
                    if (opterr) {
                        fprintf(stderr, "%s: option '--%s' requires an argument\n",
                            argv[0], opt);
                    }
                    return ':';
                }
            } else {
                if (e != NULL) {
                    // extra argument given
                    if (opterr) {
                        fprintf(stderr, "%s: option ' --%s' does not require an argument\n",
                            argv[0], opt);
                    }
                    return ':';
                }
            }
            if (longindex != NULL)
                *longindex = i;
            if (o.flag != NULL) {
                *o.flag = o.val;
                return 0;
            }
            return o.val;
        }
    }
    if (opterr) {
        fprintf(stderr, "%s: unknown option '-%s'\n", argv[0], opt);
    }

    return '?';
}

int getopt_long(
    int                 argc,
    char * const        argv[],
    const char          *optstring,
    struct option const *longopts,
    int                 *longindex)
{
    if (longindex != NULL)
        *longindex = -1;
    if (argv == NULL || optstring == NULL || longopts == NULL)
        return -1;

    if (next == NULL || *next == '\0') {
        if (optind == 0)
            ++optind;

        if (optind >= argc || argv[optind][0] != '-' || argv[optind][1] == '\0')
            return -1;

        if (argv[optind][1] == '-') {
            if (argv[optind][2] == '\0') {
                // a '--' stops parsing
                ++optind;
                return -1;
            }

            // else a long option
            next = NULL;
            return handle_long(argc, argv, longopts, argv[optind] + 2, longindex);
        }
        next = &argv[optind][1];
        ++optind;
    }

    char option = *next++;

    char const *found = strchr(optstring, option);

    if (found == NULL || option == ':') {
        if (opterr) {
            fprintf(stderr, "%s: unknown option '-%c'\n", argv[0], option);
        }
        return '?';
    }

    if (found[1] == ':') {
        // extra argument expected
        if (*next != '\0') {
            optarg = next;
            next   = NULL;
        } else if (optind < argc) {
            optarg = argv[optind];
            ++optind;
        } else {
            if (opterr) {
                fprintf(stderr, "%s: option '-%c' requires an argument\n", argv[0], option);
            }
            return ':';
        }
    }
    return option;
}


}  // getopt
}  // mi
