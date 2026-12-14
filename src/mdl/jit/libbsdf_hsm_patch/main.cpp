/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

#include "hsm_adapt.h"
#include "getopt.h"

#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>

#include <llvm/ADT/Twine.h>
#include <llvm/Support/FileSystem.h>
#include <llvm/Support/InitLLVM.h>
#include <llvm/Support/raw_ostream.h>

using namespace libbsdf_hsm;

namespace {

/// CLI mode selected by the first argv token.
enum class Mode {
    None,
    Generate,
    Apply,
    Verify,
    StripCompare
};

/// Long-option indices into \c long_options (must stay in sync).
enum Long_option {
    OPT_BASE = 0,
    OPT_REF4,
    OPT_REF2,
    OPT_REF1,
    OPT_OTHER,
    OPT_FROM_N,
    OPT_TO_N,
    OPT_DUMP_IR,
    OPT_DUMP_FP,
    OPT_MODE,
    OPT_COPYRIGHT_YEAR,
    OPT_HELP
};

/// Current calendar year in local time, used as the default copyright year for
/// generated sources.
///
/// \return Four-digit calendar year (e.g. 2026)
unsigned current_year()
{
    std::time_t const now = std::time(nullptr);
    std::tm tm{};
#if defined(_WIN32)
    localtime_s(&tm, &now);
#else
    localtime_r(&now, &tm);
#endif
    return static_cast<unsigned>(tm.tm_year) + 1900u;
}

/// Command-line driver for libbsdf_hsm_patch.
///
/// Owns the output streams shared by parsing and all subcommands.
class Application
{
public:
    /// Construct a command-line driver.
    ///
    /// \param outs  Normal output stream
    /// \param errs  Error and usage stream
    Application(llvm::raw_ostream &outs, llvm::raw_ostream &errs);

    Application(Application const &) = delete;
    Application &operator=(Application const &) = delete;

    /// Parse and execute one command line.
    ///
    /// \param argc  Argument count
    /// \param argv  Argument vector
    ///
    /// \return Process exit code
    int run(int argc, char **argv);

private:
    /// Print one error line and return false.
    ///
    /// \param message  Error text
    ///
    /// \return false
    bool error(llvm::Twine const &message);

    void print_usage(char const *argv0);
    static bool parse_u(char const *s, unsigned &out);
    bool verify_one(
        char const *base_path,
        unsigned from_n,
        unsigned to_n,
        char const *ref_path,
        Color_mode mode);
    int run_generate_or_verify(
        bool do_emit,
        char const *base_path,
        unsigned from_n,
        char const *ref4,
        char const *ref2,
        char const *ref1,
        char const *out_dir,
        Color_mode mode,
        unsigned copyright_year);
    int run_apply(
        char const *base_path,
        unsigned from_n,
        unsigned to_n,
        char const *out_path,
        char const *dump_ir_path,
        Color_mode mode);
    int run_strip_compare(
        char const *base_path,
        char const *other_path,
        char const *dump_fp_prefix,
        Color_mode mode);

    llvm::raw_ostream &m_outs;
    llvm::raw_ostream &m_errs;
};

Application::Application(llvm::raw_ostream &outs, llvm::raw_ostream &errs)
: m_outs(outs)
, m_errs(errs)
{
}

bool Application::error(llvm::Twine const &message)
{
    m_errs << message << '\n';
    return false;
}

/// Print usage to stderr.
///
/// \param argv0  Program name
void Application::print_usage(char const *argv0)
{
    m_errs
        << "Usage:\n"
        << "  " << argv0
        << " generate --base <hsm8.bc> --from-n 8 --ref4 <hsm4.bc>\n"
        << "           [--ref2 <hsm2.bc>] [--ref1 <hsm1.bc>] -o <outdir>\n"
        << "  " << argv0
        << " apply --base <hsm8.bc> --from-n 8 --to-n <N> -o <out.bc>\n"
        << "           [--dump-ir <intermediate.ll>]\n"
        << "  " << argv0
        << " verify --base <hsm8.bc> --from-n 8 --ref4 <hsm4.bc>\n"
        << "          [--ref2 <hsm2.bc>] [--ref1 <hsm1.bc>]\n"
        << "  " << argv0
        << " strip-compare --base <hsmX.bc> --other <hsmX_debug.bc>\n"
        << "                [--dump-fp <prefix>]\n"
        << "\n"
        << "strip-compare reports whether two modules are the same program\n"
        << "once all metadata is ignored (debug info and TBAA stripped from\n"
        << "both). Use it to check whether a _debug variant collapses onto its\n"
        << "non-debug counterpart. A code mismatch exits non-zero.\n"
        << "--dump-fp <prefix> writes the two fingerprints to <prefix>.base.ll\n"
        << "and <prefix>.other.ll so a mismatch can be diffed.\n"
        << "\n"
        << "Common options:\n"
        << "  --mode <rgb|spectral>  Color build being adapted (default: rgb).\n"
        << "                         'spectral' also recognizes handle-slot\n"
        << "                         arrays of %struct.Spectral_sample_struct.\n"
        << "  --copyright-year <Y>   Year stamped into generated sources\n"
        << "                         (default: current year).\n"
        << "\n"
        << "All generated sources are written only under -o (IntDir/generated).\n";
}

/// Parse an unsigned decimal integer from \p s.
///
/// \param s    Input string
/// \param out  Filled on success
///
/// \return true if the whole string was a valid unsigned value
bool Application::parse_u(char const *s, unsigned &out)
{
    char *end = nullptr;
    unsigned long v = std::strtoul(s, &end, 10);
    if (end == s || *end != '\0' || v > 0xffffffffu) {
        return false;
    }
    out = static_cast<unsigned>(v);
    return true;
}

/// Adapt \p base_path from \p from_n to \p to_n and verify against \p ref_path.
///
/// Base and reference use separate Hsm_adapter instances (distinct LLVMContexts)
/// because they share identified struct names but differ in layout.
///
/// \param base_path  Base bitcode (typically hsm8)
/// \param from_n     Source handle-slot count
/// \param to_n       Target handle-slot count
/// \param ref_path   Clang-built reference bitcode for \p to_n
/// \param mode       Color mode (RGB vs. spectral) for handle-slot detection
///
/// \return true on match
bool Application::verify_one(
    char const *base_path,
    unsigned from_n,
    unsigned to_n,
    char const *ref_path,
    Color_mode mode)
{
    Hsm_adapter base(m_errs, mode);
    Hsm_adapter ref(m_errs, mode);
    if (!base.load_bitcode(base_path) || !ref.load_bitcode(ref_path)) {
        return false;
    }
    if (!base.adapt(to_n, from_n, /*dump_ir_path=*/nullptr)) {
        return false;
    }
    if (!base.verify_matches(ref, to_n)) {
        return false;
    }
    m_outs << "OK: adapted n=" << to_n << " matches " << ref_path << '\n';
    return true;
}

/// Shared implementation of the `generate` and `verify` subcommands.
///
/// Discovers sites against ref4, verifies ref4 / optional ref2 / optional ref1,
/// and when \p do_emit is true writes the applicator sources to \p out_dir.
///
/// \param do_emit    true for generate, false for verify-only
/// \param base_path  Base bitcode path
/// \param from_n     Source handle-slot count
/// \param ref4       Required hsm4 reference path
/// \param ref2       Optional hsm2 reference path; may be nullptr
/// \param ref1       Optional hsm1 reference path; may be nullptr
/// \param out_dir    Output directory; required when \p do_emit is true
/// \param mode       Color mode (RGB vs. spectral) for handle-slot detection
/// \param copyright_year  Year stamped into the generated header's banner
///
/// \return Process exit code (0 on success)
int Application::run_generate_or_verify(
    bool do_emit,
    char const *base_path,
    unsigned from_n,
    char const *ref4,
    char const *ref2,
    char const *ref1,
    char const *out_dir,
    Color_mode mode,
    unsigned copyright_year)
{
    if (base_path == nullptr || ref4 == nullptr) {
        error("--base and --ref4 are required");
        return 1;
    }
    if (do_emit && out_dir == nullptr) {
        error("-o <outdir> is required for generate");
        return 1;
    }

    Hsm_adapter base(m_errs, mode);
    Hsm_adapter ref4_adapter(m_errs, mode);
    if (!base.load_bitcode(base_path) || !ref4_adapter.load_bitcode(ref4)) {
        return 1;
    }

    Adapt_sites sites;
    if (!base.discover_sites(ref4_adapter, from_n, 4, sites)) {
        return 1;
    }
    m_outs << "discovered " << sites.array_fields.size()
           << " array fields, " << sites.bound_icmp_count
           << " handle-bound icmps (from_n=" << from_n << ")\n";

    // Verify ref4 / optional ref2 / ref1 on fresh loads (separate contexts).
    if (!verify_one(base_path, from_n, 4, ref4, mode)) {
        return 1;
    }
    if (ref2 != nullptr && !verify_one(base_path, from_n, 2, ref2, mode)) {
        return 1;
    }
    if (ref1 != nullptr && !verify_one(base_path, from_n, 1, ref1, mode)) {
        return 1;
    }

    if (do_emit) {
        if (!base.emit_adapt_sources(sites, out_dir, copyright_year)) {
            return 1;
        }
        m_outs << "wrote libbsdf_hsm_adapt.h and libbsdf_hsm_adapt.inc to "
               << out_dir << '\n';
    }
    return 0;
}

/// Implement the `apply` subcommand: morph \p base_path to \p to_n and write
/// bitcode to \p out_path.
///
/// \param base_path     Base bitcode path
/// \param from_n        Source handle-slot count
/// \param to_n          Target handle-slot count
/// \param out_path      Destination `.bc` path
/// \param dump_ir_path  Optional IR dump path; may be nullptr
/// \param mode          Color mode (RGB vs. spectral) for handle-slot detection
///
/// \return Process exit code (0 on success)
int Application::run_apply(
    char const *base_path,
    unsigned from_n,
    unsigned to_n,
    char const *out_path,
    char const *dump_ir_path,
    Color_mode mode)
{
    if (base_path == nullptr || out_path == nullptr) {
        error("--base and -o are required for apply");
        return 1;
    }
    Hsm_adapter adapter(m_errs, mode);
    if (!adapter.load_bitcode(base_path)) {
        return 1;
    }
    if (!adapter.adapt(to_n, from_n, dump_ir_path)) {
        return 1;
    }
    if (!adapter.write_bitcode(out_path)) {
        return 1;
    }
    m_outs << "wrote " << out_path << '\n';
    return 0;
}

/// Implement the `strip-compare` subcommand: report whether two modules are the
/// same program once all metadata is ignored.
///
/// Both modules are reduced to their code-only fingerprint (see
/// Hsm_adapter::code_fingerprint): all debug info and TBAA is stripped, so a
/// `-g` build and the same build without `-g` compare equal iff clang emitted
/// identical code for both. This is the empirical check for collapsing the
/// debug/non-debug embedded pair. A mismatch is a hard error (exit 1).
///
/// \param base_path       First module (e.g. the non-debug build)
/// \param other_path      Second module (e.g. the `-g` build)
/// \param dump_fp_prefix  When non-null, write the base/other fingerprints to
///                        `<prefix>.base.ll` / `<prefix>.other.ll` for diffing
/// \param mode            Color mode (irrelevant to the fingerprint; passed through)
///
/// \return Process exit code (0 when the code is identical)
int Application::run_strip_compare(
    char const *base_path,
    char const *other_path,
    char const *dump_fp_prefix,
    Color_mode mode)
{
    if (base_path == nullptr || other_path == nullptr) {
        error("--base and --other are required for strip-compare");
        return 1;
    }

    Hsm_adapter base(m_errs, mode);
    Hsm_adapter other(m_errs, mode);
    if (!base.load_bitcode(base_path) || !other.load_bitcode(other_path)) {
        return 1;
    }

    std::string const base_fp = base.code_fingerprint();
    std::string const other_fp = other.code_fingerprint();
    if (base_fp.empty() || other_fp.empty()) {
        error("strip-compare: failed to fingerprint a module");
        return 1;
    }

    if (dump_fp_prefix != nullptr) {
        auto write_file = [&](llvm::Twine const &path, std::string const &text) {
            std::error_code ec;
            llvm::raw_fd_ostream os(path.str(), ec, llvm::sys::fs::OF_Text);
            if (ec) {
                error("failed to write " + path + ": " + ec.message());
                return;
            }
            os << text;
        };
        write_file(llvm::Twine(dump_fp_prefix) + ".base.ll", base_fp);
        write_file(llvm::Twine(dump_fp_prefix) + ".other.ll", other_fp);
    }

    if (base_fp != other_fp) {
        error(llvm::Twine("MISMATCH: ") + base_path + " and " + other_path +
            " differ in code after stripping metadata (base bytes=" +
            llvm::Twine(base_fp.size()) + ", other bytes=" +
            llvm::Twine(other_fp.size()) + ")");
        return 1;
    }

    m_outs << "OK: " << base_path << " and " << other_path
           << " have identical code (all metadata ignored)\n";
    return 0;
}

int Application::run(int argc, char **argv)
{
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    Mode mode = Mode::None;
    if (std::strcmp(argv[1], "generate") == 0) {
        mode = Mode::Generate;
    } else if (std::strcmp(argv[1], "apply") == 0) {
        mode = Mode::Apply;
    } else if (std::strcmp(argv[1], "verify") == 0) {
        mode = Mode::Verify;
    } else if (std::strcmp(argv[1], "strip-compare") == 0) {
        mode = Mode::StripCompare;
    } else if (std::strcmp(argv[1], "-h") == 0 ||
        std::strcmp(argv[1], "--help") == 0 ||
        std::strcmp(argv[1], "-?") == 0)
    {
        print_usage(argv[0]);
        return 0;
    } else {
        error(llvm::Twine("unknown command: ") + argv[1]);
        print_usage(argv[0]);
        return 1;
    }

    static mi::getopt::option const long_options[] = {
        /* OPT_BASE    */ { "base",    mi::getopt::REQUIRED_ARGUMENT, nullptr, 0 },
        /* OPT_REF4    */ { "ref4",    mi::getopt::REQUIRED_ARGUMENT, nullptr, 0 },
        /* OPT_REF2    */ { "ref2",    mi::getopt::REQUIRED_ARGUMENT, nullptr, 0 },
        /* OPT_REF1    */ { "ref1",    mi::getopt::REQUIRED_ARGUMENT, nullptr, 0 },
        /* OPT_OTHER   */ { "other",   mi::getopt::REQUIRED_ARGUMENT, nullptr, 0 },
        /* OPT_FROM_N  */ { "from-n",  mi::getopt::REQUIRED_ARGUMENT, nullptr, 0 },
        /* OPT_TO_N    */ { "to-n",    mi::getopt::REQUIRED_ARGUMENT, nullptr, 0 },
        /* OPT_DUMP_IR */ { "dump-ir", mi::getopt::REQUIRED_ARGUMENT, nullptr, 0 },
        /* OPT_DUMP_FP */ { "dump-fp", mi::getopt::REQUIRED_ARGUMENT, nullptr, 0 },
        /* OPT_MODE    */ { "mode",    mi::getopt::REQUIRED_ARGUMENT, nullptr, 0 },
        /* OPT_COPYRIGHT_YEAR */ { "copyright-year", mi::getopt::REQUIRED_ARGUMENT, nullptr, 0 },
        /* OPT_HELP    */ { "help",    mi::getopt::NO_ARGUMENT,       nullptr, 'h' },
        { nullptr, 0, nullptr, 0 }
    };

    char const *base_path = nullptr;
    char const *ref4 = nullptr;
    char const *ref2 = nullptr;
    char const *ref1 = nullptr;
    char const *other_path = nullptr;
    char const *out_path = nullptr;
    char const *dump_ir_path = nullptr;
    char const *dump_fp_path = nullptr;
    unsigned from_n = 8;
    unsigned to_n = 0;
    bool have_to_n = false;
    Color_mode color_mode = Color_mode::RGB;
    unsigned copyright_year = current_year();

    // Skip the program name and the mode subcommand.
    mi::getopt::optind = 2;
    mi::getopt::opterr = 0;

    int c = 0;
    int longidx = -1;
    while ((c = mi::getopt::getopt_long(
                argc, argv, "o:h?", long_options, &longidx)) != -1)
    {
        switch (c) {
        case 0:
            switch (longidx) {
            case OPT_BASE:
                base_path = mi::getopt::optarg;
                break;
            case OPT_REF4:
                ref4 = mi::getopt::optarg;
                break;
            case OPT_REF2:
                ref2 = mi::getopt::optarg;
                break;
            case OPT_REF1:
                ref1 = mi::getopt::optarg;
                break;
            case OPT_OTHER:
                other_path = mi::getopt::optarg;
                break;
            case OPT_FROM_N:
                if (!parse_u(mi::getopt::optarg, from_n)) {
                    error("invalid --from-n");
                    return 1;
                }
                break;
            case OPT_TO_N:
                if (!parse_u(mi::getopt::optarg, to_n)) {
                    error("invalid --to-n");
                    return 1;
                }
                have_to_n = true;
                break;
            case OPT_DUMP_IR:
                dump_ir_path = mi::getopt::optarg;
                break;
            case OPT_DUMP_FP:
                dump_fp_path = mi::getopt::optarg;
                break;
            case OPT_MODE:
                if (std::strcmp(mi::getopt::optarg, "rgb") == 0) {
                    color_mode = Color_mode::RGB;
                } else if (std::strcmp(mi::getopt::optarg, "spectral") == 0) {
                    color_mode = Color_mode::SPECTRAL;
                } else {
                    error("invalid --mode (expected 'rgb' or 'spectral')");
                    return 1;
                }
                break;
            case OPT_COPYRIGHT_YEAR:
                if (!parse_u(mi::getopt::optarg, copyright_year) ||
                    copyright_year < 1900u)
                {
                    error("invalid --copyright-year (expected a year >= 1900)");
                    return 1;
                }
                break;
            default:
                error("internal error: unhandled long option");
                return 1;
            }
            break;
        case 'o':
            out_path = mi::getopt::optarg;
            break;
        case 'h':
        case '?':
            if (c == 'h') {
                print_usage(argv[0]);
                return 0;
            }
            // Unknown option or missing argument (opterr is off).
            if (mi::getopt::optopt != 0) {
                char opt_buf[2] = {
                    static_cast<char>(mi::getopt::optopt), '\0' };
                error(llvm::Twine("unknown option -") + opt_buf);
            } else if (mi::getopt::optind > 0 &&
                mi::getopt::optind <= argc)
            {
                error(llvm::Twine("invalid option: ") +
                    argv[mi::getopt::optind - 1]);
            } else {
                error("invalid option");
            }
            print_usage(argv[0]);
            return 1;
        case ':':
            error("option requires an argument");
            print_usage(argv[0]);
            return 1;
        default:
            error("internal error: unhandled option");
            return 1;
        }
    }

    if (mi::getopt::optind < argc) {
        error(llvm::Twine("unexpected argument: ") + argv[mi::getopt::optind]);
        print_usage(argv[0]);
        return 1;
    }

    switch (mode) {
    case Mode::Generate:
        return run_generate_or_verify(
            /*do_emit=*/true, base_path, from_n, ref4, ref2, ref1, out_path,
            color_mode, copyright_year);
    case Mode::Verify:
        return run_generate_or_verify(
            /*do_emit=*/false, base_path, from_n, ref4, ref2, ref1, out_path,
            color_mode, copyright_year);
    case Mode::Apply:
        if (!have_to_n) {
            error("option --to-n is required for apply");
            return 1;
        }
        return run_apply(base_path, from_n, to_n, out_path, dump_ir_path,
            color_mode);
    case Mode::StripCompare:
        return run_strip_compare(base_path, other_path, dump_fp_path, color_mode);
    default:
        return 1;
    }
}

}  // namespace

/// Entry point for libbsdf_hsm_patch.
///
/// \param argc  Argument count
/// \param argv  Argument vector (`generate` / `apply` / `verify` plus flags)
///
/// \return Process exit code
int main(int argc, char **argv)
{
    llvm::InitLLVM init(argc, argv);
    Application application(llvm::outs(), llvm::errs());
    return application.run(argc, argv);
}
