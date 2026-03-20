#pragma once

#include "milpcpp/backend.hpp"

// Forward-declare the Xpress opaque handle so that including this header
// does not require the Xpress headers to be on the include path.
// The .cpp file includes <xprs.h> directly.
struct xo_prob_struct;
typedef struct xo_prob_struct* XPRSprob;

namespace milpcpp {

// ─── XpressBackend ────────────────────────────────────────────────────────────
//
// Wraps the Xpress Optimizer C API (libxprs).
//
// Requirements:
//   - XPRESSDIR environment variable set to the Xpress install directory, OR
//     the Xpress shared library on LD_LIBRARY_PATH / PATH.
//   - A valid Xpress licence (xpauth.xpr or XPRS_LICENCE env var).
//
// Thread safety: each XpressBackend owns a single XPRSprob handle.
//   Do not share a backend across threads.

class XpressBackend : public ISolverBackend {
public:
    XpressBackend();
    ~XpressBackend() override;

    // Non-copyable, movable
    XpressBackend(const XpressBackend&)            = delete;
    XpressBackend& operator=(const XpressBackend&) = delete;
    XpressBackend(XpressBackend&&)                 = default;
    XpressBackend& operator=(XpressBackend&&)      = default;

    // ── ISolverBackend interface ──────────────────────────────────────────

    void load_model(const ModelData& data, const SolveOptions& opts) override;
    SolveResult solve()                                              override;

    std::vector<double> get_primal_values()  const override;
    std::vector<double> get_dual_values()    const override;
    std::vector<double> get_reduced_costs()  const override;

    std::string solver_name()    const override { return "Xpress"; }
    std::string solver_version() const override;

    // ── Incremental support ───────────────────────────────────────────────

    bool supports_append_constraints() const override { return true; }
    void append_constraints(const ModelData& data, int32_t from_con) override;

    bool supports_incremental() const override { return true; }

    void update_objective_coefficient(int32_t var, double value,
                                      const ModelData& data,
                                      const SolveOptions& opts) override;

    void update_constraint_rhs(int32_t con, double lo, double hi,
                               const ModelData& data,
                               const SolveOptions& opts) override;

private:
    XPRSprob prob_     = nullptr;
    bool     has_mip_  = false;   // true if any integer/binary variable exists
    int32_t  n_vars_   = 0;
    int32_t  n_cons_   = 0;

    // Apply SolveOptions to the loaded problem.
    void apply_options(const SolveOptions& opts);

    // Apply raw_params map using XPRSsetintcontrol / XPRSsetdblcontrol /
    // XPRSsetstringcontrol (tries each in order).
    void apply_raw_params(const SolveOptions& opts);

    // Throw a std::runtime_error with the last Xpress error message.
    [[noreturn]] void throw_xpress_error(const char* context) const;

    // Check Xpress return code; throw on error.
    void check(int rc, const char* context) const;
};

} // namespace milpcpp
