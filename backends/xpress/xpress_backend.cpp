#include "xpress_backend.hpp"

// Xpress C API header — must be on the include path when building.
// Typically: $XPRESSDIR/include/xprs.h
#include <xprs.h>

#include <cassert>
#include <cmath>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace milpcpp {

// ─── Helpers ─────────────────────────────────────────────────────────────────

// Map our ConstraintSense/range to Xpress row type character.
// Xpress range rows:
//   'L'  activity <= rhs
//   'G'  activity >= rhs
//   'E'  activity == rhs
//   'R'  rhs <= activity <= rhs + rng   (if rng > 0)
//        rhs + rng <= activity <= rhs   (if rng < 0)
//
// We always store lo <= activity <= hi, so:
//   if lo == hi               → 'E', rhs = lo
//   if lo == -inf             → 'L', rhs = hi
//   if hi == +inf             → 'G', rhs = lo
//   otherwise (range)         → 'R', rhs = lo, rng = hi - lo  (always >= 0)

struct XpressRowDesc {
    char   type;
    double rhs;
    double rng;  // only meaningful for 'R' rows
};

static XpressRowDesc make_row_desc(double lo, double hi) {
    const bool lo_inf = (lo == inf::neg);
    const bool hi_inf = (hi == inf::pos);

    if (!lo_inf && !hi_inf && lo == hi) return {'E', lo,  0.0};
    if ( lo_inf && !hi_inf)             return {'L', hi,  0.0};
    if (!lo_inf &&  hi_inf)             return {'G', lo,  0.0};
    // Both finite, lo < hi → range row.
    return {'R', lo, hi - lo};
}

static char to_xpress_vartype(VariableType t) {
    switch (t) {
        case VariableType::Continuous: return 'C';
        case VariableType::Integer:    return 'I';
        case VariableType::Binary:     return 'B';
    }
    return 'C';
}

// ─── Constructor / Destructor ────────────────────────────────────────────────

XpressBackend::XpressBackend() {
    // Initialise the Xpress environment.
    // XPRSinit() is idempotent and thread-safe; it can be called multiple
    // times safely. Pass nullptr to use the XPRESSDIR env variable.
    int rc = XPRSinit(nullptr);
    if (rc != 0) {
        // rc == 32 means "already initialised" — that is fine.
        if (rc != 32)
            throw std::runtime_error("XpressBackend: XPRSinit failed (rc=" +
                                     std::to_string(rc) + "). "
                                     "Check XPRESSDIR and licence.");
    }

    rc = XPRScreateprob(&prob_);
    if (rc != 0 || prob_ == nullptr)
        throw std::runtime_error("XpressBackend: XPRScreateprob failed");
}

XpressBackend::~XpressBackend() {
    if (prob_) {
        XPRSdestroyprob(prob_);
        prob_ = nullptr;
    }
    // We do NOT call XPRSfree() here because multiple backends may share the
    // same process-level Xpress environment. The last backend to be destroyed
    // should call XPRSfree(), but managing that requires a reference count.
    // For simplicity, call XPRSfree() explicitly in main() if needed.
}

// ─── Error handling ───────────────────────────────────────────────────────────

void XpressBackend::throw_xpress_error(const char* context) const {
    char msg[512] = "(could not retrieve error message)";
    if (prob_) XPRSgetlasterror(prob_, msg);
    throw std::runtime_error(std::string("Xpress error in ") + context + ": " + msg);
}

void XpressBackend::check(int rc, const char* context) const {
    if (rc != 0) throw_xpress_error(context);
}

// ─── solver_version ───────────────────────────────────────────────────────────

std::string XpressBackend::solver_version() const {
    int ver = 0;
    XPRSgetintcontrol(prob_, XPRS_VERSION, &ver);
    return std::to_string(ver);
}

// ─── load_model ───────────────────────────────────────────────────────────────

void XpressBackend::load_model(const ModelData& data, const SolveOptions& opts) {
    assert(data.validate());

    n_vars_ = data.n_vars();
    n_cons_ = data.n_constraints();

    // ── Clear any previously loaded problem ──────────────────────────────
    // Destroy the old handle first to avoid leaking solver memory.
    if (prob_) {
        XPRSdestroyprob(prob_);
        prob_ = nullptr;
    }
    check(XPRScreateprob(&prob_), "load_model/recreate");

    // ── Apply options before loading (affects pre-solve behaviour) ────────
    apply_options(opts);

    // ── Determine objective sense ─────────────────────────────────────────
    // Xpress: XPRS_OBJ_MINIMIZE = 1, XPRS_OBJ_MAXIMIZE = -1 (or use the
    // string-based API).  We set it via XPRSchgobjsense.
    int xprs_sense = (data.obj_sense == ObjectiveSense::Minimize)
                         ? XPRS_OBJ_MINIMIZE
                         : XPRS_OBJ_MAXIMIZE;

    // ── Build column (variable) arrays ────────────────────────────────────
    // XPRSaddcols signature:
    //   int XPRSaddcols(XPRSprob, int newcol, int newnz,
    //                   const double obj[], const int start[],
    //                   const int rowind[], const double rowcoef[],
    //                   const double lb[], const double ub[])
    //
    // We add columns without any row coefficients here (newnz=0); the
    // constraint matrix is added via XPRSaddrows below.
    //
    // Xpress needs lb/ub with its own infinity value (1e+30).
    const double xprs_inf = 1e30;

    std::vector<double> lb(n_vars_), ub(n_vars_);
    for (int32_t j = 0; j < n_vars_; ++j) {
        lb[j] = (data.var_lb[j] == inf::neg) ? -xprs_inf : data.var_lb[j];
        ub[j] = (data.var_ub[j] == inf::pos) ?  xprs_inf : data.var_ub[j];
    }

    // start[] for XPRSaddcols with newnz=0: all zeros, size = newcol+1.
    std::vector<int32_t> col_start(n_vars_ + 1, 0);

    check(XPRSaddcols(prob_,
                      n_vars_,
                      0,                          // newnz = 0
                      data.obj_coeff.data(),
                      col_start.data(),
                      nullptr,                    // rowind (no entries)
                      nullptr,                    // rowcoef (no entries)
                      lb.data(),
                      ub.data()),
          "load_model/addcols");

    // ── Set variable types ────────────────────────────────────────────────
    // Only send the integer/binary columns (most problems are mostly continuous).
    std::vector<int32_t> int_indices;
    std::vector<char>    int_types;
    int_indices.reserve(n_vars_);
    int_types.reserve(n_vars_);

    has_mip_ = false;
    for (int32_t j = 0; j < n_vars_; ++j) {
        if (data.var_type[j] != VariableType::Continuous) {
            int_indices.push_back(j);
            int_types.push_back(to_xpress_vartype(data.var_type[j]));
            has_mip_ = true;
        }
    }

    if (!int_indices.empty()) {
        check(XPRSchgcoltype(prob_,
                             static_cast<int>(int_indices.size()),
                             int_indices.data(),
                             int_types.data()),
              "load_model/chgcoltype");
    }

    // ── Add constraints ───────────────────────────────────────────────────
    // XPRSaddrows signature:
    //   int XPRSaddrows(XPRSprob, int newrow, int newnz,
    //                   const char rowtype[], const double rhs[],
    //                   const double rng[],
    //                   const int start[], const int colind[],
    //                   const double rowcoef[])

    if (n_cons_ > 0) {
        std::vector<char>   row_type(n_cons_);
        std::vector<double> row_rhs (n_cons_);
        std::vector<double> row_rng (n_cons_, 0.0);

        for (int32_t i = 0; i < n_cons_; ++i) {
            auto desc   = make_row_desc(data.con_lo[i], data.con_hi[i]);
            row_type[i] = desc.type;
            row_rhs [i] = desc.rhs;
            row_rng [i] = desc.rng;
        }

        // con_term_start has n_cons+1 entries; Xpress wants exactly n_cons.
        // (The last sentinel entry is implicit for Xpress when given nnz.)
        // Note: con_term_start has n_cons+1 entries (standard CSR sentinel).
        // XPRSaddrows's start[] parameter only reads the first n_cons entries;
        // the sentinel value is implicit from the newnz argument. Passing
        // con_term_start.data() is therefore safe and correct.
        check(XPRSaddrows(prob_,
                          n_cons_,
                          data.n_nonzeros(),
                          row_type.data(),
                          row_rhs.data(),
                          row_rng.data(),
                          data.con_term_start.data(),      // size n_cons (not n_cons+1)
                          data.con_var_index.data(),
                          data.con_coefficient.data()),
              "load_model/addrows");
    }

    // ── Set objective sense ────────────────────────────────────────────────
    check(XPRSchgobjsense(prob_, xprs_sense), "load_model/chgobjsense");

    // ── Apply solver-specific raw params ──────────────────────────────────
    apply_raw_params(opts);

    // Store opts for the fallback append path.
    last_opts_ = opts;
    n_cons_    = data.n_constraints();
}


// ─── append_constraints ───────────────────────────────────────────────────────
//
// Push rows [from_con, data.n_constraints()) onto the existing XPRSprob using
// XPRSaddrows — no destroy/recreate of prob_ needed.
// XPRSaddrows expects the start[] array to have exactly newrow entries
// (the sentinel is implicit from newnz); our con_term_start has n_cons+1
// entries so con_term_start[from_con] through con_term_start[from_con+new_rows-1]
// give the first-entry positions of each new row in the global flat arrays.
// Xpress uses absolute column-indices, so no rebasing is needed here —
// the col_indices already refer to the correct columns.

void XpressBackend::append_constraints(const ModelData& data, int32_t from_con) {
    int32_t new_rows = data.n_constraints() - from_con;
    if (new_rows <= 0) return;

    int32_t base_nnz = data.con_term_start[from_con];
    int32_t new_nnz  = data.n_nonzeros() - base_nnz;

    std::vector<char>   row_type(new_rows);
    std::vector<double> row_rhs (new_rows);
    std::vector<double> row_rng (new_rows, 0.0);

    for (int32_t i = 0; i < new_rows; ++i) {
        auto desc         = make_row_desc(data.con_lo[from_con + i],
                                          data.con_hi[from_con + i]);
        row_type[i] = desc.type;
        row_rhs [i] = desc.rhs;
        row_rng [i] = desc.rng;
    }

    // XPRSaddrows start[] needs absolute flat-array offsets of each new row.
    // con_term_start[from_con + i] is exactly that.
    check(XPRSaddrows(prob_,
                      new_rows,
                      new_nnz,
                      row_type.data(),
                      row_rhs.data(),
                      row_rng.data(),
                      data.con_term_start.data() + from_con,   // &start[from_con]
                      data.con_var_index.data()  + base_nnz,   // col indices
                      data.con_coefficient.data()+ base_nnz),  // values
          "append_constraints/addrows");

    n_cons_ = data.n_constraints();
    last_opts_ = last_opts_;   // already stored
}

// ─── apply_options ────────────────────────────────────────────────────────────

void XpressBackend::apply_options(const SolveOptions& opts) {
    if (std::isfinite(opts.time_limit))
        XPRSsetdblcontrol(prob_, XPRS_MAXTIME,      opts.time_limit);

    if (opts.mip_gap_rel > 0.0)
        XPRSsetdblcontrol(prob_, XPRS_MIPRELSTOP,   opts.mip_gap_rel);

    if (opts.threads > 0)
        XPRSsetintcontrol(prob_, XPRS_THREADS,       opts.threads);

    // Verbosity: 0 = silent, 1-5 = increasing detail.
    // Xpress OUTPUTLOG: 0 = no output, 1 = default output.
    XPRSsetintcontrol(prob_, XPRS_OUTPUTLOG, opts.verbosity > 0 ? 1 : 0);
}

// ─── apply_raw_params ─────────────────────────────────────────────────────────

void XpressBackend::apply_raw_params(const SolveOptions& opts) {
    for (const auto& [key, value] : opts.raw_params) {
        // Try integer control first, then double, then string.
        // XPRSsetintcontrol / XPRSsetdblcontrol / XPRSsetstringcontrol
        // accept the control name as a string via the "named" variants.
        int    i_val;
        double d_val;

        // Xpress provides XPRSsetintcontrolname etc. for name-based lookup.
        if (XPRSsetintcontrolname(prob_, key.c_str(),
                                  std::stoi(value)) == 0) continue;
        try { d_val = std::stod(value); } catch (...) { d_val = 0.0; }
        if (XPRSsetdblcontrolname(prob_, key.c_str(), d_val) == 0) continue;
        XPRSsetstringcontrolname(prob_, key.c_str(), value.c_str());
    }
}

// ─── solve ────────────────────────────────────────────────────────────────────

SolveResult XpressBackend::solve() {
    SolveResult result;

    if (has_mip_) {
        // XPRSmipoptimize solves the LP relaxation then the MIP.
        // "" = default flags (can pass "l" to solve LP relaxation only).
        int rc = XPRSmipoptimize(prob_, "");
        if (rc != 0) throw_xpress_error("solve/mipoptimize");

        int mip_status = 0;
        XPRSgetintattrib(prob_, XPRS_MIPSTATUS, &mip_status);

        switch (mip_status) {
            case XPRS_MIP_OPTIMAL:
                result.status = SolveStatus::Optimal;
                break;
            case XPRS_MIP_INFEASIBLE:
                result.status = SolveStatus::Infeasible;
                break;
            case XPRS_MIP_UNBOUNDED:
                result.status = SolveStatus::Unbounded;
                break;
            case XPRS_MIP_SOLUTION:
                // Feasible but not proven optimal (time/node limit hit).
                result.status = SolveStatus::TimeLimitReached;
                break;
            default:
                result.status = SolveStatus::SolverError;
                break;
        }

        if (result.has_solution()) {
            XPRSgetdblattrib(prob_, XPRS_MIPOBJVAL,  &result.objective);
            XPRSgetdblattrib(prob_, XPRS_BESTBOUND,  &result.bound);
            if (result.objective != 0.0)
                result.mip_gap = std::abs(result.objective - result.bound)
                                 / std::abs(result.objective);
        }

        int64_t nodes = 0;
        XPRSgetintattrib(prob_, XPRS_NODES, reinterpret_cast<int*>(&nodes));
        result.node_count = nodes;

    } else {
        // Pure LP.
        int rc = XPRSlpoptimize(prob_, "");
        if (rc != 0) throw_xpress_error("solve/lpoptimize");

        int lp_status = 0;
        XPRSgetintattrib(prob_, XPRS_LPSTATUS, &lp_status);

        switch (lp_status) {
            case XPRS_LP_OPTIMAL:
                result.status = SolveStatus::Optimal;
                break;
            case XPRS_LP_INFEASIBLE:
                result.status = SolveStatus::Infeasible;
                break;
            case XPRS_LP_UNBOUNDED:
                result.status = SolveStatus::Unbounded;
                break;
            default:
                result.status = SolveStatus::SolverError;
                break;
        }

        if (result.has_solution())
            XPRSgetdblattrib(prob_, XPRS_LPOBJVAL, &result.objective);
    }

    return result;
}

// ─── Solution extraction ──────────────────────────────────────────────────────

std::vector<double> XpressBackend::get_primal_values() const {
    std::vector<double> x(n_vars_);

    if (has_mip_) {
        // XPRSgetmipsol(prob, x[], slack[])
        check(XPRSgetmipsol(prob_, x.data(), nullptr), "get_primal_values/mip");
    } else {
        // XPRSgetlpsol(prob, x[], slack[], dual[], redcost[])
        check(XPRSgetlpsol(prob_, x.data(), nullptr, nullptr, nullptr),
              "get_primal_values/lp");
    }

    return x;
}

std::vector<double> XpressBackend::get_dual_values() const {
    if (has_mip_) {
        // Duals are not defined for MIP solutions.
        return {};
    }

    std::vector<double> duals(n_cons_);
    check(XPRSgetlpsol(prob_, nullptr, nullptr, duals.data(), nullptr),
          "get_dual_values");
    return duals;
}

std::vector<double> XpressBackend::get_reduced_costs() const {
    if (has_mip_) return {};

    std::vector<double> rc(n_vars_);
    check(XPRSgetlpsol(prob_, nullptr, nullptr, nullptr, rc.data()),
          "get_reduced_costs");
    return rc;
}

// ─── Incremental updates ──────────────────────────────────────────────────────

void XpressBackend::update_objective_coefficient(int32_t var, double value,
                                                  const ModelData& /*data*/,
                                                  const SolveOptions& /*opts*/)
{
    // XPRSchgobj changes a range of objective coefficients.
    check(XPRSchgobj(prob_, 1, &var, &value), "update_objective_coefficient");
}

void XpressBackend::update_constraint_rhs(int32_t con,
                                           double lo, double hi,
                                           const ModelData& /*data*/,
                                           const SolveOptions& /*opts*/)
{
    auto desc = make_row_desc(lo, hi);

    // Change row type.
    check(XPRSchgrowtype(prob_, 1, &con, &desc.type), "update_constraint_rhs/type");

    // Change RHS.
    check(XPRSchgrhs(prob_, 1, &con, &desc.rhs), "update_constraint_rhs/rhs");

    // Change range value (only meaningful for 'R' rows, but harmless otherwise).
    if (desc.type == 'R')
        check(XPRSchgrhsrange(prob_, 1, &con, &desc.rng),
              "update_constraint_rhs/range");
}

} // namespace milpcpp
