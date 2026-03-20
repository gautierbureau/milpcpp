#include "highs_backend.hpp"

// HiGHS C++ API — on the include path via CMake target highs::highs
#include "Highs.h"
#include "lp_data/HConst.h"   // HighsVarType, HighsModelStatus, ObjSense, MatrixFormat

#include <cassert>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace milpcpp {

// ─── Helpers ─────────────────────────────────────────────────────────────────

static ObjSense to_highs_sense(ObjectiveSense s) {
    return (s == ObjectiveSense::Minimize) ? ObjSense::kMinimize : ObjSense::kMaximize;
}

// Build a HighsInt integrality array from our VariableType vector.
// passModel's integrality parameter expects HighsInt values equal to the
// underlying value of HighsVarType (kContinuous=0, kInteger=1).
// Binary variables are treated as integer with bounds [0,1] — HiGHS does
// not have a separate binary type in the integrality array.
static std::vector<HighsInt> make_integrality(const std::vector<VariableType>& types) {
    std::vector<HighsInt> out;
    out.reserve(types.size());
    for (auto t : types) {
        switch (t) {
            case VariableType::Integer:
            case VariableType::Binary:
                out.push_back(static_cast<HighsInt>(HighsVarType::kInteger));
                break;
            default:
                out.push_back(static_cast<HighsInt>(HighsVarType::kContinuous));
                break;
        }
    }
    return out;
}

static bool any_integer(const std::vector<VariableType>& types) {
    for (auto t : types)
        if (t != VariableType::Continuous) return true;
    return false;
}

// ─── Constructor / Destructor ────────────────────────────────────────────────

HiGHSBackend::HiGHSBackend()
    : highs_(new Highs())
{
    // Silence all HiGHS output by default; the user can re-enable via
    // SolveOptions::verbosity or raw_params["output_flag"] = "true".
    highs_->setOptionValue("output_flag", false);
}

HiGHSBackend::~HiGHSBackend() {
    delete highs_;
}

// ─── solver_version ───────────────────────────────────────────────────────────

std::string HiGHSBackend::solver_version() const {
    return std::to_string(HIGHS_VERSION_MAJOR) + "." +
           std::to_string(HIGHS_VERSION_MINOR) + "." +
           std::to_string(HIGHS_VERSION_PATCH);
}

// ─── load_model ───────────────────────────────────────────────────────────────

void HiGHSBackend::load_model(const ModelData& data, const SolveOptions& opts) {
    assert(data.validate());

    n_vars_ = data.n_vars();
    n_cons_ = data.n_constraints();
    has_mip_ = any_integer(data.var_type);

    // Reset the HiGHS instance so we start clean on repeated solves.
    highs_->clear();
    highs_->setOptionValue("output_flag", opts.verbosity > 0);

    // ── Apply portable options ────────────────────────────────────────────

    if (std::isfinite(opts.time_limit))
        highs_->setOptionValue("time_limit", opts.time_limit);

    if (opts.mip_gap_rel > 0.0)
        highs_->setOptionValue("mip_rel_gap", opts.mip_gap_rel);

    if (opts.threads > 0)
        highs_->setOptionValue("threads", opts.threads);

    // ── Apply raw solver-specific params ─────────────────────────────────
    // HiGHS accepts bool, int, double, and string options all via the same
    // setOptionValue overload set. We try them in order.

    for (const auto& [key, val] : opts.raw_params) {
        // Try bool ("true"/"false"), then integer, then double, then string.
        if (val == "true"  || val == "True"  || val == "TRUE")  {
            highs_->setOptionValue(key, true);  continue;
        }
        if (val == "false" || val == "False" || val == "FALSE") {
            highs_->setOptionValue(key, false); continue;
        }
        try {
            std::size_t pos;
            long long i = std::stoll(val, &pos);
            if (pos == val.size()) {
                highs_->setOptionValue(key, static_cast<HighsInt>(i));
                continue;
            }
        } catch (...) {}
        try {
            std::size_t pos;
            double d = std::stod(val, &pos);
            if (pos == val.size()) {
                highs_->setOptionValue(key, d);
                continue;
            }
        } catch (...) {}
        highs_->setOptionValue(key, val);
    }

    // ── Build variable bounds, clamping our ±inf to kHighsInf ────────────

    std::vector<double> lb(n_vars_), ub(n_vars_);
    for (int32_t j = 0; j < n_vars_; ++j) {
        lb[j] = (data.var_lb[j] <= inf::neg) ? -kHighsInf : data.var_lb[j];
        ub[j] = (data.var_ub[j] >= inf::pos) ?  kHighsInf : data.var_ub[j];
    }

    // ── Build constraint bounds ───────────────────────────────────────────

    std::vector<double> row_lo(n_cons_), row_hi(n_cons_);
    for (int32_t i = 0; i < n_cons_; ++i) {
        row_lo[i] = (data.con_lo[i] <= inf::neg) ? -kHighsInf : data.con_lo[i];
        row_hi[i] = (data.con_hi[i] >= inf::pos) ?  kHighsInf : data.con_hi[i];
    }

    // ── Transpose CSR → CSC (HiGHS passModel wants column-wise format) ───

    auto csc = data.to_csc();

    // ── Build integrality array (nullptr for pure LP) ─────────────────────

    std::vector<HighsInt> integrality;
    const HighsInt* integrality_ptr = nullptr;
    if (has_mip_) {
        integrality     = make_integrality(data.var_type);
        integrality_ptr = integrality.data();
    }

    // ── Pass the complete model in one shot ───────────────────────────────
    //
    // Signature (LP overload with optional integrality):
    //   passModel(num_col, num_row, num_nz,
    //             a_format, sense, offset,
    //             col_cost, col_lower, col_upper,
    //             row_lower, row_upper,
    //             a_start, a_index, a_value,
    //             integrality = nullptr)

    HighsStatus status = highs_->passModel(
        n_vars_,
        n_cons_,
        data.n_nonzeros(),
        static_cast<HighsInt>(MatrixFormat::kColwise),
        static_cast<HighsInt>(to_highs_sense(data.obj_sense)),
        0.0,                              // objective offset
        data.obj_coeff.data(),
        lb.data(),
        ub.data(),
        row_lo.data(),
        row_hi.data(),
        csc.col_start.data(),
        csc.row_index.data(),
        csc.value.data(),
        integrality_ptr
    );

    if (status != HighsStatus::kOk)
        throw std::runtime_error("HiGHSBackend::load_model: passModel failed");

    // Store opts so the fallback append_constraints() can use them.
    last_opts_ = opts;
    n_cons_    = data.n_constraints();
}


// ─── append_constraints ───────────────────────────────────────────────────────
//
// Push rows [from_con, data.n_constraints()) onto the already-loaded HiGHS
// instance using addRows().  The HiGHS addRows API expects:
//   - lower[]/upper[]  : row bounds for the NEW rows only
//   - starts[]         : CSR start array for the NEW rows only, zero-based
//                        (i.e. starts[0]=0, not the absolute flat offset)
//   - indices[]/values[]: the nonzeros for the NEW rows
//
// ModelData stores a global CSR where con_term_start[i] is the absolute
// flat-array offset of row i.  We need to subtract the base offset
// con_term_start[from_con] to get row-local starts for addRows.

void HiGHSBackend::append_constraints(const ModelData& data, int32_t from_con) {
    int32_t new_rows = data.n_constraints() - from_con;
    if (new_rows <= 0) return;

    // Base offset in the global flat arrays for the new rows.
    int32_t base_nnz = data.con_term_start[from_con];
    int32_t new_nnz  = data.n_nonzeros() - base_nnz;

    // Row bounds (clamped to kHighsInf).
    std::vector<double> row_lo(new_rows), row_hi(new_rows);
    for (int32_t i = 0; i < new_rows; ++i) {
        double lo = data.con_lo[from_con + i];
        double hi = data.con_hi[from_con + i];
        row_lo[i] = (lo <= inf::neg) ? -kHighsInf : lo;
        row_hi[i] = (hi >= inf::pos) ?  kHighsInf : hi;
    }

    // Row-local CSR starts: subtract base_nnz from each entry.
    // We need new_rows+1 entries (HiGHS addRows convention: starts[new_rows]
    // equals new_nnz, inferred; we pass only new_rows start entries and
    // the nnz count separately).
    std::vector<HighsInt> local_starts(new_rows);
    for (int32_t i = 0; i < new_rows; ++i)
        local_starts[i] = static_cast<HighsInt>(
            data.con_term_start[from_con + i] - base_nnz);

    // Column indices and values for the new rows (pointer into global flat arrays).
    const HighsInt* col_idx = reinterpret_cast<const HighsInt*>(
        data.con_var_index.data() + base_nnz);
    const double*   values  = data.con_coefficient.data() + base_nnz;

    HighsStatus s = highs_->addRows(
        new_rows,
        row_lo.data(),
        row_hi.data(),
        new_nnz,
        local_starts.data(),
        col_idx,
        values);

    if (s != HighsStatus::kOk)
        throw std::runtime_error("HiGHSBackend::append_constraints: addRows failed");

    n_cons_ = data.n_constraints();
}

// ─── solve ────────────────────────────────────────────────────────────────────

SolveResult HiGHSBackend::solve() {
    SolveResult result;

    HighsStatus run_status = highs_->run();

    // getRunTime() returns wall-clock seconds since the last clear().
    result.solve_time = highs_->getRunTime();

    if (run_status == HighsStatus::kError) {
        result.status = SolveStatus::SolverError;
        return result;
    }

    HighsModelStatus ms = highs_->getModelStatus();

    switch (ms) {
        case HighsModelStatus::kOptimal:
            result.status = SolveStatus::Optimal;
            break;
        case HighsModelStatus::kInfeasible:
            result.status = SolveStatus::Infeasible;
            break;
        case HighsModelStatus::kUnbounded:
            result.status = SolveStatus::Unbounded;
            break;
        case HighsModelStatus::kUnboundedOrInfeasible:
            result.status = SolveStatus::InfeasibleOrUnbounded;
            break;
        case HighsModelStatus::kObjectiveBound:
        case HighsModelStatus::kSolutionLimit:
            // MIP terminated early but a feasible solution exists.
            result.status = SolveStatus::NodeLimitReached;
            break;
        case HighsModelStatus::kTimeLimit: {
            // May or may not have a feasible solution.
            const HighsSolution& sol = highs_->getSolution();
            result.status = sol.value_valid
                                ? SolveStatus::TimeLimitReached
                                : SolveStatus::Infeasible;
            break;
        }
        default:
            result.status = SolveStatus::SolverError;
            break;
    }

    if (result.has_solution()) {
        highs_->getInfoValue("objective_function_value", result.objective);

        if (has_mip_) {
            highs_->getInfoValue("mip_dual_bound", result.bound);
            highs_->getInfoValue("mip_gap",        result.mip_gap);

            int64_t nodes = 0;
            highs_->getInfoValue("mip_node_count", nodes);
            result.node_count = nodes;
        } else {
            // For LP the dual bound equals the primal objective.
            result.bound   = result.objective;
            result.mip_gap = 0.0;
        }
    }

    return result;
}

// ─── Solution extraction ──────────────────────────────────────────────────────

std::vector<double> HiGHSBackend::get_primal_values() const {
    const HighsSolution& sol = highs_->getSolution();
    if (!sol.value_valid)
        return {};
    // col_value is already a std::vector<double> — return a copy.
    return sol.col_value;
}

std::vector<double> HiGHSBackend::get_dual_values() const {
    if (has_mip_) return {};   // duals not defined for MIP

    const HighsSolution& sol = highs_->getSolution();
    if (!sol.dual_valid) return {};
    return sol.row_dual;
}

std::vector<double> HiGHSBackend::get_reduced_costs() const {
    if (has_mip_) return {};

    const HighsSolution& sol = highs_->getSolution();
    if (!sol.dual_valid) return {};
    return sol.col_dual;
}

// ─── Incremental updates ──────────────────────────────────────────────────────

void HiGHSBackend::update_objective_coefficient(int32_t var, double value,
                                                  const ModelData& /*data*/,
                                                  const SolveOptions& /*opts*/)
{
    HighsStatus s = highs_->changeColCost(var, value);
    if (s != HighsStatus::kOk)
        throw std::runtime_error("HiGHSBackend::update_objective_coefficient failed");
}

void HiGHSBackend::update_constraint_rhs(int32_t con,
                                          double lo, double hi,
                                          const ModelData& /*data*/,
                                          const SolveOptions& /*opts*/)
{
    double h_lo = (lo <= inf::neg) ? -kHighsInf : lo;
    double h_hi = (hi >= inf::pos) ?  kHighsInf : hi;
    HighsStatus s = highs_->changeRowBounds(con, h_lo, h_hi);
    if (s != HighsStatus::kOk)
        throw std::runtime_error("HiGHSBackend::update_constraint_rhs failed");
}

} // namespace milpcpp
