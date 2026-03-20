#pragma once

#include "types.hpp"
#include "model_data.hpp"

#include <string>
#include <vector>

namespace milpcpp {

// ─── ISolverBackend ───────────────────────────────────────────────────────────
//
// Pure abstract interface that every solver backend must implement.
//
// Lifecycle — two modes:
//
//   Mode A (full rebuild):
//     load_model(data, opts) → solve() → get_*()
//     Used whenever variables or the objective change, or on first call.
//
//   Mode B (incremental row append):
//     load_model(data, opts)  — once, on first solve
//     append_constraints(data, from_con)  — push only new rows [from_con, n_cons)
//     solve() → get_*()
//     Used when only new constraints are added between solves (e.g. SIP cuts).
//     Avoids O(k) retransmission cost per iteration; total work stays O(N).
//
// Backends that support Mode B must:
//   - Override supports_append_constraints() to return true
//   - Override append_constraints() to push exactly the rows [from_con, n_cons)
//     onto the already-loaded solver instance WITHOUT tearing it down.
//
// Backends that do not support Mode B fall back to Mode A automatically via
// the default append_constraints() implementation.

class ISolverBackend {
public:
    virtual ~ISolverBackend() = default;

    // ── Mode A: full model load ────────────────────────────────────────────

    // Push the complete ModelData to the solver in one batch.
    // Backends must store opts internally for use in fallback paths.
    virtual void load_model(const ModelData& data, const SolveOptions& opts) = 0;

    // ── Solving ───────────────────────────────────────────────────────────

    virtual SolveResult solve() = 0;

    // ── Solution extraction ───────────────────────────────────────────────

    virtual std::vector<double> get_primal_values()  const = 0;
    virtual std::vector<double> get_dual_values()    const = 0;
    virtual std::vector<double> get_reduced_costs()  const = 0;

    // ── Mode B: incremental constraint append ─────────────────────────────
    //
    // Returns true if this backend supports appending rows without a full
    // reload. Checked by Model::solve() to choose the fast path.
    virtual bool supports_append_constraints() const { return false; }

    // Push rows [from_con, data.n_constraints()) from data onto the solver
    // that was loaded by the most recent load_model() call.
    //
    // Contract: from_con == the n_constraints() that existed at the time of
    // the last load_model() or append_constraints() call on this backend.
    //
    // Default: fall back to a full reload (always correct, never optimal).
    // Subclasses that override must NOT call load_model here.
    virtual void append_constraints(const ModelData& data, int32_t from_con) {
        // Fallback: ignore from_con, rebuild everything.
        // Subclasses override this with a true delta-push.
        load_model(data, last_opts_);
    }

    // ── Point updates (optional) ──────────────────────────────────────────

    virtual bool supports_incremental() const { return false; }

    virtual void update_objective_coefficient(int32_t /*var*/, double /*value*/,
                                              const ModelData& data,
                                              const SolveOptions& opts) {
        load_model(data, opts);
    }

    virtual void update_constraint_rhs(int32_t /*con*/,
                                       double /*lo*/, double /*hi*/,
                                       const ModelData& data,
                                       const SolveOptions& opts) {
        load_model(data, opts);
    }

    // ── Solver metadata ───────────────────────────────────────────────────

    virtual std::string solver_name()    const = 0;
    virtual std::string solver_version() const = 0;

protected:
    // Backends store opts after load_model so the fallback append_constraints
    // can pass them to load_model without the caller needing to repeat them.
    SolveOptions last_opts_;
};

} // namespace milpcpp
