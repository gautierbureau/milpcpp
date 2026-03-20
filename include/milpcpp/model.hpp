#pragma once

#include "types.hpp"
#include "linear_expr.hpp"
#include "model_data.hpp"
#include "backend.hpp"

#include <memory>
#include <string>
#include <stdexcept>

namespace milpcpp {

// ─── Model ────────────────────────────────────────────────────────────────────
//
// The user-facing entry point.  Users create a Model, attach a backend,
// build the problem with add_variable / add_constraint / set_objective,
// then call solve().
//
// ── Incremental solve semantics ───────────────────────────────────────────────
//
// Model tracks what was present at the last solve() call.  On each subsequent
// solve() it computes a diff and chooses the cheapest backend operation:
//
//   Situation                          Action
//   ─────────────────────────────────────────────────────────────────────
//   First call ever                    load_model()            (full build)
//   Variables added since last solve   load_model()            (full build)
//   Objective changed since last solve load_model()            (full build)
//   Only new constraints added         append_constraints()    (delta push)
//   Nothing changed                    solve() only            (re-solve)
//
// The "only new constraints" path is O(new rows) instead of O(all rows),
// which matters for iterative algorithms like SIP / Benders / column gen
// where the model grows by one cut per iteration.

class Model {
public:
    explicit Model(std::unique_ptr<ISolverBackend> backend);

    // ── Variable addition ─────────────────────────────────────────────────

    VariableIndex add_variable(double lb          = 0.0,
                               double ub          = inf::pos,
                               VariableType type  = VariableType::Continuous,
                               std::string name   = "");

    VariableIndex add_continuous(double lb = 0.0, double ub = inf::pos,
                                 std::string name = "");
    VariableIndex add_integer   (double lb = 0.0, double ub = inf::pos,
                                 std::string name = "");
    VariableIndex add_binary    (std::string name = "");

    // Add `count` identical variables; returns index of the first one.
    VariableIndex add_variables(int count,
                                double lb         = 0.0,
                                double ub         = inf::pos,
                                VariableType type = VariableType::Continuous);

    // ── Objective ─────────────────────────────────────────────────────────

    void set_objective(LinearExpr expr,
                       ObjectiveSense sense = ObjectiveSense::Minimize);

    void set_objective(VariableIndex v,
                   ObjectiveSense sense = ObjectiveSense::Minimize) {
      set_objective(LinearExpr{v}, sense);
    }

    // ── Constraint addition ───────────────────────────────────────────────

    ConstraintIndex add_constraint(RangeConstraint con,
                                   std::string name = "");

    // ── Solve ─────────────────────────────────────────────────────────────

    SolveResult solve(SolveOptions opts = {});

    // ── Solution access ───────────────────────────────────────────────────

    double get_value(VariableIndex v)         const;
    double get_dual_value(ConstraintIndex c)  const;
    double get_reduced_cost(VariableIndex v)  const;

    // ── Model introspection ───────────────────────────────────────────────

    int32_t n_variables()   const { return data_.n_vars(); }
    int32_t n_constraints() const { return data_.n_constraints(); }

    const ModelData& data()    const { return data_; }
    ISolverBackend&  backend()       { return *backend_; }

private:
    ModelData                        data_;
    std::unique_ptr<ISolverBackend>  backend_;

    // ── Watermarks — what was in the solver at the last load/append ───────
    //
    // n_vars_loaded_  : n_vars()        at the time of the last load_model()
    // n_cons_loaded_  : n_constraints() at the time of the last load_model()
    //                   or append_constraints() call
    // obj_dirty_      : set to true whenever set_objective() is called after
    //                   the first load_model()
    // loaded_         : false until the very first load_model() succeeds

    bool    loaded_       = false;
    int32_t n_vars_loaded_  = 0;
    int32_t n_cons_loaded_  = 0;
    bool    obj_dirty_    = false;

    // Cached solution from last solve call.
    SolveResult         last_result_;
    std::vector<double> primal_;
    std::vector<double> dual_;
    std::vector<double> reduced_costs_;

    void check_has_solution(const char* caller) const;
};

} // namespace milpcpp
