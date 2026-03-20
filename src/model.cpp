#include "milpcpp/model.hpp"
#include <stdexcept>
#include <string>

namespace milpcpp {

// ─── Constructor ──────────────────────────────────────────────────────────────

Model::Model(std::unique_ptr<ISolverBackend> backend)
    : backend_(std::move(backend))
{
    if (!backend_)
        throw std::invalid_argument("milpcpp::Model: backend must not be null");

    // con_term_start is initialised with {0} in ModelData itself;
    // each add_constraint appends the end-of-row nnz count.
}

// ─── Variable addition ────────────────────────────────────────────────────────

VariableIndex Model::add_variable(double lb, double ub,
                                   VariableType type, std::string name)
{
    return data_.add_variable(lb, ub, type, std::move(name));
}

VariableIndex Model::add_continuous(double lb, double ub, std::string name) {
    return add_variable(lb, ub, VariableType::Continuous, std::move(name));
}

VariableIndex Model::add_integer(double lb, double ub, std::string name) {
    return add_variable(lb, ub, VariableType::Integer, std::move(name));
}

VariableIndex Model::add_binary(std::string name) {
    return add_variable(0.0, 1.0, VariableType::Binary, std::move(name));
}

VariableIndex Model::add_variables(int count, double lb, double ub,
                                    VariableType type)
{
    if (count <= 0)
        throw std::invalid_argument("add_variables: count must be positive");

    VariableIndex first = data_.add_variable(lb, ub, type);
    for (int i = 1; i < count; ++i)
        data_.add_variable(lb, ub, type);
    return first;
}

// ─── Objective ────────────────────────────────────────────────────────────────

void Model::set_objective(LinearExpr expr, ObjectiveSense sense) {
    data_.set_objective(expr, sense);
    // Mark objective as dirty so the next solve() triggers a full reload.
    // We only set this flag after the first load; before the first load it
    // doesn't matter since load_model() always transmits the objective.
    if (loaded_)
        obj_dirty_ = true;
}

// ─── Constraints ──────────────────────────────────────────────────────────────

ConstraintIndex Model::add_constraint(RangeConstraint con, std::string name) {
    return data_.add_constraint(std::move(con), std::move(name));
}

// ─── Solve — the routing logic ────────────────────────────────────────────────
//
// Decision tree (evaluated in order):
//
//   !loaded_                       → full load  (first call)
//   vars added since last load     → full load  (column set changed)
//   obj changed since last load    → full load  (simpler than patching coeffs)
//   supports_append_constraints()
//     && new constraints only      → append_constraints (delta: O(new rows))
//   (else)                         → full load  (safe fallback)

SolveResult Model::solve(SolveOptions opts) {
    const int32_t cur_vars = data_.n_vars();
    const int32_t cur_cons = data_.n_constraints();

    bool need_full_load =
        !loaded_                       ||   // first call
        cur_vars != n_vars_loaded_     ||   // columns added
        obj_dirty_;                         // objective changed

    if (need_full_load) {
        backend_->load_model(data_, opts);
        loaded_        = true;
        n_vars_loaded_ = cur_vars;
        n_cons_loaded_ = cur_cons;
        obj_dirty_     = false;

    } else if (cur_cons > n_cons_loaded_) {
        // Only new rows — use the fast incremental path if available,
        // otherwise fall back to a full reload.
        if (backend_->supports_append_constraints()) {
            backend_->append_constraints(data_, n_cons_loaded_);
        } else {
            backend_->load_model(data_, opts);
        }
        n_cons_loaded_ = cur_cons;

    }
    // else: nothing changed — just re-solve with the model already in place.

    last_result_   = backend_->solve();
    primal_        = {};
    dual_          = {};
    reduced_costs_ = {};

    if (last_result_.has_solution()) {
        primal_        = backend_->get_primal_values();
        dual_          = backend_->get_dual_values();
        reduced_costs_ = backend_->get_reduced_costs();
    }

    return last_result_;
}

// ─── Solution access ──────────────────────────────────────────────────────────

void Model::check_has_solution(const char* caller) const {
    if (!last_result_.has_solution()) {
        throw std::runtime_error(
            std::string(caller) + ": no solution available (status: " +
            to_string(last_result_.status) + ")");
    }
}

double Model::get_value(VariableIndex v) const {
    check_has_solution("get_value");
    if (v.index < 0 || v.index >= static_cast<int32_t>(primal_.size()))
        throw std::out_of_range("get_value: variable index out of range");
    return primal_[v.index];
}

double Model::get_dual_value(ConstraintIndex c) const {
    check_has_solution("get_dual_value");
    if (dual_.empty())
        throw std::runtime_error("get_dual_value: duals not available (pure MIP)");
    if (c.index < 0 || c.index >= static_cast<int32_t>(dual_.size()))
        throw std::out_of_range("get_dual_value: constraint index out of range");
    return dual_[c.index];
}

double Model::get_reduced_cost(VariableIndex v) const {
    check_has_solution("get_reduced_cost");
    if (reduced_costs_.empty())
        throw std::runtime_error("get_reduced_cost: reduced costs not available");
    if (v.index < 0 || v.index >= static_cast<int32_t>(reduced_costs_.size()))
        throw std::out_of_range("get_reduced_cost: variable index out of range");
    return reduced_costs_[v.index];
}

} // namespace milpcpp
