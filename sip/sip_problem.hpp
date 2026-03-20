#pragma once
// sip/sip_problem.hpp
//
// Abstract interface for a Semi-Infinite Program in the form:
//
//   min   f(x)
//   s.t.  g(x, y) ≤ 0   ∀ y ∈ Y          (infinitely many constraints)
//         x ∈ X                            (finite base constraints)
//
// The Blankenship-Falk algorithm works on a relaxation called the Master LP,
// built with a finite active set T ⊂ Y:
//
//   min   f(x)
//   s.t.  g(x, y_k) ≤ 0   ∀ y_k ∈ T      (finite)
//         x ∈ X
//
// At each iteration, the Oracle solves the inner maximisation:
//
//   y* = argmax_{y ∈ Y} g(x_k, y)
//
// and adds y* to T if g(x_k, y*) > tolerance.

#include "milpcpp/model.hpp"

#include <string>
#include <vector>

namespace sip {

using namespace milpcpp;

// ── Oracle result ─────────────────────────────────────────────────────────────

struct OracleResult {
    // The worst-case parameter value found.
    double y_star = 0.0;

    // The maximum constraint violation: g(x, y*).
    // Positive  → infeasible at y*; add y* to active set.
    // ≤ tolerance → converged.
    double violation = 0.0;
};

// ── Abstract SIP problem ──────────────────────────────────────────────────────

class SIPProblem {
public:
    virtual ~SIPProblem() = default;

    // Human-readable name shown in solver output.
    virtual std::string name() const = 0;

    // Return an initial non-empty set of parameter values.
    // These must be enough to make the first master LP bounded.
    virtual std::vector<double> initial_scenarios() const = 0;

    // Build the master LP from scratch on a fresh model.
    //   - Declare all decision variables.
    //   - Set the objective.
    //   - Add fixed base constraints (bounds, etc.).
    //   - For every y_k in `scenarios`, add the corresponding parameterised
    //     constraint g(x, y_k) ≤ 0 (possibly multiple constraints per y_k
    //     if the problem has multiple parametric families).
    virtual void build_master(Model& model,
                               const std::vector<double>& scenarios) = 0;

    // Extract the primal solution vector from a solved master.
    // The layout is problem-specific; the BF solver stores it verbatim.
    virtual std::vector<double> get_solution(const Model& model) const = 0;

    // Extract the objective value from a solved master.
    virtual double get_objective_value(const Model& model) const = 0;

    // Solve the oracle: given the current primal solution x, find
    //   y* = argmax_{y ∈ Y} g(x, y)
    // and return the violation g(x, y*).
    //
    // For problems with multiple parametric constraint families
    // (e.g., both upper and lower envelope), return the y that gives
    // the largest overall violation across all families.
    virtual OracleResult oracle(const std::vector<double>& x) const = 0;

    // Human-readable description of the solution vector (for reporting).
    virtual std::string format_solution(const std::vector<double>& x) const = 0;
};

// ── Algorithm result ──────────────────────────────────────────────────────────

struct SIPResult {
    // Primal solution at the last (converged or final) iterate.
    std::vector<double> x;

    // Objective value of the master LP at convergence.
    double obj = 0.0;

    // Maximum constraint violation at the returned solution.
    // Near zero at convergence; positive if iteration limit was hit.
    double max_violation = 0.0;

    // Worst-case parameter value at the last oracle call.
    double y_star = 0.0;

    // Number of B-F iterations performed.
    int iterations = 0;

    // Number of scenarios in the active set at termination.
    int n_scenarios = 0;

    // True iff the violation tolerance was satisfied.
    bool converged = false;
};

} // namespace sip
