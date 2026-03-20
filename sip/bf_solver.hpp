#pragma once
// sip/bf_solver.hpp
//
// Blankenship-Falk (1976) cutting-plane algorithm for Semi-Infinite Programs.
//
// Reference: J.W. Blankenship, J.E. Falk,
//   "Infinitely Constrained Optimization Problems",
//   J. Optim. Theory Appl. 19(2):261-281, 1976.
//
// Algorithm outline:
//   T₀ = initial_scenarios()
//   for k = 0, 1, 2, ...:
//       Solve master LP(T_k) → x_k, obj_k
//       Oracle: y* = argmax_{y∈Y} g(x_k, y),  v* = g(x_k, y*)
//       if v* ≤ tol: CONVERGED, return x_k
//       T_{k+1} = T_k ∪ {y*}

#include "sip_problem.hpp"
#include "milpcpp/backend.hpp"

#include <functional>
#include <memory>

namespace sip {

class BFSolver {
public:

    // ── Options ───────────────────────────────────────────────────────────

    struct Options {
        // Convergence criterion: stop when max oracle violation ≤ tol.
        double tol       = 1e-6;

        // Maximum number of B-F iterations (cutting-plane iterations).
        int    max_iter  = 200;

        // 0 = silent
        // 1 = header + final summary only
        // 2 = one line per iteration
        // 3 = full detail (includes master LP solve info)
        int    verbosity = 2;
    };

    // ── Backend factory ───────────────────────────────────────────────────
    //
    // The solver rebuilds the master LP from scratch at each iteration.
    // It needs to create a fresh Model with a fresh backend each time.
    // Provide a factory lambda that returns a new backend on demand.
    //
    //   BFSolver solver([](){ return std::make_unique<HiGHSBackend>(); });

    using BackendFactory = std::function<std::unique_ptr<milpcpp::ISolverBackend>()>;

    explicit BFSolver(BackendFactory factory);

    // ── Solve ─────────────────────────────────────────────────────────────

    SIPResult solve(SIPProblem& problem);
    SIPResult solve(SIPProblem& problem, Options opts);

private:
    BackendFactory factory_;

    // Print column headers.
    static void print_header(const SIPProblem& p);

    // Print one iteration row.
    static void print_iter(int k, double obj, double violation,
                           double y_star, int n_scen);
};

} // namespace sip
