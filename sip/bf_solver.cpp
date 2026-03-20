// sip/bf_solver.cpp

#include "bf_solver.hpp"

#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace sip {

// ─── Constructor ─────────────────────────────────────────────────────────────

BFSolver::BFSolver(BackendFactory factory)
    : factory_(std::move(factory))
{
    if (!factory_)
        throw std::invalid_argument("BFSolver: backend factory must not be null");
}

// ─── Logging helpers ──────────────────────────────────────────────────────────

void BFSolver::print_header(const SIPProblem& p) {
    std::cout << "\n";
    std::cout << "══════════════════════════════════════════════════════════\n";
    std::cout << "  Blankenship-Falk SIP solver\n";
    std::cout << "  Problem : " << p.name() << "\n";
    std::cout << "══════════════════════════════════════════════════════════\n";
    std::cout << std::setw(6)  << "Iter"
              << std::setw(16) << "Master obj"
              << std::setw(16) << "Violation"
              << std::setw(12) << "y*"
              << std::setw(8)  << "|T|"
              << "\n";
    std::cout << "──────────────────────────────────────────────────────────\n";
}

void BFSolver::print_iter(int k, double obj, double violation,
                           double y_star, int n_scen) {
    std::cout << std::fixed << std::setprecision(8)
              << std::setw(6)  << k
              << std::setw(16) << obj
              << std::setw(16) << violation
              << std::setprecision(4)
              << std::setw(12) << y_star
              << std::setw(8)  << n_scen
              << "\n";
}

// ─── solve ───────────────────────────────────────────────────────────────────

SIPResult BFSolver::solve(SIPProblem& problem) {
    return solve(problem, Options{});
}

SIPResult BFSolver::solve(SIPProblem& problem, Options opts) {

    if (opts.verbosity >= 1)
        print_header(problem);

    // Initialise active scenario set.
    std::vector<double> scenarios = problem.initial_scenarios();
    if (scenarios.empty())
        throw std::runtime_error("BFSolver: initial_scenarios() returned empty set");

    SIPResult result;
    result.converged = false;

    milpcpp::SolveOptions master_opts;
    master_opts.verbosity = (opts.verbosity >= 3) ? 1 : 0;

    for (int k = 0; k < opts.max_iter; ++k) {

        // ── Build and solve the master LP ─────────────────────────────────

        milpcpp::Model master(factory_());
        problem.build_master(master, scenarios);

        auto status = master.solve(master_opts);

        if (!status.is_optimal()) {
            throw std::runtime_error(
                "BFSolver: master LP not optimal at iteration " +
                std::to_string(k) + " (status: " +
                milpcpp::to_string(status.status) + ")");
        }

        double obj = problem.get_objective_value(master);
        auto   x   = problem.get_solution(master);

        // ── Call the oracle ───────────────────────────────────────────────

        auto oracle = problem.oracle(x);
        double violation = oracle.violation;
        double y_star    = oracle.y_star;

        if (opts.verbosity >= 2)
            print_iter(k, obj, violation, y_star,
                       static_cast<int>(scenarios.size()));

        // ── Store iterate ─────────────────────────────────────────────────

        result.x             = x;
        result.obj           = obj;
        result.max_violation = violation;
        result.y_star        = y_star;
        result.iterations    = k + 1;
        result.n_scenarios   = static_cast<int>(scenarios.size());

        // ── Convergence check ─────────────────────────────────────────────

        if (violation <= opts.tol) {
            result.converged = true;
            break;
        }

        // ── Add worst-case scenario to active set ─────────────────────────

        scenarios.push_back(y_star);
    }

    // ── Final summary ──────────────────────────────────────────────────────

    if (opts.verbosity >= 1) {
        std::cout << "──────────────────────────────────────────────────────────\n";
        if (result.converged) {
            std::cout << "  CONVERGED in " << result.iterations << " iterations.\n";
        } else {
            std::cout << "  ITERATION LIMIT reached (" << result.iterations << ").\n";
        }
        std::cout << "  Objective value : " << std::fixed << std::setprecision(8)
                  << result.obj << "\n";
        std::cout << "  Max violation   : " << result.max_violation << "\n";
        std::cout << "  Active scenarios: " << result.n_scenarios << "\n";
        std::cout << "  Solution        : "
                  << problem.format_solution(result.x) << "\n";
        std::cout << "══════════════════════════════════════════════════════════\n\n";
    }

    return result;
}

} // namespace sip
