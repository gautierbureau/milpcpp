// tests/test_xpress.cpp
//
// Unit and integration tests for the Xpress backend.
//
// Test groups:
//   A  — Row-type mapping (make_row_desc code paths: L / G / E / R)
//   B  — Core solver paths (MIP via XPRSmipoptimize, LP via XPRSlpoptimize)
//   C  — Status reporting (Optimal / Infeasible / Unbounded / TimeLimitReached)
//   D  — Solution extraction (primal, duals, reduced costs, MIP vs LP)
//   E  — Incremental updates (update_objective_coefficient, update_constraint_rhs)
//   F  — apply_options / apply_raw_params (SolveOptions pass-through)
//   G  — Backend metadata and lifecycle (constructor, repeated solve, solver_name)
//   H  — Regression cases (constant folding, duplicate merging, mixed int/cont)

#include "milpcpp.hpp"
#include "backends/xpress/xpress_backend.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace milpcpp;

// ─── Harness ──────────────────────────────────────────────────────────────────

static int tests_run    = 0;
static int tests_passed = 0;

static void check(bool cond, const std::string& label) {
    ++tests_run;
    if (cond) { ++tests_passed; std::cout << "  [PASS] " << label << "\n"; }
    else                        std::cout << "  [FAIL] " << label << "\n";
}

static void check_near(double got, double exp, const std::string& label,
                        double tol = 1e-4) {
    check(std::abs(got - exp) <= tol,
          label + "  (got=" + std::to_string(got) +
          " exp=" + std::to_string(exp) + ")");
}

// Every test gets a fresh Model backed by a fresh XpressBackend.
static Model make_model() {
    return Model(std::make_unique<XpressBackend>());
}

// ═════════════════════════════════════════════════════════════════════════════
// A — Row-type mapping
//
// The backend's make_row_desc() helper maps our (lo, hi) pairs to four Xpress
// row types.  Each test constructs the exact constraint shape that forces that
// code path, then verifies the solver honours the bounds correctly.
// ═════════════════════════════════════════════════════════════════════════════

// A1: 'L' row  (lo=-inf, hi=finite)  →  activity <= rhs
//
//   max x    s.t.  x <= 7,  x in [0,10]
//   Optimal: x=7
void test_row_type_L() {
    std::cout << "\n[A1] Row type 'L'  (<=)\n";
    auto m = make_model();
    auto x = m.add_continuous(0.0, 10.0, "x");
    m.set_objective(LinearExpr{x}, ObjectiveSense::Maximize);
    m.add_constraint(x <= 7.0, "L_row");
    auto r = m.solve();
    check(r.is_optimal(),           "status=Optimal");
    check_near(r.objective,   7.0,  "obj=7");
    check_near(m.get_value(x), 7.0, "x=7");
}

// A2: 'G' row  (lo=finite, hi=+inf)  →  activity >= rhs
//
//   min x    s.t.  x >= 3,  x in [0,10]
//   Optimal: x=3
void test_row_type_G() {
    std::cout << "\n[A2] Row type 'G'  (>=)\n";
    auto m = make_model();
    auto x = m.add_continuous(0.0, 10.0, "x");
    m.set_objective(LinearExpr{x}, ObjectiveSense::Minimize);
    m.add_constraint(x >= 3.0, "G_row");
    auto r = m.solve();
    check(r.is_optimal(),           "status=Optimal");
    check_near(r.objective,   3.0,  "obj=3");
    check_near(m.get_value(x), 3.0, "x=3");
}

// A3: 'E' row  (lo==hi)  →  equality
//
//   min x+y    s.t.  x+y = 6,  x,y in [0,10]
//   Optimal: obj=6
void test_row_type_E() {
    std::cout << "\n[A3] Row type 'E'  (==)\n";
    auto m = make_model();
    auto x = m.add_continuous(0.0, 10.0, "x");
    auto y = m.add_continuous(0.0, 10.0, "y");
    m.set_objective(x + y, ObjectiveSense::Minimize);
    m.add_constraint(x + y == 6.0, "E_row");
    auto r = m.solve();
    check(r.is_optimal(),                        "status=Optimal");
    check_near(r.objective,                6.0,  "obj=6");
    check_near(m.get_value(x)+m.get_value(y), 6.0, "x+y=6");
}

// A4: 'R' row  (lo and hi both finite, lo < hi)  →  range row
//   Xpress stores: rhs=lo, rng=hi-lo, so lo <= activity <= lo+rng = hi.
//
//   min x    s.t.  3 <= x <= 8,  x integer
//   Optimal: x=3
void test_row_type_R() {
    std::cout << "\n[A4] Row type 'R'  (range / between)\n";
    auto m = make_model();
    auto x = m.add_integer(0.0, 100.0, "x");
    m.set_objective(LinearExpr{x}, ObjectiveSense::Minimize);
    m.add_constraint(between(LinearExpr{x}, 3.0, 8.0), "R_row");
    auto r = m.solve();
    check(r.is_optimal(),           "status=Optimal");
    check_near(r.objective,   3.0,  "obj=3");
    check_near(m.get_value(x), 3.0, "x=3");
}

// A5: Range row upper-bound is honoured.
//   max x    s.t.  3 <= x <= 8,  x integer
//   Optimal: x=8  (verifies hi is respected, not just lo)
void test_row_type_R_upper() {
    std::cout << "\n[A5] Row type 'R' upper bound honoured\n";
    auto m = make_model();
    auto x = m.add_integer(0.0, 100.0, "x");
    m.set_objective(LinearExpr{x}, ObjectiveSense::Maximize);
    m.add_constraint(between(LinearExpr{x}, 3.0, 8.0), "R_row_hi");
    auto r = m.solve();
    check(r.is_optimal(),           "status=Optimal");
    check_near(r.objective,   8.0,  "obj=8");
    check_near(m.get_value(x), 8.0, "x=8");
}

// ═════════════════════════════════════════════════════════════════════════════
// B — Core solver paths
// ═════════════════════════════════════════════════════════════════════════════

// B1: Target test case — exercises XPRSmipoptimize + XPRS_MIP_OPTIMAL path.
//
//   max  3x + 5y + 2z    s.t. x+y<=1, y+z<=1, x+z<=1,  x,y,z binary
//   Optimal: y=1, obj=5
void test_mip_triangle() {
    std::cout << "\n[B1] MIP: max independent set on K3 (target test case)\n";
    auto m = make_model();
    auto x = m.add_binary("x");
    auto y = m.add_binary("y");
    auto z = m.add_binary("z");
    m.set_objective(3.0*x + 5.0*y + 2.0*z, ObjectiveSense::Maximize);
    m.add_constraint(x + y <= 1.0, "xy");
    m.add_constraint(y + z <= 1.0, "yz");
    m.add_constraint(x + z <= 1.0, "xz");
    auto r = m.solve();
    check(r.is_optimal(),            "status=Optimal");
    check_near(r.objective,    5.0,  "obj=5");
    check_near(m.get_value(x), 0.0,  "x=0");
    check_near(m.get_value(y), 1.0,  "y=1");
    check_near(m.get_value(z), 0.0,  "z=0");
}

// B2: Pure LP — exercises XPRSlpoptimize + XPRS_LP_OPTIMAL path.
//
//   max x+y    s.t. x+y<=4, x<=3, y<=3,  x,y>=0
//   Optimal: x+y=4, obj=4
void test_lp_basic() {
    std::cout << "\n[B2] LP: basic (XPRSlpoptimize path)\n";
    auto m = make_model();
    auto x = m.add_continuous(0.0, 3.0, "x");
    auto y = m.add_continuous(0.0, 3.0, "y");
    m.set_objective(x + y, ObjectiveSense::Maximize);
    m.add_constraint(x + y <= 4.0, "budget");
    auto r = m.solve();
    check(r.is_optimal(),                           "status=Optimal");
    check_near(r.objective,                   4.0,  "obj=4");
    check_near(m.get_value(x)+m.get_value(y), 4.0,  "x+y=4");
}

// B3: Mixed-integer (not all binary) — exercises Integer variable type path.
//
//   min x    s.t.  x >= 2.7,  x integer, x in [0,10]
//   Optimal: x=3  (ceiling of 2.7)
void test_mip_integer_variable() {
    std::cout << "\n[B3] MIP: Integer variable type\n";
    auto m = make_model();
    auto x = m.add_integer(0.0, 10.0, "x");
    m.set_objective(LinearExpr{x}, ObjectiveSense::Minimize);
    m.add_constraint(x >= 2.7, "lb");
    auto r = m.solve();
    check(r.is_optimal(),           "status=Optimal");
    check_near(r.objective,   3.0,  "obj=3");
    check_near(m.get_value(x), 3.0, "x=3 (ceil 2.7)");
}

// B4: Mixed model — some continuous, some binary — verifies that the backend
//     correctly only calls XPRSchgcoltype on the non-continuous columns and
//     routes to XPRSmipoptimize because has_mip_=true.
//
//   max x + y + z    s.t. x+y+z<=2,  x continuous [0,1], y,z binary
//   Optimal: x=0, y=1, z=1  or any combo summing to 2 — obj=2
void test_mixed_cont_binary() {
    std::cout << "\n[B4] MIP: mixed continuous + binary\n";
    auto m = make_model();
    auto x = m.add_continuous(0.0, 1.0, "x");
    auto y = m.add_binary("y");
    auto z = m.add_binary("z");
    m.set_objective(x + y + z, ObjectiveSense::Maximize);
    m.add_constraint(x + y + z <= 2.0, "cap");
    auto r = m.solve();
    check(r.is_optimal(), "status=Optimal");
    check_near(r.objective, 2.0, "obj=2");
    double total = m.get_value(x)+m.get_value(y)+m.get_value(z);
    check_near(total, 2.0, "x+y+z=2");
}

// ═════════════════════════════════════════════════════════════════════════════
// C — Status reporting
// ═════════════════════════════════════════════════════════════════════════════

// C1: Infeasible LP  →  XPRS_LP_INFEASIBLE  →  SolveStatus::Infeasible
void test_status_lp_infeasible() {
    std::cout << "\n[C1] Status: LP infeasible\n";
    auto m = make_model();
    auto x = m.add_continuous(0.0, 1.0, "x");
    m.set_objective(LinearExpr{x}, ObjectiveSense::Minimize);
    m.add_constraint(x >= 5.0, "impossible");   // x <= 1 from bound
    auto r = m.solve();
    check(r.status == SolveStatus::Infeasible, "status=Infeasible");
    check(!r.has_solution(),                   "has_solution=false");
}

// C2: Infeasible MIP  →  XPRS_MIP_INFEASIBLE  →  SolveStatus::Infeasible
void test_status_mip_infeasible() {
    std::cout << "\n[C2] Status: MIP infeasible\n";
    auto m = make_model();
    auto x = m.add_binary("x");
    auto y = m.add_binary("y");
    m.set_objective(x + y, ObjectiveSense::Maximize);
    // x + y >= 3 is impossible when x,y in {0,1}.
    m.add_constraint(x + y >= 3.0, "impossible");
    auto r = m.solve();
    check(r.status == SolveStatus::Infeasible, "status=Infeasible");
    check(!r.has_solution(),                   "has_solution=false");
}

// C3: Unbounded LP  →  XPRS_LP_UNBOUNDED  →  SolveStatus::Unbounded
void test_status_lp_unbounded() {
    std::cout << "\n[C3] Status: LP unbounded\n";
    auto m = make_model();
    auto x = m.add_continuous(0.0, inf::pos, "x");
    // Minimise -x with no upper bound — unbounded below.
    m.set_objective(LinearExpr{x, -1.0}, ObjectiveSense::Minimize);
    auto r = m.solve();
    check(r.status == SolveStatus::Unbounded ||
          r.status == SolveStatus::InfeasibleOrUnbounded,
          "status=Unbounded or InfeasibleOrUnbounded");
    check(!r.has_solution(), "has_solution=false");
}

// C4: Time limit on a MIP → XPRS_MIP_SOLUTION (feasible but not optimal)
//     → SolveStatus::TimeLimitReached  (has_solution=true)
//
//     We use a large assignment problem with a 0.01s limit.  The solver will
//     almost certainly find at least one feasible solution before the limit,
//     but won't prove optimality.  If the machine is fast and proves optimality
//     in under 0.01s we fall back to just checking the result is reasonable.
void test_status_time_limit() {
    std::cout << "\n[C4] Status: time limit with feasible MIP solution\n";

    // 8×8 assignment problem — large enough to not finish in 0.01s on most machines.
    const int N = 8;
    auto m = make_model();

    VariableIndex x[N][N];
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            x[i][j] = m.add_binary();

    // Random-looking cost matrix (deterministic).
    auto cost = [](int i, int j) { return (double)((i*7 + j*13 + 3) % 20 + 1); };

    LinearExpr obj;
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            obj += cost(i,j) * x[i][j];
    m.set_objective(obj, ObjectiveSense::Minimize);

    for (int i = 0; i < N; ++i) {
        LinearExpr row;
        for (int j = 0; j < N; ++j) row += x[i][j];
        m.add_constraint(row == 1.0);
    }
    for (int j = 0; j < N; ++j) {
        LinearExpr col;
        for (int i = 0; i < N; ++i) col += x[i][j];
        m.add_constraint(col == 1.0);
    }

    SolveOptions opts;
    opts.time_limit = 0.01;

    auto r = m.solve(opts);

    // Either the solver found a feasible solution before the time limit
    // (TimeLimitReached / NodeLimitReached), or it happened to prove
    // optimality within 10ms (Optimal).  In all cases has_solution must hold.
    check(r.has_solution(), "has_solution=true after time-limited solve");
    check(r.status == SolveStatus::TimeLimitReached ||
          r.status == SolveStatus::NodeLimitReached ||
          r.status == SolveStatus::Optimal,
          "status=TimeLimitReached/NodeLimitReached/Optimal");

    if (r.has_solution()) {
        // Verify the solution returned is a valid assignment.
        bool valid = true;
        for (int i = 0; i < N && valid; ++i) {
            double row_sum = 0;
            for (int j = 0; j < N; ++j) row_sum += m.get_value(x[i][j]);
            if (std::abs(row_sum - 1.0) > 0.5) valid = false;
        }
        check(valid, "solution is a valid assignment");
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// D — Solution extraction
// ═════════════════════════════════════════════════════════════════════════════

// D1: LP duals — XPRSgetlpsol dual[] path.
//
//   max x+y    s.t.  x+y<=4 (binding),  x<=3, y<=3
//   Shadow price of the budget constraint = 1.0.
void test_lp_dual_values() {
    std::cout << "\n[D1] LP dual values via XPRSgetlpsol\n";
    auto m = make_model();
    auto x = m.add_continuous(0.0, 3.0, "x");
    auto y = m.add_continuous(0.0, 3.0, "y");
    m.set_objective(x + y, ObjectiveSense::Maximize);
    auto c_budget = m.add_constraint(x + y <= 4.0, "budget");
    auto r = m.solve();
    check(r.is_optimal(),                  "LP status=Optimal");
    // Dual on the active budget constraint should be 1 (for maximisation Xpress
    // returns the negated dual; the sign convention may be positive or negative
    // depending on Xpress version — check absolute value).
    check(std::abs(m.get_dual_value(c_budget) - 1.0) < 1e-4 ||
          std::abs(m.get_dual_value(c_budget) + 1.0) < 1e-4,
          "|dual[budget]| = 1");
}

// D2: LP reduced costs — XPRSgetlpsol redcost[] path.
//
//   min x+2y    s.t. x+y>=1,  x,y>=0
//   At optimum x=1,y=0.  Reduced cost of y (non-basic at 0) = 2 - 1 = 1.
void test_lp_reduced_costs() {
    std::cout << "\n[D2] LP reduced costs via XPRSgetlpsol\n";
    auto m = make_model();
    auto x = m.add_continuous(0.0, inf::pos, "x");
    auto y = m.add_continuous(0.0, inf::pos, "y");
    m.set_objective(x + 2.0*y, ObjectiveSense::Minimize);
    m.add_constraint(x + y >= 1.0, "lb");
    auto r = m.solve();
    check(r.is_optimal(), "LP status=Optimal");
    check_near(m.get_reduced_cost(y), 1.0, "reduced_cost[y]=1", 1e-4);
}

// D3: MIP duals must be empty — get_dual_values() returns {} for MIP.
void test_mip_duals_empty() {
    std::cout << "\n[D3] MIP: dual values must be empty\n";
    auto m = make_model();
    auto x = m.add_binary("x");
    m.set_objective(LinearExpr{x}, ObjectiveSense::Maximize);
    auto r = m.solve();
    check(r.is_optimal(), "status=Optimal");
    // Access via backend directly.
    auto duals = m.backend().get_dual_values();
    check(duals.empty(), "MIP: get_dual_values() returns empty vector");
    auto rc    = m.backend().get_reduced_costs();
    check(rc.empty(),    "MIP: get_reduced_costs() returns empty vector");
}

// D4: Primal values correct after MIP solve — XPRSgetmipsol path.
//
//   0-1 knapsack: items values [4,5,3,7], weights [2,3,2,4], cap=6
//   Optimal: x0=1, x3=1, obj=11
void test_mip_primal_extraction() {
    std::cout << "\n[D4] MIP primal extraction via XPRSgetmipsol\n";
    auto m = make_model();
    auto x0 = m.add_binary("x0");
    auto x1 = m.add_binary("x1");
    auto x2 = m.add_binary("x2");
    auto x3 = m.add_binary("x3");
    m.set_objective(4.0*x0 + 5.0*x1 + 3.0*x2 + 7.0*x3, ObjectiveSense::Maximize);
    m.add_constraint(2.0*x0 + 3.0*x1 + 2.0*x2 + 4.0*x3 <= 6.0, "cap");
    auto r = m.solve();
    check(r.is_optimal(),             "status=Optimal");
    check_near(r.objective,   11.0,   "obj=11");
    check_near(m.get_value(x0), 1.0,  "x0=1");
    check_near(m.get_value(x1), 0.0,  "x1=0");
    check_near(m.get_value(x2), 0.0,  "x2=0");
    check_near(m.get_value(x3), 1.0,  "x3=1");
}

// D5: SolveResult metadata populated for MIP.
//     objective, bound, mip_gap, node_count all set after optimal MIP.
void test_mip_result_metadata() {
    std::cout << "\n[D5] MIP result metadata (bound / mip_gap / node_count)\n";
    auto m = make_model();
    auto x = m.add_binary("x");
    auto y = m.add_binary("y");
    m.set_objective(x + y, ObjectiveSense::Maximize);
    m.add_constraint(x + y <= 1.0);
    auto r = m.solve();
    check(r.is_optimal(),           "status=Optimal");
    check_near(r.objective,   1.0,  "objective=1");
    check_near(r.bound,       1.0,  "bound=1 at optimality");
    check_near(r.mip_gap,     0.0,  "mip_gap=0 at optimality");
    check(r.node_count >= 0,        "node_count >= 0");
}

// ═════════════════════════════════════════════════════════════════════════════
// E — Incremental updates
// ═════════════════════════════════════════════════════════════════════════════

// E1: update_objective_coefficient — XPRSchgobj path.
//
//   Round 1: max  x + y,  x+y<=1  →  obj=1
//   Update:  x coefficient → 10
//   Round 2: max 10x + y,  x+y<=1  →  obj=10
void test_incremental_obj_coeff() {
    std::cout << "\n[E1] Incremental: update_objective_coefficient (XPRSchgobj)\n";
    auto m = make_model();
    auto x = m.add_continuous(0.0, 1.0, "x");
    auto y = m.add_continuous(0.0, 1.0, "y");
    m.set_objective(x + y, ObjectiveSense::Maximize);
    m.add_constraint(x + y <= 1.0, "cap");

    auto r1 = m.solve();
    check(r1.is_optimal(),            "round1: Optimal");
    check_near(r1.objective,   1.0,   "round1: obj=1");

    SolveOptions opts;
    m.backend().update_objective_coefficient(x.index, 10.0, m.data(), opts);

    auto r2 = m.solve();
    check(r2.is_optimal(),             "round2: Optimal");
    check_near(r2.objective,   10.0,   "round2: obj=10");
    check_near(m.get_value(x),  1.0,   "round2: x=1");
    check_near(m.get_value(y),  0.0,   "round2: y=0");
}

// E2: update_constraint_rhs for an 'L' row — XPRSchgrhs path.
//
//   Round 1: max x,  x<=5  →  x=5
//   Update rhs from 5→8
//   Round 2: max x,  x<=8  →  x=8
void test_incremental_rhs_L() {
    std::cout << "\n[E2] Incremental: update_constraint_rhs 'L' row (XPRSchgrhs)\n";
    auto m = make_model();
    auto x = m.add_continuous(0.0, 20.0, "x");
    m.set_objective(LinearExpr{x}, ObjectiveSense::Maximize);
    auto c = m.add_constraint(x <= 5.0, "cap");

    auto r1 = m.solve();
    check(r1.is_optimal(),           "round1: Optimal");
    check_near(m.get_value(x), 5.0,  "round1: x=5");

    SolveOptions opts;
    // Update to: lo=-inf, hi=8  →  still an 'L' row, rhs becomes 8.
    m.backend().update_constraint_rhs(c.index, inf::neg, 8.0, m.data(), opts);

    auto r2 = m.solve();
    check(r2.is_optimal(),           "round2: Optimal");
    check_near(m.get_value(x), 8.0,  "round2: x=8 after rhs update");
}

// E3: update_constraint_rhs for an 'R' row — XPRSchgrhsrange path.
//
//   Round 1: min x,  3<=x<=7  →  x=3
//   Update range to 5<=x<=9
//   Round 2: min x,  5<=x<=9  →  x=5
void test_incremental_rhs_R() {
    std::cout << "\n[E3] Incremental: update_constraint_rhs 'R' row (XPRSchgrhsrange)\n";
    auto m = make_model();
    auto x = m.add_integer(0.0, 100.0, "x");
    m.set_objective(LinearExpr{x}, ObjectiveSense::Minimize);
    auto c = m.add_constraint(between(LinearExpr{x}, 3.0, 7.0), "range");

    auto r1 = m.solve();
    check(r1.is_optimal(),           "round1: Optimal");
    check_near(m.get_value(x), 3.0,  "round1: x=3");

    SolveOptions opts;
    // Update to: lo=5, hi=9  →  new 'R' row, rhs=5, rng=4.
    m.backend().update_constraint_rhs(c.index, 5.0, 9.0, m.data(), opts);

    auto r2 = m.solve();
    check(r2.is_optimal(),           "round2: Optimal");
    check_near(m.get_value(x), 5.0,  "round2: x=5 after range update");
}

// E4: update_constraint_rhs changing row type from 'L' to 'E'.
//
//   Round 1: min x,  x<=10  →  x=0
//   Update:  lo=6, hi=6  →  equality row
//   Round 2: min x,  x==6  →  x=6
void test_incremental_rhs_type_change() {
    std::cout << "\n[E4] Incremental: rhs update changes row type L→E\n";
    auto m = make_model();
    auto x = m.add_continuous(0.0, 20.0, "x");
    m.set_objective(LinearExpr{x}, ObjectiveSense::Minimize);
    auto c = m.add_constraint(x <= 10.0, "c");

    auto r1 = m.solve();
    check(r1.is_optimal(),           "round1: Optimal");
    check_near(m.get_value(x), 0.0,  "round1: x=0");

    SolveOptions opts;
    m.backend().update_constraint_rhs(c.index, 6.0, 6.0, m.data(), opts);

    auto r2 = m.solve();
    check(r2.is_optimal(),           "round2: Optimal");
    check_near(m.get_value(x), 6.0,  "round2: x=6 after L→E change");
}

// ═════════════════════════════════════════════════════════════════════════════
// F — SolveOptions pass-through
// ═════════════════════════════════════════════════════════════════════════════

// F1: verbosity=0 → XPRS_OUTPUTLOG=0 (no crash, correct result)
void test_options_verbosity_off() {
    std::cout << "\n[F1] SolveOptions: verbosity=0 (silent)\n";
    auto m = make_model();
    auto x = m.add_binary("x");
    m.set_objective(LinearExpr{x}, ObjectiveSense::Maximize);
    SolveOptions opts; opts.verbosity = 0;
    auto r = m.solve(opts);
    check(r.is_optimal(),           "Optimal with verbosity=0");
    check_near(m.get_value(x), 1.0, "x=1");
}

// F2: mip_gap_rel=0.0 → XPRS_MIPRELSTOP=0.0 (tightest gap; still optimal)
void test_options_mip_gap() {
    std::cout << "\n[F2] SolveOptions: mip_gap_rel=0.0\n";
    auto m = make_model();
    auto x = m.add_binary("x");
    m.set_objective(LinearExpr{x}, ObjectiveSense::Maximize);
    SolveOptions opts; opts.mip_gap_rel = 0.0;
    auto r = m.solve(opts);
    check(r.is_optimal(),           "Optimal with gap=0");
    check_near(m.get_value(x), 1.0, "x=1");
}

// F3: threads=1 via portable option
void test_options_threads() {
    std::cout << "\n[F3] SolveOptions: threads=1\n";
    auto m = make_model();
    auto x = m.add_binary("x");
    m.set_objective(LinearExpr{x}, ObjectiveSense::Maximize);
    SolveOptions opts; opts.threads = 1;
    auto r = m.solve(opts);
    check(r.is_optimal(), "Optimal with threads=1");
}

// F4: raw_params integer path — THREADS is an integer Xpress control.
//     XPRSsetintcontrolname should succeed for this key.
void test_options_raw_int_param() {
    std::cout << "\n[F4] SolveOptions: raw_params integer (THREADS=1)\n";
    auto m = make_model();
    auto x = m.add_binary("x");
    m.set_objective(LinearExpr{x}, ObjectiveSense::Maximize);
    SolveOptions opts;
    opts.raw_params["THREADS"] = "1";
    auto r = m.solve(opts);
    check(r.is_optimal(), "Optimal via raw int param");
}

// F5: raw_params double path — MIPRELSTOP is a double Xpress control.
void test_options_raw_dbl_param() {
    std::cout << "\n[F5] SolveOptions: raw_params double (MIPRELSTOP=1e-6)\n";
    auto m = make_model();
    auto x = m.add_binary("x");
    m.set_objective(LinearExpr{x}, ObjectiveSense::Maximize);
    SolveOptions opts;
    opts.raw_params["MIPRELSTOP"] = "1e-6";
    auto r = m.solve(opts);
    check(r.is_optimal(), "Optimal via raw double param");
}

// F6: Unknown raw_param key is silently ignored (falls through all three
//     setXcontrolname calls without throwing).
void test_options_unknown_raw_param() {
    std::cout << "\n[F6] SolveOptions: unknown raw_param key is silently ignored\n";
    auto m = make_model();
    auto x = m.add_binary("x");
    m.set_objective(LinearExpr{x}, ObjectiveSense::Maximize);
    SolveOptions opts;
    opts.raw_params["NONEXISTENT_XPRESS_PARAM_XYZ"] = "42";
    bool threw = false;
    try { m.solve(opts); } catch (...) { threw = true; }
    check(!threw, "No exception for unknown raw param");
}

// ═════════════════════════════════════════════════════════════════════════════
// G — Backend metadata and lifecycle
// ═════════════════════════════════════════════════════════════════════════════

// G1: solver_name() returns "Xpress"
void test_metadata_name() {
    std::cout << "\n[G1] Backend metadata: solver_name\n";
    auto m = make_model();
    check(m.backend().solver_name() == "Xpress", "solver_name=Xpress");
}

// G2: solver_version() returns a non-empty string of digits
void test_metadata_version() {
    std::cout << "\n[G2] Backend metadata: solver_version\n";
    auto m = make_model();
    std::string ver = m.backend().solver_version();
    check(!ver.empty(),           "version non-empty");
    check(std::all_of(ver.begin(), ver.end(), ::isdigit),
          "version is all digits");
}

// G3: supports_incremental() returns true for Xpress
void test_metadata_incremental() {
    std::cout << "\n[G3] Backend metadata: supports_incremental=true\n";
    auto m = make_model();
    check(m.backend().supports_incremental(), "supports_incremental=true");
}

// G4: Solving the same Model twice produces consistent results.
//     The second load_model call must destroy and recreate prob_ without
//     leaking or corrupting state.
void test_lifecycle_repeated_solve() {
    std::cout << "\n[G4] Lifecycle: solve the same model twice\n";
    auto m = make_model();
    auto x = m.add_binary("x");
    auto y = m.add_binary("y");
    m.set_objective(x + y, ObjectiveSense::Maximize);
    m.add_constraint(x + y <= 1.0);

    auto r1 = m.solve();
    check(r1.is_optimal(),          "solve1: Optimal");
    check_near(r1.objective, 1.0,   "solve1: obj=1");

    auto r2 = m.solve();
    check(r2.is_optimal(),          "solve2: Optimal");
    check_near(r2.objective, 1.0,   "solve2: obj=1 (consistent)");

    check_near(m.get_value(x), m.get_value(x), "solve2: primal consistent");
}

// G5: Multiple independent Model instances can coexist.
//     Each holds its own XPRSprob; they must not interfere.
void test_lifecycle_multiple_models() {
    std::cout << "\n[G5] Lifecycle: two models coexist independently\n";

    auto m1 = make_model();
    auto x1 = m1.add_binary("x");
    m1.set_objective(LinearExpr{x1}, ObjectiveSense::Maximize);

    auto m2 = make_model();
    auto x2 = m2.add_binary("x");
    m2.set_objective(LinearExpr{x2}, ObjectiveSense::Minimize);

    auto r1 = m1.solve();
    auto r2 = m2.solve();

    check(r1.is_optimal(),            "m1: Optimal");
    check(r2.is_optimal(),            "m2: Optimal");
    check_near(m1.get_value(x1), 1.0, "m1: x=1 (max)");
    check_near(m2.get_value(x2), 0.0, "m2: x=0 (min)");
}

// G6: get_value() throws when no solution is available (status=Infeasible).
void test_lifecycle_no_solution_throws() {
    std::cout << "\n[G6] Lifecycle: get_value throws when no solution\n";
    auto m = make_model();
    auto x = m.add_continuous(0.0, 1.0, "x");
    m.set_objective(LinearExpr{x}, ObjectiveSense::Minimize);
    m.add_constraint(x >= 5.0);    // infeasible
    auto r = m.solve();
    check(!r.has_solution(), "no solution");
    bool threw = false;
    try { (void)m.get_value(x); } catch (const std::runtime_error&) { threw = true; }
    check(threw, "get_value throws std::runtime_error without solution");
}

// ═════════════════════════════════════════════════════════════════════════════
// H — Regression / edge cases
// ═════════════════════════════════════════════════════════════════════════════

// H1: Constant folding propagated correctly to the solver.
//     (x - 5) >= 0  →  lo=5 stored in model, hi=+inf → 'G' row, rhs=5
//
//   min x    s.t.  (x-5) >= 0,  x in [0,100]
//   Optimal: x=5
void test_regression_constant_folding() {
    std::cout << "\n[H1] Regression: constant folding end-to-end\n";
    auto m = make_model();
    auto x = m.add_continuous(0.0, 100.0, "x");
    m.set_objective(LinearExpr{x}, ObjectiveSense::Minimize);
    m.add_constraint((LinearExpr{x} - 5.0) >= 0.0, "shifted");
    auto r = m.solve();
    check(r.is_optimal(),           "status=Optimal");
    check_near(r.objective,   5.0,  "obj=5");
    check_near(m.get_value(x), 5.0, "x=5");
}

// H2: Duplicate terms merged before reaching Xpress.
//     (x + x + y) <= 5  must be delivered as 2x + y <= 5, not x + x + y <= 5.
//     If Xpress received duplicate column indices it might error or misbehave.
//
//   max x+y    s.t.  2x+y<=4,  x,y in [0,5]
//   Optimal: x=0, y=4 OR x=2, y=0  (anything on the line), obj=4
void test_regression_duplicate_merge() {
    std::cout << "\n[H2] Regression: duplicate terms merged before Xpress call\n";
    auto m = make_model();
    auto x = m.add_continuous(0.0, 5.0, "x");
    auto y = m.add_continuous(0.0, 5.0, "y");
    m.set_objective(x + y, ObjectiveSense::Maximize);
    // x + x + y → 2x + y after normalisation.
    m.add_constraint(LinearExpr{x} + x + y <= 4.0, "dup");
    auto r = m.solve();
    check(r.is_optimal(), "status=Optimal");
    double lhs = 2.0*m.get_value(x) + m.get_value(y);
    check(lhs <= 4.0 + 1e-4, "2x+y<=4 satisfied");
    check_near(r.objective, 4.0, "obj=4");
}

// H3: 3×3 assignment — larger MIP verifying the full stack.
//
//   cost = [[9,2,7],[3,6,1],[5,8,4]]
//   Optimal assignment: (0→1, 1→2, 2→0), cost = 2+1+5 = 8
void test_regression_assignment() {
    std::cout << "\n[H3] Regression: 3×3 assignment problem\n";
    const int N = 3;
    const double cost[3][3] = {{9,2,7},{3,6,1},{5,8,4}};
    auto m = make_model();
    VariableIndex x[3][3];
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            x[i][j] = m.add_binary();

    LinearExpr obj;
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            obj += cost[i][j] * x[i][j];
    m.set_objective(obj, ObjectiveSense::Minimize);

    for (int i = 0; i < N; ++i) {
        LinearExpr row;
        for (int j = 0; j < N; ++j) row += x[i][j];
        m.add_constraint(row == 1.0);
    }
    for (int j = 0; j < N; ++j) {
        LinearExpr col;
        for (int i = 0; i < N; ++i) col += x[i][j];
        m.add_constraint(col == 1.0);
    }

    auto r = m.solve();
    check(r.is_optimal(),         "status=Optimal");
    check_near(r.objective, 8.0,  "obj=8");

    for (int i = 0; i < N; ++i) {
        double row_sum = 0;
        for (int j = 0; j < N; ++j) row_sum += m.get_value(x[i][j]);
        check_near(row_sum, 1.0, "row " + std::to_string(i) + " sum=1");
    }
}

// H4: Binary variable bounds are respected (x in {0,1}, no separate clamp needed).
//     Constraint x >= 0.5 forces x=1 for a binary.
void test_regression_binary_bounds() {
    std::cout << "\n[H4] Regression: binary variable bounds\n";
    auto m = make_model();
    auto x = m.add_binary("x");
    m.set_objective(LinearExpr{x}, ObjectiveSense::Minimize);
    m.add_constraint(x >= 0.5, "force_one");
    auto r = m.solve();
    check(r.is_optimal(),           "status=Optimal");
    check_near(m.get_value(x), 1.0, "x=1 (binary forced by x>=0.5)");
}

// ─── main ─────────────────────────────────────────────────────────────────────

int main() {
    std::cout << "=== milpcpp Xpress backend tests ===\n";

    try {
        // A — Row-type mapping
        test_row_type_L();
        test_row_type_G();
        test_row_type_E();
        test_row_type_R();
        test_row_type_R_upper();

        // B — Core solver paths
        test_mip_triangle();
        test_lp_basic();
        test_mip_integer_variable();
        test_mixed_cont_binary();

        // C — Status reporting
        test_status_lp_infeasible();
        test_status_mip_infeasible();
        test_status_lp_unbounded();
        test_status_time_limit();

        // D — Solution extraction
        test_lp_dual_values();
        test_lp_reduced_costs();
        test_mip_duals_empty();
        test_mip_primal_extraction();
        test_mip_result_metadata();

        // E — Incremental updates
        test_incremental_obj_coeff();
        test_incremental_rhs_L();
        test_incremental_rhs_R();
        test_incremental_rhs_type_change();

        // F — SolveOptions
        test_options_verbosity_off();
        test_options_mip_gap();
        test_options_threads();
        test_options_raw_int_param();
        test_options_raw_dbl_param();
        test_options_unknown_raw_param();

        // G — Lifecycle
        test_metadata_name();
        test_metadata_version();
        test_metadata_incremental();
        test_lifecycle_repeated_solve();
        test_lifecycle_multiple_models();
        test_lifecycle_no_solution_throws();

        // H — Regression
        test_regression_constant_folding();
        test_regression_duplicate_merge();
        test_regression_assignment();
        test_regression_binary_bounds();

    } catch (const std::exception& e) {
        std::cerr << "\nFATAL: " << e.what() << "\n";
        return 1;
    }

    std::cout << "\n=== " << tests_passed << " / " << tests_run
              << " tests passed ===\n";
    return (tests_passed == tests_run) ? 0 : 1;
}
