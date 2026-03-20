// examples/dc_opf_2bus.cpp
//
// DC Optimal Power Flow — theta (voltage angle) formulation
// 2-bus network: one generator, one load, one transmission line.
//
// ─── Network diagram ──────────────────────────────────────────────────────────
//
//   Bus 1 (slack)          Line 1-2           Bus 2 (load)
//   ┌──────────┐    x=0.1 p.u. (b=10 p.u.)   ┌──────────┐
//   │  Gen G1  │────────────────────────────── │  Load D  │
//   │ 0–200 MW │                               │  100 MW  │
//   └──────────┘                               └──────────┘
//
//   System base: 100 MVA
//
// ─── DC OPF theta formulation ────────────────────────────────────────────────
//
// Decision variables:
//   P_g       generator output [p.u.]     (P_g_min ≤ P_g ≤ P_g_max)
//   θ₁        voltage angle at bus 1 [rad]
//   θ₂        voltage angle at bus 2 [rad]
//   P_12      active power flow on line 1→2 [p.u.]  (auxiliary, for readability)
//
// DC power flow relation:
//   P_12 = b₁₂ (θ₁ − θ₂)       where b₁₂ = 1/x₁₂ = line susceptance
//
// Nodal power balance (Kirchhoff's current law, DC version):
//   Bus 1:  P_g         − P_12 = 0       (generator injects, line carries away)
//   Bus 2:  P_12        − P_d  = 0       (line brings in, load consumes)
//   Note: only n−1 = 1 balance equation is independent; including both makes
//         the system explicit and lets the solver report both duals.
//
// Reference (slack bus):
//   θ₁ = 0   (angle reference — removes rotational degree of freedom)
//
// Line thermal limit:
//   −P_max ≤ P_12 ≤ P_max
//
// Objective (minimise total generation cost):
//   min  c_g · P_g      (linear cost, $/p.u. · h)

#include "milpcpp.hpp"
#include "backends/highs/highs_backend.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace milpcpp;

// ─── Network parameters ───────────────────────────────────────────────────────

struct NetworkParams {
    // System base
    double mva_base = 100.0;   // MVA

    // Generator at bus 1
    double pg1_min   =   0.0;   // p.u.
    double pg1_max   =   2.0;   // p.u.  (200 MW)
    double cost_g1   =  30.0;   // $/MWh per p.u.  (= $/h at 100 MVA base)

    // Generator at bus 1
    double pg2_min   =   0.0;   // p.u.
    double pg2_max   =   1.5;   // p.u.  (200 MW)
    double cost_g2   =  45.0;   // $/MWh per p.u.  (= $/h at 100 MVA base)

    // Load at bus 2
    double pd       =   2.5;   // p.u.  (100 MW)

    // Line 1–2
    double x_line   =  0.10;   // p.u. reactance
    double p_max    =   1.2;   // p.u. thermal limit  (150 MW)

    // Angle bounds (±30° is typical in practice; ±90° for full feasibility)
    double theta_max = M_PI / 6.0;   // rad  (30°)

    double b_line() const { return 1.0 / x_line; }   // susceptance
};

// ─── Build and solve ──────────────────────────────────────────────────────────

int main() {
    NetworkParams net;

    std::cout << "=================================================\n";
    std::cout << " DC OPF — 2-bus theta formulation\n";
    std::cout << "=================================================\n\n";

    std::cout << std::fixed << std::setprecision(4);

    // ── Print network summary ─────────────────────────────────────────────
    std::cout << "Network parameters (all in p.u. on " << net.mva_base << " MVA base):\n";
    std::cout << "  Generator: P_g in [" << net.pg1_min << ", " << net.pg1_max
              << "] p.u.,  cost = " << net.cost_g1 << " $/p.u.·h\n";
    std::cout << "  Load:      P_d = " << net.pd << " p.u.  ("
              << net.pd * net.mva_base << " MW)\n";
    std::cout << "  Line:      x = " << net.x_line << " p.u.,  b = "
              << net.b_line() << " p.u.,  P_max = " << net.p_max << " p.u.\n";
    std::cout << "  Angle bounds: ±" << net.theta_max * 180.0 / M_PI << " deg\n\n";

    // ── Create model ──────────────────────────────────────────────────────
    Model model(std::make_unique<HiGHSBackend>());

    // ── Decision variables ────────────────────────────────────────────────

    // Generator active output [p.u.]
    auto Pg1 = model.add_continuous(net.pg1_min, net.pg1_max, "Pg1");
    auto Pg2 = model.add_continuous(net.pg2_min, net.pg2_max, "Pg2");

    // Voltage angles [rad] — bus 1 is the slack; the reference constraint
    // forces θ₁=0, so we could also just fix it via bounds lb=ub=0.
    // We use equality constraint form to expose the dual (locational marginal
    // price of the reference bus).
    auto theta1 = model.add_continuous(-net.theta_max, net.theta_max, "theta1");
    auto theta2 = model.add_continuous(-net.theta_max, net.theta_max, "theta2");

    // Active power flow on line 1→2, P_12 = b(θ₁−θ₂) [p.u.]
    // Bounded by the thermal limit; the definitional constraint couples it to θ.
    auto P12 = model.add_continuous(-net.p_max, net.p_max, "P12");

    // ── Objective — minimise total cost ───────────────────────────────────
    model.set_objective(net.cost_g1 * Pg1 + net.cost_g2 * Pg2, ObjectiveSense::Minimize);

    // ── Constraints ───────────────────────────────────────────────────────

    // (1) Slack bus reference: θ₁ = 0
    auto c_slack = model.add_constraint(
        theta1 == 0.0, "slack_ref");

    // (2) DC power flow definition: P_12 = b(θ₁ − θ₂)
    //     → P_12 − b·θ₁ + b·θ₂ = 0
    auto c_pflow = model.add_constraint(
        P12 - net.b_line()*theta1 + net.b_line()*theta2 == 0.0,
        "dc_flow_def");

    // (3) Nodal power balance — Bus 1 (generator bus):
    //     P_g − P_12 = 0   (generator output = line injection)
    auto c_bal1 = model.add_constraint(
        Pg1 - P12 == 0.0,
        "balance_bus1");

    // (4) Nodal power balance — Bus 2 (load bus):
    //     P_12 − P_d = 0   (line delivery = load demand)
    auto c_bal2 = model.add_constraint(
        Pg2 + P12 == net.pd,
        "balance_bus2");

    // (5) Line thermal limit: −P_max ≤ P_12 ≤ P_max
    //     Already enforced by variable bounds on P12; add as an explicit
    //     named constraint so we can read its dual (congestion rent).
    auto c_line_pos = model.add_constraint(
        P12 <= net.p_max,  "line_limit_fwd");
    auto c_line_neg = model.add_constraint(
        P12 >= -net.p_max, "line_limit_rev");

    // ── Solve ─────────────────────────────────────────────────────────────
    SolveOptions opts;
    opts.verbosity = 0;
    auto result = model.solve(opts);

    // ── Print results ─────────────────────────────────────────────────────
    std::cout << "Solve status : " << to_string(result.status) << "\n\n";

    if (!result.is_optimal()) {
        std::cerr << "Problem did not solve to optimality.\n";
        return 1;
    }

    // Primal solution
    double pg1_pu    = model.get_value(Pg1);
    double pg2_pu    = model.get_value(Pg2);
    double t1_rad   = model.get_value(theta1);
    double t2_rad   = model.get_value(theta2);
    double p12_pu   = model.get_value(P12);

    double pg1_mw    = pg1_pu  * net.mva_base;
    double pg2_mw    = pg2_pu  * net.mva_base;
    double p12_mw   = p12_pu * net.mva_base;
    double t1_deg   = t1_rad * 180.0 / M_PI;
    double t2_deg   = t2_rad * 180.0 / M_PI;
    double angle_diff_deg = (t1_rad - t2_rad) * 180.0 / M_PI;

    std::cout << "─── Primal solution ─────────────────────────────\n";
    std::cout << "  Pg1       = " << std::setw(8) << pg1_pu  << " p.u.  ("
              << pg1_mw  << " MW)\n";
    std::cout << "  Pg2       = " << std::setw(8) << pg2_pu  << " p.u.  ("
             << pg2_mw  << " MW)\n";
    std::cout << "  θ₁       = " << std::setw(8) << t1_rad << " rad  ("
              << t1_deg << " deg)  [slack]\n";
    std::cout << "  θ₂       = " << std::setw(8) << t2_rad << " rad  ("
              << t2_deg << " deg)\n";
    std::cout << "  θ₁−θ₂    = " << std::setw(8) << angle_diff_deg << " deg\n";
    std::cout << "  P_12     = " << std::setw(8) << p12_pu << " p.u.  ("
              << p12_mw << " MW)\n";
    std::cout << "  Cost     = " << std::setw(8) << result.objective
              << " $/h\n\n";

    // Dual solution (shadow prices = locational marginal prices)
    // HiGHS sign convention for a min problem: dual > 0 means constraint is
    // binding from above (increasing RHS relaxes the problem, reduces cost).
    double lmp1  = model.get_dual_value(c_bal1);
    double lmp2  = model.get_dual_value(c_bal2);
    double mu_slack = model.get_dual_value(c_slack);
    double mu_congestion_fwd = model.get_dual_value(c_line_pos);
    double mu_congestion_rev = model.get_dual_value(c_line_neg);

    std::cout << "─── Dual solution (shadow prices) ───────────────\n";
    std::cout << "  LMP bus 1 (dual c_bal1) = " << std::setw(8) << lmp1
              << " $/p.u.·h\n";
    std::cout << "  LMP bus 2 (dual c_bal2) = " << std::setw(8) << lmp2
              << " $/p.u.·h\n";
    std::cout << "  Slack ref dual          = " << std::setw(8) << mu_slack  << "\n";
    std::cout << "  Line fwd limit dual     = " << std::setw(8) << mu_congestion_fwd << "\n";
    std::cout << "  Line rev limit dual     = " << std::setw(8) << mu_congestion_rev << "\n\n";

    // ── Verify solution manually ──────────────────────────────────────────
    std::cout << "─── Manual verification ─────────────────────────\n";

    double p12_check = net.b_line() * (t1_rad - t2_rad);
    double bal1_resid = pg1_pu - p12_pu;
    double bal2_resid = pg2_pu + p12_pu - net.pd;
    double flow_loading = std::abs(p12_pu) / net.p_max * 100.0;

    std::cout << "  P_12 from b(θ₁−θ₂) = " << p12_check
              << " p.u.  (should match P_12)\n";
    std::cout << "  Balance bus 1 residual: P_g − P_12 = "
              << bal1_resid << " (should be 0)\n";
    std::cout << "  Balance bus 2 residual: P_12 − P_d = "
              << bal2_resid << " (should be 0)\n";
    std::cout << "  Line loading: " << flow_loading << "% of limit\n";

    bool ok = std::abs(p12_check - p12_pu) < 1e-5
           && std::abs(bal1_resid)           < 1e-5
           && std::abs(bal2_resid)           < 1e-5
           && std::abs(t1_rad)               < 1e-5;

    std::cout << "\n  All checks: " << (ok ? "PASS ✓" : "FAIL ✗") << "\n\n";

    // ── Parametric study: tighten line limit ──────────────────────────────
    //
    // Reduce P_max from 1.5 to 0.8 p.u. to force congestion.
    // With a congested line the demand can't be met — this becomes infeasible
    // on a 2-bus system unless we add load shedding.  We demonstrate the
    // infeasibility detection instead.

    // std::cout << "─── Parametric: tighten line limit to 0.8 p.u. ─\n";
    // {
    //     Model m2(std::make_unique<HiGHSBackend>());
    //
    //     auto Pg2     = m2.add_continuous(net.pg2_min, net.pg2_max,   "Pg2");
    //     auto t1_2    = m2.add_continuous(-net.theta_max, net.theta_max, "theta1");
    //     auto t2_2    = m2.add_continuous(-net.theta_max, net.theta_max, "theta2");
    //     auto P12_2   = m2.add_continuous(-0.8, 0.8, "P12");   // tighter limit
    //
    //     m2.set_objective(net.cost_g * Pg2, ObjectiveSense::Minimize);
    //
    //     m2.add_constraint(LinearExpr{t1_2} == 0.0,            "slack_ref");
    //     m2.add_constraint(LinearExpr{P12_2}
    //                       - net.b_line()*t1_2
    //                       + net.b_line()*t2_2 == 0.0,         "dc_flow_def");
    //     m2.add_constraint(LinearExpr{Pg2} - P12_2 == 0.0,    "balance_bus1");
    //     m2.add_constraint(LinearExpr{P12_2} == net.pd,         "balance_bus2");
    //
    //     auto r2 = m2.solve(opts);
    //     std::cout << "  Status with P_max=0.8: " << to_string(r2.status) << "\n";
    //     std::cout << "  (Infeasible expected — demand 1.0 p.u. > line limit 0.8 p.u.)\n\n";
    // }

    // ── Parametric study: scale up load until line saturates ─────────────
    //
    // Find the maximum load P_d such that the line is not congested.
    // With no congestion: P_12 = P_d ≤ P_max → P_d_max = 1.5 p.u.

    std::cout << "─── Parametric: load sweep ──────────────────────\n";
    std::cout << "  P12_max    │ P_g2        │ P_g1      │ Cost      │ Status\n";
    std::cout << "  ───────────┼────────────-┼───────────┼───────────┼─────────\n";

    for (double p12max_sweep : {2.0, 1.5, 1.2, 1.0, 0.8, 0.6}) {
        Model ms(std::make_unique<HiGHSBackend>());

        auto Pg1_s  = ms.add_continuous(net.pg1_min, net.pg1_max,      "Pg1");
        auto Pg2_s  = ms.add_continuous(net.pg2_min, net.pg2_max,      "Pg2");
        auto t1_s  = ms.add_continuous(-net.theta_max, net.theta_max, "theta1");
        auto t2_s  = ms.add_continuous(-net.theta_max, net.theta_max, "theta2");
        auto P12_s = ms.add_continuous(-p12max_sweep, p12max_sweep,        "P12");

        ms.set_objective(net.cost_g1 * Pg1_s + net.cost_g2 * Pg2_s, ObjectiveSense::Minimize);
        ms.add_constraint(t1_s == 0.0, "slack");
        ms.add_constraint(P12_s
                          - net.b_line()*t1_s
                          + net.b_line()*t2_s == 0.0, "flow");
        ms.add_constraint(Pg1_s - P12_s == 0.0, "bal1");
        ms.add_constraint(Pg2_s + P12_s == net.pd,    "bal2");

        auto rs = ms.solve(opts);

        if (rs.is_optimal()) {
            std::cout << "     " << p12max_sweep << "  │ "
                      << std::setw(10)  << ms.get_value(Pg1_s) << "  │ "
                      << std::setw(10) << ms.get_value(Pg2_s) << "  │ "
                      << std::setw(9)  << rs.objective
                      << "  │ Optimal\n";
        } else {
            std::cout << "    —         │    —        │    —        │ "
                      << to_string(rs.status) << "\n";
        }
    }

    return 0;
}
