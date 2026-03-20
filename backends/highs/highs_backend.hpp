#pragma once

#include "milpcpp/backend.hpp"

class Highs;

namespace milpcpp {

class HiGHSBackend : public ISolverBackend {
public:
    HiGHSBackend();
    ~HiGHSBackend() override;

    HiGHSBackend(const HiGHSBackend&)            = delete;
    HiGHSBackend& operator=(const HiGHSBackend&) = delete;

    // ── ISolverBackend interface ──────────────────────────────────────────

    void load_model(const ModelData& data, const SolveOptions& opts) override;
    SolveResult solve()                                              override;

    std::vector<double> get_primal_values()  const override;
    std::vector<double> get_dual_values()    const override;
    std::vector<double> get_reduced_costs()  const override;

    std::string solver_name()    const override { return "HiGHS"; }
    std::string solver_version() const override;

    // ── Incremental row append ────────────────────────────────────────────
    //
    // Push only rows [from_con, data.n_constraints()) onto the already-loaded
    // HiGHS instance using addRows() — no clear/reload needed.
    // Cost: O(new_nnz) instead of O(total_nnz).

    bool supports_append_constraints() const override { return true; }
    void append_constraints(const ModelData& data, int32_t from_con) override;

    // ── Point updates ─────────────────────────────────────────────────────

    bool supports_incremental() const override { return true; }

    void update_objective_coefficient(int32_t var, double value,
                                      const ModelData& data,
                                      const SolveOptions& opts) override;

    void update_constraint_rhs(int32_t con, double lo, double hi,
                               const ModelData& data,
                               const SolveOptions& opts) override;

private:
    Highs*   highs_   = nullptr;
    bool     has_mip_ = false;
    int32_t  n_vars_  = 0;
    int32_t  n_cons_  = 0;
};

} // namespace milpcpp
