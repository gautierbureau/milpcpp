#pragma once

#include "types.hpp"

#include <vector>
#include <algorithm>

namespace milpcpp {

// ─── Single term: c * x ──────────────────────────────────────────────────────

struct LinearTerm {
    VariableIndex var;
    double        coefficient;
};

// ─── Affine expression: Σ cᵢxᵢ + constant ───────────────────────────────────
//
// Design notes:
//   - terms are stored unsorted and may contain duplicate variable indices.
//     Normalization (sort + merge) happens in ModelData when the constraint
//     is registered, not here. This keeps operator overloads O(1).
//   - lhs by-value in binary operators enables the compiler to move into the
//     accumulating operators without copies.

struct LinearExpr {
    std::vector<LinearTerm> terms;
    double                  constant = 0.0;

    LinearExpr() = default;

    // Construct directly from a variable (coefficient = 1)
    explicit LinearExpr(VariableIndex v, double c = 1.0) {
        terms.push_back({v, c});
    }

    // ── In-place arithmetic ───────────────────────────────────────────────

    LinearExpr& operator+=(LinearTerm t) {
        terms.push_back(t);
        return *this;
    }

    LinearExpr& operator+=(VariableIndex v) {
        terms.push_back({v, 1.0});
        return *this;
    }

    LinearExpr& operator+=(double c) {
        constant += c;
        return *this;
    }

    LinearExpr& operator+=(const LinearExpr& rhs) {
        terms.insert(terms.end(), rhs.terms.begin(), rhs.terms.end());
        constant += rhs.constant;
        return *this;
    }

    LinearExpr& operator-=(VariableIndex v) {
        terms.push_back({v, -1.0});
        return *this;
    }

    LinearExpr& operator-=(double c) {
        constant -= c;
        return *this;
    }

    LinearExpr& operator-=(const LinearExpr& rhs) {
        for (const auto& t : rhs.terms)
            terms.push_back({t.var, -t.coefficient});
        constant -= rhs.constant;
        return *this;
    }

    LinearExpr& operator*=(double scalar) {
        for (auto& t : terms) t.coefficient *= scalar;
        constant *= scalar;
        return *this;
    }

    LinearExpr& operator/=(double scalar) {
        return *this *= (1.0 / scalar);
    }
};

// ─── Range constraint: lo ≤ expr ≤ hi ────────────────────────────────────────
//
// This is the canonical internal form. Single-sided constraints just set
// one bound to ±inf. Equality sets lo == hi.

struct RangeConstraint {
    LinearExpr  expr;
    double      lo;   // -inf if unbounded below
    double      hi;   // +inf if unbounded above
};

// ─── Operator overloads: variable arithmetic ─────────────────────────────────

// Unary
inline LinearExpr operator-(VariableIndex x) {
    return LinearExpr{x, -1.0};
}

// scalar * var,  var * scalar
inline LinearExpr operator*(double c, VariableIndex x) { return LinearExpr{x, c}; }
inline LinearExpr operator*(VariableIndex x, double c) { return LinearExpr{x, c}; }

// var + var
inline LinearExpr operator+(VariableIndex a, VariableIndex b) {
    LinearExpr e;
    e.terms = {{a, 1.0}, {b, 1.0}};
    return e;
}

// var - var
inline LinearExpr operator-(VariableIndex a, VariableIndex b) {
    LinearExpr e;
    e.terms = {{a, 1.0}, {b, -1.0}};
    return e;
}

// var + scalar,  scalar + var
inline LinearExpr operator+(VariableIndex v, double c) {
    LinearExpr e{v};
    e.constant = c;
    return e;
}
inline LinearExpr operator+(double c, VariableIndex v) { return v + c; }

// var - scalar
inline LinearExpr operator-(VariableIndex v, double c) { return v + (-c); }

// ─── Operator overloads: expression arithmetic ───────────────────────────────

// expr OP expr  (lhs by value to allow move)
inline LinearExpr operator+(LinearExpr lhs, const LinearExpr& rhs) { lhs += rhs; return lhs; }
inline LinearExpr operator-(LinearExpr lhs, const LinearExpr& rhs) { lhs -= rhs; return lhs; }

// expr OP var
inline LinearExpr operator+(LinearExpr lhs, VariableIndex v)       { lhs += v; return lhs; }
inline LinearExpr operator-(LinearExpr lhs, VariableIndex v)       { lhs -= v; return lhs; }

// var OP expr
inline LinearExpr operator+(VariableIndex v, LinearExpr rhs)       { rhs += v; return rhs; }
inline LinearExpr operator-(VariableIndex v, const LinearExpr& rhs){
    LinearExpr e{v};
    e -= rhs;
    return e;
}

// expr OP scalar
inline LinearExpr operator+(LinearExpr lhs, double c)              { lhs += c; return lhs; }
inline LinearExpr operator-(LinearExpr lhs, double c)              { lhs -= c; return lhs; }
inline LinearExpr operator+(double c, LinearExpr rhs)              { rhs += c; return rhs; }

// expr * scalar,  scalar * expr
inline LinearExpr operator*(LinearExpr lhs, double c)              { lhs *= c; return lhs; }
inline LinearExpr operator*(double c, LinearExpr rhs)              { rhs *= c; return rhs; }
inline LinearExpr operator/(LinearExpr lhs, double c)              { lhs /= c; return lhs; }

// ─── Constraint builders: expr OP double → RangeConstraint ───────────────────
//
// These are what the user writes:
//   model.add_constraint(2*x + 3*y <= 10.0)

inline RangeConstraint operator<=(LinearExpr lhs, double rhs) {
    return {std::move(lhs), inf::neg, rhs};
}
inline RangeConstraint operator>=(LinearExpr lhs, double rhs) {
    return {std::move(lhs), rhs, inf::pos};
}
inline RangeConstraint operator==(LinearExpr lhs, double rhs) {
    return {std::move(lhs), rhs, rhs};
}

// Also allow var OP double directly (no intermediate expr needed)
inline RangeConstraint operator<=(VariableIndex v, double rhs) {
    return LinearExpr{v} <= rhs;
}
inline RangeConstraint operator>=(VariableIndex v, double rhs) {
    return LinearExpr{v} >= rhs;
}
inline RangeConstraint operator==(VariableIndex v, double rhs) {
    return LinearExpr{v} == rhs;
}

// Explicit range builder:  lo <= expr <= hi
//   Usage:  between(2*x + y, 1.0, 5.0)
inline RangeConstraint between(LinearExpr expr, double lo, double hi) {
    return {std::move(expr), lo, hi};
}

} // namespace milpcpp
