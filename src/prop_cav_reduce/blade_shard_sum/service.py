"""Centered parallel moment merge and polynomial normal-equation solver."""

from decimal import Decimal, localcontext
import hashlib
import math
from typing import Sequence

from prop_cav_reduce.cavitation_norm.contracts import NormalizedSample
from prop_cav_reduce.hydro_ckpt_wal.contracts import StalePolicyError

from .contracts import NormalEquationSolution, ShardMoments

_DEC_PREC = 34


def _moment_digest(
    policy_version: str,
    count: int,
    mean_x: Sequence[float],
    mean_y: float,
    cov_xy: Sequence[float],
) -> str:
    payload = f"{policy_version}|{count}|" + ",".join(f"{v:.8f}" for v in mean_x)
    payload += f"|{mean_y:.8f}|" + ",".join(f"{v:.8f}" for v in cov_xy)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _empty_moments(shard_id: str, policy_version: str, dim: int) -> ShardMoments:
    zeros = (0.0,) * dim
    return ShardMoments(
        shard_id, policy_version, 0, dim, zeros, 0.0, 0.0, zeros,
        tuple(zeros for _ in range(dim)), zeros, 0.0, 0.0,
        _moment_digest(policy_version, 0, zeros, 0.0, zeros),
    )


def summarize_shard(
    shard_id: str, samples: Sequence[NormalizedSample], policy_version: str,
    feature_dim: int = 7, use_raw_poly: bool = False,
) -> ShardMoments:
    """Compute centered two-pass shard moments, ignoring padding and isolated taps."""
    valid = [item for item in samples if item.valid_mask == 1 and item.weight > 0.0]
    for item in valid:
        if item.policy_version != policy_version:
            raise StalePolicyError(f"shard {shard_id} sample policy {item.policy_version} != active {policy_version}")
    if not valid:
        return _empty_moments(shard_id, policy_version, feature_dim)
    valid.sort(key=lambda s: s.canonical_key)
    dim = len(valid[0].raw_poly if use_raw_poly else valid[0].features)
    n_count = len(valid)
    with localcontext() as ctx:
        ctx.prec = _DEC_PREC
        dec_n = Decimal(n_count)
        rows_x = [[Decimal.from_float(v) for v in (item.raw_poly if use_raw_poly else item.features)] for item in valid]
        rows_y = [Decimal.from_float(item.target_kt) for item in valid]
        rows_kq = [Decimal.from_float(item.target_kq) for item in valid]
        weights = [Decimal.from_float(item.weight) for item in valid]
        anchor_x, anchor_y, anchor_kq = rows_x[0], rows_y[0], rows_kq[0]
        sum_dx = [Decimal(0) for _ in range(dim)]
        sum_dy, sum_dkq, weight_sum = Decimal(0), Decimal(0), Decimal(0)
        for idx in range(n_count):
            row = rows_x[idx]
            for j in range(dim):
                sum_dx[j] += row[j] - anchor_x[j]
            sum_dy += rows_y[idx] - anchor_y
            sum_dkq += rows_kq[idx] - anchor_kq
            weight_sum += weights[idx]
        mean_x_dec = [anchor_x[j] + sum_dx[j] / dec_n for j in range(dim)]
        mean_y_dec, mean_kq_dec = anchor_y + sum_dy / dec_n, anchor_kq + sum_dkq / dec_n
        cov_xx_dec = [[Decimal(0) for _ in range(dim)] for _ in range(dim)]
        cov_xy_dec = [Decimal(0) for _ in range(dim)]
        m2_y_dec = Decimal(0)
        for idx in range(n_count):
            dx = [rows_x[idx][j] - mean_x_dec[j] for j in range(dim)]
            dy = rows_y[idx] - mean_y_dec
            m2_y_dec += dy * dy
            for j in range(dim):
                dx_j = dx[j]
                cov_xy_dec[j] += dx_j * dy
                for k in range(j, dim):
                    cov_xx_dec[j][k] += dx_j * dx[k]
        for j in range(dim):
            for k in range(j):
                cov_xx_dec[j][k] = cov_xx_dec[k][j]
        mean_x = tuple(float(v) for v in mean_x_dec)
        mean_y, mean_kq = float(mean_y_dec), float(mean_kq_dec)
        m2_x = tuple(float(cov_xx_dec[j][j]) for j in range(dim))
        cov_xx = tuple(tuple(float(cov_xx_dec[j][k]) for k in range(dim)) for j in range(dim))
        cov_xy = tuple(float(v) for v in cov_xy_dec)
        m2_y, w_sum = float(m2_y_dec), float(weight_sum)
    return ShardMoments(
        shard_id, policy_version, n_count, dim, mean_x, mean_y, mean_kq, m2_x, cov_xx,
        cov_xy, m2_y, w_sum, _moment_digest(policy_version, n_count, mean_x, mean_y, cov_xy),
    )


def _merge_pair_decimal(acc: dict, nxt: ShardMoments) -> dict:
    n_a = acc["count"]
    n_b = nxt.count
    dim = acc["dim"]
    dec_na = Decimal(n_a)
    dec_nb = Decimal(n_b)
    dec_nab = Decimal(n_a + n_b)
    scale = (dec_na * dec_nb) / dec_nab

    mu_a = acc["mean_x"]
    mu_b = [Decimal.from_float(v) for v in nxt.mean_x]
    delta_x = [mu_b[j] - mu_a[j] for j in range(dim)]

    y_a = acc["mean_y"]
    y_b = Decimal.from_float(nxt.mean_y)
    delta_y = y_b - y_a

    kq_a = acc["mean_kq"]
    kq_b = Decimal.from_float(nxt.mean_kq)
    delta_kq = kq_b - kq_a

    merged_mu = [mu_a[j] + delta_x[j] * (dec_nb / dec_nab) for j in range(dim)]
    merged_y = y_a + delta_y * (dec_nb / dec_nab)
    merged_kq = kq_a + delta_kq * (dec_nb / dec_nab)

    cov_xx = acc["cov_xx"]
    cov_xy = acc["cov_xy"]
    for j in range(dim):
        dx_j = delta_x[j]
        cov_xy[j] = cov_xy[j] + Decimal.from_float(nxt.cov_xy[j]) + dx_j * delta_y * scale
        for k in range(j, dim):
            val = cov_xx[j][k] + Decimal.from_float(nxt.cov_xx[j][k]) + dx_j * delta_x[k] * scale
            cov_xx[j][k] = val
            cov_xx[k][j] = val

    return {
        "dim": dim,
        "count": n_a + n_b,
        "mean_x": merged_mu,
        "mean_y": merged_y,
        "mean_kq": merged_kq,
        "cov_xx": cov_xx,
        "cov_xy": cov_xy,
        "m2_y": acc["m2_y"] + Decimal.from_float(nxt.m2_y) + (delta_y * delta_y) * scale,
        "weight_sum": acc["weight_sum"] + Decimal.from_float(nxt.weight_sum),
    }


def merge_shard_moments(
    shards: Sequence[ShardMoments],
    policy_version: str,
    feature_dim: int = 7,
) -> ShardMoments:
    """Merge centered shard moments in parallel without order sensitivity."""
    for shard in shards:
        if shard.policy_version != policy_version:
            raise StalePolicyError(
                f"shard {shard.shard_id} policy {shard.policy_version} != active {policy_version}"
            )

    non_empty = [shard for shard in shards if shard.count > 0]
    if not non_empty:
        return _empty_moments("merged-empty", policy_version, feature_dim)

    first = non_empty[0]
    dim = first.feature_dim

    with localcontext() as ctx:
        ctx.prec = _DEC_PREC
        acc = {
            "dim": dim,
            "count": first.count,
            "mean_x": [Decimal.from_float(v) for v in first.mean_x],
            "mean_y": Decimal.from_float(first.mean_y),
            "mean_kq": Decimal.from_float(first.mean_kq),
            "cov_xx": [[Decimal.from_float(v) for v in row] for row in first.cov_xx],
            "cov_xy": [Decimal.from_float(v) for v in first.cov_xy],
            "m2_y": Decimal.from_float(first.m2_y),
            "weight_sum": Decimal.from_float(first.weight_sum),
        }
        for shard in non_empty[1:]:
            if shard.feature_dim != dim:
                raise ValueError("all shards must share identical feature_dim")
            acc = _merge_pair_decimal(acc, shard)

        mean_x = tuple(float(v) for v in acc["mean_x"])
        mean_y = float(acc["mean_y"])
        mean_kq = float(acc["mean_kq"])
        m2_x = tuple(float(acc["cov_xx"][j][j]) for j in range(dim))
        cov_xx = tuple(tuple(float(acc["cov_xx"][j][k]) for k in range(dim)) for j in range(dim))
        cov_xy = tuple(float(v) for v in acc["cov_xy"])
        m2_y = float(acc["m2_y"])
        w_sum = float(acc["weight_sum"])

    return ShardMoments(
        shard_id="merged",
        policy_version=policy_version,
        count=acc["count"],
        feature_dim=dim,
        mean_x=mean_x,
        mean_y=mean_y,
        mean_kq=mean_kq,
        m2_x=m2_x,
        cov_xx=cov_xx,
        cov_xy=cov_xy,
        m2_y=m2_y,
        weight_sum=w_sum,
        canonical_digest=_moment_digest(policy_version, acc["count"], mean_x, mean_y, cov_xy),
    )


def solve_normal_equations(
    moments: ShardMoments,
    ridge_lambda: float = 1e-4,
) -> NormalEquationSolution:
    """Solve centered ridge normal equations (C_xx + N*lambda*I) * beta = C_xy."""
    dim = moments.feature_dim
    if moments.count == 0:
        return NormalEquationSolution(
            policy_version=moments.policy_version,
            sample_count=0,
            ridge_lambda=ridge_lambda,
            coefficients=(0.0,) * dim,
            intercept=0.0,
            residual_rms=0.0,
            condition_proxy=1.0,
            merged_moments=moments,
        )

    with localcontext() as ctx:
        ctx.prec = _DEC_PREC
        dec_n = Decimal(moments.count)
        reg_diag = dec_n * Decimal.from_float(max(ridge_lambda, 1e-12))

        mat = [
            [Decimal.from_float(moments.cov_xx[i][j]) for j in range(dim)]
            for i in range(dim)
        ]
        rhs = [Decimal.from_float(moments.cov_xy[i]) for i in range(dim)]
        diag_vals = []
        for i in range(dim):
            mat[i][i] += reg_diag
            diag_vals.append(abs(mat[i][i]))

        # Gaussian elimination with partial pivoting in high precision
        for col in range(dim):
            pivot_row = max(range(col, dim), key=lambda r: abs(mat[r][col]))
            if pivot_row != col:
                mat[col], mat[pivot_row] = mat[pivot_row], mat[col]
                rhs[col], rhs[pivot_row] = rhs[pivot_row], rhs[col]

            pivot = mat[col][col]
            if abs(pivot) < Decimal("1e-24"):
                pivot = Decimal("1e-24")
                mat[col][col] = pivot

            for row in range(col + 1, dim):
                factor = mat[row][col] / pivot
                if factor == 0:
                    continue
                for k in range(col, dim):
                    mat[row][k] -= factor * mat[col][k]
                rhs[row] -= factor * rhs[col]

        beta = [Decimal(0) for _ in range(dim)]
        for row in range(dim - 1, -1, -1):
            acc = rhs[row]
            for k in range(row + 1, dim):
                acc -= mat[row][k] * beta[k]
            beta[row] = acc / mat[row][row]

        mean_x_dec = [Decimal.from_float(v) for v in moments.mean_x]
        mean_y_dec = Decimal.from_float(moments.mean_y)
        intercept_dec = mean_y_dec - sum(beta[j] * mean_x_dec[j] for j in range(dim))

        # Centered residual sum of squares: m2_y - 2*beta^T C_xy + beta^T C_xx beta
        cxy_dec = [Decimal.from_float(v) for v in moments.cov_xy]
        cxx_orig = [
            [Decimal.from_float(moments.cov_xx[i][j]) for j in range(dim)]
            for i in range(dim)
        ]
        quad = Decimal(0)
        for i in range(dim):
            row_dot = sum(cxx_orig[i][j] * beta[j] for j in range(dim))
            quad += beta[i] * row_dot
        rss = Decimal.from_float(moments.m2_y) - Decimal(2) * sum(beta[i] * cxy_dec[i] for i in range(dim)) + quad
        if rss < 0:
            rss = Decimal(0)
        rms = math.sqrt(float(rss / dec_n))

        min_diag = min(diag_vals) if diag_vals else Decimal(1)
        max_diag = max(diag_vals) if diag_vals else Decimal(1)
        cond_proxy = float(max_diag / min_diag) if min_diag > 0 else 1.0

        coeffs = tuple(float(v) for v in beta)
        intercept = float(intercept_dec)

    return NormalEquationSolution(
        policy_version=moments.policy_version,
        sample_count=moments.count,
        ridge_lambda=ridge_lambda,
        coefficients=coeffs,
        intercept=intercept,
        residual_rms=rms,
        condition_proxy=cond_proxy,
        merged_moments=moments,
    )


def predict_kt(solution: NormalEquationSolution, features: Sequence[float]) -> float:
    """Predict thrust coefficient Kt from normalized or raw polynomial features."""
    return solution.intercept + math.fsum(
        w * x for w, x in zip(solution.coefficients, features)
    )
