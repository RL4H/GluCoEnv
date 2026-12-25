"""CUDA float32 RK4 integration for the 13-state T1DCohort.

One thread integrates one patient for a minute. Keep meal bookkeeping, the
sensor clock and autoreset in the shared simulator. The four stage evaluations
below mirror T1DCohort._tensor_rhs, with explicit single-precision rounding.
"""
import random

import torch
import triton
import triton.language as tl


@triton.jit
def _advance(value, correction, weighted_sum, step):
    # CUDA eager division by a scalar uses multiplication by its reciprocal.
    increment = (step * weighted_sum) * (1.0 / 6.0)
    adjusted = tl.math.sub_rn(increment, correction)
    updated = tl.math.add_rn(value, adjusted)
    return updated, tl.math.sub_rn(tl.math.sub_rn(updated, value), adjusted)


@triton.jit
def _integrate(
    states, errors, new_states, new_errors, carbs, insulin, last_stomach, last_food,
    BW, KMAX, B, D, KMIN, KABS, F,
    KP1, KP2, KP3, FSNC, KE1, KE2, K1,
    K2, VM0, VMX, KM0, M1, M2, M4,
    KA1, KA2, VI, P2U, IB, KI, M30,
    KD, KSC,
    n_patients, substeps, step, BLOCK: tl.constexpr,
):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = lane < n_patients
    offset = lane * 13
    bw = tl.load(BW + lane, valid, 0.0)
    kmax = tl.load(KMAX + lane, valid, 0.0)
    b = tl.load(B + lane, valid, 0.0)
    d = tl.load(D + lane, valid, 0.0)
    kmin = tl.load(KMIN + lane, valid, 0.0)
    kabs = tl.load(KABS + lane, valid, 0.0)
    f = tl.load(F + lane, valid, 0.0)
    kp1 = tl.load(KP1 + lane, valid, 0.0)
    kp2 = tl.load(KP2 + lane, valid, 0.0)
    kp3 = tl.load(KP3 + lane, valid, 0.0)
    fsnc = tl.load(FSNC + lane, valid, 0.0)
    ke1 = tl.load(KE1 + lane, valid, 0.0)
    ke2 = tl.load(KE2 + lane, valid, 0.0)
    k1 = tl.load(K1 + lane, valid, 0.0)
    k2 = tl.load(K2 + lane, valid, 0.0)
    vm0 = tl.load(VM0 + lane, valid, 0.0)
    vmx = tl.load(VMX + lane, valid, 0.0)
    km0 = tl.load(KM0 + lane, valid, 0.0)
    m1 = tl.load(M1 + lane, valid, 0.0)
    m2 = tl.load(M2 + lane, valid, 0.0)
    m4 = tl.load(M4 + lane, valid, 0.0)
    ka1 = tl.load(KA1 + lane, valid, 0.0)
    ka2 = tl.load(KA2 + lane, valid, 0.0)
    vi = tl.load(VI + lane, valid, 0.0)
    p2u = tl.load(P2U + lane, valid, 0.0)
    ib = tl.load(IB + lane, valid, 0.0)
    ki = tl.load(KI + lane, valid, 0.0)
    m30 = tl.load(M30 + lane, valid, 0.0)
    kd = tl.load(KD + lane, valid, 0.0)
    ksc = tl.load(KSC + lane, valid, 0.0)

    cho = tl.load(carbs + lane, valid, 0.0) * 1000.0
    infusion = tl.math.div_rn(tl.load(insulin + lane, valid, 0.0) * 6000.0, bw)
    dbar = tl.load(last_stomach + lane, valid, 0.0) + tl.load(last_food + lane, valid, 0.0) * 1000.0
    aa = tl.math.div_rn(tl.math.div_rn(1.0, 1.0 - b) * 2.5, dbar + 1e-7)
    cc = tl.math.div_rn(tl.math.div_rn(1.0, d) * 2.5, dbar + 1e-7)

    # The pinned Triton compiler needs individual loop-carried tensors.
    x0 = tl.load(states + offset + 0, valid, 0.0)
    x1 = tl.load(states + offset + 1, valid, 0.0)
    x2 = tl.load(states + offset + 2, valid, 0.0)
    x3 = tl.load(states + offset + 3, valid, 0.0)
    x4 = tl.load(states + offset + 4, valid, 0.0)
    x5 = tl.load(states + offset + 5, valid, 0.0)
    x6 = tl.load(states + offset + 6, valid, 0.0)
    x7 = tl.load(states + offset + 7, valid, 0.0)
    x8 = tl.load(states + offset + 8, valid, 0.0)
    x9 = tl.load(states + offset + 9, valid, 0.0)
    x10 = tl.load(states + offset + 10, valid, 0.0)
    x11 = tl.load(states + offset + 11, valid, 0.0)
    x12 = tl.load(states + offset + 12, valid, 0.0)
    c0 = tl.load(errors + offset + 0, valid, 0.0)
    c1 = tl.load(errors + offset + 1, valid, 0.0)
    c2 = tl.load(errors + offset + 2, valid, 0.0)
    c3 = tl.load(errors + offset + 3, valid, 0.0)
    c4 = tl.load(errors + offset + 4, valid, 0.0)
    c5 = tl.load(errors + offset + 5, valid, 0.0)
    c6 = tl.load(errors + offset + 6, valid, 0.0)
    c7 = tl.load(errors + offset + 7, valid, 0.0)
    c8 = tl.load(errors + offset + 8, valid, 0.0)
    c9 = tl.load(errors + offset + 9, valid, 0.0)
    c10 = tl.load(errors + offset + 10, valid, 0.0)
    c11 = tl.load(errors + offset + 11, valid, 0.0)
    c12 = tl.load(errors + offset + 12, valid, 0.0)

    for _ in range(substeps):
        # x is the state at the start of the substep, y the RK stage state.
        y0, y1, y2, y3, y4 = x0, x1, x2, x3, x4
        y5, y6, y7, y8, y9 = x5, x6, x7, x8, x9
        y10, y11, y12 = x10, x11, x12
        for stage in tl.static_range(4):
            qsto = y0 + y1
            kgut_meal = kmin + (kmax - kmin) * 0.5 * (
                tl.math.tanh(aa * (qsto - b * dbar)) - tl.math.tanh(cc * (qsto - d * dbar)) + 2.0)
            kgut = tl.where(dbar > 0, kgut_meal, kmax)
            rat = tl.math.div_rn(f * kabs * y2, bw)
            egp = kp1 - kp2 * y3 - kp3 * y8
            renal = tl.where(y3 > ke2, ke1 * (y3 - ke2), 0.0)
            uid = tl.math.div_rn((vm0 + vmx * y6) * y4, km0 + y4)
            it = tl.math.div_rn(y5, vi)

            # Patient state order is the same as the Simglucose parameter table.
            d0 = -kmax * y0 + cho
            d1 = kmax * y0 - y1 * kgut
            d2 = kgut * y1 - kabs * y2
            d3 = (tl.maximum(egp, 0.0) + rat - fsnc - renal - k1 * y3 + k2 * y4) * (y3 >= 0)
            d4 = (-uid + k1 * y3 - k2 * y4) * (y4 >= 0)
            d5 = (-(m2 + m4) * y5 + m1 * y9 + ka1 * y10 + ka2 * y11) * (y5 >= 0)
            d6 = -p2u * y6 + p2u * (it - ib)
            d7 = -ki * (y7 - it)
            d8 = -ki * (y8 - y7)
            d9 = (-(m1 + m30) * y9 + m2 * y5) * (y9 >= 0)
            d10 = (infusion - (ka1 + kd) * y10) * (y10 >= 0)
            d11 = (kd * y10 - ka2 * y11) * (y11 >= 0)
            d12 = (-ksc * y12 + ksc * y3) * (y12 >= 0)

            # Accumulate k1 + 2*k2 + 2*k3 + k4 in eager evaluation order.
            if stage == 0:
                s0, s1, s2, s3, s4 = d0, d1, d2, d3, d4
                s5, s6, s7, s8, s9 = d5, d6, d7, d8, d9
                s10, s11, s12 = d10, d11, d12
            else:
                weight = 1.0 if stage == 3 else 2.0
                s0 += weight * d0
                s1 += weight * d1
                s2 += weight * d2
                s3 += weight * d3
                s4 += weight * d4
                s5 += weight * d5
                s6 += weight * d6
                s7 += weight * d7
                s8 += weight * d8
                s9 += weight * d9
                s10 += weight * d10
                s11 += weight * d11
                s12 += weight * d12
            if stage < 3:
                scale = step if stage == 2 else step * 0.5
                y0 = x0 + scale * d0
                y1 = x1 + scale * d1
                y2 = x2 + scale * d2
                y3 = x3 + scale * d3
                y4 = x4 + scale * d4
                y5 = x5 + scale * d5
                y6 = x6 + scale * d6
                y7 = x7 + scale * d7
                y8 = x8 + scale * d8
                y9 = x9 + scale * d9
                y10 = x10 + scale * d10
                y11 = x11 + scale * d11
                y12 = x12 + scale * d12

        x0, c0 = _advance(x0, c0, s0, step)
        x1, c1 = _advance(x1, c1, s1, step)
        x2, c2 = _advance(x2, c2, s2, step)
        x3, c3 = _advance(x3, c3, s3, step)
        x4, c4 = _advance(x4, c4, s4, step)
        x5, c5 = _advance(x5, c5, s5, step)
        x6, c6 = _advance(x6, c6, s6, step)
        x7, c7 = _advance(x7, c7, s7, step)
        x8, c8 = _advance(x8, c8, s8, step)
        x9, c9 = _advance(x9, c9, s9, step)
        x10, c10 = _advance(x10, c10, s10, step)
        x11, c11 = _advance(x11, c11, s11, step)
        x12, c12 = _advance(x12, c12, s12, step)

    tl.store(new_states + offset + 0, x0, valid)
    tl.store(new_states + offset + 1, x1, valid)
    tl.store(new_states + offset + 2, x2, valid)
    tl.store(new_states + offset + 3, x3, valid)
    tl.store(new_states + offset + 4, x4, valid)
    tl.store(new_states + offset + 5, x5, valid)
    tl.store(new_states + offset + 6, x6, valid)
    tl.store(new_states + offset + 7, x7, valid)
    tl.store(new_states + offset + 8, x8, valid)
    tl.store(new_states + offset + 9, x9, valid)
    tl.store(new_states + offset + 10, x10, valid)
    tl.store(new_states + offset + 11, x11, valid)
    tl.store(new_states + offset + 12, x12, valid)
    tl.store(new_errors + offset + 0, c0, valid)
    tl.store(new_errors + offset + 1, c1, valid)
    tl.store(new_errors + offset + 2, c2, valid)
    tl.store(new_errors + offset + 3, c3, valid)
    tl.store(new_errors + offset + 4, c4, valid)
    tl.store(new_errors + offset + 5, c5, valid)
    tl.store(new_errors + offset + 6, c6, valid)
    tl.store(new_errors + offset + 7, c7, valid)
    tl.store(new_errors + offset + 8, c8, valid)
    tl.store(new_errors + offset + 9, c9, valid)
    tl.store(new_errors + offset + 10, c10, valid)
    tl.store(new_errors + offset + 11, c11, valid)
    tl.store(new_errors + offset + 12, c12, valid)


def integrate(cohort):
    """Read the live buffers, including compensation restored from a checkpoint."""
    if not cohort.states.is_cuda or cohort.states.dtype != torch.float32:
        raise ValueError("rk4-fused requires CUDA float32 buffers")
    # Triton 2.2 uses Python's global RNG for cache file names. A resumed
    # process can hit the disk cache while a fresh one compiles. Neither
    # path should advance the experiment RNG, even on a new specialization.
    rng = random.getstate()
    try:
        return _launch(cohort)
    finally:
        random.setstate(rng)


def _launch(cohort):
    states = cohort.states.contiguous()
    errors = cohort._rk4_compensation.contiguous()
    updated = torch.empty_like(states)
    correction = torch.empty_like(errors)
    block = 32
    grid = (triton.cdiv(cohort.n_envs, block),)
    with torch.cuda.device(states.device):
        _integrate[grid](
            states, errors, updated, correction, cohort.action_CHO.contiguous(),
            cohort.action_ins.contiguous(), cohort._last_Qsto.contiguous(), cohort._last_foodtaken.contiguous(),
            cohort.BW, cohort.KMAX, cohort.B, cohort.D, cohort.KMIN, cohort.KABS,
            cohort.F, cohort.KP1, cohort.KP2, cohort.KP3, cohort.FSNC, cohort.KE1,
            cohort.KE2, cohort.K1, cohort.K2, cohort.VM0, cohort.VMX, cohort.KM0,
            cohort.M1, cohort.M2, cohort.M4, cohort.KA1, cohort.KA2, cohort.VI,
            cohort.P2U, cohort.IB, cohort.KI, cohort.M30, cohort.KD, cohort.KSC,
            cohort.n_envs, cohort.substeps, 1.0 / cohort.substeps,
            BLOCK=block, num_warps=1, enable_fp_fusion=False,
        )
    return updated, correction
