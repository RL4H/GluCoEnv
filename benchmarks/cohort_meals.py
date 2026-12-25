"""Fuse meal announcements and meal bookkeeping for the three-meal benchmark."""

import triton
import triton.language as tl


@triton.jit
def _meal(plan, day, age, states, queue, rate, prev, actual, amount, food, stomach, eat,
          n, days, minute, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < n
    t = (tl.load(age + i, valid, 0) % 288) * 5 + minute
    p = (i * days + tl.load(day + i, valid, 0)) * 6
    grams = tl.where(t == tl.load(plan + p, valid, 0), tl.load(plan + p + 3, valid, 0), 0)
    grams += tl.where(t == tl.load(plan + p + 1, valid, 0), tl.load(plan + p + 4, valid, 0), 0)
    grams += tl.where(t == tl.load(plan + p + 2, valid, 0), tl.load(plan + p + 5, valid, 0), 0)
    total = tl.load(queue + i, valid, 0.) + grams
    consumed = tl.minimum(tl.maximum(total, 0.), tl.load(rate + i, valid, 0.))
    old = tl.load(prev + i, valid, 0.)
    start = (old <= 0.) & (consumed > 0.)
    eating = tl.load(eat + i, valid, 0).to(tl.int1) | start
    end = (old > 0.) & (consumed <= 0.)
    q = tl.load(states + i * 13, valid, 0.) + tl.load(states + i * 13 + 1, valid, 0.)
    f = tl.where(start, 0., tl.load(food + i, valid, 0.))
    tl.store(stomach + i, tl.where(start, q, tl.load(stomach + i, valid, 0.)), valid)
    tl.store(food + i, tl.where(eating, f + consumed, f), valid)
    tl.store(eat + i, eating & (~end), valid)
    tl.store(prev + i, consumed, valid)
    tl.store(actual + i, consumed, valid)
    tl.store(amount + i, consumed, valid)
    tl.store(queue + i, tl.maximum(total - consumed, 0.), valid)


def advance(patient, meals, day, age, action):
    n = patient.n_envs
    grid = (triton.cdiv(n, 128),)
    patient.action_ins.copy_(action)
    patient._last_action_ins.copy_(action)
    patient.t0.add_(5.)
    for minute in range(5):
        _meal[grid](meals, day, age, patient.states, patient.planned_meal, patient.EAT_RATE,
                    patient._last_action_CHO, patient.action_CHO, patient.to_eat,
                    patient._last_foodtaken, patient._last_Qsto, patient.is_eating,
                    n, meals.size(1), minute, BLOCK=128, num_warps=4, enable_fp_fusion=False)
        patient.states, patient._rk4_compensation = patient._integrate_fused(patient)
    return patient.observation()
