"""The V5 task with calibrated starts, random meal plans and time-limit masks."""

import math

import torch

from glucoenv.env.core import setup_envs
from glucoenv.learning.batched_graph import GraphStep
from glucoenv.learning.task import normalize_observation, normalized_to_insulin
from .cohort_inputs import STARTS, UPDATES, basal, history, stack, streams
from .cohort_meals import advance


def reward(cgm):
    maximum = 10 * (1.509 * (math.log(600) ** 1.084 - 5.381)) ** 2
    risk = 10 * (1.509 * (cgm.clamp_min(1).log() ** 1.084 - 5.381)) ** 2
    return torch.where(cgm <= 40, -15., torch.where(cgm >= 600, 0., (maximum - risk) / maximum))


class Cohort:
    """One CUDA graph per five-minute decision, reused across a cohort."""

    def __init__(self, rows, banks, agent, *, validating=False):
        self.validating = validating
        self.agent = agent
        self.k = len(rows)
        self.width = STARTS if validating else rows[0].n_envs
        self.horizon = 288 if validating else rows[0].horizon
        names = [row.patients[0] for row in rows for _ in range(self.width)]
        lanes = len(names)
        self.patient = setup_envs("cuda", names, lanes, 0, solver="rk4-fused", substeps=32)
        self.bank = stack(banks)
        self.low = torch.tensor(39., device="cuda")
        self.high = torch.tensor(600., device="cuda")
        self.basal = torch.tensor([basal(p) for p in names], device="cuda")[:, None].expand(-1, 12)
        self.lane = torch.arange(lanes, device="cuda")
        self.offset = torch.arange(13, device="cuda")
        self.index = torch.zeros(1, dtype=torch.long, device="cuda")
        self.cursor = self.index.clone()
        self.day = torch.zeros((lanes, 1), dtype=torch.long, device="cuda")
        self.episode = torch.zeros_like(self.day)
        self.age = torch.zeros_like(self.day)
        self.sensor_index = self.day + 13
        warm = self.bank["warm"][:, 0]
        self.patient.states.copy_(warm[:, :13])
        self.patient._rk4_compensation.copy_(warm[:, 13:26])
        hist, self.held = history(warm, self.bank["noise"][:, :13])
        self.obs = torch.stack((hist.float(), self.basal), -1)
        # Keep innovation draw shapes and device RNGs independent of grouping.
        key = "validation_actions" if validating else "rollout"
        length = self.horizon if validating else self.horizon * UPDATES
        self.noise = torch.stack([
            torch.randn((length, self.width, 1), device="cuda",
                        generator=torch.Generator(device="cuda").manual_seed(streams(r)[key]))
            for r in rows
        ], 1)
        self.frames = torch.empty((self.horizon, lanes, 2 if validating else 32), device="cuda")
        self.graph = GraphStep(self._step, torch.device("cuda"), True)

    def state(self):
        names = ("states", "_rk4_compensation", "_last_Qsto", "is_eating", "t0", *self.patient._RESET_FLOATS)
        fields = ("index", "cursor", "day", "episode", "age", "sensor_index", "obs", "held")
        return {**{key: getattr(self.patient, key) for key in names},
                **{key: getattr(self, key) for key in fields}}

    def _normalize(self, values):
        return normalize_observation(values, self.low, self.high, .1).view(self.k, self.width, 12, 2)

    @torch.no_grad()
    def _step(self):
        patient = self.patient
        live = {key: getattr(patient, key) for key in
                ("states", "_rk4_compensation", "_last_Qsto", "is_eating", *patient._RESET_FLOATS)}
        obs = self._normalize(self.obs)
        noise = self.noise.index_select(0, self.cursor)[0]
        self.cursor.add_(1)
        if self.validating:
            outputs = [actor(x) for actor, x in zip(self.agent, obs.unbind())]
            means, logs = (torch.stack(xs) for xs in zip(*outputs))
            action = (means + logs.exp() * noise).tanh()
        else:
            sample = self.agent.collect(obs, noise)
            action = sample["actions"]
        insulin = normalized_to_insulin(action.reshape(-1, 1), .1, 8.)
        glucose = advance(patient, self.bank["meals"], self.day, self.age, insulin)
        held = (glucose + self.bank["noise"].gather(1, self.sensor_index)).clamp(39, 600)
        self.sensor_index.add_(1)
        cgm = (4 * self.held + held) / 5
        done = (cgm <= 40) | (cgm >= 600)
        hist = torch.cat((self.obs[:, 1:], torch.stack((cgm.float(), insulin), -1)), dim=1)
        if self.validating:
            # Scoring stops at the first termination. Keep graph shapes constant.
            frame = torch.cat((cgm.float(), done), 1)
            self.age.add_(1)
            self.obs.copy_(hist)
            self.held.copy_(held)
        else:
            timeout = (self.age + 1 == 2880) & ~done
            reset = done | timeout
            bootstrap = self.agent.critic.forward(self._normalize(hist), "head")
            fields = [obs, action, sample["raw_actions"], sample["old_log_probs"],
                      sample["values"], bootstrap]
            frame = torch.cat([x.reshape(len(hist), -1) for x in fields] +
                              [reward(cgm).float(), done, timeout], 1)
            self.episode.add_(reset)
            self.day.add_(reset | ((self.age + 1) % 288 == 0))
            self.age.copy_(torch.where(reset, 0, self.age + 1))
            # Never index outside the fixed input banks, even if many episodes fail.
            warm = self.bank["warm"][self.lane, self.episode[:, 0].clamp_max(self.bank["warm"].size(1) - 1)]
            start, initial = history(warm, self.bank["noise"].gather(1, self.sensor_index + self.offset))
            self.sensor_index.add_(13 * reset)
            self.obs.copy_(torch.where(reset.unsqueeze(-1), torch.stack((start.float(), self.basal), -1), hist))
            self.held.copy_(torch.where(reset, initial, held))
            patient.reset(reset)
            patient.states = torch.where(reset, warm[:, :13], patient.states)
            patient._rk4_compensation = torch.where(reset, warm[:, 13:26], patient._rk4_compensation)
        self.frames.index_copy_(0, self.index, frame.unsqueeze(0))
        self.index.add_(1).remainder_(self.horizon)
        # A graph reuses the original input addresses on every replay.
        for key, target in live.items():
            result = getattr(patient, key)
            if result is not target:
                target.copy_(result)
                setattr(patient, key, target)

    def run(self):
        for _ in range(self.horizon):
            self.graph()
        if self.validating:
            return self.frames.view(self.horizon, self.k, self.width, 2)
        if (self.episode >= self.bank["warm"].size(1) - self.horizon).any():
            raise RuntimeError("Insufficient reset inputs to guarantee another complete rollout")
        x = self.frames.view(self.horizon, self.k, self.width, 32)
        return dict(obs=x[..., :24].unflatten(-1, (12, 2)), actions=x[..., 24:25],
                    raw_actions=x[..., 25:26], old_log_probs=x[..., 26:27],
                    values=x[..., 27:28], next_values=x[..., 28:29], rewards=x[..., 29:30],
                    terminated=x[..., 30:31].bool(), truncated=x[..., 31:32].bool())
