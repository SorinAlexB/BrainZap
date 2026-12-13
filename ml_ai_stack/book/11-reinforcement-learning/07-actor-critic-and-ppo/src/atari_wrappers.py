"""Atari-style preprocessing as wrappers, on a synthetic image environment (chapter 11.7).

Environments follow the book's convention: reset() -> obs (and info), step(a) -> (obs, reward, terminated,
truncated, info). The real Atari recipe (Mnih et al. 2015) is: repeat each action for 4 frames and take the pixelwise
maximum of the last two (some games draw sprites on alternate frames), convert to grey and downsample to 84x84, stack
the last 4 frames so velocity is visible, clip rewards to their sign, and treat the loss of a life as the end of an
episode for learning purposes.
"""
from __future__ import annotations

from collections import deque

import numpy as np


class CatchGame:
    """A ball falls from the top of a size x size image; the paddle at the bottom moves left or right (actions
    0 = stay, 1 = left, 2 = right). Catching the ball pays 5, missing it costs a life (3 lives; game over at 0).
    The ball is drawn only on even frames, like a flickering Atari sprite, so a single frame can hide it."""

    n_actions = 3

    def __init__(self, size: int = 40, max_steps: int = 2000, seed: int = 0):
        self.size, self.max_steps = size, max_steps
        self.rng = np.random.default_rng(seed)
        self.lives, self.t = 3, 0
        self.ball = np.array([0, 0])
        self.paddle = size // 2

    def _new_ball(self):
        self.ball = np.array([0, int(self.rng.integers(2, self.size - 2))])

    def _frame(self) -> np.ndarray:
        img = np.zeros((self.size, self.size, 3), np.uint8)
        img[-2:, max(self.paddle - 3, 0):self.paddle + 4] = (0, 200, 0)            # green paddle
        if self.t % 2 == 0:                                                      # the ball flickers
            r, c = self.ball
            img[r:r + 2, max(c - 1, 0):c + 1] = (255, 60, 60)                    # red ball
        return img

    def reset(self, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.lives, self.t, self.paddle = 3, 0, self.size // 2
        self._new_ball()
        return self._frame(), {"lives": self.lives}

    def step(self, action: int):
        self.paddle = int(np.clip(self.paddle + {0: 0, 1: -2, 2: 2}[int(action)], 3, self.size - 4))
        self.ball[0] += 2
        self.t += 1
        reward = 0.0
        if self.ball[0] >= self.size - 2:
            if abs(self.ball[1] - self.paddle) <= 3:
                reward = 5.0
            else:
                self.lives -= 1
            self._new_ball()
        terminated = self.lives <= 0
        truncated = self.t >= self.max_steps and not terminated
        return self._frame(), reward, terminated, truncated, {"lives": self.lives}


class Wrapper:
    def __init__(self, env):
        self.env = env
        self.n_actions = env.n_actions

    def reset(self, **kw):
        return self.env.reset(**kw)

    def step(self, action):
        return self.env.step(action)


class MaxAndSkip(Wrapper):
    """Repeat the action `skip` times, sum the rewards, and return the elementwise max of the last two frames."""

    def __init__(self, env, skip: int = 4):
        super().__init__(env)
        self.skip = skip

    def step(self, action):
        total, frames = 0.0, deque(maxlen=2)
        for _ in range(self.skip):
            obs, r, terminated, truncated, info = self.env.step(action)
            frames.append(obs)
            total += r
            if terminated or truncated:
                break
        return np.maximum.reduce(list(frames)), total, terminated, truncated, info


class GrayResize(Wrapper):
    """Luminance grey (0.299 R + 0.587 G + 0.114 B), then block-average down to out x out; float values in [0, 1]."""

    def __init__(self, env, out: int = 20):
        super().__init__(env)
        self.out = out

    def _proc(self, obs):
        grey = obs @ np.array([0.299, 0.587, 0.114]) / 255.0
        k = grey.shape[0] // self.out
        return grey[:self.out * k, :self.out * k].reshape(self.out, k, self.out, k).mean(axis=(1, 3)).astype(np.float32)

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        return self._proc(obs), info

    def step(self, action):
        obs, r, te, tr, info = self.env.step(action)
        return self._proc(obs), r, te, tr, info


class FrameStack(Wrapper):
    """Stack the last k observations on a new first axis (k, H, W); at reset the first frame is repeated k times."""

    def __init__(self, env, k: int = 4):
        super().__init__(env)
        self.k = k
        self.frames = deque(maxlen=k)

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        for _ in range(self.k):
            self.frames.append(obs)
        return np.stack(self.frames), info

    def step(self, action):
        obs, r, te, tr, info = self.env.step(action)
        self.frames.append(obs)
        return np.stack(self.frames), r, te, tr, info


class ClipReward(Wrapper):
    """Replace the reward by its sign, so that one learning rate suits games with very different score scales."""

    def step(self, action):
        obs, r, te, tr, info = self.env.step(action)
        return obs, float(np.sign(r)), te, tr, info


class EpisodicLife(Wrapper):
    """Report `terminated = True` to the learner when a life is lost, but only reset the game when it is really over.

    The learner sees a short episode per life (a clearer credit-assignment signal); the true game continues."""

    def __init__(self, env):
        super().__init__(env)
        self.lives = 0
        self.real_done = True

    def reset(self, **kw):
        if self.real_done:
            obs, info = self.env.reset(**kw)
        else:                                   # a life was lost, not the game: take one no-op step to move on
            obs, _, te, tr, info = self.env.step(0)
            self.real_done = te or tr
            if self.real_done:
                obs, info = self.env.reset(**kw)
        self.lives = info["lives"]
        return obs, info

    def step(self, action):
        obs, r, te, tr, info = self.env.step(action)
        self.real_done = te or tr
        lost = info["lives"] < self.lives
        self.lives = info["lives"]
        return obs, r, te or lost, tr, info


def make_env(seed: int = 0, skip: int = 4, size: int = 40, out: int = 20, k: int = 4, clip: bool = True, life: bool = True):
    """The standard stack: game -> episodic life -> frame skip with max -> grey and resize -> frame stack -> clip."""
    env = CatchGame(size=size, seed=seed)
    if life:
        env = EpisodicLife(env)
    env = FrameStack(GrayResize(MaxAndSkip(env, skip), out), k)
    return ClipReward(env) if clip else env


class SyncVectorEnv:
    """Run several environments in lock-step in one process; finished ones are reset automatically.

    step(actions) returns stacked observations (n, ...), rewards (n,), terminated (n,), truncated (n,); the observation
    of a finished environment is already the first observation of its next episode."""

    def __init__(self, make_fns):
        self.envs = [f() for f in make_fns]
        self.n = len(self.envs)
        self.n_actions = self.envs[0].n_actions

    def reset(self):
        return np.stack([e.reset()[0] for e in self.envs])

    def step(self, actions):
        obs, rew, term, trunc = [], [], [], []
        for e, a in zip(self.envs, actions):
            o, r, te, tr, _ = e.step(int(a))
            if te or tr:
                o, _ = e.reset()
            obs.append(o); rew.append(r); term.append(te); trunc.append(tr)
        return np.stack(obs), np.array(rew), np.array(term), np.array(trunc)
