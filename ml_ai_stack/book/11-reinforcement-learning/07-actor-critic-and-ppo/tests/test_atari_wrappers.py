import numpy as np
import pytest

from atari_wrappers import (CatchGame, ClipReward, EpisodicLife, FrameStack, GrayResize, MaxAndSkip, SyncVectorEnv,
                            make_env)


class Ramp:
    """Frame t is the constant image t (shape 4x4x3); reward 1 each step; ends after n steps."""
    n_actions = 2

    def __init__(self, n=10):
        self.t, self.n = 0, n

    def reset(self, **kw):
        self.t = 0
        return np.full((4, 4, 3), 0, np.uint8), {"lives": 1}

    def step(self, a):
        self.t += 1
        return np.full((4, 4, 3), self.t, np.uint8), 1.0, self.t >= self.n, False, {"lives": 1}


def test_frame_skip_returns_the_max_of_the_last_two_frames_and_sums_rewards():
    env = CatchGame(seed=0)
    ref = CatchGame(seed=0)
    env.reset(); ref.reset()
    wrapped = MaxAndSkip(env, 4)
    obs, r, *_ = wrapped.step(0)
    frames, total = [], 0.0
    for _ in range(4):
        o, rr, *_ = ref.step(0)
        frames.append(o); total += rr
    assert np.array_equal(obs, np.maximum(frames[-1], frames[-2])) and r == total


def test_max_pooling_recovers_the_flickering_ball():
    env = CatchGame(seed=1)
    env.reset()
    f1 = env.step(0)[0]            # t = 1 (odd): ball not drawn
    f2 = env.step(0)[0]            # t = 2 (even): ball drawn
    red = lambda f: int((f[..., 0] == 255).sum())
    assert red(f1) == 0 and red(f2) > 0 and red(np.maximum(f1, f2)) == red(f2)
    env2 = CatchGame(seed=1); env2.reset()
    single = [red(env2.step(0)[0]) for _ in range(6)]
    assert 0 in single and max(single) > 0                    # single frames sometimes hide the ball


def test_frame_skip_stops_at_episode_end():
    w = MaxAndSkip(Ramp(10), 4)
    w.reset()
    for _ in range(2):
        w.step(0)
    obs, r, te, tr, _ = w.step(0)              # frames 9, 10 (ends after 2 frames)
    assert te and r == 2.0 and obs[0, 0, 0] == 10


def test_grayscale_and_resize():
    class Red(Ramp):
        def reset(self, **kw):
            return np.tile(np.array([255, 0, 0], np.uint8), (40, 40, 1)), {"lives": 1}
    g = GrayResize(Red(), 20)
    obs, _ = g.reset()
    assert obs.shape == (20, 20) and obs.dtype == np.float32 and np.allclose(obs, 0.299)
    img = np.zeros((40, 40, 3), np.uint8); img[:2, :2] = 255
    assert np.isclose(g._proc(img)[0, 0], 1.0) and g._proc(img)[0, 1] == 0


def test_frame_stack_keeps_order_and_resets_correctly():
    fs = FrameStack(Ramp(10), 4)
    obs, _ = fs.reset()
    assert obs.shape == (4, 4, 4, 3) and np.all(obs == 0)            # the first frame repeated
    for t in range(1, 6):
        obs, *_ = fs.step(0)
        expected = [max(t - 3 + i, 0) for i in range(4)]
        assert [int(f[0, 0, 0]) for f in obs] == expected               # oldest first, newest last
    obs, _ = fs.reset()
    assert np.all(obs == 0)                                           # no frames leak from the previous episode


def test_reward_clipping():
    class R(Ramp):
        def step(self, a):
            o, _, te, tr, i = super().step(a)
            return o, [-7.0, 0.0, 12.5][self.t % 3], te, tr, i
    c = ClipReward(R())
    c.reset()
    assert [c.step(0)[1] for _ in range(3)] == [0.0, 1.0, -1.0]


def test_episodic_life_ends_the_episode_on_a_lost_life_but_not_the_game():
    env = EpisodicLife(CatchGame(seed=0))
    env.reset()
    terminations, resets, steps = 0, 0, 0
    over = False
    while not over and steps < 5000:
        _, _, te, tr, info = env.step(0)                                # never move: lose lives quickly
        steps += 1
        if te or tr:
            terminations += 1
            over = env.real_done
            if not over:
                env.reset()
                resets += 1
    assert terminations == 3 and resets == 2 and info["lives"] == 0


def test_make_env_shapes_and_types():
    env = make_env(0)
    obs, _ = env.reset()
    assert obs.shape == (4, 20, 20) and obs.dtype == np.float32 and 0 <= obs.min() and obs.max() <= 1
    for _ in range(50):
        obs, r, te, tr, _ = env.step(1)
        assert r in (-1.0, 0.0, 1.0) and obs.shape == (4, 20, 20)
        if te or tr:
            obs, _ = env.reset()


def test_vector_env_autoresets_and_stacks():
    v = SyncVectorEnv([lambda s=s: make_env(s) for s in range(3)])
    obs = v.reset()
    assert obs.shape == (3, 4, 20, 20)
    ended = 0
    for _ in range(400):
        obs, r, te, tr = v.step(np.zeros(3, int))
        assert obs.shape == (3, 4, 20, 20) and r.shape == te.shape == tr.shape == (3,)
        ended += int(te.sum() + tr.sum())
    assert ended > 0
