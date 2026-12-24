"""
Test which entries of the agent pool SimpleFireMPE uses for training teams
"""
import jax
import numpy as np
import pytest
from jaxmarl import make

POOL_RADS = [0.3, 0.2, 0.1, 0.1, 0.2]
# use each entry's index as its accel, so that sampled teams can be read off the state
POOL_IDS = [0, 1, 2, 3, 4]


def sample_teams(num_resets=1000, **kwargs):
    env = make("MPE_simple_fire", num_agents=3, agent_rads=POOL_RADS, agent_accels=POOL_IDS, **kwargs)
    keys = jax.random.split(jax.random.PRNGKey(0), num_resets)
    _, state = jax.vmap(env.reset)(keys)
    ids = np.asarray(state.accel).astype(int)
    assert np.allclose(state.rad[:, :3], np.array(POOL_RADS)[ids])
    return ids


def test_default_uses_first_num_agents():
    ids = sample_teams()
    assert (np.sort(ids, axis=1) == np.arange(3)).all()
    assert (ids == sample_teams(train_pool_size=3)).all()


@pytest.mark.parametrize(("pool_size", "num_teams"), [(4, 4), (5, 10)])
def test_train_pool_size(pool_size, num_teams):
    teams = np.unique(np.sort(sample_teams(train_pool_size=pool_size), axis=1), axis=0)
    assert len(teams) == num_teams
    assert teams.max() == pool_size - 1
    assert (np.diff(teams, axis=1) > 0).all()  # no agent is picked twice


@pytest.mark.parametrize("pool_size", [2, 6])
def test_invalid_train_pool_size(pool_size):
    with pytest.raises(AssertionError):
        sample_teams(train_pool_size=pool_size)
