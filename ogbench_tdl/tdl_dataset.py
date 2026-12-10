"""TD lambda goal sampler for OGBench"""
import numpy as np

from utils.datasets import GCDataset


class TDLGCDataset(GCDataset):
    """GCDataset with TD lambda value goals"""

    def sample(self, batch_size, idxs=None, evaluation=False):
        if idxs is None:
            idxs = self.dataset.get_random_idxs(batch_size)
        batch = super().sample(batch_size, idxs, evaluation)

        cfg = self.config
        assert cfg['value_p_trajgoal'] == 1.0 and cfg['value_geom_sample'], 'TD lambda sampler assumes CRL value goals'
        lam, gamma = cfg['tdl_lambda'], cfg['discount']

        final_state_idxs = self.terminal_locs[np.searchsorted(self.terminal_locs, idxs)]
        remaining = final_state_idxs - idxs  # future states left
        k = np.random.geometric(p=1 - gamma, size=batch_size)
        if lam < 1.0:
            n = np.random.geometric(p=1 - lam, size=batch_size)
        else:
            n = np.full(batch_size, np.iinfo(np.int64).max // 4)
        boot = (n < remaining) & (k > n)
        goal_idxs = idxs + np.minimum(k, remaining)
        boot_idxs = idxs + np.minimum(n, remaining)

        batch['value_goals'] = self.get_observations(goal_idxs)
        batch['boot_observations'] = self.get_observations(boot_idxs)
        batch['boot_actions'] = self.dataset['actions'][boot_idxs]
        batch['boot'] = boot.astype(np.float32)
        # random other row goal
        offsets = np.random.randint(1, max(batch_size, 2), size=batch_size)
        batch['boot_col'] = (np.arange(batch_size) + offsets) % batch_size

        successes = (idxs == goal_idxs).astype(float)
        batch['masks'] = 1.0 - successes
        batch['rewards'] = successes - (1.0 if cfg['gc_negative'] else 0.0)
        return batch
