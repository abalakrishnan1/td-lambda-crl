"""Generate impls/agents/crl_tdl.py from the official OGBench CRL agent"""
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
IMPLS = os.path.join(os.getcwd(), "impls")


def sub(text, old, new):
    assert text.count(old) == 1, f"patch anchor not found exactly once:\n{old}"
    return text.replace(old, new)


src = open(os.path.join(IMPLS, "agents", "crl.py")).read()
t = src

t = sub(t, "from typing import Any\n", "import copy\nfrom typing import Any\n")
t = sub(t, "class CRLAgent(flax.struct.PyTreeNode):\n    \"\"\"Contrastive RL (CRL) agent.\n",
        "class CRLTDLAgent(flax.struct.PyTreeNode):\n    \"\"\"TD lambda contrastive RL agent\n")

# critic loss
t = sub(t, """        I = jnp.eye(batch_size)
        contrastive_loss = jax.vmap(
            lambda _logits: optax.sigmoid_binary_cross_entropy(logits=_logits, labels=I),
            in_axes=-1,
            out_axes=-1,
        )(logits)
        contrastive_loss = jnp.mean(contrastive_loss)
""", """        I = jnp.eye(batch_size)
        tdl_info = {}
        if module_name == 'critic' and 'boot' in batch:
            # MC rows keep the diagonal positive and boot rows add a weighted positive at boot_col
            boot = batch['boot']
            col = batch['boot_col']
            rows = jnp.arange(batch_size)
            t_logits = self.network.select('target_critic')(
                batch['boot_observations'], batch['value_goals'][col], actions=batch['boot_actions']
            )
            t_logits = t_logits.min(axis=0) if t_logits.ndim == 2 else t_logits
            w_raw = jnp.exp(t_logits) * (batch_size - 1)
            w = jax.lax.stop_gradient(jnp.minimum(w_raw, self.config['w_max'])) * boot
            pos = I * (1.0 - boot)[:, None] + jnp.zeros((batch_size, batch_size)).at[rows, col].add(w)
            neg = 1.0 - I
            contrastive_loss = pos[..., None] * jax.nn.softplus(-logits) + neg[..., None] * jax.nn.softplus(logits)
            contrastive_loss = jnp.mean(contrastive_loss)
            n_boot = jnp.maximum(boot.sum(), 1.0)
            tdl_info = {
                'mc_frac': 1.0 - boot.mean(),
                'w_mean': (w * boot).sum() / n_boot,
                'clip_frac': ((w_raw > self.config['w_max']) * boot).sum() / n_boot,
            }
        else:
            contrastive_loss = jax.vmap(
                lambda _logits: optax.sigmoid_binary_cross_entropy(logits=_logits, labels=I),
                in_axes=-1,
                out_axes=-1,
            )(logits)
            contrastive_loss = jnp.mean(contrastive_loss)
""")
t = sub(t, """            'logits': logits.mean(),
        }
""", """            'logits': logits.mean(),
            **tdl_info,
        }
""")

# target network
t = sub(t, """        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn)

        return self.replace(network=new_network, rng=new_rng), info
""", """        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn)
        self.target_update(new_network, 'critic')

        return self.replace(network=new_network, rng=new_rng), info

    def target_update(self, network, module_name):
        \"\"\"Polyak update of the target network as in OGBench GCIQL\"\"\"
        new_target_params = jax.tree_util.tree_map(
            lambda p, tp: p * self.config['tau'] + tp * (1 - self.config['tau']),
            self.network.params[f'modules_{module_name}'],
            self.network.params[f'modules_target_{module_name}'],
        )
        network.params[f'modules_target_{module_name}'] = new_target_params
""")
t = sub(t, """            critic=(critic_def, (ex_observations, ex_goals, ex_actions)),
            actor=(actor_def, (ex_observations, ex_goals)),
        )
""", """            critic=(critic_def, (ex_observations, ex_goals, ex_actions)),
            target_critic=(copy.deepcopy(critic_def), (ex_observations, ex_goals, ex_actions)),
            actor=(actor_def, (ex_observations, ex_goals)),
        )
""")
t = sub(t, """        network = TrainState.create(network_def, network_params, tx=network_tx)

        return cls(""", """        network = TrainState.create(network_def, network_params, tx=network_tx)

        params = network_params
        params['modules_target_critic'] = params['modules_critic']

        return cls(""")

# config
t = sub(t, "agent_name='crl',  # Agent name.", "agent_name='crl_tdl',  # Agent name.")
t = sub(t, "            discount=0.99,  # Discount factor.\n",
        "            discount=0.99,  # Discount factor.\n"
        "            tdl_lambda=1.0,  # 1 is CRL and 0 is one step TD\n"
        "            w_max=20.0,  # bootstrap weight clip\n"
        "            tau=0.005,  # target network update rate\n")
t = sub(t, "dataset_class='GCDataset',  # Dataset class name.", "dataset_class='TDLGCDataset',  # Dataset class name.")

open(os.path.join(IMPLS, "agents", "crl_tdl.py"), "w").write(t)
shutil.copy(os.path.join(HERE, "tdl_dataset.py"), os.path.join(IMPLS, "utils", "tdl_dataset.py"))

# register agent and dataset class
p = os.path.join(IMPLS, "agents", "__init__.py")
s = open(p).read()
if "crl_tdl" not in s:
    s = sub(s, "from agents.crl import CRLAgent\n", "from agents.crl import CRLAgent\nfrom agents.crl_tdl import CRLTDLAgent\n")
    s = sub(s, "    crl=CRLAgent,\n", "    crl=CRLAgent,\n    crl_tdl=CRLTDLAgent,\n")
    open(p, "w").write(s)

p = os.path.join(IMPLS, "main.py")
s = open(p).read()
if "TDLGCDataset" not in s:
    s = sub(s, "from utils.datasets import Dataset, GCDataset, HGCDataset\n",
            "from utils.datasets import Dataset, GCDataset, HGCDataset\nfrom utils.tdl_dataset import TDLGCDataset\n")
    s = sub(s, "        'HGCDataset': HGCDataset,\n", "        'HGCDataset': HGCDataset,\n        'TDLGCDataset': TDLGCDataset,\n")
    open(p, "w").write(s)

# let WANDB_MODE override the hard coded online mode
p = os.path.join(IMPLS, "utils", "log_utils.py")
s = open(p).read()
if "WANDB_MODE" not in s:
    s = sub(s, "        mode=mode,\n", "        mode=__import__('os').environ.get('WANDB_MODE', mode),\n")
    open(p, "w").write(s)

print("patched:", os.path.join(IMPLS, "agents", "crl_tdl.py"))
