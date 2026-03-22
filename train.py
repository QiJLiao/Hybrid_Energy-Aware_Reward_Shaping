"""H-EARS training entry point.

Examples
--------
# SAC on Ant-v5 with default H-EARS hyperparameters
python train.py --env ant --algo sac

# TD3 on Hopper-v5, seed 22345
python train.py --env hopper --algo td3 --seed 22345

# PPO on Humanoid-v5 with custom weights
python train.py --env humanoid --algo ppo --alpha_energy 0.002 --alpha_task 0.15

# Disable H-EARS (vanilla baseline)
python train.py --env ant --algo sac --alpha_energy 0 --alpha_task 0 --lam 0
"""

import argparse
import gymnasium as gym

from hears.wrapper import HEARSWrapper
from hears.energy import (
    ant_energy, ant_task,
    hopper_energy, hopper_task,
    lunarlander_energy, lunarlander_task,
    humanoid_energy, humanoid_task,
)
from algorithms import SAC, TD3, PPO, DDPG

ENV_MAP = {
    "ant":         ("Ant-v5",         ant_energy,         ant_task),
    "hopper":      ("Hopper-v5",      hopper_energy,      hopper_task),
    "lunarlander": ("LunarLander-v3", lunarlander_energy, lunarlander_task),
    "humanoid":    ("Humanoid-v5",    humanoid_energy,    humanoid_task),
}

ALGO_MAP = {"sac": SAC, "td3": TD3, "ppo": PPO, "ddpg": DDPG}

DEFAULTS = {
    "ant":         dict(alpha_energy=0.03,  alpha_task=0.005, lam=0.01),
    "hopper":      dict(alpha_energy=0.001, alpha_task=0.5,   lam=0.0005),
    "lunarlander": dict(alpha_energy=0.001, alpha_task=0.5,   lam=0.01),
    "humanoid":    dict(alpha_energy=0.001, alpha_task=0.1,   lam=0.0001),
}

TOTAL_STEPS = {
    "ant": 5_000_000, "hopper": 2_000_000,
    "lunarlander": 500_000, "humanoid": 5_000_000,
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--env",          choices=list(ENV_MAP), required=True)
    p.add_argument("--algo",         choices=list(ALGO_MAP), default="sac")
    p.add_argument("--seed",         type=int,   default=12345)
    p.add_argument("--total_steps",  type=int,   default=None)
    p.add_argument("--alpha_energy", type=float, default=None)
    p.add_argument("--alpha_task",   type=float, default=None)
    p.add_argument("--lam",          type=float, default=None)
    p.add_argument("--gamma",        type=float, default=0.99)
    p.add_argument("--log_dir",      type=str,   default=None)
    p.add_argument("--save_dir",     type=str,   default=None)
    return p.parse_args()


def main():
    args = parse_args()

    env_name, energy_fn, task_fn = ENV_MAP[args.env]
    defaults = DEFAULTS[args.env]

    alpha_energy = args.alpha_energy if args.alpha_energy is not None else defaults["alpha_energy"]
    alpha_task   = args.alpha_task   if args.alpha_task   is not None else defaults["alpha_task"]
    lam          = args.lam          if args.lam          is not None else defaults["lam"]
    total_steps  = args.total_steps  if args.total_steps  is not None else TOTAL_STEPS[args.env]

    log_dir  = args.log_dir  or f"logs/{args.algo}_{args.env}_seed{args.seed}"
    save_dir = args.save_dir or f"models/{args.algo}_{args.env}_seed{args.seed}"

    base_env = gym.make(env_name)
    env = HEARSWrapper(
        base_env,
        energy_fn=energy_fn,
        task_fn=task_fn,
        alpha_energy=alpha_energy,
        alpha_task=alpha_task,
        lam=lam,
        gamma=args.gamma,
    )

    AlgoCls = ALGO_MAP[args.algo]
    agent = AlgoCls(env, gamma=args.gamma, log_dir=log_dir, save_dir=save_dir)

    print(f"[H-EARS] env={env_name}  algo={args.algo.upper()}  seed={args.seed}")
    print(f"         alpha_energy={alpha_energy}  alpha_task={alpha_task}  lambda={lam}")
    print(f"         total_steps={total_steps}  log={log_dir}")

    agent.learn(total_steps=total_steps, seed=args.seed)
    env.close()


if __name__ == "__main__":
    main()
