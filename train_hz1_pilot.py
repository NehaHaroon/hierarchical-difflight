import os
import csv
import json
import pickle
import random
import copy

import numpy as np
import torch

from utils.config import (
    dic_traffic_env_conf as BASE_ENV,
    DIC_BASE_AGENT_CONF
)
from models.diffusion.difflight_agent import DiffLightAgent
import models.diffusion.difflight_agent as agent_module


# ==================================================
# CONFIGURATION
# ==================================================

SEED = 42
EPOCHS = 3
STEPS_PER_EPOCH = 10
BATCH_SIZE = 20

MEMO_FILE = "memory/hz1_pilot_memo.pkl"
MASK_FILE = "memory/hz1_pilot_mask.pkl"

OUTPUT_ROOT = "pilot_results"

torch.set_num_threads(2)


# ==================================================
# LOAD DATA
# ==================================================

with open(MEMO_FILE, "rb") as f:
    memo = pickle.load(f)

with open(MASK_FILE, "rb") as f:
    masks = pickle.load(f)

assert len(memo) == 231
assert len(masks) == 231
assert "rm_0.2" in masks[0]

print("Loaded training windows:", len(memo))
print("Missing observation pattern: rm_0.2")


# ==================================================
# ENVIRONMENT CONFIGURATION
# ==================================================

env_conf = copy.deepcopy(BASE_ENV)

env_conf.update({
    "MODEL_NAME": "DiffLight",
    "NUM_AGENTS": 1,
    "NUM_INTERSECTIONS": 16,
    "NUM_ROW": 4,
    "NUM_COL": 4,

    "TRAFFIC_FILE": "hz1_pilot.json",
    "ROADNET_FILE": "roadnet_4_4.json",

    "LIST_STATE_FEATURE": [
        "lane_num_vehicle_in",
        "lane_queue_vehicle_in"
    ],

    "DIC_REWARD_INFO": {
        "queue_length": -0.25
    },

    "HORIZON": 9,
    "COND_STEP": 6,
    "MISSING_PATTERN": "rm_0.2",

    "RUN_COUNTS": 3600,
    "TEST_MODE": False
})


# ==================================================
# AGENT CONFIGURATION
# ==================================================

agent_conf_base = copy.deepcopy(DIC_BASE_AGENT_CONF)

agent_conf_base.update({
    "LEARNING_RATE": 2e-4,
    "BATCH_SIZE": BATCH_SIZE,
    "NORMAL_FACTOR": -100,

    "EPOCHS": EPOCHS,
    "N_STEPS_PER_EPOCH": STEPS_PER_EPOCH,

    "BLOCK_DEPTH": 1,
    "DROP_DCM": False,
    "DROP_NEIGHBOR": False,
    "DROP_PRCD": False,

    "USE_UNET": False,
    "SAMPLE_STEP": 1
})


# ==================================================
# TRAINING FUNCTION
# ==================================================

def train_experiment(name, use_planner):

    print("\n" + "=" * 60)
    print("EXPERIMENT:", name)
    print("USE_PLANNER:", use_planner)
    print("=" * 60)

    # Reset random seeds for comparable initialization
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    # Reset module-level logging counters
    agent_module.step_cnt = 0
    agent_module.loss_dict = {}

    model_dir = os.path.join(
        OUTPUT_ROOT, name, "checkpoints"
    )
    work_dir = os.path.join(
        OUTPUT_ROOT, name, "logs"
    )

    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(work_dir, exist_ok=True)

    traffic_conf = copy.deepcopy(env_conf)
    agent_conf = copy.deepcopy(agent_conf_base)

    agent_conf["USE_PLANNER"] = use_planner

    paths = {
        "PATH_TO_MODEL": model_dir,
        "PATH_TO_WORK_DIRECTORY": work_dir,
        "PATH_TO_DATA": "data/Hangzhou/4_4",
        "PATH_TO_ERROR": os.path.join(work_dir, "errors"),
        "PATH_TO_MEMO": "memory"
    }

    # Initialize model
    agent = DiffLightAgent(
        dic_agent_conf=agent_conf,
        dic_traffic_env_conf=traffic_conf,
        dic_path=paths,
        cnt_round=0,
        intersection_id="0"
    )

    # Load prepared data into replay buffer
    agent.prepare_Xs_Y(memo, masks)

    print("States:", agent.memory.states.shape)
    print("Actions:", agent.memory.actions.shape)
    print("Rewards:", agent.memory.rewards.shape)
    print("Masks:", agent.memory.obs_mask.shape)

    assert agent.memory.states.shape == (231, 16, 9, 12, 2)
    assert agent.memory.actions.shape == (231, 16, 9)
    assert agent.memory.rewards.shape == (231, 16, 9)
    assert agent.memory.obs_mask.shape == (231, 16, 9)

    # Optimizer
    optimizer = torch.optim.Adam(
        agent.model.parameters(),
        lr=agent_conf["LEARNING_RATE"]
    )

    epoch_losses = []

    # Train without clearing replay buffer
    for epoch in range(EPOCHS):

        loss = agent.train_epoch(optimizer)
        loss = float(loss)

        if not np.isfinite(loss):
            raise RuntimeError(
                f"Non-finite loss detected in {name}, epoch {epoch + 1}"
            )

        epoch_losses.append(loss)

        print(
            f"{name} | Epoch {epoch + 1}/{EPOCHS} "
            f"| Average loss: {loss:.6f}"
        )

    # Synchronize EMA with final weights for this short pilot
    agent.reset_parameters()

    # Save model and EMA model
    agent.save_network("final")

    # Save loss history
    loss_path = os.path.join(work_dir, "training_loss.csv")

    with open(loss_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "training_loss"])

        for i, loss in enumerate(epoch_losses, start=1):
            writer.writerow([i, loss])

    # Save experiment details
    metadata = {
        "experiment": name,
        "planner_enabled": use_planner,
        "seed": SEED,
        "training_windows": len(memo),
        "intersections": 16,
        "horizon": 9,
        "conditioning_steps": 6,
        "missing_pattern": "rm_0.2",
        "epochs": EPOCHS,
        "steps_per_epoch": STEPS_PER_EPOCH,
        "batch_size": BATCH_SIZE,
        "losses": epoch_losses,
        "device": str(next(agent.model.parameters()).device)
    }

    with open(
        os.path.join(work_dir, "experiment_metadata.json"), "w"
    ) as f:
        json.dump(metadata, f, indent=4)

    print("Saved checkpoints:", model_dir)

    return epoch_losses


# ==================================================
# RUN BASELINE AND HIERARCHICAL MODEL
# ==================================================

results = {}

results["baseline"] = train_experiment(
    name="baseline",
    use_planner=False
)

results["hierarchical"] = train_experiment(
    name="hierarchical",
    use_planner=True
)


# ==================================================
# SAVE COMPARISON
# ==================================================

comparison_path = os.path.join(
    OUTPUT_ROOT, "training_comparison.csv"
)

with open(comparison_path, "w", newline="") as f:
    writer = csv.writer(f)

    writer.writerow([
        "epoch",
        "baseline_loss",
        "hierarchical_loss"
    ])

    for i in range(EPOCHS):
        writer.writerow([
            i + 1,
            results["baseline"][i],
            results["hierarchical"][i]
        ])

print("\n" + "=" * 60)
print("BOTH EXPERIMENTS COMPLETED")
print("=" * 60)

print("Baseline losses:", results["baseline"])
print("Hierarchical losses:", results["hierarchical"])
print("Comparison:", comparison_path)
