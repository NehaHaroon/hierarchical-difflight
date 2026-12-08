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

MEMO_FILE = "memory/jinan1_pilot_memo.pkl"
MASK_FILE = "memory/jinan1_pilot_mask.pkl"

OUTPUT_ROOT = "pilot_results/jinan1"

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
# EIGHT-PHASE CONFIGURATION
# ==================================================

jinan_phases = {
    1: [0, 1, 0, 1, 0, 0, 0, 0],
    2: [0, 0, 0, 0, 0, 1, 0, 1],
    3: [1, 0, 1, 0, 0, 0, 0, 0],
    4: [0, 0, 0, 0, 1, 0, 1, 0],
    5: [1, 1, 0, 0, 0, 0, 0, 0],
    6: [0, 0, 1, 1, 0, 0, 0, 0],
    7: [0, 0, 0, 0, 0, 0, 1, 1],
    8: [0, 0, 0, 0, 1, 1, 0, 0]
}

jinan_phase_list = [
    "WT_ET", "NT_ST", "WL_EL", "NL_SL",
    "WL_WT", "EL_ET", "SL_ST", "NL_NT"
]


# ==================================================
# ENVIRONMENT CONFIGURATION
# ==================================================

env_conf = copy.deepcopy(BASE_ENV)

env_conf.update({
    "MODEL_NAME": "DiffLight",
    "NUM_AGENTS": 1,

    "NUM_INTERSECTIONS": 12,
    "NUM_ROW": 3,
    "NUM_COL": 4,

    "TRAFFIC_FILE": "anon_3_4_jinan_real.json",
    "ROADNET_FILE": "roadnet_3_4.json",

    "LIST_STATE_FEATURE": [
        "lane_num_vehicle_in",
        "lane_queue_vehicle_in"
    ],

    "DIC_REWARD_INFO": {
        "queue_length": -0.25
    },

    "NUM_PHASES": 8,
    "PHASE": jinan_phases,
    "PHASE_LIST": jinan_phase_list,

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

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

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
        "PATH_TO_DATA": "data/Jinan/3_4",
        "PATH_TO_ERROR": os.path.join(work_dir, "errors"),
        "PATH_TO_MEMO": "memory"
    }

    agent = DiffLightAgent(
        dic_agent_conf=agent_conf,
        dic_traffic_env_conf=traffic_conf,
        dic_path=paths,
        cnt_round=0,
        intersection_id="0"
    )

    agent.prepare_Xs_Y(memo, masks)

    print("States:", agent.memory.states.shape)
    print("Actions:", agent.memory.actions.shape)
    print("Rewards:", agent.memory.rewards.shape)
    print("Masks:", agent.memory.obs_mask.shape)

    assert agent.memory.states.shape == (231, 12, 9, 12, 2)
    assert agent.memory.actions.shape == (231, 12, 9)
    assert agent.memory.rewards.shape == (231, 12, 9)
    assert agent.memory.obs_mask.shape == (231, 12, 9)

    optimizer = torch.optim.Adam(
        agent.model.parameters(),
        lr=agent_conf["LEARNING_RATE"]
    )

    epoch_losses = []

    for epoch in range(EPOCHS):

        loss = float(agent.train_epoch(optimizer))

        if not np.isfinite(loss):
            raise RuntimeError(
                f"Non-finite loss detected in {name}, epoch {epoch + 1}"
            )

        epoch_losses.append(loss)

        print(
            f"{name} | Epoch {epoch + 1}/{EPOCHS} "
            f"| Average loss: {loss:.6f}"
        )

    agent.reset_parameters()
    agent.save_network("final")

    loss_path = os.path.join(
        work_dir, "training_loss.csv"
    )

    with open(loss_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "training_loss"])

        for i, loss in enumerate(epoch_losses, start=1):
            writer.writerow([i, loss])

    metadata = {
        "dataset": "Jinan1 generated pilot",
        "traffic_file": "anon_3_4_jinan_real.json",
        "seed": SEED,
        "intersections": 12,
        "actions": 8,
        "windows": len(memo),
        "window_length": 10,
        "horizon": 9,
        "cond_step": 6,
        "missing_pattern": "rm_0.2",
        "epochs": EPOCHS,
        "steps_per_epoch": STEPS_PER_EPOCH,
        "batch_size": BATCH_SIZE,
        "use_planner": use_planner,
        "device": "CPU",
        "training_losses": epoch_losses
    }

    with open(
        os.path.join(work_dir, "metadata.json"), "w"
    ) as f:
        json.dump(metadata, f, indent=4)

    return epoch_losses


# ==================================================
# RUN BOTH EXPERIMENTS
# ==================================================

baseline_losses = train_experiment(
    "baseline", False
)

hierarchical_losses = train_experiment(
    "hierarchical", True
)


# ==================================================
# SAVE COMPARISON
# ==================================================

comparison_path = os.path.join(
    OUTPUT_ROOT, "training_comparison.csv"
)

os.makedirs(OUTPUT_ROOT, exist_ok=True)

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
            baseline_losses[i],
            hierarchical_losses[i]
        ])

print("\nJINAN1 TRAINING COMPLETED")
print("Comparison:", comparison_path)
