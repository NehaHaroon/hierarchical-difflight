import os
import csv
import copy
import gc
import random
import shutil
import tempfile

import numpy as np
import torch

from utils.config import dic_traffic_env_conf as BASE_ENV, DIC_BASE_AGENT_CONF
from utils.cityflow_env import CityFlowEnv
from models.diffusion.difflight_agent import DiffLightAgent


# ============================================================
# EVALUATION SETTINGS
# ============================================================

SEED = 42
RUN_COUNTS = 3600
MISSING_RATE = 0.20

TRAFFIC_FILES = [
    "anon_3_4_jinan_real.json"
]

ROADNET_FILE = "roadnet_3_4.json"

RESULT_DIR = "pilot_results/jinan1"
RESULT_CSV = os.path.join(RESULT_DIR, "evaluation_results.csv")

torch.set_num_threads(2)

os.makedirs(RESULT_DIR, exist_ok=True)


# ============================================================
# CONFIGURATION
# ============================================================

def make_env_config(traffic_file):
    conf = copy.deepcopy(BASE_ENV)

    conf.update({
        "MODEL_NAME": "DiffLight",
        "NUM_AGENTS": 1,
        "NUM_INTERSECTIONS": 12,
        "NUM_ROW": 3,
        "NUM_COL": 4,
        "NUM_PHASES": 8,
        "PHASE": {
            1: [0, 1, 0, 1, 0, 0, 0, 0],
            2: [0, 0, 0, 0, 0, 1, 0, 1],
            3: [1, 0, 1, 0, 0, 0, 0, 0],
            4: [0, 0, 0, 0, 1, 0, 1, 0],
            5: [1, 1, 0, 0, 0, 0, 0, 0],
            6: [0, 0, 1, 1, 0, 0, 0, 0],
            7: [0, 0, 0, 0, 0, 0, 1, 1],
            8: [0, 0, 0, 0, 1, 1, 0, 0]
        },
        "PHASE_LIST": [
            "WT_ET", "NT_ST", "WL_EL", "NL_SL",
            "WL_WT", "EL_ET", "SL_ST", "NL_NT"
        ],

        "TRAFFIC_FILE": traffic_file,
        "ROADNET_FILE": ROADNET_FILE,

        "LIST_STATE_FEATURE": [
            "lane_num_vehicle_in",
            "lane_queue_vehicle_in"
        ],

        "DIC_REWARD_INFO": {
            "queue_length": -0.25
        },

        "HORIZON": 9,
        "COND_STEP": 6,
        "REWARD": 1.0,

        "MIN_ACTION_TIME": 15,
        "RUN_COUNTS": RUN_COUNTS,

        # Original evaluator interprets rm_2 as 20%.
        "MISSING_PATTERN": "rm_2",

        "TEST_MODE": True
    })

    return conf


def make_agent_config(use_planner):
    conf = copy.deepcopy(DIC_BASE_AGENT_CONF)

    conf.update({
        "LEARNING_RATE": 2e-4,
        "BATCH_SIZE": 20,
        "NORMAL_FACTOR": -100,

        "EPOCHS": 3,
        "N_STEPS_PER_EPOCH": 10,

        "BLOCK_DEPTH": 1,
        "DROP_DCM": False,
        "DROP_NEIGHBOR": False,
        "DROP_PRCD": False,

        "USE_UNET": False,
        "SAMPLE_STEP": 1,

        "USE_PLANNER": use_planner,

        "EPSILON": 0,
        "MIN_EPSILON": 0
    })

    return conf


# ============================================================
# LOAD MODEL
# ============================================================

def load_agent(model_name, traffic_conf, use_planner, run_dir):

    checkpoint_dir = os.path.join(
        RESULT_DIR, model_name, "checkpoints"
    )

    # Verify both checkpoint files.
    for filename in ["final.pth", "final_ema.pth"]:
        path = os.path.join(checkpoint_dir, filename)
        if not os.path.isfile(path):
            raise FileNotFoundError(path)

    # Agent initialization checks whether PATH_TO_MODEL is empty.
    # Use a separate temporary empty directory, then load final weights.
    init_model_dir = tempfile.mkdtemp(
        prefix="difflight_init_",
        dir=RESULT_DIR
    )

    agent_conf = make_agent_config(use_planner)

    paths = {
        "PATH_TO_MODEL": init_model_dir,
        "PATH_TO_WORK_DIRECTORY": run_dir,
        "PATH_TO_DATA": "data/Jinan/3_4",
        "PATH_TO_ERROR": os.path.join(run_dir, "errors"),
        "PATH_TO_MEMO": "memory"
    }

    agent = DiffLightAgent(
        dic_agent_conf=agent_conf,
        dic_traffic_env_conf=traffic_conf,
        dic_path=paths,
        cnt_round=0,
        intersection_id="0"
    )

    agent.load_network("final", file_path=checkpoint_dir)

    shutil.rmtree(init_model_dir, ignore_errors=True)

    return agent


# ============================================================
# OBSERVATION BUFFER
# ============================================================

def initialize_buffers(state, horizon, initial_mask):

    state_buffer = copy.deepcopy(state)

    reward_buffer = []
    action_buffer = []
    obs_mask_buffer = []

    for i in range(len(state)):
        for feature in state[i]:
            state_buffer[i][feature] = [
                state[i][feature] for _ in range(horizon)
            ]

        reward_buffer.append([0.0] * horizon)
        action_buffer.append([0] * horizon)

        obs_mask_buffer.append(
            [0] * (horizon - 1) + [int(initial_mask[i])]
        )

    return (
        state_buffer,
        reward_buffer,
        action_buffer,
        obs_mask_buffer
    )


def update_buffers(
    state_buffer,
    reward_buffer,
    action_buffer,
    obs_mask_buffer,
    state,
    reward,
    action,
    next_mask
):

    for i in range(len(state_buffer)):

        for feature in state_buffer[i]:
            state_buffer[i][feature] = (
                state_buffer[i][feature][1:]
                + [state[i][feature]]
            )

        reward_buffer[i] = reward_buffer[i][1:] + [reward[i]]
        action_buffer[i] = action_buffer[i][1:] + [action[i]]

        obs_mask_buffer[i] = (
            obs_mask_buffer[i][1:] + [int(next_mask[i])]
        )

    return (
        state_buffer,
        reward_buffer,
        action_buffer,
        obs_mask_buffer
    )


# ============================================================
# RUN ONE EVALUATION
# ============================================================

def evaluate_model(model_name, use_planner, traffic_file, mask_schedule):

    print("\n" + "=" * 65)
    print("MODEL:", model_name)
    print("TRAFFIC:", traffic_file)
    print("PLANNER:", use_planner)
    print("=" * 65)

    scenario_name = os.path.splitext(traffic_file)[0]

    run_dir = os.path.join(
        RESULT_DIR,
        "evaluation_runs",
        scenario_name,
        model_name
    )

    log_dir = os.path.join(run_dir, "logs")

    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    # CityFlow resolves these files relative to its working directory.
    source_dir = "data/Jinan/3_4"

    shutil.copy2(
        os.path.join(source_dir, ROADNET_FILE),
        os.path.join(run_dir, ROADNET_FILE)
    )

    shutil.copy2(
        os.path.join(source_dir, traffic_file),
        os.path.join(run_dir, traffic_file)
    )

    traffic_conf = make_env_config(traffic_file)

    agent = load_agent(
        model_name,
        traffic_conf,
        use_planner,
        run_dir
    )

    env = CityFlowEnv(
        path_to_log=log_dir,
        path_to_work_directory=run_dir,
        dic_traffic_env_conf=traffic_conf
    )

    state = env.reset()

    horizon = traffic_conf["HORIZON"]
    num_steps = RUN_COUNTS // traffic_conf["MIN_ACTION_TIME"]

    state_buffer, reward_buffer, action_buffer, obs_mask_buffer = (
        initialize_buffers(
            state,
            horizon,
            mask_schedule[0]
        )
    )

    queue_values = []
    reward_values = []

    for step in range(num_steps):

        action = agent.choose_action(
            step,
            [
                state_buffer,
                reward_buffer,
                action_buffer,
                obs_mask_buffer
            ]
        )

        action = np.asarray(action, dtype=int).tolist()

        next_state, reward, done, average_rewards = env.step(action)

        # Record queue after each complete signal-control interval.
        features = env.get_feature()

        for inter_feature in features:
            queue = np.asarray(
                inter_feature["lane_queue_vehicle_in"],
                dtype=float
            )
            queue_values.append(float(np.abs(np.sum(queue))))

        # Use the interval-average reward returned by env.step().
        reward_values.extend(
            [float(x) for x in average_rewards]
        )

        state_buffer, reward_buffer, action_buffer, obs_mask_buffer = (
            update_buffers(
                state_buffer,
                reward_buffer,
                action_buffer,
                obs_mask_buffer,
                next_state,
                reward,
                action,
                mask_schedule[step + 1]
            )
        )

        if (step + 1) % 20 == 0:
            print(
                f"{model_name}: "
                f"{step + 1}/{num_steps} decisions completed"
            )

    simulated_seconds = env.get_current_time()

    result = {
        "traffic_file": traffic_file,
        "model": model_name,
        "planner_enabled": use_planner,
        "seed": SEED,
        "missing_rate": MISSING_RATE,
        "decisions": num_steps,
        "simulated_seconds": simulated_seconds,
        "average_queue_length": float(np.mean(queue_values)),
        "average_reward": float(np.mean(reward_values))
    }

    print("\nEvaluation result:")
    for key, value in result.items():
        print(f"{key}: {value}")

    # Release the CityFlow engine and model before the next run.
    del env
    del agent
    gc.collect()

    return result


# ============================================================
# MAIN
# ============================================================

def main():

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    num_steps = RUN_COUNTS // 15

    # Pre-generate one observation-mask sequence.
    # Both models receive the exact same mask at each decision.
    rng = np.random.default_rng(SEED)

    mask_schedule = (
        rng.random((num_steps + 1, 12)) >= MISSING_RATE
    ).astype(int)

    results = []

    experiments = [
        ("baseline", False),
        ("hierarchical", True)
    ]

    for traffic_file in TRAFFIC_FILES:

        for model_name, use_planner in experiments:

            result = evaluate_model(
                model_name,
                use_planner,
                traffic_file,
                mask_schedule
            )

            results.append(result)

            # Save after every completed model run.
            fieldnames = list(results[0].keys())

            with open(RESULT_CSV, "w", newline="") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=fieldnames
                )
                writer.writeheader()
                writer.writerows(results)

            print("\nCSV updated:", RESULT_CSV)

    print("\nALL EVALUATIONS COMPLETED")
    print("Final CSV:", RESULT_CSV)


if __name__ == "__main__":
    main()
