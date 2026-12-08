import os
import json
import pickle
import shutil
from copy import deepcopy

from utils import config
from utils.cityflow_env import CityFlowEnv

ROOT = os.getcwd()
DATA_DIR = os.path.join(ROOT, "data", "Hangzhou", "4_4")
WORK_DIR = os.path.join(ROOT, "records", "hz1_generated")
LOG_DIR = os.path.join(WORK_DIR, "logs")
OUTPUT = os.path.join(ROOT, "memory", "hz1_generated.pkl")

os.makedirs(WORK_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)

# CityFlow resolves roadnet and flow files relative to WORK_DIR.
for filename in [
    "roadnet_4_4.json",
    "anon_4_4_hangzhou_real.json"
]:
    shutil.copy2(
        os.path.join(DATA_DIR, filename),
        os.path.join(WORK_DIR, filename)
    )

conf = deepcopy(config.dic_traffic_env_conf)

conf.update({
    "NUM_INTERSECTIONS": 16,
    "NUM_ROW": 4,
    "NUM_COL": 4,
    "RUN_COUNTS": 3600,
    "ROADNET_FILE": "roadnet_4_4.json",
    "TRAFFIC_FILE": "anon_4_4_hangzhou_real.json",
    "PATH_TO_DATA": DATA_DIR,
    "LIST_STATE_FEATURE": [
        "lane_num_vehicle_in",
        "lane_queue_vehicle_in"
    ],
    "DIC_REWARD_INFO": {"queue_length": -0.25},
    "ACTION_PATTERN": "set",
    "MIN_ACTION_TIME": 15,
    "YELLOW_TIME": 5,
    "NUM_PHASES": 4,
    "PHASE_LIST": ["WT_ET", "NT_ST", "WL_EL", "NL_SL"],
    "MISSING_PATTERN": None
})

print("Initializing HZ1 CityFlow environment...")
env = CityFlowEnv(
    path_to_log=LOG_DIR,
    path_to_work_directory=WORK_DIR,
    dic_traffic_env_conf=conf
)

state = env.reset()
steps = conf["RUN_COUNTS"] // conf["MIN_ACTION_TIME"]

print("Starting simulation:", steps, "decisions")

try:
    for t in range(steps):
        # Reproducible cyclic four-phase policy.
        actions = [
            (t // 2 + i) % 4
            for i in range(16)
        ]

        state, reward, done, avg_reward = env.step(actions)

        if (t + 1) % 20 == 0:
            print(
                "Completed:", t + 1, "/", steps,
                "| Mean reward:", round(
                    sum(avg_reward) / len(avg_reward), 4
                )
            )

        if done:
            break

    # Save raw intersection-level trajectories.
    with open(OUTPUT, "wb") as f:
        pickle.dump(env.list_inter_log, f, protocol=pickle.HIGHEST_PROTOCOL)

    print("\nDATA GENERATION COMPLETE")
    print("Output:", OUTPUT)
    print("Intersections:", len(env.list_inter_log))
    print("Recorded decisions:", [
        len(x) for x in env.list_inter_log
    ])

finally:
    if hasattr(env, "end_cityflow"):
        env.end_cityflow()
