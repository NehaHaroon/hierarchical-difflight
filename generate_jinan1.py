import os
import pickle
import shutil
from copy import deepcopy

from utils import config
from utils.cityflow_env import CityFlowEnv

ROOT = os.getcwd()

DATA_DIR = os.path.join(ROOT, "data", "Jinan", "3_4")
WORK_DIR = os.path.join(ROOT, "records", "jinan1_generated")
LOG_DIR = os.path.join(WORK_DIR, "logs")
OUTPUT = os.path.join(ROOT, "memory", "jinan1_generated.pkl")

os.makedirs(WORK_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)

# Copy Jinan files into the simulation working directory.
for filename in [
    "roadnet_3_4.json",
    "anon_3_4_jinan_real.json"
]:
    shutil.copy2(
        os.path.join(DATA_DIR, filename),
        os.path.join(WORK_DIR, filename)
    )

# Eight active phases. CityFlow phase 0 is reserved for transition.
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

conf = deepcopy(config.dic_traffic_env_conf)

conf.update({
    "NUM_INTERSECTIONS": 12,
    "NUM_ROW": 3,
    "NUM_COL": 4,

    "RUN_COUNTS": 3600,
    "ROADNET_FILE": "roadnet_3_4.json",
    "TRAFFIC_FILE": "anon_3_4_jinan_real.json",
    "PATH_TO_DATA": DATA_DIR,

    "LIST_STATE_FEATURE": [
        "lane_num_vehicle_in",
        "lane_queue_vehicle_in"
    ],

    "DIC_REWARD_INFO": {"queue_length": -0.25},

    "ACTION_PATTERN": "set",
    "MIN_ACTION_TIME": 15,
    "YELLOW_TIME": 5,

    "NUM_PHASES": 8,
    "PHASE": jinan_phases,
    "PHASE_LIST": jinan_phase_list,

    "MISSING_PATTERN": None
})

print("Initializing Jinan1 CityFlow environment...")

env = CityFlowEnv(
    path_to_log=LOG_DIR,
    path_to_work_directory=WORK_DIR,
    dic_traffic_env_conf=conf
)

state = env.reset()
steps = conf["RUN_COUNTS"] // conf["MIN_ACTION_TIME"]

print("Intersections:", conf["NUM_INTERSECTIONS"])
print("Available actions:", len(conf["PHASE"]))
print("Starting simulation:", steps, "decisions")

try:
    for t in range(steps):

        # Reproducible cyclic eight-phase policy.
        actions = [
            (t // 2 + i) % 8
            for i in range(12)
        ]

        state, reward, done, avg_reward = env.step(actions)

        if (t + 1) % 20 == 0:
            print(
                "Completed:", t + 1, "/", steps,
                "| Mean reward:",
                round(sum(avg_reward) / len(avg_reward), 4)
            )

        if done:
            break

    with open(OUTPUT, "wb") as f:
        pickle.dump(
            env.list_inter_log,
            f,
            protocol=pickle.HIGHEST_PROTOCOL
        )

    print("\nJINAN1 DATA GENERATION COMPLETE")
    print("Output:", OUTPUT)
    print("Intersections:", len(env.list_inter_log))
    print("Recorded decisions:", [
        len(x) for x in env.list_inter_log
    ])

finally:
    if hasattr(env, "end_cityflow"):
        env.end_cityflow()
