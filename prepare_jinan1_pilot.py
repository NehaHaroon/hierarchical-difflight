import pickle
import numpy as np

INPUT = "memory/jinan1_generated.pkl"
MEMO_OUTPUT = "memory/jinan1_pilot_memo.pkl"
MASK_OUTPUT = "memory/jinan1_pilot_mask.pkl"

FEATURES = [
    "lane_num_vehicle_in",
    "lane_queue_vehicle_in"
]

WINDOW = 10
SEED = 42
MISSING_RATE = 0.20

with open(INPUT, "rb") as f:
    raw = pickle.load(f)

N = len(raw)
T = len(raw[0])

assert N == 12, f"Expected 12 intersections, found {N}"
assert all(len(inter) == T for inter in raw)

# One consistent missingness mask across overlapping windows.
rng = np.random.default_rng(SEED)

global_mask = (
    rng.random((N, 1, T)) >= MISSING_RATE
).astype(np.int32)

memo = {}
masks = {}

for sample_id, start in enumerate(range(T - WINDOW + 1)):
    end = start + WINDOW

    states = []
    actions = np.zeros((N, 1, WINDOW), dtype=np.float32)
    rewards = np.zeros_like(actions)

    for i in range(N):
        inter_state = {}

        for feature in FEATURES:
            values = np.stack([
                np.asarray(raw[i][t]["state"][feature])
                for t in range(start, end)
            ])

            inter_state[feature] = values[np.newaxis, :, :]

        states.append(inter_state)

        for j, t in enumerate(range(start, end)):
            actions[i, 0, j] = raw[i][t]["action"]
            rewards[i, 0, j] = raw[i][t]["reward"]

    memo[sample_id] = {
        "state": states,
        "action": actions,
        "reward": rewards
    }

    masks[sample_id] = {
        "rm_0.2": global_mask[:, :, start:end].copy()
    }

with open(MEMO_OUTPUT, "wb") as f:
    pickle.dump(memo, f, protocol=pickle.HIGHEST_PROTOCOL)

with open(MASK_OUTPUT, "wb") as f:
    pickle.dump(masks, f, protocol=pickle.HIGHEST_PROTOCOL)

print("\nJINAN1 WINDOWED DATASET READY")
print("Training sequences:", len(memo))
print("Intersections:", N)
print("Steps per sequence:", WINDOW)
print("Vehicle feature shape:",
      memo[0]["state"][0]["lane_num_vehicle_in"].shape)
print("Queue feature shape:",
      memo[0]["state"][0]["lane_queue_vehicle_in"].shape)
print("Action shape:", memo[0]["action"].shape)
print("Mask shape:", masks[0]["rm_0.2"].shape)
print("Missing rate:", round(1 - global_mask.mean(), 3))
print("Saved:", MEMO_OUTPUT)
print("Saved:", MASK_OUTPUT)
