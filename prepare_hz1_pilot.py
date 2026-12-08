import pickle
import numpy as np

with open("memory/hz1_generated.pkl", "rb") as f:
    raw = pickle.load(f)

FEATURES = ["lane_num_vehicle_in", "lane_queue_vehicle_in"]
N = len(raw)
T = len(raw[0])
WINDOW = 10

# One consistent missingness mask across all overlapping windows.
rng = np.random.default_rng(42)
global_mask = (
    rng.random((N, 1, T)) >= 0.20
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
            values = np.stack(
                [raw[i][t]["state"][feature]
                 for t in range(start, end)]
            )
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

with open("memory/hz1_pilot_memo.pkl", "wb") as f:
    pickle.dump(memo, f, protocol=pickle.HIGHEST_PROTOCOL)

with open("memory/hz1_pilot_mask.pkl", "wb") as f:
    pickle.dump(masks, f, protocol=pickle.HIGHEST_PROTOCOL)

print("WINDOWED DATASET READY")
print("Training sequences:", len(memo))
print("Intersections:", N)
print("Steps per sequence:", WINDOW)
print("State shape:", memo[0]["state"][0][FEATURES[0]].shape)
print("Action shape:", memo[0]["action"].shape)
print("Mask shape:", masks[0]["rm_0.2"].shape)
print("Missing rate:", round(1 - global_mask.mean(), 3))
print("Saved both pilot files.")
