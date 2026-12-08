
import torch
import torch.nn as nn


class HighLevelTrafficPlanner(nn.Module):
    """
    High-level planner for Hierarchical DiffLight.

    Input:
        traffic_state: [batch, intersections, time, features]

    Output:
        traffic_goal: [batch, intersections, time, goal_dim]
    """

    def __init__(self, input_dim=2, hidden_dim=64, goal_dim=16):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        self.goal_generator = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, goal_dim)
        )

    def forward(self, traffic_state):
        encoded_state = self.encoder(traffic_state)
        traffic_goal = self.goal_generator(encoded_state)
        return traffic_goal
