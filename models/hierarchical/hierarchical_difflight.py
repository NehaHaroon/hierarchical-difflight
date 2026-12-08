
import torch
import torch.nn as nn

from models.hierarchical.planner import HighLevelTrafficPlanner
from models.hierarchical.goal_encoder import GoalConditionedEncoder


class HierarchicalDiffLight(nn.Module):

    def __init__(
        self,
        state_dim=2,
        hidden_dim=64,
        goal_dim=16
    ):
        super().__init__()

        self.planner = HighLevelTrafficPlanner(
            input_dim=state_dim,
            hidden_dim=hidden_dim,
            goal_dim=goal_dim
        )

        self.goal_encoder = GoalConditionedEncoder(
            state_dim=state_dim,
            goal_dim=goal_dim,
            hidden_dim=hidden_dim
        )

        self.trajectory_decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, state_dim)
        )

    def forward(self, traffic_state):

        traffic_goal = self.planner(traffic_state)

        conditioned_features = self.goal_encoder(
            traffic_state,
            traffic_goal
        )

        predicted_traffic = self.trajectory_decoder(
            conditioned_features
        )

        return predicted_traffic, traffic_goal
