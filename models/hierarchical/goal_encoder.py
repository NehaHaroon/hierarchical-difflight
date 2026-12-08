
import torch
import torch.nn as nn


class GoalConditionedEncoder(nn.Module):

    def __init__(self, state_dim=2, goal_dim=16, hidden_dim=64):
        super().__init__()

        self.state_encoder = nn.Linear(state_dim, hidden_dim)
        self.goal_encoder = nn.Linear(goal_dim, hidden_dim)

        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

    def forward(self, traffic_state, traffic_goal):

        state_features = self.state_encoder(traffic_state)
        goal_features = self.goal_encoder(traffic_goal)

        combined = torch.cat(
            [state_features, goal_features], dim=-1
        )

        return self.fusion(combined)
