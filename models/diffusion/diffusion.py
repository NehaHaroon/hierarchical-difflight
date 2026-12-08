import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import math

# from models.diffusion.arinv_model import ARInvModel
from models.diffusion.helpers import (
    cosine_beta_schedule,
    extract,
    apply_conditioning,
    mask_loss_mean,
    Losses,
)


class GaussianInvDynDiffusion(nn.Module):
    def __init__(
        self,
        model,
        horizon,
        cond_step,
        lane_num,
        observation_dim,
        action_dim,
        eta=1,
        n_timesteps=100,
        sample_steps=1,
        loss_type="l1",
        clip_denoised=False,
        predict_epsilon=True,
        hidden_dim=256,
        action_weight=1.0,
        loss_discount=1.0,
        loss_weights=None,
        returns_condition=False,
        condition_guidance_w=0.1,
        ar_inv=False,
        train_only_inv=False,
        use_unet=False,
        use_planner=True,
        num_actions=4,
    ):
        super().__init__()

        self.horizon = horizon
        self.cond_step = cond_step
        self.lane_num = lane_num
        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.num_actions = num_actions
        self.transition_dim = observation_dim + action_dim
        self.model = model
        self.ar_inv = ar_inv
        self.train_only_inv = train_only_inv
        self.use_unet = use_unet
        self.use_planner = use_planner

        if self.ar_inv:
            self.inv_model = None
        else:
            self.inv_model = nn.Sequential(
                nn.Linear(
                    2 * (self.lane_num * self.observation_dim),
                    hidden_dim,
                ),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, self.num_actions),
            )

        self.returns_condition = returns_condition
        self.condition_guidance_w = condition_guidance_w

        betas = cosine_beta_schedule(n_timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, axis=0)
        alphas_cumprod_prev = torch.cat(
            [torch.ones(1), alphas_cumprod[:-1]]
        )

        self.eta = eta
        self.n_timesteps = int(n_timesteps)
        self.sample_steps = int(sample_steps)
        self.clip_denoised = clip_denoised
        self.predict_epsilon = predict_epsilon

        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)

        # Calculations for diffusion q(x_t | x_{t-1}) and related terms.
        self.register_buffer(
            "sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod)
        )
        self.register_buffer(
            "sqrt_alphas_cumprod_prev",
            torch.sqrt(alphas_cumprod_prev),
        )
        self.register_buffer(
            "sqrt_one_minus_alphas_cumprod",
            torch.sqrt(1.0 - alphas_cumprod),
        )
        self.register_buffer(
            "log_one_minus_alphas_cumprod",
            torch.log(1.0 - alphas_cumprod),
        )
        self.register_buffer(
            "sqrt_recip_alphas_cumprod",
            torch.sqrt(1.0 / alphas_cumprod),
        )
        self.register_buffer(
            "sqrt_recipm1_alphas_cumprod",
            torch.sqrt(1.0 / alphas_cumprod - 1),
        )

        # Calculations for posterior q(x_{t-1} | x_t, x_0).
        posterior_variance = (
            betas
            * (1.0 - alphas_cumprod_prev)
            / (1.0 - alphas_cumprod)
        )
        self.register_buffer("posterior_variance", posterior_variance)

        self.register_buffer(
            "posterior_log_variance_clipped",
            torch.log(torch.clamp(posterior_variance, min=1e-20)),
        )
        self.register_buffer(
            "posterior_mean_coef1",
            betas
            * np.sqrt(alphas_cumprod_prev)
            / (1.0 - alphas_cumprod),
        )
        self.register_buffer(
            "posterior_mean_coef2",
            (1.0 - alphas_cumprod_prev)
            * np.sqrt(alphas)
            / (1.0 - alphas_cumprod),
        )

        loss_weights = self.get_loss_weights(loss_discount)
        self.loss_fn = Losses["state_l2"](loss_weights)

    def get_loss_weights(self, discount):
        """
        Set loss coefficients for the trajectory.

        discount multiplies the loss at timestep t by discount**t.
        """
        self.action_weight = 1
        dim_weights = torch.ones(
            (self.lane_num, self.observation_dim),
            dtype=torch.float32,
        )

        discounts = discount ** torch.arange(
            self.horizon, dtype=torch.float
        )
        discounts = discounts / discounts.mean()
        loss_weights = torch.einsum(
            "h,lt->hlt", discounts, dim_weights
        )[None]

        if self.use_unet:
            loss_weights = loss_weights.reshape(
                *loss_weights.shape[:2],
                self.lane_num * self.observation_dim,
            )

        return loss_weights

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------

    def predict_start_from_noise(self, x_t, t, noise):
        """
        If predict_epsilon is True, model output is noise.
        Otherwise, model output is x_start directly.
        """
        if self.predict_epsilon:
            return (
                extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape)
                * x_t
                - extract(
                    self.sqrt_recipm1_alphas_cumprod, t, x_t.shape
                )
                * noise
            )
        return noise

    def q_posterior(self, x_start, epsilon_t, t, prev_t):
        sqrt_alphas_cumprod_prev_t = extract(
            self.sqrt_alphas_cumprod_prev,
            prev_t + 1,
            epsilon_t.shape,
        )
        alphas_cumprod_t = extract(
            self.alphas_cumprod, t, epsilon_t.shape
        )
        alphas_cumprod_prev_t = extract(
            self.alphas_cumprod_prev,
            prev_t + 1,
            epsilon_t.shape,
        )

        posterior_sigma = self.eta * torch.sqrt(
            ((1 - alphas_cumprod_prev_t) / (1 - alphas_cumprod_t))
            * (1 - alphas_cumprod_t / alphas_cumprod_prev_t)
        )
        posterior_dir = torch.sqrt(
            1 - alphas_cumprod_prev_t - posterior_sigma**2
        )

        posterior_mean = (
            sqrt_alphas_cumprod_prev_t * x_start
            + posterior_dir * epsilon_t
        )

        return posterior_mean, posterior_dir, posterior_sigma

    def _call_denoising_model(
        self,
        x,
        neighbor_x,
        t,
        returns=None,
        returns_mask=None,
        drop_return=False,
        planner_context=None,
        planner_mask=None,
    ):
        """
        Call the original model interface for U-Net, or the extended
        STFormer interface with historical planner context.

        The planner receives only the observed historical context and mask.
        """
        if self.use_unet:
            if self.returns_condition:
                return self.model(
                    x,
                    neighbor_x,
                    t,
                    returns,
                    returns_mask,
                    drop_return=drop_return,
                )
            return self.model(x, neighbor_x, t)

        if self.returns_condition:
            return self.model(
                x,
                neighbor_x,
                t,
                returns,
                returns_mask,
                drop_return=drop_return,
                planner_context=planner_context,
                planner_mask=planner_mask,
            )

        return self.model(
            x,
            neighbor_x,
            t,
            planner_context=planner_context,
            planner_mask=planner_mask,
        )

    def p_mean_variance(
        self,
        x,
        neighbor_x,
        cond,
        t,
        prev_t,
        returns=None,
        returns_mask=None,
        planner_context=None,
        planner_mask=None,
    ):
        if self.returns_condition:
            epsilon_cond = self._call_denoising_model(
                x,
                neighbor_x,
                t,
                returns,
                returns_mask,
                drop_return=False,
                planner_context=planner_context,
                planner_mask=planner_mask,
            )
            epsilon_uncond = self._call_denoising_model(
                x,
                neighbor_x,
                t,
                returns,
                returns_mask,
                drop_return=True,
                planner_context=planner_context,
                planner_mask=planner_mask,
            )

            epsilon_cond = epsilon_uncond + self.condition_guidance_w * (
                epsilon_cond - epsilon_uncond
            )

            # Expand reward mask to match traffic-state dimensions.
            epsilon_mask = returns_mask
            if epsilon_mask.ndim == epsilon_cond.ndim - 1:
                epsilon_mask = epsilon_mask.unsqueeze(-1)

            epsilon = (
                epsilon_mask * epsilon_cond
                + (1 - epsilon_mask) * epsilon_uncond
            )
        else:
            epsilon = self._call_denoising_model(
                x,
                neighbor_x,
                t,
                planner_context=planner_context,
                planner_mask=planner_mask,
            )

        t = t.detach().to(torch.int64)
        x_recon = self.predict_start_from_noise(
            x, t=t, noise=epsilon
        )

        if self.clip_denoised:
            x_recon.clamp_(-1.0, 1.0)
        else:
            raise RuntimeError(
                "This implementation expects clip_denoised=True."
            )

        model_mean, posterior_dir, posterior_sigma = self.q_posterior(
            x_start=x_recon,
            epsilon_t=epsilon,
            t=t,
            prev_t=prev_t,
        )

        return model_mean, posterior_dir, posterior_sigma, x_recon

    @torch.no_grad()
    def p_sample(
        self,
        x,
        neighbor_x,
        cond,
        t,
        prev_t,
        returns=None,
        returns_mask=None,
        planner_context=None,
        planner_mask=None,
    ):
        batch_size = x.shape[0]

        model_mean, _, model_sigma, x_recon = self.p_mean_variance(
            x=x,
            neighbor_x=neighbor_x,
            cond=cond,
            t=t,
            prev_t=prev_t,
            returns=returns,
            returns_mask=returns_mask,
            planner_context=planner_context,
            planner_mask=planner_mask,
        )

        noise = 0.5 * torch.randn_like(x)
        nonzero_mask = (1 - (t == 0).float()).reshape(
            batch_size, *((1,) * (len(x.shape) - 1))
        )

        return (
            model_mean + nonzero_mask * model_sigma * noise,
            x_recon,
        )

    @torch.no_grad()
    
    
    def p_sample_loop(
        self,
        shape,
        cond,
        returns=None,
        neighbor_info=None,
        obs_mask=None,
        drop_dcm=False,
        drop_prcd=False,
        verbose=True,
        return_diffusion=False,
    ):
        device = self.betas.device
        lane_neighbors_idx, lane_neighbors_idx_mask = neighbor_info

    @torch.no_grad()
    def p_sample_loop(
        self,
        shape,
        cond,
        returns=None,
        neighbor_info=None,
        obs_mask=None,
        drop_dcm=False,
        drop_prcd=False,
        verbose=True,
        return_diffusion=False,
    ):
        device = self.betas.device
        lane_neighbors_idx, lane_neighbors_idx_mask = neighbor_info

        b, n, t, l, f = shape

        c = self.cond_step
        h = self.horizon
        nl = lane_neighbors_idx.shape[1]

        
        # Initial noisy trajectory
        x = 0.5 * torch.randn(shape, device=device)
        x = apply_conditioning(
            x, cond, self.cond_step, obs_mask
        )

        # Flatten intersection and lane dimensions
        x = x.permute(0, 1, 3, 2, 4).reshape(
            b, n * l, t, f
        )

        cond = cond.permute(0, 1, 3, 2, 4).reshape(
            b, n * l, self.cond_step, f
        )

        # Expand neighbor mask to [B*N, L, 1, neighbors, 1]
        neighbor_mask = (
            lane_neighbors_idx_mask.reshape(
                1, n, l, 1, lane_neighbors_idx.shape[1], 1
            )
            .repeat(b, 1, 1, 1, 1, 1)
            .reshape(
                b * n, l, 1, lane_neighbors_idx.shape[1], 1
            )
        )

        # Prepare neighboring historical traffic states
        neighbor_x = cond[:, lane_neighbors_idx]

        neighbor_x = neighbor_x.reshape(
            b * n,
            l,
            lane_neighbors_idx.shape[1],
            self.cond_step,
            f,
        ).permute(0, 1, 3, 2, 4)

        neighbor_x = neighbor_x * neighbor_mask

        # Pad the time dimension from cond_step to horizon
        if self.horizon > self.cond_step:
            padding = torch.zeros(
                (
                    b * n,
                    l,
                    self.horizon - self.cond_step,
                    lane_neighbors_idx.shape[1],
                    f,
                ),
                device=device,
                dtype=neighbor_x.dtype,
            )
            neighbor_x = torch.cat(
                (neighbor_x, padding), dim=2
            )

        # Prepare current traffic states
        x = x.reshape(
            b * n, l, t, f
        ).permute(0, 2, 1, 3)

        cond = cond.reshape(
            b * n, l, self.cond_step, f
        ).permute(0, 2, 1, 3)

        # Prepare neighboring traffic states
        neighbor_x = neighbor_x.permute(
            0, 1, 2, 3, 4
        )

        # Flatten returns and observation masks
        returns = returns.reshape(
            -1, *returns.shape[2:], 1
        )

        obs_mask = obs_mask.reshape(
            -1, *obs_mask.shape[2:]
        )

        # Planner receives historical observations only
        if self.use_planner and not self.use_unet:
            planner_context = cond
            planner_mask = obs_mask[:, :self.cond_step]
        else:
            planner_context = None
            planner_mask = None

        # Original U-Net input format
        if self.use_unet:
            x = x.reshape(
                b * n, t, l * f
            )
            cond = cond.reshape(
                b * n, self.cond_step, l * f
            )

        # Return conditioning mask
        if not drop_prcd:
            returns_mask = obs_mask[..., None]
        else:
            returns_mask = torch.ones_like(
                obs_mask[..., None],
                device=device,
            )

        if return_diffusion:
            diffusion = [x]

        t_seq = list(
            range(0, self.n_timesteps, self.sample_steps)
        )
        prev_t_seq = [-1] + t_seq[:-1]

        for i, j in zip(
            reversed(t_seq), reversed(prev_t_seq)
        ):
            timesteps = torch.full(
                (x.shape[0],),
                i,
                device=device,
                dtype=torch.long,
            )

            prev_timesteps = torch.full(
                (x.shape[0],),
                j,
                device=device,
                dtype=torch.long,
            )

            x, x_recon = self.p_sample(
                x,
                neighbor_x,
                cond,
                timesteps,
                prev_timesteps,
                returns,
                returns_mask,
                planner_context=planner_context,
                planner_mask=planner_mask,
            )

            x = apply_conditioning(
                x,
                cond,
                self.cond_step,
                obs_mask,
                self.use_unet,
            )

            # Update neighboring states during diffusion
            if (
                not drop_dcm
                and not self.use_unet
                and i < (self.n_timesteps - 1)
            ):
                x_recon = apply_conditioning(
                    x_recon,
                    cond,
                    self.cond_step,
                    obs_mask,
                    self.use_unet,
                )

                neighbor_states = (
                    x_recon.reshape(
                        b, n, t, l, f
                    )
                    .permute(0, 1, 3, 2, 4)
                    .reshape(b, n * l, t, f)
                )

                neighbor_x = neighbor_states[:, lane_neighbors_idx]

                neighbor_x = neighbor_x.reshape(
                    b * n,
                    l,
                    lane_neighbors_idx.shape[1],
                    t,
                    f,
                ).permute(0, 1, 3, 2, 4)

                neighbor_x = neighbor_x * neighbor_mask

            if return_diffusion:
                diffusion.append(x)

        x = x.reshape(shape)

        if return_diffusion:
            return x, torch.stack(diffusion, dim=1)

        return x

    def conditional_sample(self, cond, returns=None, *args, **kwargs):
        shape = (
            *cond.shape[:2],
            self.horizon,
            self.lane_num,
            self.observation_dim,
        )
        return self.p_sample_loop(
            shape, cond, returns, *args, **kwargs
        )

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def q_sample(self, x_start, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)

        sample = (
            extract(
                self.sqrt_alphas_cumprod, t, x_start.shape
            )
            * x_start
            + extract(
                self.sqrt_one_minus_alphas_cumprod,
                t,
                x_start.shape,
            )
            * noise
        )
        return sample

    def p_losses(
        self,
        x_start,
        t,
        returns=None,
        neighbor_info=None,
        mask=None,
        drop_dcm=False,
        drop_prcd=False,
    ):
        lane_neighbors_idx, lane_neighbors_idx_mask = neighbor_info
        obs_mask, cond_mask = mask

        b_, n_, t_, l_, f_ = x_start.shape
        n_l_ = lane_neighbors_idx.shape[1]
        h_ = self.horizon

        x_start = x_start.permute(
            0, 1, 3, 2, 4
        ).reshape(b_, n_ * l_, t_, f_)

        x_noise = torch.randn_like(x_start)
        t = t.flatten()

        # Neighbor traffic states
        neighbor_x = x_start[:, lane_neighbors_idx]
        neighbor_x = neighbor_x.reshape(
            b_ * n_, l_, n_l_, h_, f_
        ).permute(0, 1, 3, 2, 4)

        lane_neighbors_idx_mask = (
            lane_neighbors_idx_mask.reshape(
                1, n_, l_, 1, n_l_, 1
            )
            .repeat(b_, 1, 1, 1, 1, 1)
            .reshape(b_ * n_, l_, 1, n_l_, 1)
        )
        neighbor_x = neighbor_x * lane_neighbors_idx_mask

        # Current intersection state
        x_start = x_start.reshape(
            b_ * n_, l_, t_, f_
        ).permute(0, 2, 1, 3)
        x_noise = x_noise.reshape(
            b_ * n_, l_, t_, f_
        ).permute(0, 2, 1, 3)

        # Convert masks to per-intersection batches.
        returns = returns.reshape(
            -1, *returns.shape[2:], 1
        )
        cond_mask = cond_mask.reshape(
            -1, *cond_mask.shape[2:]
        )
        obs_mask = obs_mask.reshape(
            -1, *obs_mask.shape[2:]
        )
        x_mask = cond_mask * obs_mask

        if not drop_prcd:
            returns_mask = x_mask[..., None]
        else:
            returns_mask = torch.ones_like(
                x_mask[..., None],
                device=x_mask.device,
            )

        # IMPORTANT: construct planner context exclusively from the
        # historical conditioning window and its effective observation mask.
        # x_mask combines the real observation mask with the training
        # condition/dropout mask, so hidden observations are excluded too.
        if self.use_planner and not self.use_unet:
            planner_mask = x_mask[:, :self.cond_step]
            planner_context = (
                x_start[:, :self.cond_step]
                * planner_mask[:, :, None, None]
            )
        else:
            planner_context = None
            planner_mask = None

        if self.use_unet:
            x_start = x_start.reshape(
                b_ * n_, t_, l_ * f_
            )
            x_noise = x_noise.reshape(
                b_ * n_, t_, l_ * f_
            )

        x_noisy = self.q_sample(
            x_start=x_start,
            t=t,
            noise=x_noise,
        )
        x_noisy = apply_conditioning(
            x_noisy,
            x_start,
            self.cond_step,
            x_mask,
            self.use_unet,
        )

        if self.use_unet:
            x_recon = self.model(
                x_noisy,
                neighbor_x,
                t,
                returns,
                returns_mask,
            )
        else:
            x_recon = self.model(
                x_noisy,
                neighbor_x,
                t,
                returns,
                returns_mask,
                planner_context=planner_context,
                planner_mask=planner_mask,
            )

        if not self.predict_epsilon:
            x_recon = apply_conditioning(
                x_recon,
                x_start,
                self.cond_step,
                x_mask,
                self.use_unet,
            )

        assert x_noise.shape == x_recon.shape

        loss_mask = 1 - cond_mask
        loss_mask[..., self.cond_step:] = obs_mask[
            ..., self.cond_step:
        ]

        if self.use_unet:
            loss_mask = loss_mask[..., None]
        else:
            loss_mask = loss_mask[..., None, None]

        if self.predict_epsilon:
            loss, info = self.loss_fn(
                x_recon, x_noise, loss_mask
            )
        else:
            loss, info = self.loss_fn(
                x_recon, x_start, loss_mask
            )

        return loss, info

    def loss(
        self,
        batch_traj_mask,
        returns=None,
        neighbor_info=None,
        drop_dcm=False,
        drop_prcd=False,
    ):
        x, a, obs_mask, cond_mask = batch_traj_mask

        if self.train_only_inv:
            loss = self.train_inv_model(x, a, obs_mask)
            info = {"inv_loss": loss}
        else:
            batch_size = x.shape[:2]
            t = torch.randint(
                0,
                self.n_timesteps,
                batch_size,
                device=x.device,
            ).long()

            diffuse_loss, info = self.p_losses(
                x,
                t,
                returns,
                neighbor_info,
                [obs_mask, cond_mask],
                drop_dcm,
                drop_prcd,
            )

            inv_loss = self.train_inv_model(x, a, obs_mask)
            loss = 0.5 * (diffuse_loss + inv_loss)

        return loss, info

    def train_inv_model(self, x, a, obs_mask):
        x_t, x_t_1 = x[..., :-1, :, :], x[..., 1:, :, :]
        obs_mask_t = obs_mask[..., :-1]
        obs_mask_t_1 = obs_mask[..., 1:]
        a_t = a[..., :-1]

        x_comb_t = torch.cat([x_t, x_t_1], dim=-1)
        x_comb_t = x_comb_t.reshape(
            -1,
            2 * (self.lane_num * self.observation_dim),
        )
        a_t = a_t.reshape(-1, self.action_dim)
        action_mask_t = (obs_mask_t * obs_mask_t_1).flatten()

        if self.ar_inv:
            inv_loss = self.inv_model.calc_loss(x_comb_t, a_t)
        else:
            pred_a_t = self.inv_model(x_comb_t)
            target_a_t = torch.zeros_like(pred_a_t).scatter(
                1, a_t.long(), 1
            )
            inv_loss = F.cross_entropy(
                pred_a_t,
                target_a_t,
                reduction="none",
            )
            inv_loss = mask_loss_mean(
                inv_loss, action_mask_t
            )

        return inv_loss

    def reset_inv_model(self):
        for p in self.inv_model.parameters():
            if p.dim() > 1:
                stdv = 1.0 / math.sqrt(p.size(1))
                p.data.uniform_(-stdv, stdv)
            else:
                # Preserve the original initialization behavior.
                stdv = 1.0 / math.sqrt(p.size(1)) if p.dim() > 1 else 0.01
                p.data.uniform_(-stdv, stdv)

    def forward(self, cond, *args, **kwargs):
        return self.conditional_sample(
            cond=cond, *args, **kwargs
        )
