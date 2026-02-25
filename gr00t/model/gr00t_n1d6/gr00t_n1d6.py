from typing import Tuple

from gr00t.configs.model.gr00t_n1d6 import Gr00tN1d6Config
from gr00t.model.modules.dit import AlternateVLDiT, DiT
from gr00t.model.modules.eagle_backbone import EagleBackbone
from gr00t.model.modules.embodiment_conditioned_mlp import (
    CategorySpecificMLP,
    MultiEmbodimentActionEncoder,
)
from gr00t.model.gr00t_n1d6.lie_group_utils import exp_map, log_map, se3_exp_map, se3_log_map
import torch
from torch import nn
from torch.distributions import Beta
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, PreTrainedModel
from transformers.feature_extraction_utils import BatchFeature
import tree


class Gr00tN1d6ActionHead(nn.Module):
    """Action head component for flow matching diffusion policy."""

    supports_gradient_checkpointing = True

    def __init__(self, config: Gr00tN1d6Config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.input_embedding_dim = config.input_embedding_dim

        # Initialize components directly from config
        if config.use_alternate_vl_dit:
            self.model = AlternateVLDiT(
                **config.diffusion_model_cfg,
                cross_attention_dim=config.backbone_embedding_dim,
                attend_text_every_n_blocks=config.attend_text_every_n_blocks,
            )
            print("Using AlternateVLDiT for diffusion model")
        else:
            self.model = DiT(
                **config.diffusion_model_cfg, cross_attention_dim=config.backbone_embedding_dim
            )
            print("Using DiT for diffusion model")
        self.action_dim = config.max_action_dim
        self.action_horizon = config.action_horizon
        self.num_inference_timesteps = config.num_inference_timesteps

        self.state_encoder = CategorySpecificMLP(
            num_categories=config.max_num_embodiments,
            input_dim=config.max_state_dim,
            hidden_dim=self.hidden_size,
            output_dim=self.input_embedding_dim,
        )
        self.action_encoder = MultiEmbodimentActionEncoder(
            action_dim=self.action_dim,
            hidden_size=self.input_embedding_dim,
            num_embodiments=config.max_num_embodiments,
        )
        self.action_decoder = CategorySpecificMLP(
            num_categories=config.max_num_embodiments,
            input_dim=self.hidden_size,
            hidden_dim=self.hidden_size,
            output_dim=self.action_dim,
        )

        self.vlln = (
            nn.LayerNorm(config.backbone_embedding_dim) if config.use_vlln else nn.Identity()
        )

        if config.add_pos_embed:
            self.position_embedding = nn.Embedding(config.max_seq_len, self.input_embedding_dim)
            nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)

        # State dropout parameters
        self.state_dropout_prob = config.state_dropout_prob
        self.mask_token = (
            nn.Parameter(0.02 * torch.randn(1, 1, self.input_embedding_dim))
            if self.state_dropout_prob > 0
            else None
        )

        # State noise parameters
        self.state_additive_noise_scale = config.state_additive_noise_scale

        self.beta_dist = Beta(config.noise_beta_alpha, config.noise_beta_beta)
        self.num_timestep_buckets = config.num_timestep_buckets

        # Lie group rotation mode
        self.use_lie_group_rotation = getattr(config, "use_lie_group_rotation", False)
        if self.use_lie_group_rotation:
            self.lie_rot_start = config.lie_rot_start
            self.lie_rot_end = config.lie_rot_end
            self.lie_rot_loss_weight = config.lie_rot_loss_weight
            self.lie_num_langevin_steps = getattr(config, "lie_num_langevin_steps", 100)

            # Build PowerNoiseSchedule sqrt_alphas:
            #   alphas[i] = (alpha_end^(1/p) + i/(N-1) * (alpha_start^(1/p) - alpha_end^(1/p)))^p
            # with alpha_start=1e-8, alpha_end=1.0, power=3.0, N=num_timestep_buckets+1
            # so sqrt_alphas[0] ~ 1e-4 (min noise, nearly clean) and sqrt_alphas[N-1] = 1.0 (max noise).
            # Reference iterates t from timesteps-1 (max noise) down to 0 (nearly clean).
            _N = config.num_timestep_buckets + 1  # 1001 points → 1000 intervals
            _p = 3.0
            _a_start, _a_end = 1e-8, 1.0
            import numpy as np
            _lin = np.linspace(_a_start ** (1.0 / _p), _a_end ** (1.0 / _p), _N)
            _alphas = (_lin ** _p).astype(np.float32)
            _sqrt_alphas = np.sqrt(_alphas)
            # Register as buffer so it moves with the model (device/dtype aware)
            self.register_buffer(
                "lie_sqrt_alphas",
                torch.tensor(_sqrt_alphas, dtype=torch.float32),
                persistent=False,
            )
            print(
                f"[LieGroup] SE(3) score matching enabled for pose dims "
                f"[0:{self.lie_rot_end}], "
                f"Langevin steps={self.lie_num_langevin_steps}, "
                f"PowerNoiseSchedule sqrt_alphas[0]={_sqrt_alphas[0]:.2e} sqrt_alphas[-1]={_sqrt_alphas[-1]:.4f}"
            )

        self.set_trainable_parameters(
            config.tune_projector, config.tune_diffusion_model, config.tune_vlln
        )

    def set_trainable_parameters(
        self, tune_projector: bool, tune_diffusion_model: bool, tune_vlln: bool
    ):
        self.tune_projector = tune_projector
        self.tune_diffusion_model = tune_diffusion_model
        self.tune_vlln = tune_vlln
        for p in self.parameters():
            p.requires_grad = True
        if not tune_projector:
            self.state_encoder.requires_grad_(False)
            self.action_encoder.requires_grad_(False)
            self.action_decoder.requires_grad_(False)
            if self.config.add_pos_embed:
                self.position_embedding.requires_grad_(False)
            if self.state_dropout_prob > 0:
                self.mask_token.requires_grad_(False)
        if not tune_diffusion_model:
            self.model.requires_grad_(False)
        if not tune_vlln:
            self.vlln.requires_grad_(False)
        print(f"Tune action head projector: {self.tune_projector}")
        print(f"Tune action head diffusion model: {self.tune_diffusion_model}")
        print(f"Tune action head vlln: {self.tune_vlln}")
        # Check if any parameters are still trainable. If not, print a warning.
        if not tune_projector and not tune_diffusion_model and not tune_vlln:
            for name, p in self.named_parameters():
                if p.requires_grad:
                    print(f"Action head trainable parameter: {name}")
        if not any(p.requires_grad for p in self.parameters()):
            print("Warning: No action head trainable parameters found.")

    def set_frozen_modules_to_eval_mode(self):
        """
        Huggingface will call model.train() at each training_step. To ensure
        the expected behaviors for modules like dropout, batchnorm, etc., we
        need to call model.eval() for the frozen modules.
        """
        if self.training:
            if not self.tune_projector:
                self.state_encoder.eval()
                self.action_encoder.eval()
                self.action_decoder.eval()
                if self.config.add_pos_embed:
                    self.position_embedding.eval()
            if not self.tune_diffusion_model:
                self.model.eval()

    def sample_time(self, batch_size, device, dtype):
        sample = self.beta_dist.sample([batch_size]).to(device, dtype=dtype)
        sample = (1 - sample) * self.config.noise_s
        return sample

    def process_backbone_output(self, backbone_output: BatchFeature) -> BatchFeature:
        backbone_features = backbone_output["backbone_features"]
        backbone_features = self.vlln(backbone_features)
        backbone_output["backbone_features"] = backbone_features
        return backbone_output

    def _create_lie_noisy_trajectory(
        self,
        actions: torch.Tensor,
        noise: torch.Tensor,
        t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Create noisy trajectory using SE(3) VE score matching for pose dims
        and standard Euclidean flow matching for remaining dims (e.g. gripper).

        SE(3) treats position + rotation as a coupled rigid-body transformation.
        Dims [0 : lie_rot_end] = [v(3), omega(3)] form the se(3) tangent vector.
        Dims [lie_rot_end :] stay Euclidean (gripper, padding, etc).

        Reference: liepose (PowerNoiseSchedule)
            sqrt_alphas_t = noise_schedule.sqrt_alphas[t]
            rt = r0 @ exp_se3(sqrt_alphas_t * zt)
            target = -zt

        Args:
            actions: [B, H, D] ground truth actions (normalized, in tangent space)
            noise: [B, H, D] sampled Gaussian noise z ~ N(0, I)
            t: [B, 1, 1] continuous time in [0, noise_s]; discretized to [0, N-1]

        Returns:
            noisy_trajectory: [B, H, D] noisy actions (tangent space for pose dims)
            velocity: [B, H, D] target = -z (unit noise, what the model learns to predict)
        """
        assert self.use_lie_group_rotation, "This method should only be called when use_lie_group_rotation is True!"
        re = self.lie_rot_end  # end of SE(3) pose dims (e.g. 6)

        # --- SE(3) part: pose dims [0 : re] = [x,y,z, roll,pitch,yaw] ---
        pose_actions = actions[..., :re]  # [B, H, 6] ground truth in se(3) tangent space
        pose_noise = noise[..., :re]      # [B, H, 6] z ~ N(0, I) in se(3) tangent space

        # Noise scale from PowerNoiseSchedule: σ_t = sqrt_alphas[t_idx]
        # t is continuous in [0, noise_s]; discretize to index into sqrt_alphas.
        # lie_sqrt_alphas has shape [N+1] where index 0 ~ 1e-4 (nearly clean), N ~ 1.0 (full noise).
        t_idx = (t[:, 0, 0] * self.num_timestep_buckets).long().clamp(0, len(self.lie_sqrt_alphas) - 1)
        sigma_t = self.lie_sqrt_alphas[t_idx].to(dtype=actions.dtype)  # [B]
        sigma_t = sigma_t[:, None, None]  # [B, 1, 1] for broadcast

        # T_0 = exp_se3(pose_actions): ground truth pose on SE(3)
        T_0 = se3_exp_map(pose_actions)  # [B, H, 4, 4]

        # T_t = T_0 · exp_se3(σ_t * z): add noise on SE(3) manifold
        T_t = torch.matmul(T_0, se3_exp_map(sigma_t * pose_noise))  # [B, H, 4, 4]

        # Convert noisy pose back to se(3) tangent space for network input
        pose_noisy = se3_log_map(T_t)  # [B, H, 6]

        # Target: negative noise (score matching), same as liepose ta = -zt
        pose_target = -pose_noise  # [B, H, 6]

        # --- Remaining dims [re :] (gripper, padding, etc.): no noise ---
        rest_noisy = actions[..., re:]    # ground truth, no noise added
        rest_target = actions[..., re:]   # target = ground truth

        # Combine
        noisy_trajectory = torch.cat([pose_noisy, rest_noisy], dim=-1)
        velocity = torch.cat([pose_target, rest_target], dim=-1)

        return noisy_trajectory, velocity

    def _zero_out_gripper_dim(self, actions: torch.Tensor) -> torch.Tensor:
        """Zero out gripper dimension (re) to prevent encoder from seeing it.

        The gripper should be predicted purely from vision/state context,
        not from seeing the gripper input. This is applied during both
        training and inference.

        Args:
            actions: [B, H, D] action tensor with gripper at dim [re]

        Returns:
            [B, H, D] with gripper dim zeroed out
        """
        if self.use_lie_group_rotation:
            re = self.lie_rot_end
            actions_masked = actions.clone()
            actions_masked[..., re] = 0.0
            return actions_masked
        return actions

    def _run_model_forward(
        self,
        actions: torch.Tensor,
        timesteps_tensor: torch.Tensor,
        embodiment_id: torch.Tensor,
        state_features: torch.Tensor,
        vl_embeds: torch.Tensor,
        backbone_output: BatchFeature,
    ) -> torch.Tensor:
        """Run a single model forward pass and return predicted velocity/score.

        Shared helper used by both Euclidean and Lie group inference loops.
        """
        # Zero out gripper dim so encoder doesn't see it
        actions_for_encoder = self._zero_out_gripper_dim(actions)
        action_features = self.action_encoder(actions_for_encoder, timesteps_tensor, embodiment_id)
        if self.config.add_pos_embed:
            pos_ids = torch.arange(
                action_features.shape[1], dtype=torch.long, device=actions.device
            )
            pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs

        sa_embs = torch.cat((state_features, action_features), dim=1)

        if self.config.use_alternate_vl_dit:
            model_output = self.model(
                hidden_states=sa_embs,
                encoder_hidden_states=vl_embeds,
                timestep=timesteps_tensor,
                image_mask=backbone_output.image_mask,
                backbone_attention_mask=backbone_output.backbone_attention_mask,
            )
        else:
            model_output = self.model(
                hidden_states=sa_embs,
                encoder_hidden_states=vl_embeds,
                timestep=timesteps_tensor,
            )
        pred = self.action_decoder(model_output, embodiment_id)
        return pred[:, -self.action_horizon :]

    def forward(self, backbone_output: BatchFeature, action_input: BatchFeature) -> BatchFeature:
        """
        Forward pass through the action head.

        Args:
            backbone_output: Output from the backbone model containing:
                - backbone_features: [B, seq_len, backbone_embedding_dim]
                - backbone_attention_mask: [B, seq_len]
            action_input: Input containing:
                - state: [B, state_dim]
                - action: [B, action_horizon, action_dim] (during training)
                - embodiment_id: [B] (embodiment IDs)
                - action_mask: [B, action_horizon, action_dim]

        Returns:
            BatchFeature containing:
                - loss: action prediction loss
        """
        # Set frozen modules to eval
        self.set_frozen_modules_to_eval_mode()

        backbone_output = self.process_backbone_output(backbone_output)

        # Get vision and language embeddings.
        vl_embeds = backbone_output.backbone_features
        device = vl_embeds.device

        # Get embodiment ID.
        embodiment_id = action_input.embodiment_id

        # Embed state.
        state_features = self.state_encoder(action_input.state, embodiment_id)

        # Dropout state features.
        if self.state_dropout_prob > 0:
            do_dropout = (
                torch.rand(state_features.shape[0], device=state_features.device)
                < self.state_dropout_prob
            )
            do_dropout = do_dropout[:, None, None].to(dtype=state_features.dtype)
            state_features = state_features * (1 - do_dropout) + self.mask_token * do_dropout

        # Add Gaussian noise to state features.
        if self.training and self.state_additive_noise_scale > 0:
            print(
                f"Adding Gaussian noise to state features with scale {self.state_additive_noise_scale}"
            )
            noise = torch.randn_like(state_features) * self.state_additive_noise_scale
            state_features = state_features + noise

        # Embed noised action trajectory.
        actions = action_input.action
        noise = torch.randn(actions.shape, device=actions.device, dtype=actions.dtype)

        if self.use_lie_group_rotation:
            # Use uniform integer timestep sampling matching the reference (liepose).
            # Beta distribution skews toward mid-noise, under-sampling the low-noise
            # timesteps that matter most for fine-grained inference refinement.
            t_idx = torch.randint(
                0, len(self.lie_sqrt_alphas), (actions.shape[0],), device=actions.device
            )  # [B], integer indices into sqrt_alphas
            # Convert to continuous t in [0, 1] for _create_lie_noisy_trajectory lookup
            t = (t_idx.float() / self.num_timestep_buckets)[:, None, None]
        else:
            t = self.sample_time(actions.shape[0], device=actions.device, dtype=actions.dtype)
            t = t[:, None, None]  # shape (B,1,1) for broadcast

        if self.use_lie_group_rotation:
            # SE(3) VE score matching for pose dims, ground truth for gripper/padding.
            noisy_trajectory, velocity = self._create_lie_noisy_trajectory(actions, noise, t)
            if self.training and not hasattr(self, '_logged_lie_group_forward'):
                print(f"[Training] Using SE(3) score matching (pose dims [0:{self.lie_rot_end}])")
                print(f"  Pose velocity range: [{velocity[..., :self.lie_rot_end].min():.6f}, {velocity[..., :self.lie_rot_end].max():.6f}]")
                print(f"  Gripper velocity range: [{velocity[..., self.lie_rot_end].min():.6f}, {velocity[..., self.lie_rot_end].max():.6f}]")
                self._logged_lie_group_forward = True
        else:
            # Original Euclidean flow matching for all dims.
            noisy_trajectory = (1 - t) * noise + t * actions
            velocity = actions - noise
            if self.training and not hasattr(self, '_logged_euclidean_forward'):
                print(f"[Training] Using Euclidean flow matching (all dims)")
                print(f"  Pose velocity range: [{velocity[..., :6].min():.6f}, {velocity[..., :6].max():.6f}]")
                print(f"  Gripper velocity range: [{velocity[..., 6].min():.6f}, {velocity[..., 6].max():.6f}]")
                self._logged_euclidean_forward = True

        # Convert (continuous) t -> discrete if needed
        t_discretized = (t[:, 0, 0] * self.num_timestep_buckets).long()

        # Zero out gripper dim so encoder doesn't see it (for Lie group mode)
        noisy_for_encoder = self._zero_out_gripper_dim(noisy_trajectory)
        action_features = self.action_encoder(noisy_for_encoder, t_discretized, embodiment_id)

        # Maybe add position embedding.
        if self.config.add_pos_embed:
            pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
            pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs

        # Join vision, language, state and action embedding along sequence dimension.
        sa_embs = torch.cat((state_features, action_features), dim=1)
        vl_attn_mask = backbone_output.backbone_attention_mask

        if self.config.use_alternate_vl_dit:
            image_mask = backbone_output.image_mask
            backbone_attention_mask = backbone_output.backbone_attention_mask
            model_output, _ = self.model(
                hidden_states=sa_embs,
                encoder_hidden_states=vl_embeds,
                encoder_attention_mask=vl_attn_mask,
                timestep=t_discretized,
                return_all_hidden_states=True,
                image_mask=image_mask,
                backbone_attention_mask=backbone_attention_mask,
            )
        else:
            model_output, _ = self.model(
                hidden_states=sa_embs,
                encoder_hidden_states=vl_embeds,
                encoder_attention_mask=vl_attn_mask,
                timestep=t_discretized,
                return_all_hidden_states=True,
            )

        pred = self.action_decoder(model_output, embodiment_id)
        pred_actions = pred[:, -actions.shape[1] :]

        # Slice out only the action portion of pred and target.
        action_mask = action_input.action_mask
        action_loss = F.mse_loss(pred_actions, velocity, reduction="none") * action_mask

        # Apply rotation loss weighting if using Lie group mode
        if self.use_lie_group_rotation and self.lie_rot_loss_weight != 1.0:
            rs, re = self.lie_rot_start, self.lie_rot_end
            loss_weight = torch.ones(1, 1, action_loss.shape[-1], device=action_loss.device)
            loss_weight[..., rs:re] = self.lie_rot_loss_weight
            action_loss = action_loss * loss_weight

        loss = action_loss.sum() / (action_mask.sum() + 1e-6)

        # Debug logging: check if Lie group branch was actually used
        if self.use_lie_group_rotation and self.training and not hasattr(self, '_logged_loss_once'):
            print(f"\n[LOSS DEBUG] Lie group mode detected in training:")
            print(f"  velocity shape: {velocity.shape}")
            print(f"  velocity[pose] range: [{velocity[..., :self.lie_rot_end].min():.6f}, {velocity[..., :self.lie_rot_end].max():.6f}]")
            print(f"  velocity[gripper] mean: {velocity[..., self.lie_rot_end].mean():.6f}")
            print(f"  pred_actions shape: {pred_actions.shape}")
            print(f"  loss: {loss.item():.6f}")
            self._logged_loss_once = True

        return {
            "loss": loss,
            "action_loss": action_loss,
            "action_mask": action_mask,
            "backbone_features": vl_embeds,
            "state_features": state_features,
        }

    def _encode_features(
        self, backbone_output: BatchFeature, action_input: BatchFeature
    ) -> BatchFeature:
        """
        Encode features for the action head.

        Args:
            backbone_output: Output from the backbone model containing:
                - backbone_features: [B, seq_len, backbone_embedding_dim]
                - backbone_attention_mask: [B, seq_len]
            action_input: Input containing:
                - state: [B, state_dim]
                - embodiment_id: [B] (embodiment IDs)

        Returns:
            BatchFeature containing:
                - backbone_features: [B, seq_len, backbone_embedding_dim]
                - state_features: [B, state_horizon, input_embedding_dim]
        """
        backbone_output = self.process_backbone_output(backbone_output)

        # Get vision and language embeddings.
        vl_embeds = backbone_output.backbone_features
        embodiment_id = action_input.embodiment_id

        # Embed state.
        state_features = self.state_encoder(action_input.state, embodiment_id)

        return BatchFeature(data={"backbone_features": vl_embeds, "state_features": state_features})

    @torch.no_grad()
    def get_action_with_features(
        self,
        backbone_features: torch.Tensor,
        state_features: torch.Tensor,
        embodiment_id: torch.Tensor,
        backbone_output: BatchFeature,
    ) -> BatchFeature:
        """
        Generate actions using the flow matching diffusion process.

        Args:
            backbone_features: [B, seq_len, backbone_embedding_dim]
            state_features: [B, state_horizon, input_embedding_dim]
            embodiment_id: [B] (embodiment IDs)
            backbone_output: Output from the backbone model
        """
        vl_embeds = backbone_features

        batch_size = vl_embeds.shape[0]
        device = vl_embeds.device

        if self.use_lie_group_rotation:
            # =============================================================
            # Annealed Langevin MCMC on SE(3) for pose, direct prediction
            # for gripper/rest dims.
            #
            # Reference: liepose_pytorch randomWalkSampling (testbed.py)
            #   time_arr = linspace(timesteps-1, 0, steps)  [high → low noise]
            #   sigma_t  = noise_schedule.sqrt_alphas[t]    [PowerNoiseSchedule]
            #   sigma_L  = sqrt(alpha_start) = 1e-4         [noise floor]
            #   epsilon  = 2e-8
            #   step_size = epsilon * 0.5 * sigma_t^2 / sigma_L^2
            #   T_new = T_cur @ exp(step_size * score/sigma_t
            #                       + 0.01 * sqrt(2*step_size) * z_new)
            #
            # Key: keep poses as SE(3) matrices throughout the loop.
            # Only convert to tangent space for the model input each step.
            # =============================================================
            re = self.lie_rot_end
            num_steps = self.lie_num_langevin_steps
            sigma_L = float(self.lie_sqrt_alphas[0])  # sqrt(alpha_start) = 1e-4
            epsilon = 2e-8

            B, H = batch_size, self.config.action_horizon

            # Time indices: high noise (timesteps-1) → low noise (0), num_steps points
            max_t_idx = len(self.lie_sqrt_alphas) - 1  # = num_timestep_buckets = 1000
            time_arr = torch.linspace(max_t_idx, 0, num_steps).long()  # [num_steps]

            # Initialize poses as SE(3) matrices from a unit normal sample in tangent space.
            pose_init_tan = torch.randn(B * H, re, dtype=vl_embeds.dtype, device=device)
            T_poses = se3_exp_map(pose_init_tan)  # [B*H, 4, 4]

            # rest dims (gripper etc.) stored separately, updated each step
            rest_new = torch.zeros(B, H, self.action_dim - re, dtype=vl_embeds.dtype, device=device)

            for step in range(num_steps):
                t_idx = time_arr[step].item()  # integer index into sqrt_alphas
                sigma_t = float(self.lie_sqrt_alphas[t_idx])  # scalar

                timesteps_tensor = torch.full(
                    size=(batch_size,), fill_value=t_idx, device=device
                )

                # Convert current SE(3) matrices to tangent vectors for model input
                pose_tan = se3_log_map(T_poses)  # [B*H, 6]
                pose_tan = pose_tan.view(B, H, re)

                # Assemble full action tensor (tangent pose + current rest)
                actions = torch.cat([pose_tan, rest_new], dim=-1)

                pred = self._run_model_forward(
                    actions, timesteps_tensor, embodiment_id,
                    state_features, vl_embeds, backbone_output,
                )

                # --- Pose dims [0:re]: Langevin step on SE(3) ---
                score = pred[..., :re].reshape(B * H, re)  # predicted -z

                step_size = epsilon * 0.5 * (sigma_t ** 2) / (sigma_L ** 2)
                z_new = torch.randn_like(score)

                delta = step_size * score / sigma_t + 0.01 * (2.0 * step_size) ** 0.5 * z_new  # [B*H, 6]

                # Update: T_new = T_cur @ exp(delta)  — stays on SE(3) manifold
                T_poses = torch.bmm(T_poses, se3_exp_map(delta))

                # --- Rest dims [re:]: direct prediction (no diffusion) ---
                rest_new = pred[..., re:]

            # Final conversion: SE(3) matrix -> tangent vector, once, after all steps
            pose_final = se3_log_map(T_poses).view(B, H, re)  # [B, H, 6]
            actions = torch.cat([pose_final, rest_new], dim=-1)

        else:
            # =============================================================
            # Original Euclidean flow matching (Euler integration).
            # =============================================================
            actions = torch.randn(
                size=(batch_size, self.config.action_horizon, self.action_dim),
                dtype=vl_embeds.dtype,
                device=device,
            )

            dt = 1.0 / self.num_inference_timesteps

            for t in range(self.num_inference_timesteps):
                t_cont = t / float(self.num_inference_timesteps)
                t_discretized = int(t_cont * self.num_timestep_buckets)

                timesteps_tensor = torch.full(
                    size=(batch_size,), fill_value=t_discretized, device=device
                )

                pred_velocity = self._run_model_forward(
                    actions, timesteps_tensor, embodiment_id,
                    state_features, vl_embeds, backbone_output,
                )

                actions = actions + dt * pred_velocity

        return BatchFeature(
            data={
                "action_pred": actions,
                "backbone_features": vl_embeds,
                "state_features": state_features,
            }
        )

    @torch.no_grad()
    def get_action(self, backbone_output: BatchFeature, action_input: BatchFeature) -> BatchFeature:
        """
        Generate actions using the flow matching diffusion process.

        Args:
            backbone_output: Output from the backbone model containing:
                - backbone_features: [B, seq_len, backbone_embedding_dim]
                - backbone_attention_mask: [B, seq_len]
            action_input: Input containing:
                - state: [B, state_dim]
                - embodiment_id: [B] (embodiment IDs)

        Returns:
            BatchFeature containing:
                - action_pred: [B, action_horizon, action_dim] predicted actions
        """
        features = self._encode_features(backbone_output, action_input)
        return self.get_action_with_features(
            backbone_features=features.backbone_features,
            state_features=features.state_features,
            embodiment_id=action_input.embodiment_id,
            backbone_output=backbone_output,
        )

    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype

    def prepare_input(self, batch: dict) -> BatchFeature:
        """Prepare input batch for the action head."""
        return BatchFeature(data=batch)


def get_backbone_cls(config: Gr00tN1d6Config):
    if "NVEagle" in config.model_name or "nvidia/Eagle" in config.model_name:
        return EagleBackbone
    else:
        raise ValueError(f"Unsupported model name: {config.model_name}")


class Gr00tN1d6(PreTrainedModel):
    """Gr00tN1d6: Vision-Language-Action model with backbone."""

    config_class = Gr00tN1d6Config
    supports_gradient_checkpointing = True

    def __init__(
        self,
        config: Gr00tN1d6Config,
        transformers_loading_kwargs: dict = {"trust_remote_code": True},
    ):
        """
        Initialize Gr00tN1d6 model.

        Args:
            config: Model configuration
            transformers_loading_kwargs: Dict with transformers loading parameters:
                - transformers_trust_remote_code: Whether to trust remote code when loading from HF Hub
                - transformers_local_files_only: Whether to only use local files
                - model_revision: Specific model revision to use
                - transformers_cache_dir: Directory to cache downloaded models
                - transformers_access_token: HuggingFace access token for gated models

        Note: During training, transformers parameters are passed from training config.
              During inference (e.g., from_pretrained), defaults are used.
        """
        super().__init__(config)
        self.config = config

        backbone_cls = get_backbone_cls(config)
        self.backbone = backbone_cls(
            model_name=config.model_name,
            tune_llm=config.tune_llm,
            tune_visual=config.tune_visual,
            select_layer=config.select_layer,
            reproject_vision=config.reproject_vision,
            use_flash_attention=config.use_flash_attention,
            load_bf16=config.load_bf16,
            tune_top_llm_layers=config.tune_top_llm_layers,
            trainable_params_fp32=config.backbone_trainable_params_fp32,
            transformers_loading_kwargs=transformers_loading_kwargs,
        )

        # Initialize action head
        self.action_head = Gr00tN1d6ActionHead(config)
        from .processing_gr00t_n1d6 import Gr00tN1d6DataCollator

        self.collator = Gr00tN1d6DataCollator(
            model_name=config.model_name,
            model_type=config.backbone_model_type,
            transformers_loading_kwargs=transformers_loading_kwargs,
        )

    def prepare_input(self, inputs: dict) -> Tuple[BatchFeature, BatchFeature]:
        """Prepare inputs for backbone and action head."""

        # NOTE -- currently the eval code doesn't use collator, so we need to add it here
        # this should ideally be fixed upstream
        if "vlm_content" in inputs:
            # Fix for n_envs > 1: Process all environments' VLM content, not just the first
            vlm_content_list = inputs["vlm_content"]
            # Ensure vlm_content_list is always a list for consistent processing
            if not isinstance(vlm_content_list, list):
                vlm_content_list = [vlm_content_list]

            # Process all VLM contents through the collator
            prep = self.collator([{"vlm_content": vlm} for vlm in vlm_content_list])["inputs"]
            inputs.pop("vlm_content")
            inputs.update(prep)

        backbone_inputs = self.backbone.prepare_input(inputs)
        action_inputs = self.action_head.prepare_input(inputs)

        # Move to device and dtype
        def to_device_with_dtype(x):
            if torch.is_floating_point(x):
                return x.to(self.device, dtype=self.dtype)
            else:
                return x.to(self.device)

        backbone_inputs = tree.map_structure(to_device_with_dtype, backbone_inputs)
        action_inputs = tree.map_structure(to_device_with_dtype, action_inputs)

        return backbone_inputs, action_inputs

    def forward(self, inputs: dict) -> BatchFeature:
        """
        Forward pass through the complete model.

        Args:
            inputs: Dictionary containing:
                - Eagle inputs (prefixed with 'eagle_')
                - Action inputs (state, action, embodiment_id, etc.)

        Returns:
            BatchFeature containing loss and other outputs
        """
        # Prepare inputs for backbone and action head
        backbone_inputs, action_inputs = self.prepare_input(inputs)
        backbone_outputs = self.backbone(backbone_inputs)
        action_outputs = self.action_head(backbone_outputs, action_inputs)

        return action_outputs

    def get_action(self, inputs: dict) -> BatchFeature:
        """
        Generate actions using the complete model.
        """
        # Prepare inputs for backbone and action head
        backbone_inputs, action_inputs = self.prepare_input(inputs)

        # Forward through backbone
        backbone_outputs = self.backbone(backbone_inputs)
        action_outputs = self.action_head.get_action(backbone_outputs, action_inputs)

        return action_outputs

    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype


# Register the model with HuggingFace
AutoConfig.register("Gr00tN1d6", Gr00tN1d6Config)
AutoModel.register(Gr00tN1d6Config, Gr00tN1d6)
