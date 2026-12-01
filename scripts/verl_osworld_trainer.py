"""OSWorld rollout scheduling, lazy multimodal materialization, segmentation and critic hooks for verl."""
import copy
from io import BytesIO
import math

import numpy as np
import ray
import torch
from tensordict import TensorDict
from verl import DataProto
from verl.experimental.agent_loop.agent_loop import (
    AgentLoopManager,
    AgentLoopOutput,
    AgentLoopWorker,
)
from verl.single_controller.base.decorator import Dispatch, register
from verl.trainer.main_ppo import TaskRunner
from verl.trainer.ppo.ray_trainer import RayPPOTrainer, Role
from verl.trainer.ppo.utils import need_critic
from verl.utils.model import compute_position_id_with_mask
from verl.utils.ray_utils import auto_await
from verl.workers.engine_workers import ActorRolloutRefWorker, TrainingWorker


def encode_images_png(images):
    blobs = []
    for image in images:
        buf = BytesIO()
        image.convert('RGB').save(buf, format='PNG')
        blobs.append(buf.getvalue())
    return blobs


def _unwrap_nontensor(value):
    return value.data if hasattr(value, 'data') and not isinstance(value, (dict, list, tuple, bytes, torch.Tensor)) else value


def materialize_multi_modal_entry(entry, processor):
    """Lazily reconstruct pixel_values from compressed screenshot bytes for one micro-batch item."""
    raw = _unwrap_nontensor(entry)
    if not isinstance(raw, dict) or '_cua_image_bytes' not in raw:
        return raw
    if 'pixel_values' in raw:
        updated = dict(raw)
        updated.pop('_cua_image_bytes', None)
        return updated
    from verl_osworld_loop import decode_image_bytes

    blobs = raw['_cua_image_bytes']
    updated = {k: v for k, v in raw.items() if k != '_cua_image_bytes'}
    if blobs:
        images = decode_image_bytes(blobs)
        processed = processor.image_processor(images=images, return_tensors='pt')
        updated['pixel_values'] = processed['pixel_values']
        if 'image_grid_thw' not in updated and 'image_grid_thw' in processed:
            updated['image_grid_thw'] = processed['image_grid_thw']
    return updated


def materialize_micro_batch_images(micro_batch, processor):
    """Replace compact screenshot bytes with pixel_values on a shallow micro-batch copy."""
    if processor is None or 'multi_modal_inputs' not in micro_batch.keys():
        return micro_batch
    mm_list = micro_batch.get('multi_modal_inputs')
    if mm_list is None:
        return micro_batch
    items = list(mm_list)
    if not any(isinstance(_unwrap_nontensor(x), dict) and '_cua_image_bytes' in _unwrap_nontensor(x) for x in items):
        return micro_batch
    materialized = [materialize_multi_modal_entry(x, processor) for x in items]
    if isinstance(micro_batch, dict):
        cloned = dict(micro_batch)
        cloned['multi_modal_inputs'] = materialized
        return cloned
    cloned = micro_batch.clone(recurse=False)
    from verl.utils import tensordict_utils as tu

    tu.assign_non_tensor_stack(cloned, 'multi_modal_inputs', materialized)
    return cloned


def install_lazy_pixel_values(engine, processor):
    """Wrap engine.prepare_model_inputs so pixel_values live in RAM one micro-batch at a time."""
    if engine is None or processor is None or not hasattr(engine, 'prepare_model_inputs'):
        return
    if getattr(engine, '_cua_lazy_mm_installed', False):
        return
    original = engine.prepare_model_inputs

    def wrapped_prepare(micro_batch, *args, **kwargs):
        return original(materialize_micro_batch_images(micro_batch, processor), *args, **kwargs)

    engine.prepare_model_inputs = wrapped_prepare
    engine._cua_lazy_mm_installed = True


def freeze_vision_module(module, optimizer=None):
    """Freeze Qwen3-VL visual tower parameters and prune them from optimizer param groups."""
    candidates = []
    unwrapped = getattr(module, '_fsdp_wrapped_module', module)
    for owner in (module, unwrapped, getattr(module, 'model', None), getattr(unwrapped, 'model', None)):
        visual = getattr(owner, 'visual', None) if owner is not None else None
        if visual is not None and visual not in candidates:
            candidates.append(visual)
    frozen = set()
    for visual in candidates:
        for param in visual.parameters():
            param.requires_grad_(False)
            frozen.add(id(param))
    if not frozen:
        raise RuntimeError(f'Expected a visual tower to freeze on {type(module).__name__}')
    if optimizer is not None:
        for group in optimizer.param_groups:
            group['params'] = [p for p in group['params'] if id(p) not in frozen and p.requires_grad]
    return len(frozen)


def _load_worker_processor(model_config):
    from verl.utils import hf_processor
    from verl.utils.fs import copy_to_local

    path = getattr(model_config, 'path', None)
    if not path:
        return None
    trust_remote_code = bool(getattr(model_config, 'trust_remote_code', False))
    local_path = copy_to_local(path, use_shm=bool(getattr(model_config, 'use_shm', False)))
    return hf_processor(local_path, trust_remote_code=trust_remote_code, use_fast=True)


def _pack_internal_segment(internal):
    return {
        'prompts': internal.prompt_ids,
        'responses': internal.response_ids,
        'input_ids': internal.input_ids,
        'position_ids': internal.position_ids,
        'response_mask': internal.response_mask,
        'attention_mask': internal.attention_mask,
        'rollout_log_probs': internal.response_logprobs,
        'reward_score': internal.reward_score,
        'multi_modal_inputs': internal.multi_modal_inputs,
        'num_turns': internal.num_turns,
        'episode_uid': internal.extra_fields.get('cua_episode_uid'),
        'segment_idx': internal.extra_fields.get('cua_segment_idx', 0),
        'num_segments': internal.extra_fields.get('cua_num_segments', 1),
        'is_last_segment': internal.extra_fields.get('cua_is_last_segment', True),
        'episode_reward': internal.extra_fields.get('cua_episode_reward', internal.reward_score),
        'episode_turns': internal.extra_fields.get('cua_episode_turns', internal.num_turns),
    }


class OSWorldAgentLoopWorker(AgentLoopWorker):
    """AgentLoopWorker that avoids shipping float32 pixel_values over Ray and postprocesses segments."""

    def _compute_multi_modal_inputs(self, output, input_ids):
        mm = super()._compute_multi_modal_inputs(output, input_ids)
        if 'pixel_values' in mm:
            blobs = (output.extra_fields or {}).get('cua_image_bytes')
            if blobs is None:
                images = (output.multi_modal_data or {}).get('images') or []
                blobs = encode_images_png(images)
            mm.pop('pixel_values', None)
            mm['_cua_image_bytes'] = list(blobs)
        return mm

    async def _agent_loop_postprocess(self, output, validate, **kwargs):
        extra_segments = output.extra_fields.pop('cua_extra_segments', None)
        if validate and extra_segments:
            # Validation does not expand segments; attach the true episode reward to the returned row.
            output.reward_score = output.extra_fields.get('cua_episode_reward', output.reward_score)
            extra_segments = None
        primary = await super()._agent_loop_postprocess(output, validate, **kwargs)
        primary.multi_modal_data = None
        primary.extra_fields.pop('cua_image_bytes', None)

        if extra_segments:
            from verl_osworld_loop import decode_image_bytes

            packed = []
            reward_extra_info = dict(output.extra_fields.get('reward_extra_info', {}))
            for seg in extra_segments:
                images = decode_image_bytes(seg['image_bytes']) if seg.get('image_bytes') else []
                seg_out = AgentLoopOutput(
                    prompt_ids=seg['prompt_ids'],
                    response_ids=seg['response_ids'],
                    response_mask=seg['response_mask'],
                    response_logprobs=seg['response_logprobs'],
                    multi_modal_data={'images': images} if images else {},
                    reward_score=seg['reward_score'],
                    num_turns=seg['num_turns'],
                    extra_fields={
                        'reward_extra_info': dict(reward_extra_info),
                        'cua_image_bytes': seg['image_bytes'],
                        'cua_episode_uid': seg['episode_uid'],
                        'cua_segment_idx': seg['segment_idx'],
                        'cua_num_segments': seg['num_segments'],
                        'cua_is_last_segment': seg['is_last_segment'],
                        'cua_episode_reward': seg['episode_reward'],
                        'cua_episode_turns': seg['episode_turns'],
                    },
                )
                internal = await super()._agent_loop_postprocess(seg_out, validate, **kwargs)
                internal.multi_modal_data = None
                internal.extra_fields.pop('cua_image_bytes', None)
                packed.append(_pack_internal_segment(internal))
            primary.extra_fields['cua_extra_segments'] = packed
        return primary


class OSWorldAgentLoopManager(AgentLoopManager):
    def __init__(self, *args, **kwargs):
        self.agent_loop_workers_class = ray.remote(OSWorldAgentLoopWorker)
        super().__init__(*args, **kwargs)

    @auto_await
    async def generate_sequences(self, prompts):
        workers = len(self.agent_loop_workers)
        size = len(prompts)
        # Validation and traced rollouts keep verl's per-worker trace grouping.
        if (size <= workers or size % workers or workers == 1 or
                prompts.meta_info.get('validate') or self.rollout_config.trace.backend):
            return await super().generate_sequences(prompts)

        # verl repeats each prompt contiguously, then sends one chunk per worker.
        # Give worker i rows i, i + workers, ... so slow tasks span the desktops.
        rows = np.arange(size).reshape(-1, workers)
        dispatched = rows.T.reshape(-1)
        output = await super().generate_sequences(prompts.select_idxs(dispatched))
        # The trainer joins rewards and generated actions to the original batch by position.
        return output.select_idxs(np.argsort(dispatched))


def _engine_processor(engine, fallback_model_config):
    model_cfg = getattr(engine, 'model_config', None)
    if model_cfg is not None and hasattr(model_cfg, 'get_processor'):
        proc = model_cfg.get_processor()
        if proc is not None:
            return proc
    return _load_worker_processor(fallback_model_config)


class OSWorldActorRolloutRefWorker(ActorRolloutRefWorker):
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        freeze_actor_vit = 'actor' in self.role and bool(self.config.actor.get('freeze_vision_tower', False))
        frozen_count = 0
        if freeze_actor_vit:
            from verl.workers.engine.fsdp.transformer_impl import FSDPEngine

            original_build = FSDPEngine._build_module

            def build_with_frozen_vit(engine_self):
                nonlocal frozen_count
                module = original_build(engine_self)
                if not engine_self.engine_config.forward_only:
                    frozen_count = freeze_vision_module(module)
                return module

            FSDPEngine._build_module = build_with_frozen_vit
            try:
                super().init_model()
            finally:
                FSDPEngine._build_module = original_build
        else:
            super().init_model()

        processor = None
        if 'actor' in self.role and getattr(self, 'actor', None) is not None:
            processor = _engine_processor(self.actor.engine, self.config.model)
            install_lazy_pixel_values(self.actor.engine, processor)
            if freeze_actor_vit:
                # Prune any frozen visual params from optimizer param groups defensively.
                frozen_count = freeze_vision_module(self.actor.engine.module, self.actor.engine.optimizer)
                if getattr(self.actor.engine, 'rank', 0) == 0:
                    print(f'Froze {frozen_count} actor vision tower parameter tensors', flush=True)
        if 'ref' in self.role and getattr(self, 'ref', None) is not None:
            processor = processor or _engine_processor(self.ref.engine, self.config.model)
            install_lazy_pixel_values(self.ref.engine, processor)


class OSWorldCriticWorker(TrainingWorker):
    def __init__(self, config):
        # HFModelConfig was constructed on the driver. Ray sends it to another interpreter.
        import verl_cua_value  # noqa: F401

        super().__init__(config)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def reset(self):
        from verl_cua_value import Qwen3VLForTokenValue

        super().reset()
        if not isinstance(self.engine.module, Qwen3VLForTokenValue):
            raise RuntimeError(f"Expected the Qwen3-VL token critic, loaded {type(self.engine.module).__name__}")
        processor = _engine_processor(self.engine, self.config.model_config)
        install_lazy_pixel_values(self.engine, processor)


class TurnCriticWorker(OSWorldCriticWorker):
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def set_loss_fn(self, loss_fn):
        from verl_turn_ppo import turn_value_loss
        super().set_loss_fn(turn_value_loss)


def _make_padding_tensors(template_batch, pad_token_id):
    """Build a minimal 2-token text-only zero-mask padding row matching batch tensor shapes."""
    prompt_len = template_batch['prompts'].shape[1]
    resp_len = template_batch['responses'].shape[1]
    total_len = prompt_len + resp_len
    tok_dtype = template_batch['prompts'].dtype

    prompts = torch.full((1, prompt_len), pad_token_id, dtype=tok_dtype)
    responses = torch.full((1, resp_len), pad_token_id, dtype=tok_dtype)
    input_ids = torch.cat([prompts, responses], dim=1)
    attention_mask = torch.zeros((1, total_len), dtype=template_batch['attention_mask'].dtype)
    attention_mask[0, prompt_len - 1] = 1
    attention_mask[0, prompt_len] = 1
    response_mask = torch.zeros((1, resp_len), dtype=template_batch['response_mask'].dtype)

    base_pos = compute_position_id_with_mask(attention_mask)  # (1, total_len)
    src_pos = template_batch['position_ids']
    if src_pos.dim() == 3:
        position_ids = base_pos.unsqueeze(1).expand(1, src_pos.shape[1], total_len).to(src_pos.dtype).clone()
    else:
        position_ids = base_pos.to(src_pos.dtype)

    tensors = {
        'prompts': prompts,
        'responses': responses,
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'response_mask': response_mask,
        'position_ids': position_ids,
    }
    if 'rollout_log_probs' in template_batch.keys():
        tensors['rollout_log_probs'] = torch.zeros((1, resp_len), dtype=template_batch['rollout_log_probs'].dtype)
    if 'rm_scores' in template_batch.keys():
        tensors['rm_scores'] = torch.zeros((1, resp_len), dtype=template_batch['rm_scores'].dtype)
    for key in template_batch.keys():
        if key not in tensors:
            src = template_batch[key]
            tensors[key] = torch.zeros((1, *src.shape[1:]), dtype=src.dtype)
    return tensors


def _rm_scores_tensor(response_mask, attention_mask, prompt_len, score):
    rm = torch.zeros_like(response_mask, dtype=torch.float32)
    if score != 0.0:
        resp_len = int(attention_mask[0, prompt_len:].sum().item()) - 1
        if resp_len >= 0:
            rm[0, resp_len] = float(score)
    return rm


def expand_segments_and_pad(batch: DataProto, pad_multiple: int, pad_token_id: int):
    """Unpack multi-segment OSWorld episodes into rows and pad to a multiple of pad_multiple."""
    n_orig = len(batch)
    non_tensor = batch.non_tensor_batch
    extra_col = non_tensor.get('cua_extra_segments')
    has_extra = extra_col is not None and any(x for x in extra_col)

    # Record un-diluted episode-level metrics before expanding/padding.
    ep_metrics = {}
    if 'cua_episode_reward' in non_tensor:
        ep_rewards = [float(x) for x in non_tensor['cua_episode_reward']]
        ep_metrics['cua/episode_reward/mean'] = float(np.mean(ep_rewards))
        ep_metrics['cua/episode_full_credit_rate'] = float(np.mean([r == 1.0 for r in ep_rewards]))
    if 'cua_episode_turns' in non_tensor:
        ep_metrics['cua/episode_turns/mean'] = float(np.mean([int(x) for x in non_tensor['cua_episode_turns']]))
    if 'cua_num_segments' in non_tensor:
        ep_metrics['cua/segments_per_episode/mean'] = float(np.mean([int(x) for x in non_tensor['cua_num_segments']]))

    if not has_extra and (pad_multiple <= 1 or n_orig % pad_multiple == 0):
        if 'cua_extra_segments' in non_tensor:
            non_tensor.pop('cua_extra_segments', None)
        if 'cua_is_padding' not in non_tensor:
            non_tensor['cua_is_padding'] = np.zeros(n_orig, dtype=bool)
        ep_metrics['cua/expanded_batch_size'] = n_orig
        ep_metrics['cua/padding_rows'] = 0
        return batch, ep_metrics

    tensor_keys = list(batch.batch.keys())
    nt_keys = [k for k in non_tensor.keys() if k != 'cua_extra_segments']
    if 'cua_is_padding' not in nt_keys:
        nt_keys.append('cua_is_padding')

    rows_t = {k: [] for k in tensor_keys}
    rows_nt = {k: [] for k in nt_keys}
    prompt_len = batch.batch['prompts'].shape[1]

    for i in range(n_orig):
        for k in tensor_keys:
            rows_t[k].append(batch.batch[k][i : i + 1])
        for k in nt_keys:
            if k == 'cua_is_padding':
                rows_nt[k].append(False)
            else:
                rows_nt[k].append(non_tensor[k][i])

        extras = extra_col[i] if extra_col is not None else None
        if not extras:
            continue
        for seg in extras:
            for k in tensor_keys:
                if k == 'rm_scores':
                    rows_t[k].append(_rm_scores_tensor(
                        seg['response_mask'], seg['attention_mask'], prompt_len, seg['reward_score']
                    ))
                elif k in seg and seg[k] is not None:
                    rows_t[k].append(seg[k])
                else:
                    src = batch.batch[k][i : i + 1]
                    rows_t[k].append(torch.zeros_like(src))
            for k in nt_keys:
                if k == 'cua_is_padding':
                    rows_nt[k].append(False)
                elif k == 'multi_modal_inputs':
                    rows_nt[k].append(seg['multi_modal_inputs'])
                elif k == '__num_turns__':
                    rows_nt[k].append(int(seg['num_turns']))
                elif k == 'cua_segment_idx':
                    rows_nt[k].append(int(seg['segment_idx']))
                elif k == 'cua_is_last_segment':
                    rows_nt[k].append(bool(seg['is_last_segment']))
                elif k == 'cua_episode_uid':
                    rows_nt[k].append(seg['episode_uid'])
                elif k == 'cua_num_segments':
                    rows_nt[k].append(int(seg['num_segments']))
                elif k == 'cua_episode_reward':
                    rows_nt[k].append(seg['episode_reward'])
                elif k == 'cua_episode_turns':
                    rows_nt[k].append(int(seg['episode_turns']))
                else:
                    rows_nt[k].append(non_tensor[k][i])

    real_rows = len(rows_t[tensor_keys[0]])
    remainder = real_rows % pad_multiple if pad_multiple > 1 else 0
    pad_rows = (pad_multiple - remainder) if remainder else 0
    if pad_rows:
        pad_t = _make_padding_tensors(batch.batch, pad_token_id)
        for p_idx in range(pad_rows):
            for k in tensor_keys:
                rows_t[k].append(pad_t[k].clone())
            for k in nt_keys:
                if k == 'cua_is_padding':
                    rows_nt[k].append(True)
                elif k == 'multi_modal_inputs':
                    rows_nt[k].append({})
                elif k == '__num_turns__':
                    rows_nt[k].append(0)
                elif k == 'cua_episode_uid':
                    rows_nt[k].append(f'__pad_ep_{p_idx}')
                elif k == 'uid':
                    rows_nt[k].append(f'__pad_uid_{p_idx}')
                elif k == 'cua_segment_idx':
                    rows_nt[k].append(0)
                elif k == 'cua_num_segments':
                    rows_nt[k].append(1)
                elif k == 'cua_is_last_segment':
                    rows_nt[k].append(True)
                elif k in ('cua_episode_reward', 'cua_episode_turns'):
                    rows_nt[k].append(0)
                else:
                    sample = non_tensor[k][0]
                    if isinstance(sample, (int, float, np.integer, np.floating)):
                        rows_nt[k].append(type(sample)(0))
                    else:
                        rows_nt[k].append(copy.deepcopy(sample))

    total_rows = real_rows + pad_rows
    new_batch = TensorDict({k: torch.cat(rows_t[k], dim=0) for k in tensor_keys}, batch_size=[total_rows])
    new_non_tensor = {}
    for k in nt_keys:
        if k in ('multi_modal_inputs', 'uid', 'cua_episode_uid'):
            arr = np.empty(total_rows, dtype=object)
            arr[:] = rows_nt[k]
            new_non_tensor[k] = arr
        elif k in non_tensor and non_tensor[k].dtype == object:
            arr = np.empty(total_rows, dtype=object)
            arr[:] = rows_nt[k]
            new_non_tensor[k] = arr
        elif k == 'cua_is_padding':
            new_non_tensor[k] = np.array(rows_nt[k], dtype=bool)
        elif k == '__num_turns__':
            new_non_tensor[k] = np.array(rows_nt[k], dtype=np.int32)
        else:
            new_non_tensor[k] = np.array(rows_nt[k])

    ep_metrics['cua/expanded_batch_size'] = total_rows
    ep_metrics['cua/padding_rows'] = pad_rows
    expanded = DataProto(batch=new_batch, non_tensor_batch=new_non_tensor, meta_info=dict(batch.meta_info))
    return expanded, ep_metrics


class OSWorldRayPPOTrainer(RayPPOTrainer):
    """RayPPOTrainer with multi-segment unpacking, DP padding and full-batch mini-batch sizing."""

    def _balance_batch(self, batch: DataProto, metrics, logging_prefix='global_seqlen', keep_minibatch=False):
        dp_size = self._get_dp_size(self.actor_rollout_wg, 'actor')
        rollout_n = int(self.config.actor_rollout_ref.rollout.n)
        pad_multiple = math.lcm(dp_size, rollout_n)
        pad_token_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id
        expanded, ep_metrics = expand_segments_and_pad(batch, pad_multiple=pad_multiple, pad_token_id=pad_token_id)
        batch.batch = expanded.batch
        batch.non_tensor_batch = expanded.non_tensor_batch
        batch.meta_info = expanded.meta_info
        metrics.update(ep_metrics)
        return super()._balance_batch(batch, metrics, logging_prefix=logging_prefix, keep_minibatch=keep_minibatch)

    def _update_actor(self, batch: DataProto) -> DataProto:
        rollout_n = int(self.config.actor_rollout_ref.rollout.n)
        actor_cfg = self.config.actor_rollout_ref.actor
        orig_mini = actor_cfg.ppo_mini_batch_size
        # Keep 1 full-batch step per PPO epoch when multi-segment expansion changes row count.
        if len(batch) != orig_mini * rollout_n and len(batch) % rollout_n == 0:
            actor_cfg.ppo_mini_batch_size = len(batch) // rollout_n
        try:
            output = super()._update_actor(batch)
        finally:
            actor_cfg.ppo_mini_batch_size = orig_mini
        if 'cua_grpo_zero_var_group_frac' in batch.meta_info:
            output.meta_info['metrics']['cua/grpo_zero_var_group_frac'] = batch.meta_info['cua_grpo_zero_var_group_frac']
        if 'cua_turn_explained_var' in batch.meta_info:
            output.meta_info['metrics']['cua/turn_explained_var'] = batch.meta_info['cua_turn_explained_var']
        return output

    def _update_critic(self, batch: DataProto) -> DataProto:
        rollout_n = int(self.config.actor_rollout_ref.rollout.n)
        critic_cfg = self.config.critic
        orig_mini = critic_cfg.ppo_mini_batch_size
        if len(batch) != orig_mini * rollout_n and len(batch) % rollout_n == 0:
            critic_cfg.ppo_mini_batch_size = len(batch) // rollout_n
        try:
            return super()._update_critic(batch)
        finally:
            critic_cfg.ppo_mini_batch_size = orig_mini


class OSWorldTaskRunner(TaskRunner):
    def add_actor_rollout_worker(self, config):
        actor_rollout_cls, ray_worker_group_cls = super().add_actor_rollout_worker(config)
        for role in (Role.ActorRolloutRef, Role.ActorRollout):
            if role in self.role_worker_mapping:
                self.role_worker_mapping[role] = ray.remote(OSWorldActorRolloutRefWorker)
        return OSWorldActorRolloutRefWorker, ray_worker_group_cls

    def add_critic_worker(self, config):
        super().add_critic_worker(config)
        if need_critic(config):
            self.role_worker_mapping[Role.Critic] = ray.remote(OSWorldCriticWorker)

    def run(self, config):
        from verl.trainer import main_ppo

        original_trainer = main_ppo.RayPPOTrainer
        try:
            main_ppo.RayPPOTrainer = OSWorldRayPPOTrainer
            return super().run(config)
        finally:
            main_ppo.RayPPOTrainer = original_trainer


class OSWorldTurnTaskRunner(OSWorldTaskRunner):
    def add_critic_worker(self, config):
        super().add_critic_worker(config)
        if need_critic(config):
            self.role_worker_mapping[Role.Critic] = ray.remote(TurnCriticWorker)

    def run(self, config):
        from verl.trainer.ppo import ray_trainer
        from verl_turn_ppo import compute_turn_advantage

        # verl 0.8's generic advantage registry omits critic values. Install the
        # adapter only for this dedicated driver while the native fit loop runs.
        original = ray_trainer.compute_advantage
        try:
            ray_trainer.compute_advantage = compute_turn_advantage
            return super().run(config)
        finally:
            ray_trainer.compute_advantage = original


class OSWorldGrpoTaskRunner(OSWorldTaskRunner):
    def run(self, config):
        from verl.trainer.ppo import ray_trainer
        from episode_grpo import compute_episode_grpo_advantage

        original = ray_trainer.compute_advantage
        try:
            ray_trainer.compute_advantage = compute_episode_grpo_advantage
            return super().run(config)
        finally:
            ray_trainer.compute_advantage = original
