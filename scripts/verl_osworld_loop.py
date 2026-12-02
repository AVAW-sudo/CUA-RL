"""Run one strictly scored OSWorld desktop episode for the verl 0.8 Agent Loop.

Supports SCALE-CUA Visual Context Segmentation (images_to_keep / min_removal_threshold)
so 50-turn desktop tasks complete without length truncation while keeping every segment
within the multimodal context window and preserving compressed screenshot bytes for lazy
worker-side pixel_values materialization.
"""
import asyncio
import base64
import copy
from io import BytesIO
import time
from uuid import uuid4

import aiohttp
from PIL import Image
from omegaconf import OmegaConf
from agentrl.trainer.agentic import tasks
from agentrl.trainer.agentic.loops import extract_image, parse_tools
from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput


class UnscoredEpisode(RuntimeError):
    """The controller or inference server could not deliver a usable trajectory."""


def terminal_score(obs, penalty):
    status = obs.get('status')
    if status == 'completed':
        reward = obs.get('reward')
        if type(reward) in (int, float) and 0 <= reward <= 1:
            return float(reward)
    elif status in ('agent context limit', 'agent validation failed', 'agent invalid action', 'task limit reached'):
        return penalty
    raise UnscoredEpisode(f'Unscored OSWorld episode: status={status!r}, reward={obs.get("reward")!r}')


def screen_messages_with_bytes(messages):
    """Extract inline screenshots as both RGB PIL Images and raw compressed bytes."""
    messages, urls = extract_image(messages, is_vision_model=True)
    images = []
    raw_bytes = []
    for url in urls:
        prefix, data = url.split(',', 1)
        if not prefix.startswith('data:image/') or not prefix.endswith(';base64'):
            raise ValueError('Expected an inline desktop screenshot')
        payload = base64.b64decode(data, validate=True)
        with Image.open(BytesIO(payload)) as image:
            images.append(image.convert('RGB'))
        raw_bytes.append(payload)
    return messages, images, raw_bytes


def screen_messages(messages):
    cleaned, images, _ = screen_messages_with_bytes(messages)
    return cleaned, images


def decode_image_bytes(blobs):
    images = []
    for payload in blobs:
        with Image.open(BytesIO(payload)) as image:
            images.append(image.convert('RGB'))
    return images


def _is_image_block(item):
    return isinstance(item, dict) and item.get('type') == 'image'


def _count_image_blocks(messages):
    total = 0
    for msg in messages:
        content = msg.get('content')
        if isinstance(content, list):
            total += sum(1 for item in content if _is_image_block(item))
    return total


def compact_history(messages, images, image_bytes, images_to_keep):
    """Keep all text history and only the most recent ``images_to_keep`` screenshots."""
    if images_to_keep < 0:
        raise ValueError(f'images_to_keep must be non-negative, got {images_to_keep}')
    drop = max(0, len(images) - images_to_keep)
    compacted = copy.deepcopy(messages)
    if drop == 0:
        return compacted, list(images), list(image_bytes)

    removed = 0
    for msg in compacted:
        content = msg.get('content')
        if not isinstance(content, list):
            continue
        new_content = []
        for item in content:
            if removed < drop and _is_image_block(item):
                removed += 1
                continue
            new_content.append(item)
        if not new_content:
            new_content = [{'type': 'text', 'text': ''}]
        msg['content'] = new_content

    kept_images = list(images[drop:])
    kept_bytes = list(image_bytes[drop:])
    if _count_image_blocks(compacted) != len(kept_images):
        raise RuntimeError(
            f'Visual compaction mismatch: {_count_image_blocks(compacted)} placeholders vs {len(kept_images)} images'
        )
    return compacted, kept_images, kept_bytes


def _trim_oldest_text_message(messages, protect_prefix):
    """Drop the oldest non-initial message that contains no images, returning True if trimmed."""
    for idx in range(protect_prefix, len(messages)):
        content = messages[idx].get('content')
        has_image = isinstance(content, list) and any(_is_image_block(item) for item in content)
        if not has_image:
            del messages[idx]
            return True
    return False


async def start_session_with_retry(task_index, task_name, controller, task_kwargs, *, max_attempts=15, wait_seconds=3.0):
    """Retry transient controller 400s while recently finished desktop slots finish releasing."""
    last_exc = None
    for attempt in range(max_attempts):
        try:
            return await tasks.openai_chat_start(task_index, task_name, controller, task_kwargs)
        except aiohttp.ClientResponseError as exc:
            last_exc = exc
            if exc.status != 400 or attempt + 1 >= max_attempts:
                raise
            await asyncio.sleep(wait_seconds)
    raise last_exc


class OSWorldAgentLoop(AgentLoopBase):
    # AgentLoopWorker creates one object per trajectory in the same event loop.
    slots = None

    def __init__(self, *args, controller, task_name, task_kwargs, concurrency,
                 max_tokens_per_turn=4096, images_to_keep=5, min_removal_threshold=5,
                 global_dispatch=False, global_slots=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_tokens_per_turn = max_tokens_per_turn
        self.images_to_keep = images_to_keep
        self.min_removal_threshold = min_removal_threshold
        self.global_dispatch = bool(global_dispatch)
        self.global_slots = int(global_slots) if global_slots else None
        self.controller = controller
        self.task_name = task_name
        self.task_kwargs = (OmegaConf.to_container(task_kwargs, resolve=True)
                            if OmegaConf.is_config(task_kwargs) else dict(task_kwargs))
        if type(self).slots is None:
            # When the manager enforces a global desktop slot pool, let each worker take any
            # dynamically stolen episodes without per-worker 2-slot throttling.
            limit = max(concurrency, self.global_slots or concurrency) if self.global_dispatch else concurrency
            type(self).slots = asyncio.Semaphore(limit)

    async def _encode_compacted_prompt(self, history, images, image_bytes, tools, protect_prefix):
        """Encode compacted history into prompt_ids, trimming oldest text turns only if needed."""
        keep = self.images_to_keep
        compacted, kept_images, kept_bytes = compact_history(history, images, image_bytes, keep)
        while True:
            try:
                prompt_ids = await self.apply_chat_template(
                    compacted, images=kept_images or None, tools=tools or None
                )
                return prompt_ids, compacted, kept_images, kept_bytes
            except ValueError as exc:
                if 'prompt_length' not in str(exc):
                    raise
                if _trim_oldest_text_message(compacted, protect_prefix):
                    continue
                if len(kept_images) > 1:
                    compacted, kept_images, kept_bytes = compact_history(
                        compacted, kept_images, kept_bytes, len(kept_images) - 1
                    )
                    continue
                raise

    async def run(self, sampling_params, **kwargs):
        task_index = kwargs['extra_info']['task_index']
        wait_start = time.monotonic()
        async with self.slots:
            slot_wait = time.monotonic() - wait_start
            for attempt in range(2):
                try:
                    output = await self.episode(task_index, sampling_params)
                except (UnscoredEpisode, aiohttp.ClientError, TimeoutError) as exc:
                    if attempt:
                        raise
                    print(f'Restarting unscored desktop episode {task_index}: {exc}', flush=True)
                    continue
                output.extra_fields['reward_extra_info']['osworld_infra_retries'] = attempt
                output.extra_fields['reward_extra_info']['osworld_slot_wait_seconds'] = slot_wait
                return output

    async def episode(self, task_index, sampling_params):
        start = time.monotonic()
        started = await start_session_with_retry(task_index, self.task_name, self.controller, self.task_kwargs)
        reset_time = time.monotonic() - start
        sid = str(started['sid'])
        done = False
        penalty = -0.2
        max_seg_images = (self.images_to_keep + self.min_removal_threshold
                          if self.images_to_keep > 0 and self.min_removal_threshold > 0 else 0)
        try:
            mm_before = time.monotonic()
            init_messages, init_images, init_bytes = await asyncio.to_thread(
                screen_messages_with_bytes, started['messages']
            )
            tools = started.get('tools') or []
            protect_prefix = len(init_messages)
            history = copy.deepcopy(init_messages)
            history_images = list(init_images)
            history_bytes = list(init_bytes)

            seg_prompt = await self.apply_chat_template(init_messages, images=init_images or None, tools=tools or None)
            mm_time = time.monotonic() - mm_before
            seg_images = list(init_images)
            seg_bytes = list(init_bytes)
            seg_resp, seg_mask, seg_logprobs = [], [], []
            seg_turns = 0
            completed_segments = []

            reward = penalty
            # Keep a single sticky session key across all visual segments of this episode so
            # GlobalRequestLoadBalancer pins turns to the same vLLM replica (prefix + mm cache).
            request = uuid4().hex
            gen_time = env_time = 0.0
            decode_tokens = 0
            turns = 0
            truncated_by_length = False
            obs = {}

            for turns in range(1, self.task_kwargs['max_rounds'] + 1):
                budget = self.rollout_config.response_length - len(seg_resp)
                if budget <= 0:
                    truncated_by_length = True
                    break
                before = time.monotonic()
                output = await self.server_manager.generate(
                    request_id=request, prompt_ids=seg_prompt + seg_resp, image_data=seg_images or None,
                    sampling_params=dict(sampling_params, logprobs=True,
                                         max_tokens=min(self.max_tokens_per_turn, budget)))
                gen_time += time.monotonic() - before
                ids, probs = output.token_ids, output.log_probs
                if not ids or output.stop_reason == 'aborted' or len(ids) > budget or probs is None or len(ids) != len(probs):
                    raise UnscoredEpisode(f'Incomplete vLLM output for {task_index}')
                seg_resp.extend(ids)
                seg_mask.extend([1] * len(ids))
                seg_logprobs.extend(probs)
                seg_turns += 1
                decode_tokens += len(ids)

                text = self.tokenizer.decode(ids, skip_special_tokens=True)
                history.append({'role': 'assistant', 'content': text})
                message = {'role': 'assistant', 'content': text}
                if tools:
                    try:
                        content, calls = parse_tools(tools, text, 'hermes', style='vllm', tokenizer=self.tokenizer)
                    except ValueError:
                        # Send malformed model output to the desktop's normal invalid-action handler.
                        content, calls = text, []
                    message.update(content=content, tool_calls=calls)
                if isinstance(message['content'], str):
                    message['content'] = [{'type': 'text', 'text': message['content']}]

                before = time.monotonic()
                try:
                    obs = await tasks.openai_chat_obs(message, sid, self.controller)
                except AssertionError as exc:
                    # AgentRL uses an assertion to report a non-200 controller response.
                    raise UnscoredEpisode(f'OSWorld interact failed for {task_index}') from exc
                env_time += time.monotonic() - before
                done = obs['finish']
                if done:
                    reward = terminal_score(obs, penalty)
                    break
                if turns == self.task_kwargs['max_rounds']:
                    break
                if not obs['messages']:
                    raise UnscoredEpisode(f'Missing OSWorld observation for {task_index}')

                mm_before = time.monotonic()
                updates, screenshots, shot_bytes = await asyncio.to_thread(
                    screen_messages_with_bytes, obs['messages']
                )
                history.extend(copy.deepcopy(updates))
                history_images.extend(screenshots)
                history_bytes.extend(shot_bytes)

                # Preserve sampled IDs within a segment. Encode only the inter-turn template and new screenshots.
                suffix = await self.apply_chat_template(updates, images=screenshots or None)
                eos = self.tokenizer.eos_token_id
                separator = ([] if ids[-1] == eos else [eos]) + self.tokenizer.encode('\n', add_special_tokens=False)
                suffix = separator + suffix
                mm_time += time.monotonic() - mm_before

                exceeds_images = bool(max_seg_images and len(seg_images) + len(screenshots) > max_seg_images)
                reply_headroom = min(512, self.max_tokens_per_turn, self.rollout_config.response_length // 4)
                exceeds_tokens = len(seg_resp) + len(suffix) + reply_headroom > self.rollout_config.response_length
                if exceeds_images or exceeds_tokens:
                    # Visual Context Segmentation: close the active segment cleanly and continue
                    # the same desktop episode with compacted visual history.
                    completed_segments.append({
                        'prompt_ids': seg_prompt,
                        'response_ids': seg_resp,
                        'response_mask': seg_mask,
                        'response_logprobs': seg_logprobs,
                        'images': seg_images,
                        'image_bytes': seg_bytes,
                        'num_turns': seg_turns,
                    })
                    mm_before = time.monotonic()
                    try:
                        seg_prompt, history, seg_images, seg_bytes = await self._encode_compacted_prompt(
                            history, history_images, history_bytes, tools, protect_prefix
                        )
                    except ValueError:
                        truncated_by_length = True
                        seg_resp, seg_mask, seg_logprobs, seg_turns = [], [], [], 0
                        break
                    mm_time += time.monotonic() - mm_before
                    history_images = list(seg_images)
                    history_bytes = list(seg_bytes)
                    seg_resp, seg_mask, seg_logprobs = [], [], []
                    seg_turns = 0
                    continue

                seg_images.extend(screenshots)
                seg_bytes.extend(shot_bytes)
                seg_resp.extend(suffix)
                seg_mask.extend([0] * len(suffix))
                seg_logprobs.extend([0.0] * len(suffix))

            if seg_turns > 0:
                completed_segments.append({
                    'prompt_ids': seg_prompt,
                    'response_ids': seg_resp,
                    'response_mask': seg_mask,
                    'response_logprobs': seg_logprobs,
                    'images': seg_images,
                    'image_bytes': seg_bytes,
                    'num_turns': seg_turns,
                })
            if not completed_segments:
                raise UnscoredEpisode(f'No generated turns recorded for {task_index}')

            episode_uid = uuid4().hex
            num_segments = len(completed_segments)
            first = completed_segments[0]
            reward_extra_info = {
                'osworld_reset_seconds': reset_time,
                'osworld_interact_seconds': env_time,
                'osworld_mm_seconds': mm_time,
                'osworld_decode_tokens': decode_tokens,
                'osworld_completed': int(done and obs.get('status') == 'completed'),
                'osworld_full_credit': int(reward == 1),
                'osworld_turns': turns,
                'osworld_segments': num_segments,
                'osworld_truncated_by_length': int(truncated_by_length),
            }
            extra_segments = None
            if num_segments > 1:
                extra_segments = [
                    {
                        'prompt_ids': seg['prompt_ids'],
                        'response_ids': seg['response_ids'],
                        'response_mask': seg['response_mask'],
                        'response_logprobs': seg['response_logprobs'],
                        'image_bytes': seg['image_bytes'],
                        'num_turns': seg['num_turns'],
                        'reward_score': reward if idx == num_segments - 1 else 0.0,
                        'episode_uid': episode_uid,
                        'segment_idx': idx,
                        'num_segments': num_segments,
                        'is_last_segment': idx == num_segments - 1,
                        'episode_reward': reward,
                        'episode_turns': turns,
                    }
                    for idx, seg in enumerate(completed_segments[1:], start=1)
                ]

            return AgentLoopOutput(
                prompt_ids=first['prompt_ids'],
                response_ids=first['response_ids'],
                response_mask=first['response_mask'],
                response_logprobs=first['response_logprobs'],
                multi_modal_data={'images': first['images']} if first['images'] else {},
                reward_score=reward if num_segments == 1 else 0.0,
                num_turns=first['num_turns'],
                metrics={'generate_sequences': gen_time, 'tool_calls': reset_time + env_time},
                extra_fields={
                    'reward_extra_info': reward_extra_info,
                    'cua_image_bytes': first['image_bytes'],
                    'cua_episode_uid': episode_uid,
                    'cua_segment_idx': 0,
                    'cua_num_segments': num_segments,
                    'cua_is_last_segment': num_segments == 1,
                    'cua_episode_reward': reward,
                    'cua_episode_turns': turns,
                    'cua_extra_segments': extra_segments,
                },
            )
        finally:
            await tasks.openai_chat_end(sid, done, self.controller)
