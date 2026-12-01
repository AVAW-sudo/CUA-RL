"""Run one strictly scored OSWorld desktop episode for the verl 0.8 Agent Loop."""
import asyncio
import base64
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


def screen_messages(messages):
    messages, urls = extract_image(messages, is_vision_model=True)
    images = []
    for url in urls:
        prefix, data = url.split(',', 1)
        if not prefix.startswith('data:image/') or not prefix.endswith(';base64'):
            raise ValueError('Expected an inline desktop screenshot')
        with Image.open(BytesIO(base64.b64decode(data, validate=True))) as image:
            images.append(image.convert('RGB'))
    return messages, images


class OSWorldAgentLoop(AgentLoopBase):
    # AgentLoopWorker creates one object per trajectory in the same event loop.
    slots = None

    def __init__(self, *args, controller, task_name, task_kwargs, concurrency, max_tokens_per_turn=4096, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_tokens_per_turn = max_tokens_per_turn
        self.controller = controller
        self.task_name = task_name
        self.task_kwargs = OmegaConf.to_container(task_kwargs, resolve=True) if OmegaConf.is_config(task_kwargs) else dict(task_kwargs)
        if type(self).slots is None:
            type(self).slots = asyncio.Semaphore(concurrency)

    async def run(self, sampling_params, **kwargs):
        task_index = kwargs['extra_info']['task_index']
        async with self.slots:
            for attempt in range(2):
                try:
                    output = await self.episode(task_index, sampling_params)
                except (UnscoredEpisode, aiohttp.ClientError, TimeoutError) as exc:
                    if attempt:
                        raise
                    print(f'Restarting unscored desktop episode {task_index}: {exc}', flush=True)
                    continue
                output.extra_fields['reward_extra_info']['osworld_infra_retries'] = attempt
                return output

    async def episode(self, task_index, sampling_params):
        start = time.monotonic()
        started = await tasks.openai_chat_start(task_index, self.task_name, self.controller, self.task_kwargs)
        reset_time = time.monotonic() - start
        sid = str(started['sid'])
        done = False
        penalty = -0.2
        try:
            messages, images = await asyncio.to_thread(screen_messages, started['messages'])
            tools = started.get('tools') or []
            initial = await self.apply_chat_template(messages, images=images or None, tools=tools or None)
            resp, mask, logprobs = [], [], []
            reward = penalty
            request = uuid4().hex
            gen_time = env_time = 0.0
            turns = 0
            for turns in range(1, self.task_kwargs['max_rounds'] + 1):
                budget = self.rollout_config.response_length - len(resp)
                before = time.monotonic()
                output = await self.server_manager.generate(
                    request_id=request, prompt_ids=initial + resp, image_data=images or None,
                    sampling_params=dict(sampling_params, logprobs=True, max_tokens=min(self.max_tokens_per_turn, budget)))
                gen_time += time.monotonic() - before
                ids, probs = output.token_ids, output.log_probs
                if not ids or output.stop_reason == 'aborted' or len(ids) > budget or probs is None or len(ids) != len(probs):
                    raise UnscoredEpisode(f'Incomplete vLLM output for {task_index}')
                resp.extend(ids)
                mask.extend([1] * len(ids))
                logprobs.extend(probs)
                text = self.tokenizer.decode(ids, skip_special_tokens=True)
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
                if turns == self.task_kwargs['max_rounds'] or len(resp) >= self.rollout_config.response_length:
                    break
                if not obs['messages']:
                    raise UnscoredEpisode(f'Missing OSWorld observation for {task_index}')
                updates, screenshots = await asyncio.to_thread(screen_messages, obs['messages'])
                # Preserve sampled IDs. Encode only the inter-turn template and new screenshots.
                suffix = await self.apply_chat_template(updates, images=screenshots or None)
                eos = self.tokenizer.eos_token_id
                separator = ([] if ids[-1] == eos else [eos]) + self.tokenizer.encode('\n', add_special_tokens=False)
                suffix = separator + suffix
                if len(resp) + len(suffix) >= self.rollout_config.response_length:
                    break
                images.extend(screenshots)
                resp.extend(suffix)
                mask.extend([0] * len(suffix))
                logprobs.extend([0.0] * len(suffix))
            return AgentLoopOutput(prompt_ids=initial, response_ids=resp, response_mask=mask,
                                   response_logprobs=logprobs, multi_modal_data={'images': images} if images else {},
                                   reward_score=reward, num_turns=turns, metrics={'generate_sequences': gen_time,
                                   'tool_calls': reset_time + env_time}, extra_fields={'reward_extra_info': {
                                       'osworld_reset_seconds': reset_time, 'osworld_interact_seconds': env_time,
                                       'osworld_completed': int(done and obs['status'] == 'completed'),
                                       'osworld_full_credit': int(reward == 1), 'osworld_turns': turns}})
        finally:
            await tasks.openai_chat_end(sid, done, self.controller)
