"""OSWorld rollout scheduling and the Qwen3-VL critic for the native verl trainer."""
import numpy as np
import ray
from verl.experimental.agent_loop.agent_loop import AgentLoopManager
from verl.single_controller.base.decorator import Dispatch, register
from verl.trainer.main_ppo import TaskRunner
from verl.trainer.ppo.ray_trainer import Role
from verl.utils.ray_utils import auto_await
from verl.workers.engine_workers import TrainingWorker


class OSWorldAgentLoopManager(AgentLoopManager):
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


class OSWorldTaskRunner(TaskRunner):
    def add_critic_worker(self, config):
        super().add_critic_worker(config)
        self.role_worker_mapping[Role.Critic] = ray.remote(OSWorldCriticWorker)


class TurnCriticWorker(OSWorldCriticWorker):
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def set_loss_fn(self, loss_fn):
        from verl_turn_ppo import turn_value_loss
        super().set_loss_fn(turn_value_loss)


class OSWorldTurnTaskRunner(OSWorldTaskRunner):
    def add_critic_worker(self, config):
        super().add_critic_worker(config)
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
