import hydra
from omegaconf import DictConfig

from fast_rua.trainer.advantages_prism import PrismOptions
from fast_rua.trainer.config import RunConfig
from fast_rua.trainer.runner_prism import TrainingRunner
from verl.trainer.main_ppo import run_ppo
from verl.trainer.ppo.utils import need_critic, need_reference_policy
from verl.utils.config import validate_config
from verl.utils.device import auto_set_device


class Training:
    """A training run from its composed config: verl's checks, then verl's launch with Fast-RUA's runner."""

    def __init__(self, config: DictConfig) -> None:
        self.config = config

    def run(self) -> None:
        RunConfig(self.config).prepare()
        estimator = self.config.algorithm.adv_estimator
        if estimator == "prism":
            options = PrismOptions.from_config(self.config.prism)
            if self.config.algorithm.use_kl_in_reward or self.config.actor_rollout_ref.actor.use_kl_loss:
                raise ValueError("PRISM uses the no-KL Fast-RUA training configuration")
            correction = self.config.algorithm.get("rollout_correction")
            if correction and not correction.get("bypass_mode"):
                raise ValueError("PRISM supports the native bypass loss or clipped PPO without rollout correction")
            if options.const_length_norm is not None:
                actor = self.config.actor_rollout_ref.actor
                actor.loss_agg_mode = "seq-mean-token-sum-norm"
                actor.loss_scale_factor = options.const_length_norm
        auto_set_device(self.config)
        validate_config(
            config=self.config,
            use_reference_policy=need_reference_policy(self.config),
            use_critic=need_critic(self.config),
        )

        run_ppo(self.config, task_runner_class=TrainingRunner)


@hydra.main(config_path="../configs", config_name="training_prism", version_base=None)
def main(config: DictConfig) -> None:
    Training(config).run()


if __name__ == "__main__":
    main()
