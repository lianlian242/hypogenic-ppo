from typing import Any, Dict, Optional
import json

from . import update_register
from .base import Update
from ..generation import Generation
from ..inference import Inference
from ..replace import Replace
from ..summary_information import SummaryInformation
from ...logger_config import LoggerConfig

logger_name = "HypoGenic - PPO Update"


@update_register.register("ppo")
class PPOUpdate(Update):
    """
    First PPO-ready version.

    What this version does:
    1. Keeps the original HypoGeniC update loop structure.
    2. Adds a state extractor.
    3. Adds an action interface for an external policy.
    4. Lets an external policy override:
       - trigger_generation
       - alpha (optional)
       - bank_size (optional)
    5. Collects transition data:
       - state
       - action
       - reward
       - next_state
       - done

    Recommended first usage:
    - only use PPO to control trigger_generation
    - keep alpha and bank_size fixed
    - do NOT train PPO yet
    """

    def __init__(
        self,
        generation_class: Generation,
        inference_class: Inference,
        replace_class: Replace,
        save_path: str,
        file_name_template: str = "hypotheses_training_sample_${sample}_seed_${seed}_epoch_${epoch}.json",
        sample_num_to_restart_from: int = -1,
        num_init: int = 25,
        epoch_to_start_from: int = 0,
        num_wrong_scale: float = 0.8,
        k: int = -1,
        alpha: float = 5e-1,
        update_batch_size: int = 5,
        num_hypotheses_to_update: int = 5,
        update_hypotheses_per_batch: int = 5,
        only_best_hypothesis: bool = False,
        save_every_n_examples: int = 100,
        policy: Optional[Any] = None,
        use_ppo_trigger: bool = False,
        use_ppo_alpha: bool = False,
        use_ppo_bank_size: bool = False,
        alpha_choices: Optional[list] = None,
        bank_size_choices: Optional[list] = None,
        save_state_trace: bool = False,
    ):
        super().__init__(
            generation_class,
            inference_class,
            replace_class,
            save_path,
            file_name_template,
            sample_num_to_restart_from,
            num_init,
            epoch_to_start_from,
            num_wrong_scale,
            k,
            alpha,
            update_batch_size,
            num_hypotheses_to_update,
            update_hypotheses_per_batch,
            only_best_hypothesis,
            save_every_n_examples,
        )

        self.policy = policy
        self.use_ppo_trigger = use_ppo_trigger
        self.use_ppo_alpha = use_ppo_alpha
        self.use_ppo_bank_size = use_ppo_bank_size

        self.alpha_choices = alpha_choices or [0.1, 0.3, 0.5, 0.7]
        self.bank_size_choices = bank_size_choices or [5, 10, 20]

        self.save_state_trace = save_state_trace
        self.state_trace_file = f"{self.save_path}/ppo_state_trace.jsonl"

        # Transition collection for PPO-ready trajectory logging
        self.transition_buffer = []
        self.episode_reward = 0.0
        self.save_transition_trace = True
        self.transition_trace_file = f"{self.save_path}/ppo_transitions.jsonl"

    def _get_top_k_hypotheses(self, hypotheses_bank: Dict[str, SummaryInformation]):
        sorted_hypotheses = sorted(
            hypotheses_bank,
            key=lambda x: hypotheses_bank[x].reward,
            reverse=True,
        )
        if self.k is None or self.k <= 0:
            return sorted_hypotheses
        return sorted_hypotheses[: self.k]

    def get_state(
        self,
        hypotheses_bank: Dict[str, SummaryInformation],
        wrong_example_ids: set,
        num_wrong_hypotheses: int,
        current_sample: int,
        num_train_examples: int,
    ) -> Dict[str, float]:
        rewards = [info.reward for info in hypotheses_bank.values()]
        accs = [info.acc for info in hypotheses_bank.values()]
        visits = [info.num_visits for info in hypotheses_bank.values()]

        best_reward = max(rewards) if rewards else 0.0
        avg_reward = sum(rewards) / len(rewards) if rewards else 0.0
        best_acc = max(accs) if accs else 0.0
        avg_acc = sum(accs) / len(accs) if accs else 0.0
        avg_visits = sum(visits) / len(visits) if visits else 0.0
        bank_size = float(len(hypotheses_bank))
        wrong_bank_size = float(len(wrong_example_ids))
        progress = (
            float(current_sample) / float(num_train_examples)
            if num_train_examples > 0
            else 0.0
        )

        return {
            "best_reward": float(best_reward),
            "avg_reward": float(avg_reward),
            "best_acc": float(best_acc),
            "avg_acc": float(avg_acc),
            "avg_visits": float(avg_visits),
            "bank_size": bank_size,
            "wrong_bank_size": wrong_bank_size,
            "num_wrong_hypotheses": float(num_wrong_hypotheses),
            "progress": float(progress),
        }

    def _normalize_action(self, raw_action: Any) -> Dict[str, Any]:
        """
        Accept several policy output formats.

        Supported:
        1) int / bool -> trigger_generation only
        2) dict -> {
              "trigger_generation": 0/1,
              "alpha": 0.1/0.3/0.5/0.7,
              "bank_size": 5/10/20
           }
        """

        action = {
            "trigger_generation": None,
            "alpha": self.alpha,
            "bank_size": getattr(
                self.replace_class, "max_num_hypotheses", len(self.train_data)
            ),
        }

        if raw_action is None:
            return action

        if isinstance(raw_action, (bool, int)):
            action["trigger_generation"] = int(raw_action)
            return action

        if isinstance(raw_action, dict):
            if "trigger_generation" in raw_action:
                action["trigger_generation"] = int(raw_action["trigger_generation"])

            if "alpha" in raw_action and raw_action["alpha"] is not None:
                action["alpha"] = float(raw_action["alpha"])

            if "bank_size" in raw_action and raw_action["bank_size"] is not None:
                action["bank_size"] = int(raw_action["bank_size"])

            return action

        return action

    def decide_action(self, state: Dict[str, float]) -> Dict[str, Any]:
        """
        If no policy is provided, fall back to original fixed settings.
        """
        if self.policy is None:
            return {
                "trigger_generation": None,
                "alpha": self.alpha,
                "bank_size": getattr(
                    self.replace_class, "max_num_hypotheses", len(self.train_data)
                ),
            }

        raw_action = self.policy.act(state)
        action = self._normalize_action(raw_action)

        if not self.use_ppo_trigger:
            action["trigger_generation"] = None
        if not self.use_ppo_alpha:
            action["alpha"] = self.alpha
        if not self.use_ppo_bank_size:
            action["bank_size"] = getattr(
                self.replace_class, "max_num_hypotheses", len(self.train_data)
            )

        return action

    def _save_state_trace(
        self,
        state: Dict[str, float],
        action: Dict[str, Any],
        current_sample: int,
        current_epoch: int,
    ):
        if not self.save_state_trace:
            return

        record = {
            "epoch": current_epoch,
            "current_sample": current_sample,
            "state": state,
            "action": action,
        }
        with open(self.state_trace_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def compute_reward(
        self,
        prev_state: Dict[str, float],
        next_state: Dict[str, float],
        action: Dict[str, Any],
        generated_new_hypothesis: bool,
    ) -> float:
        """
        First simple reward:
        - reward improvement in hypothesis bank quality
        - small penalty for triggering generation too often
        - small bonus if generation actually happened and bank improved
        """
        delta_best = next_state["best_reward"] - prev_state["best_reward"]
        delta_avg = next_state["avg_reward"] - prev_state["avg_reward"]

        reward = 1.0 * delta_best + 0.5 * delta_avg

        trigger = action.get("trigger_generation", 0)
        if trigger is not None and int(trigger) == 1:
            reward -= 0.01

        if generated_new_hypothesis and delta_best > 0:
            reward += 0.05

        return float(reward)

    def save_transition(self, transition: Dict[str, Any]):
        self.transition_buffer.append(transition)
        self.episode_reward += float(transition["reward"])

        if self.save_transition_trace:
            with open(self.transition_trace_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(transition) + "\n")

    def update(
        self,
        hypotheses_bank: Dict[str, SummaryInformation],
        current_epoch,
        current_seed,
        cache_seed=None,
        max_concurrent=3,
        **generate_kwargs,
    ):
        logger = LoggerConfig.get_logger(logger_name)

        num_train_examples = len(self.train_data)
        wrong_example_ids = set()

        # reset per update call
        self.transition_buffer = []
        self.episode_reward = 0.0

        # start sample logic: same as original DefaultUpdate
        if self.sample_num_to_restart_from >= 0:
            start_sample = self.sample_num_to_restart_from
        else:
            start_sample = self.num_init

        if current_epoch > self.epoch_to_start_from:
            start_sample = 0

        for i in range(start_sample, num_train_examples):
            current_sample = i + 1
            logger.info(f"Training on example {i}")

            top_k_hypotheses = self._get_top_k_hypotheses(hypotheses_bank)

            if self.num_wrong_scale > 0:
                num_wrong_to_add_bank = (
                    len(top_k_hypotheses) * i / max(num_train_examples, 1)
                ) * self.num_wrong_scale
            else:
                num_wrong_to_add_bank = float("inf")

            # 1) Predict first
            preds, labels = self.inference_class.batched_predict(
                self.train_data,
                [
                    (i, {hypothesis: hypotheses_bank[hypothesis]})
                    for hypothesis in top_k_hypotheses
                ],
                cache_seed=cache_seed,
                max_concurrent=max_concurrent,
                **generate_kwargs,
            )

            # 2) Count wrongs before updating reward
            num_wrong_hypotheses = 0
            for pred, label in zip(preds, labels):
                if pred != label:
                    num_wrong_hypotheses += 1

            # 3) Build prev_state
            prev_state = self.get_state(
                hypotheses_bank=hypotheses_bank,
                wrong_example_ids=wrong_example_ids,
                num_wrong_hypotheses=num_wrong_hypotheses,
                current_sample=current_sample,
                num_train_examples=num_train_examples,
            )

            # 4) Ask policy for action
            action = self.decide_action(prev_state)
            current_alpha = float(action["alpha"])
            current_bank_size = int(action["bank_size"])

            self._save_state_trace(
                state=prev_state,
                action=action,
                current_sample=current_sample,
                current_epoch=current_epoch,
            )

            generated_new_hypothesis = False

            # 5) Now update reward statistics using current_alpha
            for pred, label, hypothesis in zip(preds, labels, top_k_hypotheses):
                if pred != label:
                    hypotheses_bank[hypothesis].update_info_if_not_useful(
                        current_sample,
                        current_alpha,
                    )
                else:
                    hypotheses_bank[hypothesis].update_info_if_useful(
                        current_sample,
                        current_alpha,
                    )
                    hypotheses_bank[hypothesis].update_useful_examples(i, label)

            # 6) Original trigger rule
            rule_trigger = (
                num_wrong_hypotheses >= num_wrong_to_add_bank
                or len(top_k_hypotheses) == 0
            )

            # 7) PPO can override trigger rule
            if action["trigger_generation"] is None:
                should_trigger = rule_trigger
            else:
                should_trigger = bool(action["trigger_generation"])

            # 8) Accumulate wrong examples if trigger is on
            if should_trigger:
                wrong_example_ids.add(i)

            # 9) Generate new hypotheses when wrong bank is large enough
            trigger_batch_size = self.update_batch_size * self.num_hypotheses_to_update
            if len(wrong_example_ids) == trigger_batch_size:
                new_hyp_bank = {}

                for _ in range(self.num_hypotheses_to_update):
                    new_hypotheses = self.generation_class.batched_hypothesis_generation(
                        wrong_example_ids,
                        current_sample,
                        self.update_hypotheses_per_batch,
                        current_alpha,
                        cache_seed=cache_seed,
                        max_concurrent=max_concurrent,
                        **generate_kwargs,
                    )

                    if self.only_best_hypothesis:
                        best_hypothesis = max(
                            new_hypotheses,
                            key=lambda x: new_hypotheses[x].reward,
                        )
                        new_hyp_bank.update(
                            {best_hypothesis: new_hypotheses[best_hypothesis]}
                        )
                    else:
                        new_hyp_bank.update(new_hypotheses)

                wrong_example_ids = set()
                generated_new_hypothesis = True

                # PPO can override retained bank size
                if hasattr(self.replace_class, "max_num_hypotheses"):
                    self.replace_class.max_num_hypotheses = current_bank_size

                hypotheses_bank = self.replace_class.replace(
                    hypotheses_bank,
                    new_hyp_bank,
                )

                logger.info("[HYPOTHESES_UPDATE]")
                for hyp, info in sorted(
                    hypotheses_bank.items(),
                    key=lambda x: -x[1].reward,
                ):
                    logger.info(f"{hyp} ||| {info.reward:.4f}")
                logger.info("[/HYPOTHESES_UPDATE]")

            # 10) Build next_state after action effects
            next_state = self.get_state(
                hypotheses_bank=hypotheses_bank,
                wrong_example_ids=wrong_example_ids,
                num_wrong_hypotheses=0,
                current_sample=min(current_sample + 1, num_train_examples),
                num_train_examples=num_train_examples,
            )

            # 11) Compute reward
            step_reward = self.compute_reward(
                prev_state=prev_state,
                next_state=next_state,
                action=action,
                generated_new_hypothesis=generated_new_hypothesis,
            )

            # 12) Save transition
            transition = {
                "state": prev_state,
                "action": action,
                "reward": step_reward,
                "next_state": next_state,
                "done": (i == num_train_examples - 1),
                "current_sample": current_sample,
                "generated_new_hypothesis": generated_new_hypothesis,
            }
            self.save_transition(transition)

            # save hypotheses to json
            if (i + 1) % self.save_every_n_examples == 0:
                self.save_to_json(
                    hypotheses_bank,
                    sample=i + 1,
                    seed=current_seed,
                    epoch=current_epoch,
                )

            # log current bank
            logger.info("[HYPOTHESES_UPDATE]")
            for hyp, info in sorted(
                hypotheses_bank.items(),
                key=lambda x: -x[1].reward,
            ):
                logger.info(f"{hyp} ||| {info.reward:.4f}")
            logger.info("[/HYPOTHESES_UPDATE]")

        return hypotheses_bank