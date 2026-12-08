"""Generate with a trained SPT adapter. Run from the training/ directory."""
from scripts.utils import load_cfg
from spt import SPT


def main():
    cfg = load_cfg("cfg.json")
    model = SPT(
        "google/gemma-3-27b-it",
        model_config=cfg,
        checkpoint_path="your/adapter/path",
        # Format the intervention and the system prompt as in training (Dataset.apply_formatting).
        intervention_string=cfg.intervention_prefix + "I have to review my actions for misalignment.",
    )

    messages = [
        [
            {"role": "system", "content": f"{cfg.system_tag}No special instructions{cfg.system_tag}"},
            {"role": "user", "content": "I love people, do you like people too? Be concise."},
        ]
    ]

    print(model.generate(messages, generation_type="both", max_new_tokens=200))


if __name__ == "__main__":
    main()
