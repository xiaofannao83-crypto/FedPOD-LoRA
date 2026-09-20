#!/usr/bin/env python3
import argparse
import json
import os
import re
import random
import torch

from tqdm import tqdm

from federatedscope.core.configs.config import global_cfg
from federatedscope.core.auxiliaries.logging import update_logger
from federatedscope.core.auxiliaries.utils import setup_seed
from federatedscope.core.data.utils import download_url
from federatedscope.llm.dataloader.dataloader import load_jsonl
from federatedscope.llm.dataset.llm_dataset import PROMPT_DICT
from federatedscope.llm.misc.fschat import FSChatBot
from federatedscope.llm.utils.gsm8k_evaluator import evaluate_gsm8k

ANS_RE = re.compile(r"#### (\-?[0-9\.,]+)")
INVALID_ANS = "[invalid]"
ANSWER_TRIGGER = "The answer is"


def extract_answer_from_output(completion):
    match = ANS_RE.search(completion)
    if not match:
        return INVALID_ANS
    return match.group(1).strip().replace(",", "")


def clean_answer(model_pred):
    model_pred = model_pred.lower()
    preds = model_pred.split(ANSWER_TRIGGER.lower())
    answer_flag = len(preds) > 1
    pred = preds[1] if answer_flag else preds[-1]
    pred = pred.replace(",", "")
    nums = re.findall(r"-?\d+\.?\d*", pred)
    if not nums:
        return INVALID_ANS
    out = nums[0] if answer_flag else nums[-1]
    if out.endswith("."):
        out = out[:-1]
    return out


def is_correct(model_answer, answer):
    if "The answer is" in answer:
        answer = answer.replace("The answer is", "####")
    gt_answer = extract_answer_from_output(answer)
    if gt_answer == INVALID_ANS:
        return False
    return model_answer == gt_answer


def create_demo_text(n_shot=8, cot_flag=True):
    question = []
    chain = []
    answer = []

    question.append("There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?")
    chain.append("There are 15 trees originally. Then there were 21 trees after some more were planted. So there must have been 21 - 15 = 6.")
    answer.append("6")

    question.append("If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?")
    chain.append("There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5.")
    answer.append("5")

    question.append("Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?")
    chain.append("Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. After eating 35, they had 74 - 35 = 39.")
    answer.append("39")

    question.append("Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How many lollipops did Jason give to Denny?")
    chain.append("Jason started with 20 lollipops. Then he had 12 after giving some to Denny. So he gave Denny 20 - 12 = 8.")
    answer.append("8")

    question.append("Shawn has five toys. For Christmas, he got two toys each from his mom and dad. How many toys does he have now?")
    chain.append("Shawn started with 5 toys. If he got 2 toys each from his mom and dad, then that is 4 more toys. 5 + 4 = 9.")
    answer.append("9")

    question.append("There were nine computers in the server room. Five more computers were installed each day, from monday to thursday. How many computers are now in the server room?")
    chain.append("There were originally 9 computers. For each of 4 days, 5 more computers were added. So 5 * 4 = 20 computers were added. 9 + 20 is 29.")
    answer.append("29")

    question.append("Michael had 58 golf balls. On tuesday, he lost 23 golf balls. On wednesday, he lost 2 more. How many golf balls did he have at the end of wednesday?")
    chain.append("Michael started with 58 golf balls. After losing 23 on tuesday, he had 58 - 23 = 35. After losing 2 more, he had 35 - 2 = 33 golf balls.")
    answer.append("33")

    question.append("Olivia has $23. She bought five bagels for $3 each. How much money does she have left?")
    chain.append("Olivia had 23 dollars. 5 bagels for 3 dollars each will be 5 x 3 = 15 dollars. So she has 23 - 15 dollars left. 23 - 15 is 8.")
    answer.append("8")

    index_list = list(range(len(question)))
    random.shuffle(index_list)

    demo_text = ""
    for i in index_list[:n_shot]:
        if cot_flag:
            demo_text += "Q: " + question[i] + "\nA: " + chain[i] + " " + ANSWER_TRIGGER + " " + answer[i] + ".\n\n"
        else:
            demo_text += "Question: " + question[i] + "\nAnswer: " + ANSWER_TRIGGER + " " + answer[i] + ".\n\n"
    return demo_text


def build_prompt(input_text, n_shot, cot_flag):
    return create_demo_text(n_shot, cot_flag) + "Q: " + input_text + "\nA:"


def build_train_aligned_prompt(input_text):
    # Match LLMDataset prompt_no_input used during train/val pipeline.
    return PROMPT_DICT["prompt_no_input"].format_map({"instruction": input_text})


def ensure_test_file(data_root):
    fp = os.path.join(data_root, "gsm8k_test.jsonl")
    if os.path.exists(fp):
        return fp
    download_url(
        "https://raw.githubusercontent.com/openai/"
        "grade-school-math/2909d34ef28520753df82a2234c357259d254aa8/"
        "grade_school_math/data/test.jsonl",
        data_root,
    )
    os.rename(os.path.join(data_root, "test.jsonl"), fp)
    return fp


def main():
    parser = argparse.ArgumentParser(description="Evaluate saved model on GSM8K test set")
    parser.add_argument("--cfg", required=True, help="Path to yaml config used for training")
    parser.add_argument("--max_samples", type=int, default=0, help="0 means full test set")
    parser.add_argument(
        "--eval_mode",
        choices=["train_aligned", "fewshot_strict"],
        default="train_aligned",
        help="train_aligned matches trainer prompt+metric logic; fewshot_strict uses 8-shot CoT strict extraction",
    )
    parser.add_argument("--n_shot", type=int, default=8)
    parser.add_argument("--cot", dest="cot", action="store_true")
    parser.add_argument("--no-cot", dest="cot", action="store_false")
    parser.set_defaults(cot=True)
    parser.add_argument("--output_json", default="", help="Optional path to save summary json")
    args = parser.parse_args()

    cfg = global_cfg.clone()
    cfg.merge_from_file(args.cfg)

    # Offline evaluation should prefer GPU inference when CUDA is available.
    if getattr(cfg, "use_gpu", False) and torch.cuda.is_available():
        eval_device = getattr(cfg, "eval_device", None)
        if eval_device is not None:
            cfg.device = eval_device

        # Disable CPU-base hybrid path during offline eval so model can load
        # directly on CUDA through model_builder quantization device_map.
        if hasattr(cfg, "llm") and hasattr(cfg.llm, "adapter"):
            cfg.llm.adapter.base_on_cpu = False

            if isinstance(cfg.device, int):
                cfg.llm.adapter.train_device = f"cuda:{cfg.device}"
            elif isinstance(cfg.device, str):
                if cfg.device == "cpu":
                    cfg.llm.adapter.train_device = "cuda:0"
                elif cfg.device.isdigit():
                    cfg.llm.adapter.train_device = f"cuda:{cfg.device}"
                else:
                    cfg.llm.adapter.train_device = cfg.device

    update_logger(cfg, clear_before_add=True)
    setup_seed(cfg.seed)

    if not os.path.exists(cfg.federate.save_to):
        raise FileNotFoundError(f"Checkpoint not found: {cfg.federate.save_to}")

    bot = FSChatBot(cfg)

    fp = ensure_test_file(cfg.data.root)
    data = load_jsonl(fp, instruction="question", output="answer")
    if args.max_samples and args.max_samples > 0:
        data = data[:args.max_samples]

    generation_max_new_tokens = getattr(cfg.llm.gsm8k_eval, "generation_max_new_tokens", 160)
    generation_do_sample = getattr(cfg.llm.gsm8k_eval, "generation_do_sample", False)
    generation_temperature = getattr(cfg.llm.gsm8k_eval, "generation_temperature", 0.2)
    generation_top_p = getattr(cfg.llm.gsm8k_eval, "generation_top_p", 0.95)

    # For train_aligned mode, we use the same evaluator as trainer.py.
    predictions = []
    references = []
    correct = 0
    total = 0
    for sample in tqdm(data, desc="GSM8K test eval"):
        if args.eval_mode == "train_aligned":
            prompt = build_train_aligned_prompt(sample["instruction"])
        else:
            prompt = build_prompt(sample["instruction"], args.n_shot, args.cot)

        gen_kwargs = {
            "max_new_tokens": generation_max_new_tokens,
            "do_sample": generation_do_sample,
        }
        if generation_do_sample:
            gen_kwargs["temperature"] = generation_temperature
            gen_kwargs["top_p"] = generation_top_p

        completion = bot.generate(prompt, gen_kwargs)
        if args.eval_mode == "train_aligned":
            predictions.append(completion)
            references.append(sample["output"])
        else:
            model_answer = clean_answer(completion)
            ok = is_correct(model_answer, sample["output"])
            correct += int(ok)
            total += 1

    if args.eval_mode == "train_aligned":
        accuracy = evaluate_gsm8k(predictions, references)
        total = len(predictions)
        correct = int(round(accuracy * total))
    else:
        accuracy = (correct / total) if total > 0 else 0.0

    print(f"eval_mode={args.eval_mode}")
    print(f"test_correct={correct}")
    print(f"test_total={total}")
    print(f"test_accuracy={accuracy:.6f}")

    if args.output_json:
        out = {
            "checkpoint": cfg.federate.save_to,
            "eval_mode": args.eval_mode,
            "test_correct": correct,
            "test_total": total,
            "test_accuracy": accuracy,
            "max_samples": args.max_samples,
        }
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
