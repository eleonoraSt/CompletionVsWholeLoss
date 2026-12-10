"""Сравнение двух масок loss при LoRA-дообучении Qwen на GSM8K."""
import argparse
import re
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import SFTConfig, SFTTrainer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
OLD_PROMPT = "Solve the problem and write the answer in the end in the following format:\n\nProblem: "


def read_examples(path):
    if path is None:
        local = Path("train.jsonl")
        if local.is_file():
            with local.open("rb") as f:
                is_pointer = f.readline(128).startswith(b"version https://git-lfs.")
            if not is_pointer:
                path = local
        if path is None:
            print("Загружаем официальный GSM8K main/train с Hugging Face.")
            return load_dataset("openai/gsm8k", "main", split="train")
    with path.open("rb") as f:
        if f.readline(128).startswith(b"version https://git-lfs."):
            raise ValueError(f"{path} содержит указатель Git LFS. Выполните git lfs pull.")
    return load_dataset("json", data_files=str(path), split="train")


def encode(row, tokenizer, completion_only):
    if "question" in row:
        question, answer = row["question"], row["answer"]
    else:
        question, answer = row["prompt"].removeprefix(OLD_PROMPT), row["completion"]
    number = answer.rsplit("####", 1)[-1].strip()
    if not question.strip() or not re.fullmatch(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?", number):
        raise ValueError(f"Проверьте условие или эталонный ответ: {number[:80]!r}")
    messages = [
        {"role": "system", "content": "Solve the problem. Return only the final number."},
        {"role": "user", "content": question.strip()},
    ]
    prompt_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    answer_ids = tokenizer.encode(number.replace(",", ""), add_special_tokens=False)
    answer_ids.append(tokenizer.eos_token_id)
    
    input_ids = prompt_ids + answer_ids
    # Создаем labels: если completion_only, то промпт заменяем на -100, иначе оставляем как есть
    labels = [-100] * len(prompt_ids) + answer_ids if completion_only else input_ids
    
    return {
        "input_ids": input_ids,
        "labels": labels,
    }

def prepare(data, tokenizer, max_length, completion_only):
    tokens = data.map(encode, fn_kwargs={"tokenizer": tokenizer, "completion_only": completion_only}, remove_columns=data.column_names)
    kept = tokens.filter(lambda row: len(row["input_ids"]) <= max_length)
    print(f"Осталось {len(kept)} из {len(data)} примеров, лимит {max_length} токенов.")
    if not len(kept):
        raise ValueError("После фильтрации не осталось примеров. Увеличьте --max-length.")
    return kept


def check_batch(trainer, tokenizer, completion_only):
    rows = [trainer.train_dataset[i] for i in range(min(2, len(trainer.train_dataset)))]
    batch = trainer.data_collator(rows)
    for i, row in enumerate(rows):
        ids = torch.tensor(row["input_ids"])
        expected = torch.tensor(row["labels"])
        length = len(ids)
        labels = batch["labels"][i]
        
        if (not torch.equal(batch["input_ids"][i, :length], ids)
                or not torch.equal(labels[:length], expected)
                or torch.any(labels[length:] != -100)):
            raise ValueError("Метки батча расходятся с ожидаемой границей ответа.")
        
        # Декодируем только те токены, где label != -100
        active_tokens = [t for t, l in zip(ids.tolist(), expected.tolist()) if l != -100]
        answer = tokenizer.decode(active_tokens)
        print(f"Пример {i + 1}: ответ {answer!r}, целевых позиций {int((labels[1:] != -100).sum())}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["whole", "completion"], required=True)
    parser.add_argument("--data", type=Path, help="Локальный train.jsonl в формате проекта или GSM8K.")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--output", type=Path, help="Новая директория для этого запуска.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--smoke", action="store_true", help="Один шаг и валидация на малой выборке.")
    args = parser.parse_args()
    cuda = torch.cuda.is_available()
    if not cuda and not args.smoke:
        parser.error("Для полного запуска включите GPU. Проверка --smoke работает и на CPU.")
    prefix = "smoke" if args.smoke else "train"
    output = args.output or Path("runs") / f"{prefix}-{args.mode}-seed{args.seed}"
    if output.exists() and any(output.iterdir()):
        parser.error(f"{output} уже содержит результаты. Задайте другую папку через --output.")
    if args.epochs < 1 or args.max_length < 2:
        parser.error("Проверьте --epochs и --max-length.")

    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    data = read_examples(args.data)

    # Сплит одинаков для A/B и повторов с другим сидом обучения.
    split = data.train_test_split(test_size=0.05, seed=42)
    train, val = split["train"], split["test"]
    if args.smoke:
        train = train.select(range(min(8, len(train))))
        val = val.select(range(min(4, len(val))))
        
    # Переносим определение completion_only СЮДА
    completion_only = args.mode == "completion"
    
    train = prepare(train, tokenizer, args.max_length, completion_only)
    val = prepare(val, tokenizer, args.max_length, completion_only)

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16 if cuda else torch.float32)
    model.config.use_cache = False

    config = SFTConfig(
        output_dir=str(output), seed=args.seed, data_seed=args.seed,
        dataset_kwargs={"skip_prepare_dataset": True}, # Убрали completion_only_loss
        max_length=args.max_length, packing=False,
        fp16=cuda, bf16=False, gradient_checkpointing=False, optim="adamw_torch",
        learning_rate=1e-4, per_device_train_batch_size=2, per_device_eval_batch_size=2,
        gradient_accumulation_steps=1 if args.smoke else 8,
        num_train_epochs=args.epochs, max_steps=1 if args.smoke else -1,
        logging_steps=1 if args.smoke else 10, eval_strategy="steps",
        eval_steps=1 if args.smoke else 50, save_strategy="epoch", dataloader_pin_memory=cuda,
        report_to="tensorboard", logging_dir=str(output / "logs"),
    )
    adapter = LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16,
                         lora_dropout=0.0, target_modules=["q_proj", "v_proj"])
    trainer = SFTTrainer(model=model, processing_class=tokenizer, args=config, peft_config=adapter,
                         train_dataset=train, eval_dataset=val)
    check_batch(trainer, tokenizer, completion_only)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    result = trainer.train()
    metrics = dict(result.metrics)
    if cuda:
        metrics["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
    trainer.save_metrics("train", metrics)
    trainer.save_model(str(output / "adapter"))
    tokenizer.save_pretrained(output / "adapter")
    # Оба финальных адаптера оцениваем по одним и тем же токенам ответа.
    trainer.data_collator.completion_only_loss = True
    common = trainer.evaluate(metric_key_prefix="answer")
    trainer.save_metrics("answer", common)
    trainer.save_state()
    print(f"Результаты: {output}. Validation loss по ответу: {common['answer_loss']:.4f}")


if __name__ == "__main__":
    main()
