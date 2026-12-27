"""Скрипт для оценки обученных LoRA-адаптеров (и базовой модели) на тестовой выборке GSM8K."""
import argparse
import json
import re
from pathlib import Path

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

# Числа с разделителями тысяч и дробной частью, со знаком.
NUMBER_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
# Явный маркер GSM8K (на случай, если модель всё же выдаст reasoning).
HASH_NUMBER_RE = re.compile(r"####\s*([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")


def extract_number(text):
    """Извлечь последнее число из генерации.

    Возвращает (float | None, raw_str | None).
    Алгоритм:
      1. Если есть `#### <число>` — берём его (эталонный формат GSM8K).
      2. Иначе ищем все числа (целые/дробные, с запятыми-разделителями тысяч)
         и берём последнее.
    """
    if not text:
        return None, None
    m = HASH_NUMBER_RE.search(text)
    if m:
        raw = m.group(1)
    else:
        matches = NUMBER_RE.findall(text)
        if not matches:
            return None, None
        raw = matches[-1]
    try:
        return float(raw.replace(",", "")), raw
    except ValueError:
        return None, raw


def main():
    parser = argparse.ArgumentParser(description="Оценка модели на GSM8K")
    parser.add_argument(
        "--adapter",
        default=None,
        help="Путь к папке с обученным адаптером (например, runs/whole_model/adapter). "
             "Если не задан — оценивается базовая модель без адаптера.",
    )
    parser.add_argument(
        "--limit", type=int, default=500,
        help="Сколько тестовых задач взять (для скорости). 0 = все задачи.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="Куда сохранить predictions.jsonl и metrics.json. "
             "По умолчанию: <adapter>/../eval или runs/eval-base.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=10)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Загрузка базовой модели и адаптера на {device}...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        dtype=torch.float16 if device == "cuda" else torch.float32,
    )

    if args.adapter:
        model = PeftModel.from_pretrained(base_model, args.adapter)
        model_id = args.adapter
        default_out = Path(args.adapter).parent / "eval"
    else:
        model = base_model
        model_id = f"{MODEL} (base, без адаптера)"
        default_out = Path("runs") / "eval-base"
    model.to(device)
    model.eval()

    output_dir = args.output_dir or default_out
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "predictions.jsonl"
    metrics_path = output_dir / "metrics.json"

    print("Загрузка датасета GSM8K (test split)...")
    dataset = load_dataset("openai/gsm8k", "main", split="test")
    if args.limit > 0:
        dataset = dataset.select(range(min(args.limit, len(dataset))))

    total = 0
    exact_matches = 0
    parsed_count = 0
    empty_generations = 0
    mae_sum = 0.0
    mse_sum = 0.0
    mae_sum_clipped = 0.0
    mse_sum_clipped = 0.0
    clipped_count = 0
    EXTREME_ABS_ERR = 1e6
    parse_failures = []

    print(f"Начинаем генерацию на {len(dataset)} примерах...")

    with predictions_path.open("w", encoding="utf-8") as pred_f:
        for i, row in enumerate(dataset):
            question = row["question"].strip()
            true_answer_str = row["answer"].rsplit("####", 1)[-1].strip()
            true_number = float(true_answer_str.replace(",", ""))

            messages = [
                {"role": "system", "content": "Solve the problem. Return only the final number."},
                {"role": "user", "content": question},
            ]
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = tokenizer(prompt, return_tensors="pt").to(device)

            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            generated_text = tokenizer.decode(
                outputs[0][inputs["input_ids"].shape[1]:],
                skip_special_tokens=True,
            )
            predicted_number, pred_raw = extract_number(generated_text)

            total += 1
            exact = False
            abs_err = None
            sq_err = None
            if predicted_number is not None:
                parsed_count += 1
                abs_err = abs(predicted_number - true_number)
                sq_err = (predicted_number - true_number) ** 2
                mae_sum += abs_err
                mse_sum += sq_err
                if abs_err > EXTREME_ABS_ERR:
                    clipped_count += 1
                else:
                    mae_sum_clipped += abs_err
                    mse_sum_clipped += sq_err
                if abs_err < 1e-4:
                    exact = True
                    exact_matches += 1
            else:
                if not generated_text.strip():
                    empty_generations += 1
                parse_failures.append({
                    "idx": i,
                    "generated_raw": generated_text,
                })

            record = {
                "idx": i,
                "question": question,
                "gold": true_number,
                "gold_raw": true_answer_str,
                "generated_raw": generated_text,
                "pred_raw": pred_raw,
                "pred": predicted_number,
                "parsed": predicted_number is not None,
                "exact": exact,
                "abs_err": abs_err,
                "sq_err": sq_err,
            }
            pred_f.write(json.dumps(record, ensure_ascii=False) + "\n")

            if (i + 1) % 50 == 0:
                print(f"Обработано {i + 1} задач...")

    accuracy = exact_matches / total if total else 0.0
    parse_rate = parsed_count / total if total else 0.0
    mae_parsed = mae_sum / parsed_count if parsed_count else float("inf")
    mse_parsed = mse_sum / parsed_count if parsed_count else float("inf")
    n_clipped = parsed_count - clipped_count
    mae_clipped = mae_sum_clipped / n_clipped if n_clipped else float("inf")
    mse_clipped = mse_sum_clipped / n_clipped if n_clipped else float("inf")

    metrics = {
        "model": model_id,
        "adapter": args.adapter,
        "limit": args.limit,
        "total": total,
        "parsed": parsed_count,
        "parse_rate": parse_rate,
        "empty_generations": empty_generations,
        "accuracy": accuracy,
        "mae_parsed": mae_parsed,
        "mse_parsed": mse_parsed,
        "extreme_abs_err_threshold": EXTREME_ABS_ERR,
        "extreme_errors_count": clipped_count,
        "mae_excluding_extremes": mae_clipped,
        "mse_excluding_extremes": mse_clipped,
        "parse_failures_count": len(parse_failures),
        "max_new_tokens": args.max_new_tokens,
    }
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 40)
    print(f"РЕЗУЛЬТАТЫ ДЛЯ: {model_id}")
    print(f"Всего задач: {total}")
    print(f"Распарсено чисел: {parsed_count} ({parse_rate:.2%})")
    print(f"Пустых генераций: {empty_generations}")
    print(f"Accuracy: {accuracy:.2%}")
    print(f"MAE (по распарсенным): {mae_parsed:.4f}")
    print(f"MSE (по распарсенным): {mse_parsed:.4f}")
    print(f"Выбросов |err|>{EXTREME_ABS_ERR:g}: {clipped_count}")
    print(f"MAE без выбросов: {mae_clipped:.4f}")
    print(f"MSE без выбросов: {mse_clipped:.4f}")
    print(f"Файлы: {predictions_path}, {metrics_path}")
    print("=" * 40)


if __name__ == "__main__":
    main()
