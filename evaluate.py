"""Скрипт для оценки обученных LoRA-адаптеров на тестовой выборке GSM8K."""
import argparse
import re
import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

def extract_number(text):
    """Достает последнее число из текста ответа модели."""
    # Поиск целых или дробных чисел (включая отрицательные)
    numbers = re.findall(r"[-+]?\d*\.?\d+", text)
    if not numbers:
        return None
    try:
        return float(numbers[-1])
    except ValueError:
        return None

def main():
    parser = argparse.ArgumentParser(description="Оценка модели на GSM8K")
    parser.add_argument("--adapter", required=True, help="Путь к папке с обученным адаптером (например, runs/whole_model/adapter)")
    parser.add_argument("--limit", type=int, default=500, help="Сколько тестовых задач взять (для скорости). 0 = все задачи.")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Загрузка базовой модели и адаптера на {device}...")
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL, 
        torch_dtype=torch.float16 if device=="cuda" else torch.float32
    )
    
    #LoRA веса
    model = PeftModel.from_pretrained(base_model, args.adapter)
    model.to(device)
    model.eval()

    # Загрузка тестовой части GSM8K
    print("Загрузка датасета GSM8K (test split)...")
    dataset = load_dataset("openai/gsm8k", "main", split="test")
    
    if args.limit > 0:
        dataset = dataset.select(range(min(args.limit, len(dataset))))
    
    exact_matches = 0
    total = 0
    mae_sum = 0
    mse_sum = 0
    numeric_matches = 0

    print(f"Начинаем генерацию на {len(dataset)} примерах...")

    for i, row in enumerate(dataset):
        question = row["question"].strip()
        true_answer_str = row["answer"].rsplit("####", 1)[-1].strip()
        true_number = float(true_answer_str.replace(",", ""))

        messages = [
            {"role": "system", "content": "Solve the problem. Return only the final number."},
            {"role": "user", "content": question},
        ]
        
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs, 
                max_new_tokens=10, 
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )
        
        generated_text = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        predicted_number = extract_number(generated_text)

        total += 1
        if predicted_number is not None:
            if abs(predicted_number - true_number) < 1e-4:
                exact_matches += 1
            numeric_matches += 1
            mae_sum += abs(predicted_number - true_number)
            mse_sum += (predicted_number - true_number) ** 2
        
        if (i + 1) % 50 == 0:
            print(f"Обработано {i + 1} задач...")

    # Итоговые метрики
    accuracy = exact_matches / total if total > 0 else 0
    mae = mae_sum / numeric_matches if numeric_matches > 0 else float('inf')
    mse = mse_sum / numeric_matches if numeric_matches > 0 else float('inf')

    print("\n" + "="*40)
    print(f"РЕЗУЛЬТАТЫ ДЛЯ АДАПТЕРА: {args.adapter}")
    print(f"Всего задач: {total}")
    print(f"Модель выдала число (не пустоту): {numeric_matches} раз ({numeric_matches/total:.2%})")
    print(f"Accuracy (Точность): {accuracy:.2%}")
    print(f"MAE (Средняя абсолютная ошибка): {mae:.4f}")
    print(f"MSE (Средняя квадратичная ошибка): {mse:.4f}")
    print("="*40)

if __name__ == "__main__":
    main()