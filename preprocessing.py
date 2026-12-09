from io import TextIOWrapper
import json
import pandas as pd


def read_train_df() -> pd.DataFrame:
    splits = {'train': 'main/train-00000-of-00001.parquet', 'test': 'main/test-00000-of-00001.parquet'}
    df = pd.read_parquet("hf://datasets/openai/gsm8k/" + splits["train"])
    return df


def row_to_prompt_completion(row: pd.Series) -> dict:
    return {
        "prompt": ("Solve the problem and write the answer in the end in the following format:" \
                   "\n\nProblem: " + row["question"].strip()),
        "completion": row["answer"].strip()
    }


def write_row(row: dict, file: TextIOWrapper):
    file.write(json.dumps(row) + '\n')


def edit_database(df: pd.DataFrame, file: TextIOWrapper):
    iterrows = df.iterrows()
    while True:
        try:
            row = next(iterrows)[1]
        except StopIteration:
            break
        else:
            write_row(row_to_prompt_completion(row), file)


def main():
    df = read_train_df()
    with open("train.jsonl", mode='w') as file:
        edit_database(df, file)


if __name__ == "__main__":
    main()
