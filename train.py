"""Fine-tune the local reader on a SQuAD 2.0 JSON dataset.

Usage:
  python train.py training.json output/roberta-markdown-qa
"""
from pathlib import Path
import sys
from datasets import load_dataset
from transformers import (AutoTokenizer, AutoModelForQuestionAnswering,
                          TrainingArguments, Trainer, default_data_collator)

MODEL_NAME = "deepset/deberta-v3-large-squad2"
MAX_LENGTH = 384
DOC_STRIDE = 128

if len(sys.argv) != 3:
    raise SystemExit("Usage: python train.py training.json output_directory")

input_path = Path(sys.argv[1])
output_path = Path(sys.argv[2])
dataset = load_dataset("json", data_files={"train": str(input_path)})["train"]
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForQuestionAnswering.from_pretrained(MODEL_NAME)


def prepare_features(examples):
    questions = [question.strip() for question in examples["question"]]
    inputs = tokenizer(
        questions,
        examples["context"],
        max_length=MAX_LENGTH,
        truncation="only_second",
        stride=DOC_STRIDE,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
    )
    sample_mapping = inputs.pop("overflow_to_sample_mapping")
    offsets = inputs.pop("offset_mapping")
    start_positions, end_positions = [], []
    for feature_index, offset in enumerate(offsets):
        sample_index = sample_mapping[feature_index]
        answer = examples["answers"][sample_index]
        sequence_ids = inputs.sequence_ids(feature_index)
        context_start = next(i for i, value in enumerate(sequence_ids) if value == 1)
        context_end = len(sequence_ids) - 1
        while sequence_ids[context_end] != 1:
            context_end -= 1
        if not answer["answer_start"]:
            start_positions.append(0)
            end_positions.append(0)
            continue
        start_char = answer["answer_start"][0]
        end_char = start_char + len(answer["text"][0])
        if not (offset[context_start][0] <= start_char and offset[context_end][1] >= end_char):
            start_positions.append(0)
            end_positions.append(0)
            continue
        token_start = context_start
        while token_start <= context_end and offset[token_start][0] <= start_char:
            token_start += 1
        token_end = context_end
        while token_end >= context_start and offset[token_end][1] >= end_char:
            token_end -= 1
        start_positions.append(token_start - 1)
        end_positions.append(token_end + 1)
    inputs["start_positions"] = start_positions
    inputs["end_positions"] = end_positions
    return inputs


tokenized = dataset.map(prepare_features, batched=True, remove_columns=dataset.column_names)
args = TrainingArguments(
    output_dir=str(output_path),
    learning_rate=2e-5,
    num_train_epochs=2,
    per_device_train_batch_size=8,
    weight_decay=0.01,
    save_strategy="epoch",
    logging_steps=25,
    report_to="none",
)
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=tokenized,
    tokenizer=tokenizer,
    data_collator=default_data_collator,
)
trainer.train()
trainer.save_model(output_path)
tokenizer.save_pretrained(output_path)
print(f"Saved fine-tuned model to {output_path}")
