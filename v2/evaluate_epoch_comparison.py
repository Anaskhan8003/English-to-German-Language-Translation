import sys
import csv
from pathlib import Path

import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "v2" / "src"))

from transformer import Transformer
from dataset import create_dataloader
from inference import Translator

from v2.configs.config import (
    VOCAB_SIZE, D_MODEL, NUM_HEADS,
    NUM_ENCODER_LAYERS, NUM_DECODER_LAYERS,
    D_FF, DROPOUT, MAX_LENGTH, PAD_ID,
    TEST_FILE, BATCH_SIZE
)

BASE_DIR = Path(__file__).resolve().parent

CHECKPOINTS = {
    4: BASE_DIR / "checkpoints" / "best_model.pth",
    6: BASE_DIR / "checkpoints" / "continuation_epoch6" / "best_model.pth"
}

TOKENIZER_PATH = BASE_DIR / "tokenizer" / "linguaai_bpe.model"

OUTPUT_DIR = BASE_DIR / "checkpoints" / "evaluation_full_epoch4_vs_epoch6"

GENERATED_SAMPLE_COUNT = 1976


def build_model(device):
    model = Transformer(
        vocab_size=VOCAB_SIZE,
        d_model=D_MODEL,
        num_heads=NUM_HEADS,
        num_encoder_layers=NUM_ENCODER_LAYERS,
        num_decoder_layers=NUM_DECODER_LAYERS,
        d_ff=D_FF,
        max_length=MAX_LENGTH,
        dropout=DROPOUT,
        padding_idx=PAD_ID
    )
    return model.to(device)


def evaluate_teacher_forced(model, loader, device):
    model.eval()

    total_loss = 0.0
    total_tokens = 0
    total_correct = 0
    total_exact = 0
    total_sentences = 0

    with torch.no_grad():
        for batch in loader:
            src = batch["src_ids"].to(device)
            decoder_input = batch["decoder_input"].to(device)
            targets = batch["decoder_target"].to(device)

            logits = model(
                src_ids=src,
                decoder_input=decoder_input,
                src_padding_mask=batch["src_padding_mask"].to(device),
                decoder_padding_mask=batch["decoder_padding_mask"].to(device)
            )

            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=PAD_ID
            )

            predictions = logits.argmax(dim=-1)
            valid = targets.ne(PAD_ID)

            token_count = valid.sum().item()
            correct = predictions.eq(targets) & valid

            exact_rows = ((predictions.eq(targets) | ~valid).all(dim=1))

            total_loss += loss.item() * token_count
            total_tokens += token_count
            total_correct += correct.sum().item()
            total_exact += exact_rows.sum().item()
            total_sentences += targets.size(0)

    return {
        "test_loss": total_loss / total_tokens,
        "token_accuracy": total_correct / total_tokens,
        "exact_sentence_accuracy": total_exact / total_sentences,
        "target_tokens": total_tokens,
        "sentences": total_sentences
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for epoch, path in CHECKPOINTS.items():
        if not path.exists():
            raise FileNotFoundError(path)

        checkpoint = torch.load(
            path, map_location="cpu", weights_only=False
        )

        if checkpoint["epoch"] != epoch:
            raise RuntimeError(
                f"Expected epoch {epoch}, found {checkpoint['epoch']} "
                f"in {path}"
            )

    if not TOKENIZER_PATH.exists() or not Path(TEST_FILE).exists():
        raise FileNotFoundError("Tokenizer or test dataset is missing.")

    if OUTPUT_DIR.exists():
        raise RuntimeError(
            f"Output directory already exists: {OUTPUT_DIR}"
        )

    OUTPUT_DIR.mkdir(parents=True)

    loader = create_dataloader(
        TEST_FILE,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    dataset = loader.dataset
    sample_indices = [
        i * len(dataset) // GENERATED_SAMPLE_COUNT
        for i in range(GENERATED_SAMPLE_COUNT)
    ]

    all_metrics = {}
    all_generations = {}

    print("\nDevice:", device)
    print("Test examples:", len(dataset))
    print("Generated translation samples:", len(sample_indices))

    for epoch, checkpoint_path in CHECKPOINTS.items():
        print(f"\n========== EVALUATING EPOCH {epoch} ==========")

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False
        )

        model = build_model(device)
        model.load_state_dict(checkpoint["model_state_dict"])

        metrics = evaluate_teacher_forced(model, loader, device)
        all_metrics[epoch] = metrics

        print(f"Test loss: {metrics['test_loss']:.4f}")
        print(f"Token accuracy: {metrics['token_accuracy']:.4%}")
        print(
            "Exact sentence accuracy: "
            f"{metrics['exact_sentence_accuracy']:.4%}"
        )

        translator = Translator(
            model=model,
            tokenizer_path=TOKENIZER_PATH,
            device=device
        )

        predictions = {}

        for index in sample_indices:
            item = dataset[index]
            source_ids = item["src_ids"]
            target_ids = item["tgt_ids"]

            source_text = translator.tokenizer.decode(source_ids[1:-1])
            reference_text = translator.tokenizer.decode(target_ids[1:-1])
            generated_text = translator.translate(source_text)

            predictions[index] = {
                "source": source_text,
                "reference": reference_text,
                "prediction": generated_text
            }

        all_generations[epoch] = predictions

        del translator, model, checkpoint

        if device.type == "cuda":
            torch.cuda.empty_cache()

    metrics_path = OUTPUT_DIR / "metrics.csv"

    with open(metrics_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "epoch", "test_loss", "token_accuracy",
            "exact_sentence_accuracy", "target_tokens", "sentences"
        ])

        for epoch, metrics in all_metrics.items():
            writer.writerow([
                epoch,
                metrics["test_loss"],
                metrics["token_accuracy"],
                metrics["exact_sentence_accuracy"],
                metrics["target_tokens"],
                metrics["sentences"]
            ])

    predictions_path = OUTPUT_DIR / "generated_comparison.csv"

    with open(predictions_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "test_index", "english", "reference_german",
            "epoch4_translation", "epoch6_translation"
        ])

        for index in sample_indices:
            old = all_generations[4][index]
            new = all_generations[6][index]

            writer.writerow([
                index,
                old["source"],
                old["reference"],
                old["prediction"],
                new["prediction"]
            ])

    print("\n========== FINAL COMPARISON ==========")

    for epoch, metrics in all_metrics.items():
        print(
            f"Epoch {epoch}: "
            f"Loss={metrics['test_loss']:.4f}, "
            f"Token Acc={metrics['token_accuracy']:.2%}, "
            f"Exact Acc={metrics['exact_sentence_accuracy']:.2%}"
        )

    print("\nEvaluation completed.")
    print("Metrics:", metrics_path)
    print("Generated translations:", predictions_path)


if __name__ == "__main__":
    main()
