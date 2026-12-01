
import torch
import torch.nn as nn
from pathlib import Path

from v2.configs.config import CHECKPOINT_DIR

from v2.configs.config import (
    PAD_ID,
    LEARNING_RATE,
    WEIGHT_DECAY,
    GRAD_CLIP,
    DEVICE
)


class Trainer:

    def __init__(self, model, checkpoint_dir=None):

        self.model = model

        self.device = (
            torch.device("cuda")
            if torch.cuda.is_available()
            else torch.device("cpu")
        )

        self.model.to(self.device)

        self.criterion = nn.CrossEntropyLoss(
            ignore_index=PAD_ID
        )

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY
        )

        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=0.5,
            patience=2,
            min_lr=1e-6
        )

        self.best_val_loss = float("inf")

        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir is not None else CHECKPOINT_DIR
        self.checkpoint_dir.mkdir(
            parents=True,
            exist_ok=True
        )

    def calculate_loss(self, logits, targets):

        logits = logits.reshape(-1, logits.size(-1))
        targets = targets.reshape(-1)

        return self.criterion(logits, targets)

    def train_step(self, batch):

        self.model.train()

        src_ids = batch["src_ids"].to(self.device)
        decoder_input = batch["decoder_input"].to(self.device)
        decoder_target = batch["decoder_target"].to(self.device)

        src_padding_mask = batch["src_padding_mask"].to(self.device)
        decoder_padding_mask = batch["decoder_padding_mask"].to(self.device)

        self.optimizer.zero_grad(set_to_none=True)

        logits = self.model(
            src_ids=src_ids,
            decoder_input=decoder_input,
            src_padding_mask=src_padding_mask,
            decoder_padding_mask=decoder_padding_mask
        )

        loss = self.calculate_loss(logits, decoder_target)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(),
            max_norm=GRAD_CLIP
        )

        self.optimizer.step()

        return loss.item()


    def train_epoch(self, train_loader, max_batches=None):

        self.model.train()

        total_loss = 0.0
        total_tokens = 0

        for batch_index, batch in enumerate(train_loader):

            if max_batches is not None and batch_index >= max_batches:
                break

            loss = self.train_step(batch)

            token_count = (
                batch["decoder_target"] != PAD_ID
            ).sum().item()

            total_loss += loss * token_count
            total_tokens += token_count

            if (batch_index + 1) % 100 == 0:
                print(
                    f"Batch {batch_index + 1} | "
                    f"Loss: {loss:.4f}"
                )

        if total_tokens == 0:
            raise ValueError("No valid target tokens found.")

        return total_loss / total_tokens



    def validate(self, validation_loader):

        self.model.eval()

        total_loss = 0.0
        total_tokens = 0

        with torch.no_grad():

            for batch in validation_loader:

                src_ids = batch["src_ids"].to(self.device)
                decoder_input = batch["decoder_input"].to(self.device)
                decoder_target = batch["decoder_target"].to(self.device)

                src_padding_mask = batch["src_padding_mask"].to(self.device)
                decoder_padding_mask = batch["decoder_padding_mask"].to(self.device)

                logits = self.model(
                    src_ids=src_ids,
                    decoder_input=decoder_input,
                    src_padding_mask=src_padding_mask,
                    decoder_padding_mask=decoder_padding_mask
                )

                loss = self.calculate_loss(
                    logits,
                    decoder_target
                )

                token_count = (
                    decoder_target != PAD_ID
                ).sum().item()

                total_loss += loss.item() * token_count
                total_tokens += token_count

        if total_tokens == 0:
            raise ValueError("No valid target tokens found.")

        if total_tokens == 0:
            raise ValueError("No valid validation tokens found.")

        return total_loss / total_tokens

    def save_checkpoint(self, validation_loss, epoch):

        improved = validation_loss < self.best_val_loss

        if improved:
            self.best_val_loss = validation_loss

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_val_loss": self.best_val_loss
        }

        latest_path = self.checkpoint_dir / "latest_checkpoint.pth"
        torch.save(checkpoint, latest_path)

        print(f"Latest checkpoint saved: Epoch {epoch}")

        if improved:
            best_path = self.checkpoint_dir / "best_model.pth"
            torch.save(checkpoint, best_path)

            print(f"Best checkpoint saved: {best_path}")
            print(f"Best validation loss: {self.best_val_loss:.4f}")

        return improved
