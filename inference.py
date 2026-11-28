
import torch
import sentencepiece as spm

from model import Transformer


class TranslationModel:
    def __init__(
        self,
        checkpoint_path="artifacts/checkpoint.pth",
        tokenizer_path="artifacts/bpe.model"
    ):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=True
        )

        self.pad_id = checkpoint["pad_id"]
        self.bos_id = checkpoint["bos_id"]
        self.eos_id = checkpoint["eos_id"]
        self.max_sequence_length = checkpoint["max_sequence_length"]

        self.sp = spm.SentencePieceProcessor()
        self.sp.load(tokenizer_path)

        self.model = Transformer(
            vocab_size=checkpoint["vocab_size"],
            d_model=checkpoint["d_model"],
            n_heads=checkpoint["n_heads"],
            n_layers=checkpoint["n_layers"],
            d_ff=checkpoint["d_ff"],
            max_len=checkpoint["max_len"],
            pad_id=self.pad_id
        ).to(self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

    @torch.no_grad()
    def translate(self, sentence, max_len=50, beam_size=5):

        if not sentence.strip():
            return "Please enter an English sentence."

        src = (
            [self.bos_id]
            + self.sp.encode(sentence, out_type=int)
            + [self.eos_id]
        )

        src = src[:self.max_sequence_length]

        if src[-1] != self.eos_id:
            src[-1] = self.eos_id

        src += [self.pad_id] * (
            self.max_sequence_length - len(src)
        )

        src = torch.tensor(
            src, dtype=torch.long
        ).unsqueeze(0).to(self.device)

        beams = [([self.bos_id], 0.0)]

        for _ in range(max_len):
            new_beams = []

            for tokens, score in beams:

                if tokens[-1] == self.eos_id:
                    new_beams.append((tokens, score))
                    continue

                tgt = torch.tensor(
                    tokens, dtype=torch.long
                ).unsqueeze(0).to(self.device)

                logits = self.model(src, tgt)

                log_probs = torch.log_softmax(
                    logits[0, -1], dim=-1
                )

                topk = torch.topk(log_probs, beam_size)

                for i in range(beam_size):
                    next_token = topk.indices[i].item()

                    new_tokens = tokens + [next_token]
                    new_score = score + topk.values[i].item()

                    new_beams.append((new_tokens, new_score))

            beams = sorted(
                new_beams,
                key=lambda x: x[1],
                reverse=True
            )[:beam_size]

            if all(tokens[-1] == self.eos_id for tokens, _ in beams):
                break

        best_tokens = beams[0][0]

        if best_tokens[-1] == self.eos_id:
            best_tokens = best_tokens[:-1]

        return self.sp.decode(best_tokens[1:])
