
import torch
import sentencepiece as spm

from v2.configs.config import (
    PAD_ID,
    BOS_ID,
    EOS_ID,
    MAX_LENGTH
)


class Translator:

    def __init__(self, model, tokenizer_path, device):

        self.model = model
        self.device = device

        self.tokenizer = spm.SentencePieceProcessor()
        self.tokenizer.load(str(tokenizer_path))

        self.model.to(self.device)
        self.model.eval()

    def translate(self, sentence):

        self.model.eval()

        src_tokens = self.tokenizer.encode(
            sentence,
            out_type=int
        )

        src_ids = [BOS_ID] + src_tokens + [EOS_ID]

        if len(src_ids) > MAX_LENGTH:
            src_ids = src_ids[:MAX_LENGTH]
            src_ids[-1] = EOS_ID

        src_ids = torch.tensor(
            [src_ids],
            dtype=torch.long,
            device=self.device
        )

        src_padding_mask = src_ids.eq(PAD_ID)

        decoder_ids = torch.tensor(
            [[BOS_ID]],
            dtype=torch.long,
            device=self.device
        )

        with torch.no_grad():

            for _ in range(MAX_LENGTH - 1):

                decoder_padding_mask = decoder_ids.eq(PAD_ID)

                logits = self.model(
                    src_ids=src_ids,
                    decoder_input=decoder_ids,
                    src_padding_mask=src_padding_mask,
                    decoder_padding_mask=decoder_padding_mask
                )

                next_token = logits[:, -1, :].argmax(dim=-1)

                next_id = next_token.item()

                if next_id == EOS_ID:
                    break

                decoder_ids = torch.cat(
                    [decoder_ids, next_token.unsqueeze(0)],
                    dim=1
                )

        generated_ids = decoder_ids[0, 1:].tolist()

        return self.tokenizer.decode(generated_ids)
