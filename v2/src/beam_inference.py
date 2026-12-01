import torch
import torch.nn.functional as F
import sentencepiece as spm

from v2.configs.config import (
    PAD_ID,
    BOS_ID,
    EOS_ID,
    MAX_LENGTH
)


class BeamSearchTranslator:

    def __init__(
        self,
        model,
        tokenizer_path,
        device,
        beam_width=4,
        length_penalty=0.6
    ):
        self.model = model
        self.device = device
        self.beam_width = beam_width
        self.length_penalty = length_penalty

        self.tokenizer = spm.SentencePieceProcessor()
        self.tokenizer.load(str(tokenizer_path))

        self.model.to(self.device)
        self.model.eval()

    def _score(self, log_probability, length):

        penalty = ((5 + length) / 6) ** self.length_penalty

        return log_probability / penalty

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

        # Each beam: (token_ids, cumulative_log_probability)
        active_beams = [
            ([BOS_ID], 0.0)
        ]

        completed_beams = []

        with torch.no_grad():

            for _ in range(MAX_LENGTH - 1):

                candidates = []

                for token_ids, beam_score in active_beams:

                    decoder_ids = torch.tensor(
                        [token_ids],
                        dtype=torch.long,
                        device=self.device
                    )

                    decoder_padding_mask = decoder_ids.eq(PAD_ID)

                    logits = self.model(
                        src_ids=src_ids,
                        decoder_input=decoder_ids,
                        src_padding_mask=src_padding_mask,
                        decoder_padding_mask=decoder_padding_mask
                    )

                    next_token_logits = logits[0, -1, :].clone()

                    # Never generate PAD or BOS.
                    next_token_logits[PAD_ID] = float("-inf")
                    next_token_logits[BOS_ID] = float("-inf")

                    log_probs = F.log_softmax(
                        next_token_logits,
                        dim=-1
                    )

                    top_values, top_indices = torch.topk(
                        log_probs,
                        k=min(self.beam_width + 1, log_probs.size(-1))
                    )

                    for log_prob, token in zip(
                        top_values.tolist(),
                        top_indices.tolist()
                    ):

                        new_tokens = token_ids + [token]
                        new_score = beam_score + log_prob

                        if token == EOS_ID:

                            completed_beams.append(
                                (new_tokens, new_score)
                            )

                        else:

                            candidates.append(
                                (new_tokens, new_score)
                            )

                # Keep the best active hypotheses.
                candidates.sort(
                    key=lambda item: item[1],
                    reverse=True
                )

                active_beams = candidates[:self.beam_width]

                if not active_beams:
                    break

        # Prefer completed hypotheses when available.
        final_beams = completed_beams if completed_beams else active_beams

        if not final_beams:
            return ""

        best_tokens, _ = max(
            final_beams,
            key=lambda item: self._score(
                item[1],
                len(item[0]) - 1
            )
        )

        generated_ids = best_tokens[1:]

        if generated_ids and generated_ids[-1] == EOS_ID:
            generated_ids = generated_ids[:-1]

        return self.tokenizer.decode(generated_ids)
