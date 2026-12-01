
import torch
from transformers import MarianMTModel, MarianTokenizer


class MarianTranslator:

    def __init__(self, model_name="Helsinki-NLP/opus-mt-en-de"):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        print("Loading MarianMT tokenizer...")
        self.tokenizer = MarianTokenizer.from_pretrained(model_name)

        print("Loading MarianMT model...")
        self.model = MarianMTModel.from_pretrained(model_name)

        self.model.to(self.device)
        self.model.eval()

        print("MarianMT loaded on:", self.device)

    def translate(self, text):

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512
        ).to(self.device)

        with torch.no_grad():

            generated = self.model.generate(
                **inputs,
            max_new_tokens=128,
            num_beams=4
        )

        return self.tokenizer.decode(
            generated[0],
            skip_special_tokens=True
        )
