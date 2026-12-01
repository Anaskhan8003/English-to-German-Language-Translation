
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "v2" / "src"))

from marian_inference import MarianTranslator


def main():

    translator = MarianTranslator()

    test_sentences = [
        "Hello, how are you?",
        "I love learning new things.",
        "The weather is beautiful today.",
        "Machine learning is an interesting field.",
        "I am building a language translation model."
    ]

    print("\n========== MARIANMT RESULTS ==========\n")

    for sentence in test_sentences:

        translation = translator.translate(sentence)

        print("English:", sentence)
        print("German: ", translation)
        print("-" * 60)


if __name__ == "__main__":
    main()
