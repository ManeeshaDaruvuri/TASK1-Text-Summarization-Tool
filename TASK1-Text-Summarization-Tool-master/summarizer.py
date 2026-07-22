from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lsa import LsaSummarizer
import nltk

# Download tokenizer data (first run only)
nltk.download('punkt')
nltk.download('punkt_tab')

text = """
Artificial Intelligence is transforming industries worldwide. It enables computers to perform tasks that typically require human intelligence, such as language understanding, decision-making, and image recognition. AI applications are widely used in healthcare, education, finance, and transportation. Machine learning and deep learning have accelerated AI development, making systems more accurate and efficient. Despite its benefits, AI raises concerns regarding privacy, fairness, and job displacement.
"""

parser = PlaintextParser.from_string(text, Tokenizer("english"))
summarizer = LsaSummarizer()

print("===== INPUT TEXT =====\n")
print(text)

print("\n===== SUMMARY =====\n")
for sentence in summarizer(parser.document, 2):
    print(sentence)