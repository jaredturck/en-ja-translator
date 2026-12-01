import json
from difflib import SequenceMatcher

from main import EN2JAModel

with open("benchmark.json", encoding="utf-8") as file:
    english_sentences, references = zip(*json.load(file))

pipeline = EN2JAModel().pipe
pipeline.tokenizer.padding_side = "left"
prompts = [[{"role": "user", "content": f"EN2JA: {sentence}"}] for sentence in english_sentences]
results = pipeline(prompts, batch_size=256, tokenizer_encode_kwargs={"enable_thinking": False}, return_full_text=False, clean_up_tokenization_spaces=False)

total_similarity = 0.0
for result, reference in zip(results, references, strict=True):
    translation = result[0]["generated_text"].strip()
    matcher = SequenceMatcher(None, translation, reference)
    total_similarity += matcher.ratio()

score = total_similarity / len(references)
print(f"Average character similarity: {score:.2%}")
