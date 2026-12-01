from pathlib import Path
import transformers, torch

MODEL_DIR = Path(__file__).resolve().parent / 'qwen_model' / 'Qwen3-0.6B-en-ja'

class EN2JAModel:
    def __init__(self):
        self.checkpoint_path = str(MODEL_DIR)
        self.pipe = transformers.pipeline(
            "text-generation",
            model=self.checkpoint_path,
            device=0,
            torch_dtype=torch.bfloat16,
            model_kwargs={"attn_implementation": "sdpa"},
        )
    
    def translate(self, txt):
        outputs = self.pipe(
            [{"role": "user", "content": f"EN2JA: {txt}"}],
            tokenizer_encode_kwargs={"enable_thinking": False},
            clean_up_tokenization_spaces=False,
        )

        output = outputs[0]["generated_text"][-1]["content"]
        print(output)

if __name__ == "__main__":
    model = EN2JAModel()
    while True:
        sentence = input('English> ')
        model.translate(sentence)
