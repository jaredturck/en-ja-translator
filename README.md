# English-to-Japanese Translator
This project fine-tunes `Qwen/Qwen3-0.6B` on English prompts and Japanese completions.
```
> python is a high level programming language, used for tasks like AI and websites
JA: pythonは 人工知能やウェブサイトなどの 高度なプログラミング言語です
> modern AI LLMs are used for language translation 
JA: 近代のAI LLMは翻訳に使われます
> 
```

To train the model use:
```py
accelerate launch --multi_gpu --num_processes=2 --mixed_precision=bf16 train.py
```
For inference
```py
python main.py
```
