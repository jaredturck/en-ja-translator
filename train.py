import os, torch
from pathlib import Path
from d9d.optim.stochastic import StochasticAdamW
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer
from prepare_data import load_training_data

MODEL_ID = 'Qwen/Qwen3-0.6B'
TRAIN_DATA = Path('/mnt/8TB_HDD/datasets/en-ja-translator/train.jsonl')
OUTPUT_DIR = Path(__file__).resolve().parent / 'qwen_model' / 'Qwen3-0.6B-en-ja'

def main():
    dataset = load_training_data(TRAIN_DATA)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, attn_implementation='flash_attention_2'
    )
    use_cache = model.config.use_cache
    model.config.use_cache = False

    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    cpus_per_rank = max(1, len(os.sched_getaffinity(0)) // world_size)
    config = SFTConfig(
        output_dir=str(OUTPUT_DIR),
        bf16=True,
        tf32=True,
        use_liger_kernel=True,
        liger_kernel_config={
            'fused_linear_cross_entropy': True,
            'cross_entropy': False,
            'rms_norm': False,
            'rope': False,
            'swiglu': False,
        },
        learning_rate=2e-5,
        lr_scheduler_type='cosine',
        warmup_ratio=0.03,
        weight_decay=0.01,
        max_grad_norm=1.0,
        num_train_epochs=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        max_length=8192,
        packing=True,
        packing_strategy='bfd',
        group_by_length=False,
        pad_to_multiple_of=None,
        completion_only_loss=True,
        eos_token=tokenizer.eos_token,
        dataset_num_proc=max(1, min(8, cpus_per_rank - 2)),
        dataloader_num_workers=min(2, cpus_per_rank - 1),
        gradient_checkpointing=False,
        ddp_find_unused_parameters=False,
        logging_steps=25,
        report_to='none',
        save_strategy='steps',
        save_steps=200,
        save_total_limit=3,
        save_only_model=False,
    )
    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=dataset,
        processing_class=tokenizer,
        optimizer_cls_and_kwargs=(
            StochasticAdamW,
            {
                'lr': config.learning_rate,
                'betas': (config.adam_beta1, config.adam_beta2),
                'eps': config.adam_epsilon,
                'state_dtype': torch.float32,
                # Use identical rounding noise on both data-parallel replicas.
                'generator': torch.Generator().manual_seed(config.seed),
            },
        ),
    )
    trainer.train()
    model.config.use_cache = use_cache
    trainer.save_model()
    trainer.accelerator.wait_for_everyone()
    trainer.accelerator.end_training()

if __name__ == '__main__':
    main()
