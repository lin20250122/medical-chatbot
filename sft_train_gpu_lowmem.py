import json
import os
import torch
from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq
)
from peft import LoraConfig, get_peft_model, TaskType
from datasets import Dataset
import sys

def load_sft_data(data_file: str):
    print(f"加载数据：{data_file}")
    with open(data_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    print(f"加载了 {len(data)} 条数据")
    return data

def format_for_training(data, tokenizer, max_length=512):
    formatted_data = []
    
    for item in data:
        instruction = item.get('instruction', '')
        input_text = item.get('input', '')
        output_text = item.get('output', '')
        
        prompt = f"{instruction}\n\n{input_text}\n\n回答："
        
        inputs = tokenizer(
            prompt,
            max_length=max_length,
            truncation=True,
            padding=False
        )
        
        labels = tokenizer(
            output_text,
            max_length=max_length,
            truncation=True,
            padding=False
        )
        
        input_ids = inputs['input_ids'] + labels['input_ids']
        attention_mask = inputs['attention_mask'] + labels['attention_mask']
        
        labels_ids = [-100] * len(inputs['input_ids']) + labels['input_ids']
        
        formatted_data.append({
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels_ids
        })
    
    return formatted_data

def main():
    print("=" * 80)
    print("开始 SFT 训练（低显存版本）")
    print("=" * 80)
    
    base_dir = Path(__file__).parent
    
    model_path = base_dir / 'Qwen2.5-1.5B'
    data_file = base_dir / 'sft_train_data.json'
    output_dir = base_dir / 'sft_gpu_output_lowmem'
    
    if not model_path.exists():
        print(f"错误：模型目录不存在：{model_path}")
        return
    
    if not data_file.exists():
        print(f"错误：数据文件不存在：{data_file}")
        return
    
    print(f"模型路径：{model_path}")
    print(f"数据文件：{data_file}")
    print(f"输出目录：{output_dir}")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备：{device}")
    
    if device.type == 'cuda':
        print(f"GPU 名称：{torch.cuda.get_device_name(0)}")
        print(f"GPU 显存：{torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
        print(f"GPU 显存使用：{torch.cuda.memory_allocated(0) / 1024**3:.2f} GB")
    
    print("\n" + "=" * 80)
    print("加载模型和tokenizer...")
    print("=" * 80)
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True
        )
        
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16 if device.type == 'cuda' else torch.float32,
            device_map='auto' if device.type == 'cuda' else None,
            trust_remote_code=True
        )
        
        if device.type == 'cpu':
            model = model.to(device)
        
        print(f"模型参数量：{model.num_parameters():,}")
        
        if device.type == 'cuda':
            print(f"模型加载后显存：{torch.cuda.memory_allocated(0) / 1024**3:.2f} GB")
        
    except Exception as e:
        print(f"加载模型失败：{e}")
        return
    
    print("\n" + "=" * 80)
    print("配置 LoRA...")
    print("=" * 80)
    
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=8,
        lora_alpha=32,
        lora_dropout=0.1,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    print("\n" + "=" * 80)
    print("准备训练数据...")
    print("=" * 80)
    
    sft_data = load_sft_data(data_file)
    
    train_size = int(0.9 * len(sft_data))
    train_data = sft_data[:train_size]
    eval_data = sft_data[train_size:]
    
    print(f"训练集大小：{len(train_data)}")
    print(f"验证集大小：{len(eval_data)}")
    
    print("\n格式化训练数据...")
    train_formatted = format_for_training(train_data, tokenizer)
    eval_formatted = format_for_training(eval_data, tokenizer)
    
    train_dataset = Dataset.from_list(train_formatted)
    eval_dataset = Dataset.from_list(eval_formatted)
    
    print("\n" + "=" * 80)
    print("配置训练参数（低显存版本）...")
    print("=" * 80)
    
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=1,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=8,
        warmup_steps=50,
        logging_steps=10,
        save_steps=500,
        eval_steps=500,
        eval_strategy='steps',
        save_strategy='steps',
        learning_rate=2e-4,
        fp16=device.type == 'cuda',
        bf16=False,
        logging_dir=str(output_dir / 'logs'),
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model='eval_loss',
        greater_is_better=False,
        report_to='none',
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
        gradient_checkpointing=True,
        dataloader_num_workers=0,
        max_grad_norm=1.0
    )
    
    print(f"训练轮数：{training_args.num_train_epochs}")
    print(f"批次大小：{training_args.per_device_train_batch_size}")
    print(f"梯度累积步数：{training_args.gradient_accumulation_steps}")
    print(f"学习率：{training_args.learning_rate}")
    print(f"有效批次大小：{training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps}")
    print(f"FP16：{training_args.fp16}")
    print(f"梯度检查点：{training_args.gradient_checkpointing}")
    print(f"最大梯度范数：{training_args.max_grad_norm}")
    print(f"预计训练时间：约2-3小时")
    
    print("\n" + "=" * 80)
    print("开始训练...")
    print("=" * 80)
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer=tokenizer,
            padding=True,
            return_tensors='pt'
        )
    )
    
    try:
        trainer.train()
        
        print("\n" + "=" * 80)
        print("训练完成！")
        print("=" * 80)
        
        final_model_path = output_dir / 'final_model'
        trainer.save_model(str(final_model_path))
        print(f"模型已保存到：{final_model_path}")
        
        tokenizer.save_pretrained(str(final_model_path))
        
    except KeyboardInterrupt:
        print("\n训练被中断")
    except Exception as e:
        print(f"\n训练失败：{e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "=" * 80)
    print("SFT 训练结束")
    print("=" * 80)

if __name__ == "__main__":
    main()
