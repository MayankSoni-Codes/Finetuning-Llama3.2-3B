# Finetuning-Llama3.2-3B
A lightweight, end-to-end Google Colab notebook for fine-tuning **Llama-3.2-3B-Instruct** using **Unsloth**, 4-bit quantization (QLoRA), and Hugging Face **TRL** on the `FineTome-100k` dataset.

## Tech Stack
- **Model:** `unsloth/Llama-3.2-3B-Instruct` (4-bit quantized, `max_seq_length = 2048`)
- **Dataset:** `mlabonne/FineTome-100k` (standardized with `standardize_sharegpt`)
- **Libraries:** `unsloth`, `transformers`, `trl`, `datasets`, `torch`
- **Hardware:** Google Colab (Tesla T4 GPU)

## Workflow Overview
1. **Install & Import:** Install `unsloth`, `transformers`, and `trl`.
2. **Load Model:** Load `unsloth/Llama-3.2-3B-Instruct` in 4-bit precision with `FastLanguageModel.from_pretrained`.
3. **Add LoRA Adapters:** Configure PEFT/LoRA (`r=16`) targeting attention and MLP layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).
4. **Prepare Dataset:**
   - Apply the `llama-3.1` chat template via `get_chat_template`.
   - Load `mlabonne/FineTome-100k`, standardize conversations, and format them into a `"text"` column using `apply_chat_template`.
5. **Train:** Fine-tune with `SFTTrainer` (`max_steps = 60`, `learning_rate = 2e-4`, `per_device_train_batch_size = 2`, `gradient_accumulation_steps = 4`, mixed precision FP16/BF16).
6. **Save & Test:** Save the fine-tuned adapter to `finetuned_model/`, reload it, and run prompt-based inference on GPU.

## Quick Start
1. Open the `.ipynb` notebook in **Google Colab**.
2. Go to **Runtime → Change runtime type** and select **T4 GPU**.
3. Run the cells sequentially from top to bottom.
4. *(Optional)* Change `text_prompts` in the final cell to test your own queries.

## Note on Inference Bug (Quick Fix)
In the final inference cell, change:
- `pad_token_id = inference_tokenizer.pad_token_type_id` → `pad_token_id = inference_tokenizer.pad_token_id`
- `generated_ids[0]` → `generated_ids` (so `batch_decode` decodes the full response string instead of a single token)
