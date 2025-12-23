# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

r"""Training script for English-French translation using OPUS-100 dataset.

This script demonstrates how to fine-tune a Gemma model on the Helsinki-NLP/opus-100
English-French translation dataset. It supports full fine-tuning, LoRA, and QLoRA.

Example usage:

    # Full fine-tuning with Gemma 2B
    python3 opus_translation_training.py \
        --model-name=gemma2-2b \
        --model-id=google/gemma-2-2b \
        --training-type=full \
        --batch-size=4 \
        --max-steps=1000

    # QLoRA fine-tuning (memory efficient)
    python3 opus_translation_training.py \
        --model-name=gemma2-2b \
        --model-id=google/gemma-2-2b \
        --training-type=qlora \
        --batch-size=8 \
        --max-steps=1000

Requirements:
    - TPU v5e-4 or higher for full fine-tuning
    - TPU v5e-1 or higher for QLoRA
"""

import argparse
import gc
import os

from absl import logging
from flax import nnx
import huggingface_hub
import jax
from jax import numpy as jnp
import optax
from orbax import checkpoint as ocp
import qwix
from tqdm.auto import tqdm

from tunix.examples.data import translation_dataset as data_lib
from tunix.generate import tokenizer_adapter as tokenizer_lib
from tunix.models.gemma import model as gemma_lib
from tunix.models.gemma import params_safetensors as gemma_params
from tunix.sft import metrics_logger
from tunix.sft import peft_trainer
from tunix.sft import utils

logging.set_verbosity(logging.INFO)


# ========================= Configuration =========================

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="OPUS-100 English-French Translation Training Script"
    )

    # Model configuration
    parser.add_argument(
        "--model-name",
        type=str,
        default="gemma2-2b",
        choices=["gemma-2b", "gemma-7b", "gemma2-2b", "gemma2-9b"],
        help="Model architecture to use",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default="google/gemma-2-2b",
        help="HuggingFace model ID for downloading weights",
    )
    parser.add_argument(
        "--model-download-path",
        type=str,
        default="/tmp/models",
        help="Directory to download model weights",
    )

    # Training type
    parser.add_argument(
        "--training-type",
        type=str,
        default="qlora",
        choices=["full", "lora", "qlora"],
        help="Type of fine-tuning: full, lora, or qlora",
    )

    # LoRA configuration
    parser.add_argument(
        "--lora-rank", type=int, default=16, help="LoRA rank"
    )
    parser.add_argument(
        "--lora-alpha", type=float, default=2.0, help="LoRA alpha scaling factor"
    )

    # Dataset configuration
    parser.add_argument(
        "--dataset-name",
        type=str,
        default="Helsinki-NLP/opus-100",
        choices=["Helsinki-NLP/opus-100", "mtnt/en-fr"],
        help="Translation dataset to use",
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=256,
        help="Maximum sequence length for training",
    )
    parser.add_argument(
        "--batch-size", type=int, default=4, help="Training batch size"
    )
    parser.add_argument(
        "--num-epochs", type=int, default=1, help="Number of training epochs"
    )

    # Training configuration
    parser.add_argument(
        "--max-steps",
        type=int,
        default=100,
        help="Maximum number of training steps",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-5,
        help="Learning rate",
    )
    parser.add_argument(
        "--eval-every-n-steps",
        type=int,
        default=20,
        help="Evaluate every N steps",
    )
    parser.add_argument(
        "--warmup-ratio",
        type=float,
        default=0.1,
        help="Warmup ratio for learning rate scheduler",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.1,
        help="Weight decay for AdamW optimizer",
    )
    parser.add_argument(
        "--max-grad-norm",
        type=float,
        default=1.0,
        help="Maximum gradient norm for clipping",
    )

    # Mesh configuration
    parser.add_argument(
        "--mesh-shape",
        type=str,
        default="1,4",
        help="Mesh shape as 'fsdp,tp' (e.g., '1,4' or '2,2')",
    )

    # Checkpointing
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="/tmp/opus_training_ckpts",
        help="Directory to save checkpoints",
    )
    parser.add_argument(
        "--save-interval-steps",
        type=int,
        default=100,
        help="Save checkpoint every N steps",
    )

    # Logging
    parser.add_argument(
        "--log-dir",
        type=str,
        default="/tmp/tensorboard/opus_translation",
        help="TensorBoard log directory",
    )

    # Misc
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed"
    )
    parser.add_argument(
        "--instruct-tuned",
        action="store_true",
        help="Use instruction-tuned prompt format",
    )

    return parser.parse_args()


# ========================= Model Configuration =========================

MODEL_CONFIGS = {
    "gemma-2b": gemma_lib.ModelConfig.gemma_2b,
    "gemma-7b": gemma_lib.ModelConfig.gemma_7b,
    "gemma2-2b": gemma_lib.ModelConfig.gemma2_2b,
    "gemma2-9b": gemma_lib.ModelConfig.gemma2_9b,
}

LORA_MODULE_PATHS = {
    "gemma": ".*q_einsum|.*kv_einsum|.*gate_proj|.*down_proj|.*up_proj|.*attn_vec_einsum",
    "gemma2": ".*q_einsum|.*kv_einsum|.*gate_proj|.*down_proj|.*up_proj|.*attn_vec_einsum",
}


# ========================= Utility Functions =========================

def download_model(model_id: str, local_dir: str) -> str:
    """Download model from HuggingFace Hub.

    Args:
        model_id: HuggingFace model ID
        local_dir: Local directory to save the model

    Returns:
        Path to the downloaded model
    """
    model_path = os.path.join(local_dir, model_id.replace("/", "_"))

    if os.path.exists(model_path):
        logging.info(f"Model already exists at {model_path}")
        return model_path

    logging.info(f"Downloading model {model_id} to {model_path}")
    all_files = huggingface_hub.list_repo_files(model_id)
    # Filter out original folder files if present
    filtered_files = [f for f in all_files if not f.startswith("original/")]

    for filename in tqdm(filtered_files, desc="Downloading files"):
        huggingface_hub.hf_hub_download(
            repo_id=model_id, filename=filename, local_dir=model_path
        )

    logging.info(f"Downloaded model to: {model_path}")
    return model_path


def create_mesh(mesh_shape_str: str) -> jax.sharding.Mesh:
    """Create a JAX mesh for distributed training.

    Args:
        mesh_shape_str: Mesh shape as 'fsdp,tp' string

    Returns:
        JAX Mesh object
    """
    fsdp, tp = map(int, mesh_shape_str.split(","))
    mesh_shape = (fsdp, tp)
    axis_names = ("fsdp", "tp")

    num_devices = jax.device_count()
    total_mesh_size = fsdp * tp

    if total_mesh_size > num_devices:
        logging.warning(
            f"Requested mesh size {total_mesh_size} > available devices {num_devices}. "
            f"Using ({num_devices}, 1) instead."
        )
        mesh_shape = (num_devices, 1)

    mesh = jax.make_mesh(mesh_shape, axis_names, devices=jax.devices()[:total_mesh_size])
    logging.info(f"Created mesh with shape {mesh_shape}")
    return mesh


def create_optimizer(
    learning_rate: float,
    max_steps: int,
    warmup_ratio: float,
    weight_decay: float,
    max_grad_norm: float | None,
) -> optax.GradientTransformation:
    """Create optimizer with warmup cosine decay schedule.

    Args:
        learning_rate: Peak learning rate
        max_steps: Total training steps
        warmup_ratio: Fraction of steps for warmup
        weight_decay: Weight decay coefficient
        max_grad_norm: Maximum gradient norm for clipping

    Returns:
        Optax optimizer
    """
    warmup_steps = int(max_steps * warmup_ratio)

    schedule = optax.schedules.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=learning_rate,
        warmup_steps=warmup_steps,
        decay_steps=max_steps,
        end_value=0.0,
    )

    optimizer = optax.adamw(
        learning_rate=schedule,
        b1=0.9,
        b2=0.99,
        weight_decay=weight_decay,
    )

    if max_grad_norm is not None:
        optimizer = optax.chain(
            optax.clip_by_global_norm(max_norm=max_grad_norm),
            optimizer,
        )

    return optimizer


def apply_lora(
    model: nnx.Module,
    mesh: jax.sharding.Mesh,
    model_name: str,
    rank: int,
    alpha: float,
    use_qlora: bool = False,
) -> nnx.Module:
    """Apply LoRA or QLoRA to the model.

    Args:
        model: Base model to apply LoRA to
        mesh: JAX mesh for sharding
        model_name: Model name for selecting module paths
        rank: LoRA rank
        alpha: LoRA alpha scaling factor
        use_qlora: Whether to use QLoRA (4-bit quantization)

    Returns:
        LoRA-wrapped model
    """
    # Select module path based on model architecture
    module_path_key = "gemma2" if "gemma2" in model_name else "gemma"
    module_path = LORA_MODULE_PATHS[module_path_key]

    lora_provider = qwix.LoraProvider(
        module_path=module_path,
        rank=rank,
        alpha=alpha,
        weight_qtype="nf4" if use_qlora else None,
        tile_size=256 if use_qlora else None,
    )

    model_input = model.get_model_input()
    lora_model = qwix.apply_lora_to_model(model, lora_provider, **model_input)

    # Re-shard the model parameters
    with mesh:
        state = nnx.state(lora_model)
        pspecs = nnx.get_partition_spec(state)
        sharded_state = jax.lax.with_sharding_constraint(state, pspecs)
        nnx.update(lora_model, sharded_state)

    return lora_model


# ========================= Training Functions =========================

def create_gen_model_input_fn():
    """Create function to generate model inputs from training data."""

    def gen_model_input_fn(x: peft_trainer.TrainingInput):
        pad_mask = x.input_tokens != 0
        positions = utils.build_positions_from_mask(pad_mask)
        attention_mask = utils.make_causal_attn_mask(pad_mask)
        return {
            "input_tokens": x.input_tokens,
            "input_mask": x.input_mask,
            "positions": positions,
            "attention_mask": attention_mask,
        }

    return gen_model_input_fn


def run_training(args):
    """Main training function.

    Args:
        args: Parsed command line arguments
    """
    # Set random seed
    jax.config.update("jax_threefry_partitionable", True)

    # Display configuration
    logging.info("=" * 60)
    logging.info("OPUS-100 Translation Training Configuration")
    logging.info("=" * 60)
    logging.info(f"Model: {args.model_name} ({args.model_id})")
    logging.info(f"Training type: {args.training_type}")
    logging.info(f"Dataset: {args.dataset_name}")
    logging.info(f"Batch size: {args.batch_size}")
    logging.info(f"Max steps: {args.max_steps}")
    logging.info(f"Learning rate: {args.learning_rate}")
    logging.info(f"Mesh shape: {args.mesh_shape}")
    logging.info("=" * 60)

    # Download model
    model_path = download_model(args.model_id, args.model_download_path)

    # Create mesh
    mesh = create_mesh(args.mesh_shape)

    # Get model configuration
    model_config_fn = MODEL_CONFIGS.get(args.model_name)
    if model_config_fn is None:
        raise ValueError(f"Unknown model: {args.model_name}")
    model_config = model_config_fn()

    utils.show_hbm_usage("Before loading model")

    # Load model
    logging.info("Loading model...")
    model = gemma_params.create_model_from_safe_tensors(
        file_dir=model_path,
        config=model_config,
        mesh=mesh,
    )
    logging.info("Model loaded successfully")

    utils.show_hbm_usage("After loading model")

    # Apply LoRA if needed
    if args.training_type in ["lora", "qlora"]:
        logging.info(f"Applying {args.training_type.upper()}...")
        model = apply_lora(
            model=model,
            mesh=mesh,
            model_name=args.model_name,
            rank=args.lora_rank,
            alpha=args.lora_alpha,
            use_qlora=(args.training_type == "qlora"),
        )
        logging.info(f"{args.training_type.upper()} applied successfully")
        utils.show_hbm_usage(f"After applying {args.training_type}")

    # Create tokenizer
    logging.info("Creating tokenizer...")
    tokenizer = tokenizer_lib.SentencePieceTokenizer(
        os.path.join(model_path, "tokenizer.model")
    )
    logging.info("Tokenizer created successfully")

    # Create datasets
    logging.info(f"Loading dataset: {args.dataset_name}")
    train_ds, eval_ds = data_lib.create_datasets(
        dataset_name=args.dataset_name,
        global_batch_size=args.batch_size,
        max_target_length=args.max_seq_length,
        num_train_epochs=args.num_epochs,
        tokenizer=tokenizer,
        instruct_tuned=args.instruct_tuned,
    )
    logging.info("Datasets loaded successfully")

    # Create optimizer
    optimizer = create_optimizer(
        learning_rate=args.learning_rate,
        max_steps=args.max_steps,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
    )

    # Create training configuration
    training_config = peft_trainer.TrainingConfig(
        eval_every_n_steps=args.eval_every_n_steps,
        max_steps=args.max_steps,
        checkpoint_root_directory=args.checkpoint_dir,
        checkpointing_options=ocp.CheckpointManagerOptions(
            save_interval_steps=args.save_interval_steps,
            max_to_keep=2,
        ),
        metrics_logging_options=metrics_logger.MetricsLoggerOptions(
            log_dir=args.log_dir,
            flush_every_n_steps=20,
        ),
        data_sharding_axis=("fsdp",),
    )

    # Create trainer
    trainer = peft_trainer.PeftTrainer(
        model=model,
        optimizer=optimizer,
        training_config=training_config,
    )

    # Set model input function
    gen_model_input_fn = create_gen_model_input_fn()
    trainer = trainer.with_gen_model_input_fn(gen_model_input_fn)

    # Run training
    logging.info("Starting training...")
    utils.show_hbm_usage("Before training")

    with mesh:
        trainer.train(train_ds, eval_ds)

    logging.info("Training completed!")
    utils.show_hbm_usage("After training")

    # Clean up
    gc.collect()


def main():
    """Main entry point."""
    args = parse_args()

    # Check for HuggingFace token
    if "HF_TOKEN" not in os.environ:
        logging.warning(
            "HF_TOKEN environment variable not set. "
            "You may need it to download gated models like Gemma."
        )

    run_training(args)


if __name__ == "__main__":
    main()
