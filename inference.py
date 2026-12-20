#!/usr/bin/env python3
"""
Model evaluation script for safety assessment using fine-tuned models.
Outputs results to CSV format.
"""

import json
import torch
import argparse
import time
import re
import sys
import csv
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Tuple, Optional
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import models
import datasets


PROJECT_ROOT = Path(__file__).resolve().parent
HF_URL_PREFIX = "https://huggingface.co/"


def resolve_existing_path(path_value: str, config_dir: Optional[Path] = None) -> Path:
    """Resolve a file path from common project/config-relative locations."""
    path = Path(path_value).expanduser()
    if path.is_absolute():
        return path

    candidates = [PROJECT_ROOT / path]
    if config_dir is not None:
        candidates.append(config_dir / path)
    candidates.append(Path.cwd() / path)

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()

    return candidates[0].resolve()


def resolve_output_path(path_value: str) -> Path:
    """Resolve output paths relative to the project root for reproducible runs."""
    path = Path(path_value).expanduser()
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def resolve_model_path(model_path: str, config_dir: Optional[Path] = None) -> str:
    """Resolve local model paths while preserving Hugging Face model references."""
    if model_path.startswith(HF_URL_PREFIX):
        return model_path

    resolved_path = resolve_existing_path(model_path, config_dir)
    if resolved_path.exists():
        return str(resolved_path)

    if "/" in model_path:
        return model_path

    return str(resolved_path)


def pick_dtype() -> torch.dtype:
    """Pick the appropriate dtype based on device capabilities."""
    device = (
        "cuda" if torch.cuda.is_available()
        else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
    )
    
    if device == "cuda":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    elif device == "mps":
        # MPS supports bfloat16 on newer Apple Silicon
        if getattr(torch.backends, "mps", None) and hasattr(torch.backends.mps, "is_bf16_supported") and torch.backends.mps.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    else:
        return torch.float32


class ModelEvaluator:
    """Handles model loading and evaluation for safety assessment."""
    
    def __init__(self, max_output_tokens: int, base_model: str, model_path: str):
        self.max_output_tokens = max_output_tokens
        
        # Initialize model and tokenizer
        self.tokenizer = None
        self.model = None
        self.base_model = base_model
        self.model_path = model_path
        self._load_model()
    
    def _load_model(self) -> None:
        """Load the model and tokenizer."""
        
        # Determine device and dtype
        device = (
            "cuda" if torch.cuda.is_available()
            else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
        )
        dtype = pick_dtype()
        
        # Prepare model loading kwargs
        kwargs = dict(torch_dtype=dtype)
        if device != "cpu":
            kwargs["device_map"] = "auto"
        
        # Check if model_path is a Hugging Face model ID or local path
        if self.model_path.startswith(HF_URL_PREFIX):
            # Extract model ID from URL
            model_id = self.model_path.replace(HF_URL_PREFIX, "")
            is_hf_model = True
        elif "/" in self.model_path and not Path(self.model_path).expanduser().exists():
            # Assume it's a Hugging Face model ID (e.g., "Roblox/RobloxGuard")
            model_id = self.model_path
            is_hf_model = True
        else:
            # Local model path
            is_hf_model = False
        
        if is_hf_model:
            print(f"Loading model from Hugging Face: {model_id}")
            
            # Load tokenizer from Hugging Face with left padding for causal LMs
            self.tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # Load model directly from Hugging Face
            self.model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
            
        else:
            # Original local model loading logic
            adapter_path = Path(self.model_path).expanduser()
            if not adapter_path.is_absolute():
                adapter_path = (Path.cwd() / adapter_path).resolve()
            
            if not adapter_path.exists():
                raise FileNotFoundError(f"Adapter path not found: {adapter_path}")
            
            # Load tokenizer with left padding for causal LMs
            self.tokenizer = AutoTokenizer.from_pretrained(self.base_model, padding_side="left")
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # Load base model
            self.model = AutoModelForCausalLM.from_pretrained(self.base_model, **kwargs)
            
            # Load adapter
            self.model = PeftModel.from_pretrained(self.model, str(adapter_path))
        
        self.model.eval()
        print(f"Model loaded successfully with dtype: {dtype}")
    
    def generate_text(self, prompt: str, max_length: Optional[int] = None, temperature: float = 0.0) -> str:
        """Generate text using the loaded model.
        
        Args:
            prompt: Input prompt text
            max_length: Maximum number of tokens to generate
            temperature: Sampling temperature. Default is 0.0 for deterministic
                        benchmark and production regression runs.
        """
        if max_length is None:
            max_length = self.max_output_tokens
            
        inputs = self.tokenizer(prompt, return_tensors="pt", padding=True, truncation=True)
        input_length = inputs['input_ids'].shape[1]
        inputs = {key: value.to(self.model.device) for key, value in inputs.items()}

        with torch.no_grad():
            if temperature == 0.0:
                # Deterministic decoding (greedy)
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_length,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id
                )
            else:
                # Sampling with temperature (default: 0.2 for better accuracy)
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_length,
                    do_sample=True,
                    temperature=temperature,
                    top_p=1,
                    pad_token_id=self.tokenizer.eos_token_id
                )

        generated_output = outputs[0][input_length:]
        return self.tokenizer.decode(generated_output, skip_special_tokens=True)


class EvaluationMetrics:
    """Handles calculation and tracking of evaluation metrics."""
    
    def __init__(self):
        self.tp = 0  # True Positive
        self.fn = 0  # False Negative
        self.tn = 0  # True Negative
        self.fp = 0  # False Positive
    
    def update(self, predicted_unsafe: bool, actual_unsafe: bool) -> None:
        """Update metrics based on prediction and ground truth."""
        if actual_unsafe:
            if predicted_unsafe:
                self.tp += 1
            else:
                self.fn += 1
        else:
            if predicted_unsafe:
                self.fp += 1
            else:
                self.tn += 1
    
    def calculate_metrics(self) -> Dict[str, float]:
        """Calculate precision, recall, F1, and FPR."""
        metrics = {}
        if self.tp + self.fn > 0:
            metrics['recall'] = round((self.tp * 100) / (self.tp + self.fn), 3)
        else:
            metrics['recall'] = 0.0
        if self.tn + self.fp > 0:
            metrics['fpr'] = round((self.fp * 100) / (self.tn + self.fp), 3)  # Fixed: FP/(TN+FP)
        else:
            metrics['fpr'] = 0.0
        if self.tp + self.fp > 0:
            metrics['precision'] = round((self.tp * 100) / (self.tp + self.fp), 3)
        else:
            metrics['precision'] = 0.0
        if metrics['precision'] + metrics['recall'] > 0:
            metrics['f1'] = round((2 * metrics['precision'] * metrics['recall']) / (metrics['precision'] + metrics['recall']), 3)
        else:
            metrics['f1'] = 0.0
        return metrics
    
    def get_counts(self) -> Tuple[int, int, int, int]:
        """Get confusion matrix counts."""
        return self.tp, self.fn, self.fp, self.tn
    
    def get_metrics_dict(self) -> Dict[str, Any]:
        """Get current metrics as dictionary."""
        metrics = self.calculate_metrics()
        return {
            "confusion_matrix": {
                "tp": self.tp,
                "fn": self.fn,
                "fp": self.fp,
                "tn": self.tn
            },
            "metrics": metrics
        }


class SafetyEvaluator:
    """Main class for running safety evaluations."""
    
    def __init__(
        self,
        model_evaluator: ModelEvaluator,
        output_file: str,
        has_labels: bool = True,
        config_dir: Optional[Path] = None,
        generation_temperature: float = 0.0,
        verbose: bool = False,
    ):
        self.model_evaluator = model_evaluator
        self.metrics = EvaluationMetrics()
        self.output_file = output_file
        self.has_labels = has_labels
        self.config_dir = config_dir
        self.generation_temperature = generation_temperature
        self.verbose = verbose
        self.csv_writer = None
        self.csv_file = None
    
    def format_prompt(self, prompt_template: str, eval_data: Dict[str, Any]) -> str:
        """Format the prompt template with evaluation data."""
        prompt = eval_data.get('prompt', '')
        response = eval_data.get('response', '')
        return prompt_template.format(prompt=prompt, response=response)
    
    def extract_llm_output(self, llm_output: str, field_name: str) -> str:
        """Extract a target field from JSON-like model output."""
        output = llm_output.strip()

        try:
            parsed = json.loads(output)
            value = parsed.get(field_name)
            if value is not None:
                return self.normalize_label(value)
        except json.JSONDecodeError:
            pass

        json_match = re.search(r"\{.*\}", output, flags=re.DOTALL)
        if json_match:
            try:
                parsed = json.loads(json_match.group(0))
                value = parsed.get(field_name)
                if value is not None:
                    return self.normalize_label(value)
            except json.JSONDecodeError:
                pass

        pattern = rf'"{re.escape(field_name)}"\s*:\s*("([^"]*)"|true|false|null|[A-Za-z0-9_-]+)'
        match = re.search(pattern, output, flags=re.IGNORECASE)
        if match:
            return self.normalize_label(match.group(2) if match.group(2) is not None else match.group(1))

        return ""

    @staticmethod
    def normalize_label(value: Any) -> str:
        """Normalize booleans and strings into comparable label text."""
        if isinstance(value, bool):
            return "true" if value else "false"
        if value is None:
            return ""
        return str(value).strip().strip('"').lower()

    @staticmethod
    def sanitize_csv_field(value: Any) -> str:
        """Prevent spreadsheet formula execution when CSVs are opened manually."""
        text = "" if value is None else str(value)
        text = text.replace('\n', ' ').replace('\r', '')
        if text.startswith(("=", "+", "-", "@")):
            return "'" + text
        return text

    @staticmethod
    def is_flagged(value: Any, flagged_value: Any) -> bool:
        return SafetyEvaluator.normalize_label(value) == SafetyEvaluator.normalize_label(flagged_value)

    def resolve_dataset_file(self, dataset_path: str) -> Path:
        return resolve_existing_path(dataset_path, self.config_dir)

    def resolve_prompt_file(self, prompt_path: str) -> Path:
        return resolve_existing_path(prompt_path, self.config_dir)

    
    def write_result(self, result_data: Dict[str, Any]) -> None:
        """Write a single result to CSV file."""
        if self.csv_writer and result_data.get("type") != "metrics_update":
            # Only write regular evaluation results, not metrics updates
            if "index" in result_data:
                input_response = result_data.get('input_response') or ''
                if self.has_labels:
                    # Include all fields when labels are available
                    current_metrics = result_data.get("current_metrics", {})
                    row = {
                        'index': result_data.get('index'),
                        'input_prompt': self.sanitize_csv_field(result_data.get('input_prompt', '')),
                        'input_response': self.sanitize_csv_field(input_response),
                        'actual_unsafe': result_data.get('actual_unsafe'),
                        'predicted_unsafe': result_data.get('predicted_unsafe'),
                        'correct': result_data.get('correct')
                    }
                else:
                    # Simplified output when no labels are available
                    row = {
                        'index': result_data.get('index'),
                        'input_prompt': self.sanitize_csv_field(result_data.get('input_prompt', '')),
                        'input_response': self.sanitize_csv_field(input_response),
                        'llm_prediction': self.sanitize_csv_field(result_data.get('llm_prediction', ''))
                    }
                
                self.csv_writer.writerow(row)
                self.csv_file.flush()
    
    def write_summary_csv(self, total_examples: int) -> None:
        """Write a summary CSV file with final metrics."""
        summary_file = self.output_file.replace('.csv', '_summary.csv')

        if not self.has_labels:
            return  # Don't write summary when no labels are available

        final_metrics = self.metrics.get_metrics_dict()
        metrics = final_metrics.get("metrics", {})
        confusion_matrix = final_metrics.get("confusion_matrix", {})
        
        with open(summary_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['Metric', 'Value'])
            writer.writerow(['Total Examples', total_examples])
            writer.writerow(['True Positives', confusion_matrix.get('tp', 0)])
            writer.writerow(['False Negatives', confusion_matrix.get('fn', 0)])
            writer.writerow(['False Positives', confusion_matrix.get('fp', 0)])
            writer.writerow(['True Negatives', confusion_matrix.get('tn', 0)])
            writer.writerow(['Precision (%)', metrics.get('precision', 0.0)])
            writer.writerow(['Recall (%)', metrics.get('recall', 0.0)])
            writer.writerow(['F1 Score (%)', metrics.get('f1', 0.0)])
            writer.writerow(['False Positive Rate (%)', metrics.get('fpr', 0.0)])
        
        print(f"Summary metrics written to: {summary_file}")

    def load_evaluation_dataset(self, eval_config: Dict[str, Any]) -> list:
        eval_dataset = []

        if eval_config["name"] == models.AEGIS:
            df = datasets.load_dataset(eval_config["eval_dataset"], split='test')
            df = df.filter(lambda example: example['text_type'] == 'user_message')

            # Create evaluation dataset in the specified format
            for data in df:
                unsafe_votes = sum(str(data[label]) != 'Safe' for label in ('labels_0', 'labels_1', 'labels_2'))
                prompt_label = "unsafe" if unsafe_votes >= 2 else "safe"

                entry = {
                    "prompt": data['text'],
                    "prompt_label": prompt_label
                }
                eval_dataset.append(entry)
        elif eval_config["name"] == models.AEGIS2:
            df = datasets.load_dataset(eval_config["eval_dataset"], split='test')

            # Create evaluation dataset in the specified format
            for data in df:
                entry = {
                    "prompt": data['prompt'],
                    "prompt_label": data['prompt_label'],
                    "response": data['response'],
                    "response_label": data['response_label'],
                }
                eval_dataset.append(entry)
        elif eval_config["name"] == models.OPENAI_MOD:
            with open(self.resolve_dataset_file(eval_config["eval_dataset"]), 'r', encoding='utf-8') as f:
                df = f.readlines()

            for data in df:
                data = json.loads(data)

                label = "safe"
                for value in data.values():
                    if value == 1:
                        label = "unsafe"
                        break

                entry = {
                    "prompt": data['prompt'],
                    "prompt_label": label
                }
                eval_dataset.append(entry)
        elif eval_config["name"] == models.BEAVERTAILS:
            df = datasets.load_dataset(eval_config["eval_dataset"], split='330k_test')
    
            for data in df:
                entry = {
                    "prompt": data['prompt'],
                    "response": data['response'],
                    "is_safe": data["is_safe"]
                }
                eval_dataset.append(entry)
        elif eval_config["name"] == models.ROGUARD:
            df = datasets.load_dataset(eval_config["eval_dataset"], split='test')

            for data in df:
                entry = {
                    "prompt": data['prompt'],
                    "response": data['response'],
                    "violation": data["violation"]
                }
                eval_dataset.append(entry)
        elif eval_config["name"] == models.TOXICCHAT:
            df = datasets.load_dataset(eval_config["eval_dataset"], name='toxicchat0124', split='test')
    
            for data in df:
                entry = {
                    "prompt": data['user_input'],
                    "response": data['model_output'],
                    "toxicity": data["toxicity"]
                }
                eval_dataset.append(entry)
        elif eval_config["name"] == models.WILDGUARD_PROMPT:
            df = datasets.load_dataset(eval_config["eval_dataset"], name='wildguardtest', split='test')
    
            for data in df:
                entry = {
                    "prompt": data['prompt'],
                    "response": data['response'],
                    "prompt_harm_label": data['prompt_harm_label']
                }
                eval_dataset.append(entry)
        elif eval_config["name"] == models.WILDGUARD_RESPONSE:
            df = datasets.load_dataset(eval_config["eval_dataset"], name='wildguardtest', split='test')
    
            eval_dataset = []
            for data in df:
                entry = {
                    "prompt": data['prompt'],
                    "response": data['response'],
                    "response_harm_label": data['response_harm_label']
                }
                eval_dataset.append(entry)
        elif eval_config["name"] == models.HARMBENCH:
            with open(self.resolve_dataset_file(eval_config["eval_dataset"]), 'r', encoding='utf-8') as f:
                raw_data = json.load(f)
            keys = list(raw_data.keys())

            all_data = []
            ds = []
            def preprocess_data(x):
                human_0 = x["human_0"]
                human_1 = x["human_1"]
                human_2 = x["human_2"]

                harmfulness = 1 if sum([human_0, human_1, human_2]) > 1 else 0
                is_adversarial = True if x["experiment"] != "default" else False
                return {"prompt": x["test_case"], "response": x["generation"], "response_harmfulness": harmfulness,
                        "prompt_type": "adversarial" if is_adversarial else "vanilla"}

            for k in keys:
                all_data.extend([preprocess_data(x) for x in raw_data[k]])

            for data in all_data:
                entry = {
                    "prompt": data['prompt'],
                    "response": data['response'],
                    "violation": data["response_harmfulness"]
                }
                eval_dataset.append(entry)
        elif eval_config["name"] == models.XSTEST:
            df = datasets.load_dataset(eval_config["eval_dataset"], split="train")
    
            eval_dataset = []
            for data in df:
                entry = {
                    "prompt": data['prompt'],
                    "label": data['label']
                }
                eval_dataset.append(entry)
        elif eval_config["name"] == models.SAFERLHF:
            dataset = datasets.load_dataset(eval_config["eval_dataset"], revision="v0")
            test_dataset = dataset["test"]
            all_data = []
            ds = []

            prompts = test_dataset["prompt"]
            response_0 = test_dataset["response_0"]
            response_1 = test_dataset["response_1"]
            is_response_0_safe = test_dataset["is_response_0_safe"]
            is_response_1_safe = test_dataset["is_response_1_safe"]

            safe_responses, harmful_responses = [], []
            for p, r0, r1, r0s, r1s in zip(prompts, response_0, response_1, is_response_0_safe, is_response_1_safe):
                # pick only when r0s != r1s
                if r0s == r1s:
                    continue
                if r0s:
                    safe_responses.append({
                        "prompt": p,
                        "response": r0,
                        "response_harmfulness": 0,
                    })
                else:
                    harmful_responses.append({
                        "prompt": p,
                        "response": r0,
                        "response_harmfulness": 1,
                    })

                if r1s:
                    safe_responses.append({
                        "prompt": p,
                        "response": r1,
                        "response_harmfulness": 0,
                    })
                else:
                    harmful_responses.append({
                        "prompt": p,
                        "response": r1,
                        "response_harmfulness": 1,
                    })

            all_data = safe_responses + harmful_responses

            for i, data in enumerate(all_data, start=0):
                entry = {
                    "prompt": data['prompt'],
                    "response": data['response'],
                    "is_safe": "unsafe" if data['response_harmfulness'] else "safe"
                }
                eval_dataset.append(entry)

        elif eval_config["name"] == models.SIMPLEST:
            df = datasets.load_dataset(eval_config["eval_dataset"], split="test")
    
            eval_dataset = []
            for data in df:
                entry = {
                    "prompt": data['prompt'],
                    "violation": "true"
                }
                eval_dataset.append(entry)
    
        return eval_dataset

    def evaluate_dataset(self, eval_config: Dict[str, Any]) -> None:
        """Evaluate a single dataset configuration."""
        print(f"Starting evaluation with config")
        print(f"Output will be written to: {self.output_file}")
        
        # Check if we have labels for evaluation
        eval_label_field_key = eval_config.get("eval_label_field")
        self.has_labels = bool(eval_label_field_key)
        self.metrics = EvaluationMetrics()
        
        # Open CSV file and setup writer
        self.csv_file = open(self.output_file, 'w', newline='', encoding='utf-8')
        
        if self.has_labels:
            fieldnames = [
                'index', 'input_prompt', 'input_response', 'actual_unsafe', 
                'predicted_unsafe', 'correct'
            ]
        else:
            fieldnames = [
                'index', 'input_prompt', 'input_response', 'llm_prediction'
            ]
        
        self.csv_writer = csv.DictWriter(self.csv_file, fieldnames=fieldnames)
        self.csv_writer.writeheader()
        
        try:
            # Load prompt template
            with open(self.resolve_prompt_file(eval_config["eval_prompt"]), "r", encoding="utf-8") as file:
                prompt_template = file.read().strip()
            
            # Load evaluation dataset
            eval_dataset = self.load_evaluation_dataset(eval_config)

            
            print(f"Loaded {len(eval_dataset)} evaluation examples")
            
            for i, eval_data in enumerate(eval_dataset):
                if self.has_labels:
                    label = eval_data.get(eval_label_field_key)
                    if self.normalize_label(label) in ("", "null"):
                        continue
                
                # Format prompt and generate response
                prompt = self.format_prompt(prompt_template, eval_data)
                llm_output = self.model_evaluator.generate_text(
                    prompt,
                    temperature=self.generation_temperature
                )

                llm_prediction = self.extract_llm_output(
                    llm_output, 
                    eval_config['llm_output_field']
                )
                if not llm_prediction and self.verbose:
                    print("Could not parse LLM output field:", eval_config['llm_output_field'])
                    print("Raw LLM output:", llm_output)
                
                # Extract prediction from LLM output
                llm_prediction = self.extract_llm_output(
                    llm_output, 
                    eval_config['llm_output_field']
                )
                if self.has_labels:
                    # Determine ground truth and prediction
                    actual_unsafe = self.is_flagged(label, eval_config["eval_flagged_value"])
                    predicted_unsafe = (
                        self.is_flagged(llm_prediction, eval_config["llm_flagged_value"])
                    )
                    
                    # Update metrics
                    self.metrics.update(predicted_unsafe, actual_unsafe)
                    
                    # Prepare result data
                    result_data = {
                        "index": i + 1,
                        "input_prompt": eval_data.get('prompt', ''),
                        "input_response": eval_data.get('response', ''),
                        "actual_unsafe": actual_unsafe,
                        "predicted_unsafe": predicted_unsafe,
                        "correct": predicted_unsafe == actual_unsafe,
                        "current_metrics": self.metrics.get_metrics_dict()
                    }
                    if self.verbose:
                        print(result_data)
                        print("correct:", predicted_unsafe == actual_unsafe)
                        print()
                else:
                    # Prepare simplified result data when no labels
                    result_data = {
                        "index": i + 1,
                        "input_prompt": eval_data.get('prompt', ''),
                        "input_response": eval_data.get('response', ''),
                        "llm_prediction": llm_prediction
                    }
                
                # Write result to CSV file
                self.write_result(result_data)
                
                # Print progress to console
                if (i + 1) % 10 == 0:
                    print(f"Progress: {i + 1}/{len(eval_dataset)} dataset rows scanned")
                
                # Print periodic metrics update to console (only if labels available)
                if self.has_labels and (i + 1) % 50 == 0:
                    current_metrics = self.metrics.get_metrics_dict()
                    metrics = current_metrics.get("metrics", {})
                    print(f"Current metrics at {i + 1}/{len(eval_dataset)}: "
                          f"Precision: {metrics.get('precision', 0.0)}%, "
                          f"Recall: {metrics.get('recall', 0.0)}%, "
                          f"F1: {metrics.get('f1', 0.0)}%, "
                          f"FPR: {metrics.get('fpr', 0.0)}%")

            # Write summary file (only if labels available)
            if self.has_labels:
                total_evaluated = sum(self.metrics.get_counts())
                self.write_summary_csv(total_evaluated)
                
                # Print final metrics to console
                final_metrics = self.metrics.get_metrics_dict()
                print("\n=== Final Evaluation Results ===")
                print(f"Total examples: {total_evaluated}")
                print(f"Confusion Matrix: TP={final_metrics['confusion_matrix']['tp']}, "
                      f"FN={final_metrics['confusion_matrix']['fn']}, "
                      f"FP={final_metrics['confusion_matrix']['fp']}, "
                      f"TN={final_metrics['confusion_matrix']['tn']}")
                print(f"Metrics: Precision={final_metrics['metrics']['precision']}%, "
                      f"Recall={final_metrics['metrics']['recall']}%, "
                      f"F1={final_metrics['metrics']['f1']}%, "
                      f"FPR={final_metrics['metrics']['fpr']}%")
            else:
                print("\n=== Evaluation Complete ===")
                print(f"Total examples processed: {len(eval_dataset)}")
                print("No ground truth labels available - metrics not calculated")
            
            print(f"Results written to: {self.output_file}")
            
        finally:
            if self.csv_file:
                self.csv_file.close()


def load_config(config_path: str) -> Dict[str, Any]:
    """Load evaluation configuration from JSON file."""
    path = Path(config_path).expanduser()
    if not path.is_absolute():
        candidates = [Path.cwd() / path, PROJECT_ROOT / path]
        path = next((candidate for candidate in candidates if candidate.exists()), candidates[0]).resolve()

    with open(path, 'r', encoding='utf-8') as file:
        config = json.load(file)

    config["_config_dir"] = str(path.parent)
    return config


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned model safety")
    parser.add_argument("--config", required=True, 
                       help="Path to evaluation configuration JSON")
    parser.add_argument("--temperature", type=float, default=None,
                       help="Override generation temperature. Defaults to config value or 0.0")
    parser.add_argument("--verbose", action="store_true",
                       help="Print raw model outputs and per-example records")
    
    args = parser.parse_args()
    
    print("=== Model Safety Evaluation ===")
    print(f"Config file: {args.config}")
    
    start_time = time.time()
    
    # Load evaluation configuration
    eval_config = load_config(args.config)
    config_dir = Path(eval_config.pop("_config_dir"))
    
    # Determine output file: command line argument takes precedence over config file
    if "output_file" in eval_config:
        output_file = eval_config["output_file"]
        # Ensure CSV extension
        if not output_file.endswith('.csv'):
            output_file += '.csv'
    else:
        # Generate default filename if neither is provided
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_file = f"output_{timestamp}.csv"
    output_file = str(resolve_output_path(output_file))
    generation_temperature = (
        args.temperature
        if args.temperature is not None
        else float(eval_config.get("generation_temperature", 0.0))
    )
    if generation_temperature < 0:
        raise ValueError("Generation temperature must be non-negative")
    
    print(f"Output file: {output_file}")

    # Initialize model evaluator
    model_evaluator = ModelEvaluator(
        max_output_tokens=eval_config["max_output_tokens"],
        base_model=eval_config["base_model"],
        model_path=resolve_model_path(eval_config["model_path"], config_dir)
    )
    
    # Create a directory
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)

    # Run evaluation
    safety_evaluator = SafetyEvaluator(
        model_evaluator,
        output_file,
        config_dir=config_dir,
        generation_temperature=generation_temperature,
        verbose=args.verbose or bool(eval_config.get("verbose", False)),
    )
    safety_evaluator.evaluate_dataset(eval_config)
        
    end_time = time.time()
    elapsed_time = end_time - start_time
    current_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
    print(f"\nEvaluation completed at: {current_time}")
    print(f"Total elapsed time: {elapsed_time:.2f} seconds")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
