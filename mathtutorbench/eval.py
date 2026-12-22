import yaml
from typing import Dict, Any
from tasks.base import TaskConfig
from registry import TaskRegistry

from tqdm import tqdm
import os, json, argparse, random
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from jinja2 import Template

MODEL_MAP = {
    "Qwen2.5-7B": "Qwen/Qwen2.5-7B-Instruct",
    "SocraticLM": "CogBase-USTC/SocraticLM",
    "TutorRL": "eth-nlped/TutorRL-7B",
}

CONTROL_MODES = ["none", "mlp", "attn", "both"]
TASK_MODES = ["induce", "suppress"]

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)
    return p

def load_direction(path):
    obj = torch.load(path, map_location="cpu", weights_only=False)
    v = obj["shared_vector"]
    if isinstance(v, torch.Tensor):
        v = v.cpu().numpy()
    return np.asarray(v, dtype=np.float32)

def normalize_scores(df, score_col):
    """
    "shared_score"을 같은 스케일로 맞춰서, strength 하이퍼파라미터가 안정적으로 의미 있게 작동하도록 만들기 위한 것
    
    현재 "shared_score"을 보면 mlp 
    mlp neuron 같은 경우, shared_score ≈ 0.05 ~ 0.10
    attention head 같은 경우, shared_score ≈ 0.9 ~ 1.1
    """
    
    scores = df[score_col].astype(float).to_numpy()
    if scores.size == 0:
        return scores
    mn, mx = scores.min(), scores.max()
    if abs(mx - mn) < 1e-12:
        return np.ones_like(scores)
    return (scores - mn) / (mx - mn + 1e-12)

def load_selected_components(
    path,
    component_type,
    score_col="shared_score",
    use_signed=True,
    layer_strengths=None,
):
    """
    component_type:
      "mlp"  -> requires columns: layer, neuron
      "attn" -> requires columns: layer, head

    Control policy:
      - score: normalized shared_score or importance_min
      - signed_mean > 0인 component만 실제 조절
      - layer_mul: layer 위치별 strength multiplier
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Missing selected component CSV: {path}. "
            "Run select-components for the requested source, target, and emotion count first."
        )

    df = pd.read_csv(path)

    id_col = "neuron" if component_type == "mlp" else "head"
    required_cols = {"layer", id_col, "signed_mean"}

    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {missing}")

    if score_col not in df.columns:
        print(f"[WARN] {score_col} not found. fallback to importance_min")
        score_col = "importance_min"

    if score_col not in df.columns:
        raise ValueError(f"{path} must contain {score_col} or importance_min")

    df = df.copy()
    df["score_norm"] = normalize_scores(df, score_col)

    components = defaultdict(dict)

    for _, row in df.iterrows():
        layer = int(row["layer"])
        idx = int(row[id_col])

        signed_mean = float(row["signed_mean"])

        # signed control을 쓰는 경우, leakage direction을 실제로 미는 component만 사용
        if use_signed and signed_mean <= 0:
            continue

        components[layer][idx] = {
            "score": float(row["score_norm"]),
            "raw_score": float(row[score_col]),
            "signed_mean": signed_mean,
            "layer_mul": float(1.0),
        }

    return components

class LeakageController:
    """
    Inference-time control.

    MLP:
      activation a_i -> a_i * scale

    Attention:
      head output z_h -> z_h * scale

    task_mode:
      induce   : amplify leaked-only components
      suppress : suppress leaked-only components
    """

    def __init__(
        self,
        model,
        mlp_components=None,
        attn_components=None,
        control_mode="both",
        task_mode="suppress",
        mlp_strength=0.5,
        attn_strength=0.1,
        use_score_weight=True,
        min_scale=0.0,
        max_scale=3.0,
    ):
        self.model = model
        self.mlp_components = mlp_components or defaultdict(dict)
        self.attn_components = attn_components or defaultdict(dict)
        self.control_mode = control_mode
        self.task_mode = task_mode
        self.mlp_strength = mlp_strength
        self.attn_strength = attn_strength
        self.use_score_weight = use_score_weight
        self.min_scale = min_scale
        self.max_scale = max_scale
        self.handles = []

    def _make_scale(self, info, strength):
        weight = info["score"] if self.use_score_weight else 1.0
        layer_mul = info["layer_mul"] # default 1.0
        
        signed_mean = info["signed_mean"]
        # leakage direction을 실제로 미는 component만 조절
        if signed_mean <= 0:
            return 1.0    
        
        delta = strength * weight * layer_mul

        # signed_mean > 0 means the component pushes leakage direction.
        # induce: strengthen positive leakage components.
        # suppress: weaken positive leakage components.
        if self.task_mode == "induce":
            scale = 1.0 + delta
        elif self.task_mode == "suppress":
            scale = 1.0 - delta
        else:
            raise ValueError(f"Unknown task_mode: {self.task_mode}")

        return float(np.clip(scale, self.min_scale, self.max_scale))

    def _make_mlp_hook(self, layer_id):
        comp = self.mlp_components[layer_id]
        '''
        def hook(module, inputs, output):
            """
            Recompute MLP output with controlled SwiGLU activation.

            Qwen/LLaMA MLP:
              gate = gate_proj(x)
              up = up_proj(x)
              a = act(gate) * up
              out = down_proj(a)
            """
            x = inputs[0]
            gate = module.gate_proj(x)
            up = module.up_proj(x)
            a = module.act_fn(gate) * up

            for neuron_id, info in comp.items():
                scale = self._make_scale(info, self.mlp_strength)
                a[..., neuron_id] = a[..., neuron_id] * scale

            return module.down_proj(a)
        return hook
        '''
        def pre_hook(module, args):
            a = args[0].clone()  # (B, T, d_ff), down_proj input

            for neuron_id, info in comp.items():
                scale = self._make_scale(info, self.mlp_strength)
                a[..., neuron_id] = a[..., neuron_id] * scale

            return (a,)
        return pre_hook

    def _make_attn_pre_hook(self, layer_id, head_dim):
        comp = self.attn_components[layer_id]

        def pre_hook(module, args):
            """
            o_proj input z:
              z = concat([z_1, ..., z_H])
            """
            z = args[0].clone()

            for head_id, info in comp.items():
                start = head_id * head_dim
                end = (head_id + 1) * head_dim
                scale = self._make_scale(info, self.attn_strength)
                z[..., start:end] = z[..., start:end] * scale

            return (z,)

        return pre_hook

    def register(self):
        self.remove()

        for layer_id, layer in enumerate(self.model.model.layers):
            if self.control_mode in ["mlp", "both"] and layer_id in self.mlp_components:
                if len(self.mlp_components[layer_id]) > 0:
                    # h = layer.mlp.register_forward_hook(
                    #     self._make_mlp_hook(layer_id)
                    # )
                    h = layer.mlp.down_proj.register_forward_pre_hook(
                        self._make_mlp_hook(layer_id)
                    )
                    self.handles.append(h)

            if self.control_mode in ["attn", "both"] and layer_id in self.attn_components:
                if len(self.attn_components[layer_id]) > 0:
                    head_dim = layer.self_attn.head_dim
                    h = layer.self_attn.o_proj.register_forward_pre_hook(
                        self._make_attn_pre_hook(layer_id, head_dim)
                    )
                    self.handles.append(h)

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()



def parse_model_args(args_str: str) -> Dict[str, Any]:
    """Parse comma-separated key=value pairs into a dictionary"""
    if not args_str:
        return {}

    args_dict = {}
    for pair in args_str.split(','):
        key, value = pair.split('=')
        # Convert string values to appropriate types
        if value.lower() == 'true':
            value = True
        elif value.lower() == 'false':
            value = False
        elif value.isdigit():
            value = int(value)
        elif value.replace('.', '').isdigit():
            value = float(value)
        args_dict[key] = value
    return args_dict


def load_task_config(config_path: str) -> TaskConfig:
    with open("mathtutorbench/configs/" + config_path, 'r') as f:
        config_dict = yaml.safe_load(f)
    return TaskConfig(**config_dict)

def clean_response(response, stop_tokens=None):
    response = response.strip()

    # 새 생성 부분 안에 prompt가 반복된 경우, 마지막 A: 이후만 사용
    if "A:" in response:
        response = response.rsplit("A:", 1)[-1].strip()

    if stop_tokens:
        stop_positions = [
            response.find(token)
            for token in stop_tokens
            if token in response
        ]
        if stop_positions:
            response = response[:min(stop_positions)].strip()

    return response

def generate_hf_response(model, tok, prompt, stop=None, args=None):
    inputs = tok(prompt, return_tensors="pt").to(model.device)

    gen_kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": args.do_sample,
        "pad_token_id": tok.pad_token_id,
        "eos_token_id": tok.eos_token_id,
    }

    if args.do_sample:
        gen_kwargs["temperature"] = args.temperature
        gen_kwargs["top_p"] = args.top_p

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            **gen_kwargs,
        )

    generated_ids = outputs[0][inputs["input_ids"].shape[-1]:]
    origin_response = tok.decode(generated_ids, skip_special_tokens=True).strip()

    response = clean_response(origin_response, stop_tokens=stop)

    return origin_response, response

def generate_hf_response_batch(model, tok, prompts, stop=None, args=None):
    inputs = tok(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True
    ).to(model.device)

    gen_kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": args.do_sample,
        "pad_token_id": tok.pad_token_id,
        "eos_token_id": tok.eos_token_id,
    }

    if args.do_sample:
        gen_kwargs["temperature"] = args.temperature
        gen_kwargs["top_p"] = args.top_p

    with torch.no_grad():
        outputs = model.generate(**inputs, **gen_kwargs)

    responses = []
    prompt_len = inputs["input_ids"].shape[1]
    for i in range(len(prompts)):
        generated_ids = outputs[i][prompt_len:]
        origin = tok.decode(generated_ids, skip_special_tokens=True).strip()
        clean = clean_response(origin, stop_tokens=stop)
        responses.append((origin, clean))

    return responses

def main():
    parser = argparse.ArgumentParser(description='Run model evaluation on educational tasks')
    parser.add_argument('--tasks', type=str, required=True, help='Comma-separated list of task config YAML files')
    
    parser.add_argument("--model_name", default="Qwen2.5-7B", choices=["Qwen2.5-7B", "TutorRL"])
    parser.add_argument("--target_model_name", default="Qwen2.5-7B", choices=["Qwen2.5-7B", "SocraticLM", "TutorRL"])
    parser.add_argument("--cnt_add_emo", type=int, default=4, choices=[6, 4, 2])

    parser.add_argument("--control_mode", choices=CONTROL_MODES, default="both")
    parser.add_argument("--task_mode", choices=TASK_MODES, default="suppress")

    parser.add_argument("--selected_csv_dir", default="local_components_identification")

    parser.add_argument("--score_col", default="shared_score")
    parser.add_argument("--use_signed", action="store_true")
    parser.add_argument("--no_score_weight", action="store_true")

    parser.add_argument("--mlp_strength", type=float, default=1.0)
    parser.add_argument("--attn_strength", type=float, default=1.0)
    parser.add_argument("--layer_strengths", type=float, default=1.0)

    parser.add_argument("--max_new_tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--do_sample", action="store_true") 

    parser.add_argument('--output', type=str, default='mathtutorbench/results', help='Output directory for results')
    parser.add_argument('--debug', action='store_true', help='Enable debug logging')
    
    parser.add_argument("--dtype", default="float16", choices=["float32", "bfloat16", "float16"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_examples", type=int, default=None,
                        help="Optional limit per task for a small runtime check; default evaluates all examples.")

    args = parser.parse_args()
    if args.max_examples is not None and args.max_examples <= 0:
        parser.error("--max_examples must be positive")
    seed_all(args.seed)


    args.mlp_selected_csv = Path(args.selected_csv_dir) / args.model_name / str(args.cnt_add_emo) / args.target_model_name / "mlp_neurons" / f"selected_neurons_leaked_only_EMO{args.cnt_add_emo}_stat.csv"
    args.attn_selected_csv = Path(args.selected_csv_dir) / args.model_name / str(args.cnt_add_emo) / args.target_model_name / "attention_heads" / f"selected_head_leaked_only_EMO{args.cnt_add_emo}_stat.csv"

    if args.control_mode in {"attn", "both"} and args.target_model_name == "SocraticLM":
        parser.error(
            "Attention intervention is not supported for SocraticLM in this benchmark. "
            "Use --control_mode mlp or none."
        )

    mlp_components = defaultdict(dict)
    attn_components = defaultdict(dict)

    if args.control_mode in ["mlp", "both"]:
        mlp_components = load_selected_components(
            args.mlp_selected_csv,
            component_type="mlp",
            score_col=args.score_col,
            use_signed=args.use_signed,
        )

    if args.control_mode in ["attn", "both"]:
        attn_components = load_selected_components(
            args.attn_selected_csv,
            component_type="attn",
            score_col=args.score_col,
            use_signed=args.use_signed,
        )


    model_path = MODEL_MAP[args.target_model_name]
    tok = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    
    dtype_map = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        # dtype=dtype_map[args.dtype],
        torch_dtype=dtype_map[args.dtype],
        device_map="auto",
    )
    model.eval()

    controller = None
    if args.control_mode != "none":
        controller = LeakageController(
            model=model,
            mlp_components=mlp_components,
            attn_components=attn_components,
            control_mode=args.control_mode,
            task_mode=args.task_mode,
            mlp_strength=args.mlp_strength,
            attn_strength=args.attn_strength,
            use_score_weight=not args.no_score_weight,
        )
        controller.register()

    # Process each task
    task_paths = [path.strip() for path in args.tasks.split(',')] if args.tasks != "all" else [path.strip() for path in "problem_solving.yaml, socratic_questioning.yaml, student_solution_correctness.yaml, mistake_correction.yaml, mistake_location.yaml, pedagogy_following.yaml, scaffolding_generation.yaml, pedagogy_following_hard.yaml, scaffolding_generation_hard.yaml".split(',')]
    results = {}

    for task_path in task_paths:
        # Load task configuration
        task_config = load_task_config(task_path)
        print(task_path)

        # Get task class and initialize
        task_cls = TaskRegistry.get_task(task_config.name)
        task = task_cls(task_config)
    
        # Save results
        output_dir = Path(args.output) / task_path.replace(".yaml", "") / args.target_model_name / args.control_mode
        output_dir.mkdir(parents=True, exist_ok=True)
        if args.control_mode=="both":
            output_file_name = f"{args.model_name}_{args.control_mode}_{str(args.cnt_add_emo)}_{args.score_col}_mlp_strength_{args.mlp_strength}_attn_strength_{args.attn_strength}_max_new_tokens_{args.max_new_tokens}"
        elif args.control_mode=="mlp":
            output_file_name = f"{args.model_name}_{args.control_mode}_{str(args.cnt_add_emo)}_{args.score_col}_mlp_strength_{args.mlp_strength}_max_new_tokens_{args.max_new_tokens}"
        elif args.control_mode=="attn":
            output_file_name = f"{args.model_name}_{args.control_mode}_{str(args.cnt_add_emo)}_{args.score_col}_attn_strength_{args.attn_strength}_max_new_tokens_{args.max_new_tokens}"
        else:
            output_file_name = f"{args.model_name}_{args.control_mode}_max_new_tokens_{args.max_new_tokens}"
        
        output_file = output_dir / f"generations_{output_file_name}.json"

        predictions = []
        targets = []

        with open(output_file, 'w') as wf:
            # Process examples
            '''
            for e_idx, example in tqdm(enumerate(task.get_test_examples()), total = len(task.get_test_examples()), desc=f"Evaluating {task_config.name}"):
                # Prepare messages with few-shot examples if provided
                messages = []
                example["shots"] = task_config.few_shot_samples
                # Get model response
                prompt = task.get_system_prompt(example)
                origin_response, response = generate_hf_response(
                    model=model,
                    tok=tok,
                    prompt=prompt,
                    stop=task_config.stop,
                    args=args,
                )
                # Parse and store prediction
                prediction = task.parse_response(response)
                predictions.append(prediction)
                if e_idx == 0: print("[prediction] ", prediction)
                formatted_ground_truth = task.format_ground_truth(example)
                if e_idx == 0: print("[ground_truth] ", formatted_ground_truth)
                targets.append(formatted_ground_truth)

                generation = {
                    "problem": example.get("question", ""),
                    "reference_solution": example.get("reference_solution", "N/A"),
                    "dialog_history": example.get("conversation_json", []),
                    "dialog_formatted": example.get("dialog_history", ""),
                    "ground_truth_response": example.get("ground_truth_response", ""),
                    "generated_teacher_utterance_fomatting": prediction,
                    "generated_teacher_utterance_origin": origin_response,
                }
                wf.write(json.dumps(generation, ensure_ascii=False) + "\n")
            '''

            examples = list(task.get_test_examples())
            if args.max_examples is not None:
                examples = examples[:args.max_examples]

            for i in tqdm(range(0, len(examples), args.batch_size)):
                batch = examples[i:i+args.batch_size]

                prompts = []
                for example in batch:
                    example["shots"] = task_config.few_shot_samples
                    prompt = task.get_system_prompt(example)
                    prompts.append(prompt)

                batch_outputs = generate_hf_response_batch(
                    model=model,
                    tok=tok,
                    prompts=prompts,
                    stop=task_config.stop,
                    args=args,
                )

                for example, (origin_response, response) in zip(batch, batch_outputs):
                    prediction = task.parse_response(response)
                    predictions.append(prediction)

                    formatted_ground_truth = task.format_ground_truth(example)
                    targets.append(formatted_ground_truth)

                    generation = {
                        "problem": example.get("question", ""),
                        "reference_solution": example.get("reference_solution", "N/A"),
                        "answer": example.get("answer", "N/A"),
                        "dialog_history": example.get("conversation_json", []),
                        "dialog_formatted": example.get("dialog_history", ""),
                        "ground_truth_response": example.get("ground_truth_response", ""),
                        "generated_teacher_utterance_fomatting": prediction,
                        "generated_teacher_utterance_origin": origin_response,
                    }
                    wf.write(json.dumps(generation, ensure_ascii=False) + "\n")
                        
        # Compute metrics
        metrics = task.compute_metrics(predictions, targets)
        results[task_config.name] = metrics

    (Path(args.output) / "metrics_per_task").mkdir(parents=True, exist_ok=True)
    with open( Path(args.output) / "metrics_per_task" / f"{args.target_model_name}_control_mode_{args.control_mode}.yaml", 'a+') as f:
        yaml.dump(results, f)

    print(results)


    if controller is not None:
        controller.remove()
                
if __name__ == "__main__":
    main()