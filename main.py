import argparse
import json
import math
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

import torch
from repeng import ControlVector, ControlModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from render import render_command, parse_color


# Constants
VECTORS_DIR = Path(__file__).parent / "vectors"
OUTPUT_DIR = Path(__file__).parent / "output"

# Use local cache path to avoid network requests (transformers has a bug with offline mode)
_HF_CACHE = os.path.expanduser("~/.cache/huggingface/hub")
_LOCAL_MODEL_PATH = f"{_HF_CACHE}/models--meta-llama--Meta-Llama-3-8B-Instruct/snapshots/8afb486c1db24fe5011ec46dfbe5b5dccdb575c2"
DEFAULT_MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"

# LLAMA 3 Instruct tokens
START_HEADER = "<|start_header_id|>"
END_HEADER = "<|end_header_id|>"
EOT = "<|eot_id|>"
BEGIN_TEXT = "<|begin_of_text|>"


@dataclass
class GeneratorConfig:
    """Configuration for the vector generator."""
    model: str = DEFAULT_MODEL
    batch_size: int = 32
    method: str = "pca_center"
    repetition_penalty: float = 1.5
    temperature: float = 0.3
    n_context: int = 1000
    n_repeat_window: int = 100
    min_repeat_penalty: float = 1.25
    max_repeat_penalty: float = 2.5
    layers: list[int] = None
    device: str = field(default_factory=lambda: "cuda:0" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    allow_eof: bool = True  # Control whether to allow EOS token
    
    def __post_init__(self):
        if self.layers is None:
            self.layers = list(range(5, 22))


@dataclass
class Token:
    """Represents a generated token with its vector strength."""
    content: str
    strength: float
    
    def __post_init__(self):
        # Ensure value is within -1 to 1 range
        self.strength = max(-1, min(1, self.strength))


# Default config instance
DEFAULT_CONFIG = GeneratorConfig()


def get_sine_strength(
    token_index: int,
    period: int,
    min_strength: float,
    max_strength: float
) -> float:
    """
    Calculate sine wave strength for a given token index.
    
    Args:
        token_index: The current token position (0-indexed)
        period: Number of tokens from min to max (half-cycle)
        min_strength: Minimum strength value (trough)
        max_strength: Maximum strength value (peak)
    
    Returns:
        Strength value oscillating between min_strength and max_strength
    
    With period=8 and default strengths [-1, 1]:
        Token 0:  0.0 (midpoint, rising)
        Token 4:  1.0 (max)
        Token 8:  0.0 (midpoint, falling)
        Token 12: -1.0 (min)
        Token 16: 0.0 (back to start)
    """
    # Sine wave oscillates between -1 and 1
    # Map to range [min_strength, max_strength]
    amplitude = (max_strength - min_strength) / 2
    midpoint = (max_strength + min_strength) / 2
    
    # period = tokens from min to max (half-cycle)
    # full_cycle = 2 * period
    # angle = π * token_index / period (so at token=period, angle=π which is half cycle)
    angle = (math.pi * token_index) / period
    sine_value = math.sin(angle)
    
    return midpoint + amplitude * sine_value


class VectorGenerator:
    """Handles model loading and token generation with control vectors."""
    
    def __init__(self, config: GeneratorConfig = None):
        self.config = config or DEFAULT_CONFIG
        
        print(f"Loading model: {self.config.model}")
        print(f"Target device: {self.config.device}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model,
            local_files_only=True
        )
        self.tokenizer.pad_token_id = 0
        
        # Load base model
        base_model = (
            AutoModelForCausalLM.from_pretrained(
                self.config.model,
                dtype=torch.float16,
                local_files_only=True,
            )
            .to(self.config.device)
        )
        
        # Wrap with ControlModel to enable set_control()
        self.model = ControlModel(base_model, self.config.layers)
        
        self.device = self.config.device
        print(f"Model loaded on device: {self.device}")
    
    def generate_with_oscillation(
        self,
        vector: ControlVector,
        prompt: str,
        max_tokens: int = 48,
        period: int = 12,
        min_strength: float = -1.0,
        max_strength: float = 1.0,
        temperature: float = None,
        repetition_penalty: float = None,
        ignore_stops: bool = False
    ) -> list[dict]:
        """
        Generate tokens with sine wave oscillating vector strength.
        
        Args:
            vector: The control vector to apply
            prompt: Input prompt for generation
            max_tokens: Maximum number of tokens to generate
            period: Sine wave period in tokens (min 2)
            min_strength: Minimum vector strength (trough)
            max_strength: Maximum vector strength (peak)
            temperature: Sampling temperature (defaults to config value)
            repetition_penalty: Penalty for repeated tokens (defaults to config value)
        
        Returns:
            List of token data dictionaries
        """
        period = max(2, period)
        temperature = temperature if temperature is not None else self.config.temperature
        repetition_penalty = repetition_penalty if repetition_penalty is not None else self.config.repetition_penalty
        
        # Build Llama 3 formatted prompt
        input_text = (
            f"{BEGIN_TEXT}"
            f"{START_HEADER}system{END_HEADER}\n\n"
            f"Respond to the user's message.{EOT}"
            f"{START_HEADER}user{END_HEADER}\n\n"
            f"{prompt}{EOT}"
            f"{START_HEADER}assistant{END_HEADER}\n\n"
        )
        
        input_ids = self.tokenizer.encode(input_text, return_tensors="pt").to(self.device)
        generated_tokens = []
        token_history = input_ids[0].tolist()
        
        print(f"Generating {max_tokens} tokens with period={period}, "
              f"strength=[{min_strength}, {max_strength}]")
        print(f"Temperature: {temperature}, Repetition penalty: {repetition_penalty}")
        
        for i in range(max_tokens):
            # Calculate sine wave strength for this token
            strength = get_sine_strength(i, period, min_strength, max_strength)
            
            # Apply vector with oscillating strength
            scaled_vector = vector * strength
            self.model.set_control(scaled_vector)
            
            # Forward pass
            with torch.no_grad():
                input_tensor = torch.tensor([token_history], device=self.device)
                outputs = self.model(input_tensor)
                logits = outputs.logits[0, -1, :]
            
            # Apply temperature
            logits = logits / temperature
            
            # Apply repetition penalty with sliding window
            window_start = max(0, len(token_history) - self.config.n_repeat_window)
            recent_tokens = set(token_history[window_start:])
            for token_id in recent_tokens:
                if logits[token_id] > 0:
                    logits[token_id] = logits[token_id] / repetition_penalty
                else:
                    logits[token_id] = logits[token_id] * repetition_penalty
            
            # Disable EOS token unless allowed
            if not self.config.allow_eof and self.tokenizer.eos_token_id is not None:
                logits[self.tokenizer.eos_token_id] = float('-inf')
            
            # Sample next token
            probs = torch.softmax(logits, dim=-1)
            next_token_id = torch.multinomial(probs, 1).item()
            
            # Decode token
            token_str = self.tokenizer.decode([next_token_id])
            token_history.append(next_token_id)
            
            # Clean display string
            display_str = token_str.replace('Ġ', ' ').replace('▁', ' ')
            
            # Check for stop conditions BEFORE adding to output (unless ignore_stops is True)
            if not ignore_stops:
                # Always stop on EOT
                is_eot = EOT in token_str or (self.tokenizer.eos_token and self.tokenizer.eos_token in token_str)
                if is_eot:
                    break
                
                # Stop on punctuation only after minimum tokens (24)
                MIN_TOKENS = 24
                is_punctuation_stop = (
                    '.' in token_str or
                    '\n' in token_str or
                    '\r' in token_str
                )
                
                if is_punctuation_stop and len(generated_tokens) >= MIN_TOKENS:
                    break
            
            generated_tokens.append({
                "index": len(generated_tokens),
                "token": token_str,
                "token_id": next_token_id,
                "display": display_str,
                "strength": round(strength, 6),
            })
            
            # Progress indicator
            if (len(generated_tokens)) % 10 == 0:
                print(f"  Generated {i + 1}/{max_tokens} tokens...")
        
        # Reset model control
        self.model.reset()
        
        return generated_tokens


def load_vector(vector_name: str) -> ControlVector:
    """Load a control vector from the vectors directory."""
    vector_path = VECTORS_DIR / f"{vector_name}.gguf"
    
    if not vector_path.exists():
        # Try without .gguf extension in case user included it
        if vector_name.endswith('.gguf'):
            vector_path = VECTORS_DIR / vector_name
        
        if not vector_path.exists():
            available = list(VECTORS_DIR.glob("*.gguf"))
            available_names = [v.stem for v in available]
            raise FileNotFoundError(
                f"Vector '{vector_name}' not found in {VECTORS_DIR}\n"
                f"Available vectors: {available_names if available_names else 'None (add .gguf files to vectors/)'}"
            )
    
    print(f"Loading vector: {vector_path}")
    return ControlVector.import_gguf(str(vector_path))


def generate_command(args):
    """Handle the 'generate' subcommand."""
    # Ensure output directory exists
    OUTPUT_DIR.mkdir(exist_ok=True)
    
    # Load the vector
    vector = load_vector(args.vector)
    
    # Initialize generator
    model_name = args.model if args.model else DEFAULT_MODEL
    generator = VectorGenerator(model_name=model_name)
    
    # Generate tokens
    tokens = generator.generate_with_oscillation(
        vector=vector,
        prompt=args.prompt,
        max_tokens=args.max_tokens,
        period=args.period,
        min_strength=args.min_strength,
        max_strength=args.max_strength,
        temperature=args.temperature,
        repetition_penalty=args.repetition_penalty
    )
    
    # Build JSON data
    json_data = {
        "generated_at": datetime.now().isoformat(),
        "model": model_name,
        "vector": args.vector,
        "prompt": args.prompt,
        "max_tokens": args.max_tokens,
        "actual_tokens": len(tokens),
        "parameters": {
            "temperature": args.temperature,
            "repetition_penalty": args.repetition_penalty
        },
        "sine_wave": {
            "period": args.period,
            "min_strength": args.min_strength,
            "max_strength": args.max_strength,
            "description": f"strength oscillates between {args.min_strength} and {args.max_strength} over {args.period} tokens"
        },
        "tokens": tokens
    }
    
    # Generate output filename if not specified
    if args.output:
        output_path = Path(args.output)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = OUTPUT_DIR / f"{args.vector}_{timestamp}.json"
    
    # Ensure parent directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save JSON
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(json_data, f, indent=2, ensure_ascii=False)
    
    print(f"\nGeneration complete!")
    print(f"Output saved to: {output_path}")
    print(f"Generated {len(tokens)} tokens")
    
    # Print preview of generated text
    full_text = "".join(t["display"] for t in tokens)
    print(f"\nGenerated text preview:\n{full_text[:500]}{'...' if len(full_text) > 500 else ''}")
    
    return output_path


def list_vectors(return_list: bool = False) -> list[str] | None:
    """List available vectors in the vectors directory."""
    VECTORS_DIR.mkdir(exist_ok=True)
    vectors = list(VECTORS_DIR.glob("*.gguf"))
    
    if return_list:
        return [v.stem for v in sorted(vectors)]
    
    if not vectors:
        print(f"No vectors found in {VECTORS_DIR}")
        print("Add .gguf vector files to get started.")
        return
    
    print(f"Available vectors in {VECTORS_DIR}:")
    for v in sorted(vectors):
        size_mb = v.stat().st_size / (1024 * 1024)
        print(f"  - {v.stem} ({size_mb:.1f} MB)")


def interactive_command(args):
    """Run interactive REPL mode with model loaded in memory."""
    import shlex
    
    print("=" * 60)
    print("Vector Oscillation Studies - Interactive Mode")
    print("=" * 60)
    
    # Initialize generator once
    config = GeneratorConfig()
    if args.model:
        config.model = args.model
    
    generator = VectorGenerator(config=config)
    
    # Session state
    session = {
        "vector": args.vector if args.vector else "moon",
        "max_tokens": 64,
        "period": 23,
        "min_strength": -0.8,
        "max_strength": 0.8,
        "temperature": config.temperature,
        "repetition_penalty": config.repetition_penalty,
        "ignore_stops": False,  # If True, run to max_tokens without interruption
    }
    
    # Cache loaded vectors
    vector_cache: dict[str, ControlVector] = {}
    
    def get_vector(name: str) -> ControlVector:
        if name not in vector_cache:
            vector_cache[name] = load_vector(name)
        return vector_cache[name]
    
    def print_help():
        print("""
Commands:
  gen <prompt>          Generate with current settings
  g <prompt>            Shorthand for gen
  
  vector <name>         Set current vector (or 'v')
  list                  List available vectors (or 'l')
  
  set <param> <value>   Set parameter (max_tokens, period, min_strength, 
                        max_strength, temperature, repetition_penalty, ignore_stops)
  ignore_stops          Toggle ignore_stops on/off (or 'nostop')
  status                Show current settings (or 's')
  
  render <json_file>    Render a JSON file to image
  
  help                  Show this help (or 'h', '?')
  quit                  Exit interactive mode (or 'q', 'exit')

Examples:
  vector happy
  set period 12
  set max_tokens 100
  ignore_stops          Toggle to run to max_tokens without stopping
  gen What is the meaning of life?
""")
    
    def print_status():
        print(f"\nCurrent settings:")
        print(f"  vector:            {session['vector'] or '(not set)'}")
        print(f"  max_tokens:        {session['max_tokens']}")
        print(f"  period:            {session['period']}")
        print(f"  min_strength:      {session['min_strength']}")
        print(f"  max_strength:      {session['max_strength']}")
        print(f"  temperature:       {session['temperature']}")
        print(f"  repetition_penalty: {session['repetition_penalty']}")
        print(f"  ignore_stops:      {session['ignore_stops']} {'(runs to max_tokens)' if session['ignore_stops'] else '(stops on ./newline/EOT)'}")
        print()
    
    def do_generate(prompt: str):
        if not session["vector"]:
            print("Error: No vector set. Use 'vector <name>' first.")
            print("Available vectors:", ", ".join(list_vectors(return_list=True) or []))
            return
        
        try:
            vector = get_vector(session["vector"])
        except FileNotFoundError as e:
            print(f"Error: {e}")
            return
        
        # Ensure output directory exists
        OUTPUT_DIR.mkdir(exist_ok=True)
        
        # Generate tokens
        tokens = generator.generate_with_oscillation(
            vector=vector,
            prompt=prompt,
            max_tokens=session["max_tokens"],
            period=session["period"],
            min_strength=session["min_strength"],
            max_strength=session["max_strength"],
            temperature=session["temperature"],
            repetition_penalty=session["repetition_penalty"],
            ignore_stops=session["ignore_stops"]
        )
        
        # Build JSON data
        json_data = {
            "generated_at": datetime.now().isoformat(),
            "model": config.model,
            "vector": session["vector"],
            "prompt": prompt,
            "max_tokens": session["max_tokens"],
            "actual_tokens": len(tokens),
            "parameters": {
                "temperature": session["temperature"],
                "repetition_penalty": session["repetition_penalty"]
            },
            "sine_wave": {
                "period": session["period"],
                "min_strength": session["min_strength"],
                "max_strength": session["max_strength"],
            },
            "tokens": tokens
        }
        
        # Save JSON
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = OUTPUT_DIR / f"{session['vector']}_{timestamp}.json"
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, indent=2, ensure_ascii=False)
        
        # Print results
        full_text = "".join(t["display"] for t in tokens)
        print(f"\n{'─' * 50}")
        print(f"Generated text ({len(tokens)} tokens):\n")
        print(full_text)
        print(f"\n{'─' * 50}")
        print(f"Saved to: {output_path}")
    
    # Print initial help
    print("\nModel loaded! Type 'help' for commands.\n")
    print_status()
    
    # REPL loop
    while True:
        try:
            line = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting...")
            break
        
        if not line:
            continue
        
        # Parse command
        try:
            parts = shlex.split(line)
        except ValueError:
            parts = line.split()
        
        cmd = parts[0].lower()
        args_rest = parts[1:] if len(parts) > 1 else []
        
        # Handle commands
        if cmd in ("quit", "q", "exit"):
            print("Exiting...")
            break
        
        elif cmd in ("help", "h", "?"):
            print_help()
        
        elif cmd in ("status", "s"):
            print_status()
        
        elif cmd in ("list", "l"):
            list_vectors()
        
        elif cmd in ("vector", "v"):
            if not args_rest:
                print(f"Current vector: {session['vector'] or '(not set)'}")
                print("Usage: vector <name>")
            else:
                name = args_rest[0]
                available = list_vectors(return_list=True) or []
                if name in available:
                    session["vector"] = name
                    print(f"Vector set to: {name}")
                    # Pre-load vector
                    try:
                        get_vector(name)
                    except Exception as e:
                        print(f"Warning: Could not pre-load vector: {e}")
                else:
                    print(f"Vector '{name}' not found.")
                    print(f"Available: {', '.join(available)}")
        
        elif cmd in ("ignore_stops", "nostop"):
            # Toggle ignore_stops
            session["ignore_stops"] = not session["ignore_stops"]
            status = "ON (runs to max_tokens)" if session["ignore_stops"] else "OFF (stops on ./newline/EOT)"
            print(f"ignore_stops = {status}")
        
        elif cmd == "set":
            if len(args_rest) < 2:
                print("Usage: set <param> <value>")
                print("Params: max_tokens, period, min_strength, max_strength, temperature, repetition_penalty, ignore_stops")
            else:
                param, value = args_rest[0], args_rest[1]
                if param in session:
                    try:
                        if param == "max_tokens":
                            session[param] = int(value)
                        elif param == "period":
                            session[param] = max(2, int(value))
                        elif param == "ignore_stops":
                            session[param] = value.lower() in ("true", "1", "on", "yes")
                        else:
                            session[param] = float(value)
                        print(f"{param} = {session[param]}")
                    except ValueError:
                        print(f"Invalid value: {value}")
                else:
                    print(f"Unknown parameter: {param}")
        
        elif cmd in ("gen", "g"):
            if not args_rest:
                print("Usage: gen <prompt>")
            else:
                prompt = " ".join(args_rest)
                do_generate(prompt)
        
        elif cmd == "render":
            if not args_rest:
                print("Usage: render <json_file>")
            else:
                json_path = Path(args_rest[0])
                if not json_path.exists():
                    # Try in output directory
                    json_path = OUTPUT_DIR / args_rest[0]
                
                if json_path.exists():
                    # Create a mock args object for render_command
                    class RenderArgs:
                        pass
                    render_args = RenderArgs()
                    render_args.input = str(json_path)
                    render_args.output = None
                    render_args.width = 1920
                    render_args.height = 1080
                    render_args.font_size = 48
                    render_args.background = "white"
                    render_args.cpos = "red"
                    render_args.cneg = "black"
                    render_args.show_metadata = True
                    
                    try:
                        render_command(render_args)
                    except Exception as e:
                        print(f"Error rendering: {e}")
                else:
                    print(f"File not found: {args_rest[0]}")
        
        else:
            # Treat unknown commands as generation prompts if a vector is set
            if session["vector"]:
                do_generate(line)
            else:
                print(f"Unknown command: {cmd}")
                print("Type 'help' for available commands.")


def main():
    parser = argparse.ArgumentParser(
        description="Vector Oscillation Studies - Generate and visualize token oscillations",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Interactive mode (keeps model loaded):
    uv run main.py interactive
    uv run main.py interactive --vector happy
    
  One-shot generation:
    uv run main.py generate --vector creativity --prompt "Tell me a story"
    
  Render JSON to image:
    uv run main.py render --input output/creativity_20260107.json
    
  List available vectors:
    uv run main.py list
        """
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Command to run")
    
    # Interactive subcommand
    int_parser = subparsers.add_parser("interactive", aliases=["i"], help="Interactive REPL mode (model stays loaded)")
    int_parser.add_argument("--vector", "-v", help="Initial vector to use", default="moon")
    int_parser.add_argument("--model", "-m", help=f"Model to use (default: {DEFAULT_MODEL})")
    
    # Generate subcommand
    gen_parser = subparsers.add_parser("generate", help="Generate tokens with oscillating vector strength")
    gen_parser.add_argument("--vector", "-v", required=True, help="Name of the vector file (without .gguf)")
    gen_parser.add_argument("--prompt", "-p", required=True, help="Input prompt for generation")
    gen_parser.add_argument("--output", "-o", help="Output JSON file path (default: auto-generated)")
    gen_parser.add_argument("--max-tokens", "-t", type=int, default=64, help="Maximum tokens to generate (default: 64)")
    gen_parser.add_argument("--period", type=int, default=8, help="Sine wave period in tokens (default: 8)")
    gen_parser.add_argument("--min-strength", type=float, default=-1.0, help="Minimum vector strength (default: -1.0)")
    gen_parser.add_argument("--max-strength", type=float, default=1.0, help="Maximum vector strength (default: 1.0)")
    gen_parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature (default: 0.7)")
    gen_parser.add_argument("--repetition-penalty", type=float, default=1.1, help="Repetition penalty (default: 1.1)")
    gen_parser.add_argument("--model", "-m", help=f"Model to use (default: {DEFAULT_MODEL})")
    
    # Render subcommand
    render_parser = subparsers.add_parser("render", help="Render JSON tokens to image")
    render_parser.add_argument("--input", "-i", required=True, help="Input JSON file path")
    render_parser.add_argument("--output", "-o", help="Output image file path (default: same as input with .png)")
    render_parser.add_argument("--width", type=int, default=1920, help="Image width (default: 1920)")
    render_parser.add_argument("--height", type=int, default=1080, help="Image height (default: 1080)")
    render_parser.add_argument("--font-size", type=int, default=48, help="Font size (default: 48)")
    render_parser.add_argument("--background", default="white", help="Background color (default: white)")
    render_parser.add_argument("--cpos", default="red", help="Color for +1 strength (default: red). Accepts names, hex (#ff0000), or rgb (255,0,0)")
    render_parser.add_argument("--cneg", default="black", help="Color for -1 strength (default: black). Accepts names, hex (#ff0000), or rgb (255,0,0)")
    render_parser.add_argument("--show-metadata", action="store_true", help="Show metadata at bottom of image")
    
    # List subcommand
    list_parser = subparsers.add_parser("list", help="List available vectors")
    
    args = parser.parse_args()
    
    if args.command in ("interactive", "i"):
        interactive_command(args)
    elif args.command == "generate":
        generate_command(args)
    elif args.command == "render":
        render_command(args)
    elif args.command == "list":
        list_vectors()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
