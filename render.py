import argparse
import json
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


# Named colors mapping
COLOR_NAMES = {
    "black": (0, 0, 0),
    "white": (255, 255, 255),
    "red": (255, 0, 0),
    "green": (0, 255, 0),
    "blue": (0, 0, 255),
    "yellow": (255, 255, 0),
    "cyan": (0, 255, 255),
    "magenta": (255, 0, 255),
    "orange": (255, 165, 0),
    "purple": (128, 0, 128),
    "pink": (255, 192, 203),
    "gray": (128, 128, 128),
    "grey": (128, 128, 128),
    "brown": (139, 69, 19),
    "navy": (0, 0, 128),
    "teal": (0, 128, 128),
    "maroon": (128, 0, 0),
    "olive": (128, 128, 0),
    "lime": (0, 255, 0),
    "aqua": (0, 255, 255),
    "gold": (255, 215, 0),
    "coral": (255, 127, 80),
    "crimson": (220, 20, 60),
}


def parse_color(color_str: str) -> tuple[int, int, int]:
    """
    Parse a color string to RGB tuple.
    
    Accepts:
        - Named colors: "red", "blue", "orange", etc.
        - Hex codes: "#ff0000", "ff0000"
        - RGB tuples: "255,0,0"
    
    Returns:
        RGB tuple (r, g, b) with values 0-255
    """
    color_str = color_str.strip().lower()
    
    # Check named colors
    if color_str in COLOR_NAMES:
        return COLOR_NAMES[color_str]
    
    # Check hex code
    if color_str.startswith("#"):
        color_str = color_str[1:]
    
    if len(color_str) == 6:
        try:
            r = int(color_str[0:2], 16)
            g = int(color_str[2:4], 16)
            b = int(color_str[4:6], 16)
            return (r, g, b)
        except ValueError:
            pass
    
    # Check RGB tuple format "r,g,b"
    if "," in color_str:
        try:
            parts = [int(p.strip()) for p in color_str.split(",")]
            if len(parts) == 3:
                return (parts[0], parts[1], parts[2])
        except ValueError:
            pass
    
    # Default to black if parsing fails
    print(f"Warning: Could not parse color '{color_str}', using black")
    return (0, 0, 0)


def strength_to_color(
    strength: float,
    min_strength: float,
    max_strength: float,
    color_neg: tuple[int, int, int] = (0, 0, 0),
    color_pos: tuple[int, int, int] = (255, 0, 0)
) -> tuple[int, int, int]:
    """
    Convert strength value to RGB color by interpolating between two colors.
    
    Args:
        strength: The current strength value
        min_strength: Minimum possible strength
        max_strength: Maximum possible strength
        color_neg: Color for minimum strength (default: black)
        color_pos: Color for maximum strength (default: red)
    
    Returns:
        RGB tuple (r, g, b) with values 0-255
    """
    # Normalize strength to [0, 1] range
    if max_strength == min_strength:
        t = 0.5
    else:
        t = (strength - min_strength) / (max_strength - min_strength)
    
    # Clamp to [0, 1]
    t = max(0.0, min(1.0, t))
    
    # Linear interpolation between color_neg and color_pos
    r = int(color_neg[0] + t * (color_pos[0] - color_neg[0]))
    g = int(color_neg[1] + t * (color_pos[1] - color_neg[1]))
    b = int(color_neg[2] + t * (color_pos[2] - color_neg[2]))
    
    return (r, g, b)


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a font at the specified size, with fallbacks."""
    font_paths = [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNSMono.ttf",
        "/System/Library/Fonts/Monaco.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ]
    
    for font_path in font_paths:
        if os.path.exists(font_path):
            try:
                return ImageFont.truetype(font_path, size)
            except Exception:
                continue
    
    # Fall back to default
    return ImageFont.load_default()


def render_command(args):
    """Handle the 'render' subcommand."""
    # Load JSON data
    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    
    with open(input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    tokens = data.get("tokens", [])
    if not tokens:
        raise ValueError("No tokens found in input file")
    
    sine_wave = data.get("sine_wave", {})
    min_strength = sine_wave.get("min_strength", -1.0)
    max_strength = sine_wave.get("max_strength", 1.0)
    
    # Parse colors
    color_pos = parse_color(args.cpos)
    color_neg = parse_color(args.cneg)
    
    # Image dimensions
    img_width = args.width
    img_height = args.height
    
    # Create image
    img = Image.new('RGB', (img_width, img_height), color=args.background)
    draw = ImageDraw.Draw(img)
    
    # Load font
    font_size = args.font_size
    font = load_font(font_size)
    
    # Calculate text layout - wrap text to fit width
    max_text_width = img_width - 200  # 100px margin on each side
    
    # Build lines with tokens and their colors
    lines = []  # Each line: [(display_str, color), ...]
    current_line = []
    current_line_width = 0
    
    for token_data in tokens:
        display_str = token_data.get("display", token_data.get("token", ""))
        
        # Skip newline/return tokens
        if display_str.strip() == '' and ('\n' in display_str or '\r' in display_str):
            continue
        
        # Remove any newlines from the display string
        display_str = display_str.replace('\n', ' ').replace('\r', ' ')
        
        # Calculate color from strength
        strength = token_data.get("strength", 0)
        color = strength_to_color(strength, min_strength, max_strength, color_neg, color_pos)
        
        bbox = draw.textbbox((0, 0), display_str, font=font)
        token_width = bbox[2] - bbox[0]
        
        # Check if we need to wrap
        if current_line_width + token_width > max_text_width and current_line:
            lines.append(current_line)
            current_line = []
            current_line_width = 0
        
        current_line.append((display_str, color))
        current_line_width += token_width
    
    # Add final line
    if current_line:
        lines.append(current_line)
    
    # Calculate total height for centering
    line_height = font_size + 10
    total_height = len(lines) * line_height
    start_y = (img_height - total_height) // 2
    
    # Draw each line centered
    for line_idx, line_tokens in enumerate(lines):
        # Calculate line width for centering
        line_width = sum(
            draw.textbbox((0, 0), t[0], font=font)[2] - draw.textbbox((0, 0), t[0], font=font)[0]
            for t in line_tokens
        )
        start_x = (img_width - line_width) // 2
        
        curr_x = start_x
        y = start_y + line_idx * line_height
        
        for token_str, color in line_tokens:
            draw.text((curr_x, y), token_str, fill=color, font=font)
            bbox = draw.textbbox((0, 0), token_str, font=font)
            curr_x += bbox[2] - bbox[0]
    
    # Add metadata text at bottom if requested
    if args.show_metadata:
        meta_font = load_font(16)
        vector_name = data.get("vector", "unknown")
        period = sine_wave.get("period", "?")
        meta_text = f"Vector: {vector_name} | Period: {period} | Strength: [{min_strength}, {max_strength}]"
        meta_bbox = draw.textbbox((0, 0), meta_text, font=meta_font)
        meta_x = (img_width - (meta_bbox[2] - meta_bbox[0])) // 2
        draw.text((meta_x, img_height - 40), meta_text, fill=(128, 128, 128), font=meta_font)
    
    # Determine output path
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = input_path.with_suffix('.png')
    
    # Ensure parent directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save image
    img_format = output_path.suffix.lstrip('.').upper()
    if img_format == 'JPG':
        img_format = 'JPEG'
    
    save_kwargs = {}
    if img_format == 'JPEG':
        save_kwargs['quality'] = 95
    elif img_format == 'PNG':
        save_kwargs['compress_level'] = 6
    
    img.save(output_path, format=img_format, **save_kwargs)
    
    print(f"Image saved to: {output_path}")
    print(f"Dimensions: {img_width}x{img_height}")
    print(f"Tokens rendered: {len(tokens)}")
    
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Render JSON token data to images with color-coded strength visualization"
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Command to run")
    
    # Render subcommand
    render_parser = subparsers.add_parser("render", help="Render JSON tokens to image")
    render_parser.add_argument("--input", "-i", required=True, help="Input JSON file path")
    render_parser.add_argument("--output", "-o", help="Output image file path (default: same as input with .png)")
    render_parser.add_argument("--width", type=int, default=1920, help="Image width (default: 1920)")
    render_parser.add_argument("--height", type=int, default=1080, help="Image height (default: 1080)")
    render_parser.add_argument("--font-size", type=int, default=48, help="Font size (default: 48)")
    render_parser.add_argument("--background", default="white", help="Background color (default: white)")
    render_parser.add_argument("--cpos", default="red", help="Color for +1 strength (default: red)")
    render_parser.add_argument("--cneg", default="black", help="Color for -1 strength (default: black)")
    render_parser.add_argument("--show-metadata", action="store_true", help="Show metadata at bottom of image")
    
    args = parser.parse_args()
    
    if args.command == "render":
        render_command(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
