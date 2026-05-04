#!/usr/bin/env python3
import sys
import os
import argparse
import logging

# Ensure project root is in path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser(description="AI Music Studio")
    parser.add_argument("--cli", action="store_true", help="Run in CLI mode")
    parser.add_argument("--backend", type=str, default="ace_step", help="Backend name")
    parser.add_argument("--tags", type=str, default="electronic, synth", help="Style tags")
    parser.add_argument("--duration", type=float, default=30.0, help="Duration in seconds")
    parser.add_argument("--output", type=str, default="output.wav", help="Output filename")
    args = parser.parse_args()

    if args.cli:
        run_cli(args)
    else:
        run_gui()

def run_cli(args):
    from core import AppConfig, force_gc
    from plugins import PluginManager
    
    config = AppConfig()
    manager = PluginManager()
    
    backend_cls = manager.get_backend(args.backend)
    if not backend_cls:
        print(f"Error: Backend '{args.backend}' not found.")
        print(f"Available: {', '.join(manager.list_backends())}")
        return

    engine = backend_cls(config.to_dict())
    
    try:
        print(f"Initializing {args.backend}...")
        engine.initialize()
        
        print(f"Generating: {args.tags} ({args.duration}s)")
        output_path = os.path.join(config.output_dir, args.output)
        
        success, errors = engine.generate_batch(
            tags_list=[args.tags],
            output_paths=[output_path],
            durations=[args.duration],
            lyrics_list=[""]
        )
        
        if success:
            print(f"Success: Saved to {output_path}")
        else:
            print(f"Error: {errors}")
    except Exception as e:
        logger.exception("Generation failed")
    finally:
        engine.cleanup()
        force_gc()

def run_gui():
    from PyQt6.QtWidgets import QApplication
    from gui import MusicGenApp
    
    app = QApplication(sys.argv)
    window = MusicGenApp()
    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
