#!/usr/bin/env python3
import argparse
import sys
import tkinter as tk
from tkinter import filedialog
import yaml
from pathlib import Path
from src.rag_system import run_rag_pipeline

def select_files(title, filetypes, multiple=False):
    """Opens a file dialog to select files (Forces window to front)."""
    root = tk.Tk()
    root.withdraw()  # Hide the main tkinter window
    
    # --- FIX: Force window to the front ---
    root.attributes('-topmost', True)
    root.focus_force()
    # --------------------------------------
    
    if multiple:
        # Pass parent=root to ensure the dialog inherits the 'topmost' property
        file_paths = filedialog.askopenfilenames(parent=root, title=title, filetypes=filetypes)
        root.destroy() # Clean up the hidden window
        return list(file_paths)
    else:
        file_path = filedialog.askopenfilename(parent=root, title=title, filetypes=filetypes)
        root.destroy() # Clean up
        return file_path

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Manual Test Case Generator (TestRail Export)")
    parser.add_argument("--query", required=True, help="Focus areas for test generation")
    parser.add_argument("--rebuild", action="store_true", help="Force full rebuild (Triggers File Pickers)")
    parser.add_argument("--format", choices=["csv", "excel"], default="csv", help="Output format")

    args = parser.parse_args()

    # Update config for Excel if needed
    if args.format == "excel":
        config = yaml.safe_load(open("config.yaml"))
        config["paths"]["output_file"] = "output/generated_tests.xlsx"
        with open("config.yaml", "w") as f:
            yaml.dump(config, f)

    # ---------------------------------------------------------
    # INTERACTIVE FILE SELECTION
    # ---------------------------------------------------------
    selected_pdfs = []
    selected_jira = None
    selected_existing_tests = None

    # We trigger selection if --rebuild is passed OR if key files are missing
    config = yaml.safe_load(open("config.yaml"))
    chunks_exist = Path(config["paths"]["chunks_file"]).exists()

    if args.rebuild or not chunks_exist:
        print("\n📂 [1/3] Select PDF Manuals (Multi-select allowed)...")
        # Ensure we capture the result, even if it's empty
        selected_pdfs = select_files("Select PDF Manuals", [("PDF Files", "*.pdf")], multiple=True)
        
        # Check if the user clicked "Cancel" (returns empty tuple/list)
        if not selected_pdfs:
            print("❌ No Manuals selected. Exiting.")
            sys.exit(1)
            
        print("\n📂 [2/3] Select Jira Export CSV...")
        selected_jira = select_files("Select Jira CSV", [("CSV Files", "*.csv")], multiple=False)
        
        print("\n📂 [3/3] Select Existing Test Cases CSV (for Coverage)...")
        selected_existing_tests = select_files("Select Existing Tests CSV", [("CSV Files", "*.csv")], multiple=False)
        
        print(f"\n✅ Setup Complete:")
        print(f"   - Manuals: {len(selected_pdfs)} files")
        print(f"   - Jira: {Path(selected_jira).name if selected_jira else 'None'}")
        print(f"   - Existing Tests: {Path(selected_existing_tests).name if selected_existing_tests else 'None'}")

    # Run the pipeline with ALL selected paths
    run_rag_pipeline(
        query=args.query, 
        rebuild_index=args.rebuild, 
        pdf_paths=selected_pdfs,
        jira_path=selected_jira,
        existing_tests_path=selected_existing_tests
    )