from pathlib import Path
import json
import pandas as pd
import yaml
import os

from src.document_processor import extract_and_clean_pdf
from src.embedder import create_chunks
from src.generator import generate_functional_tests, generate_regression_tests, consolidate_test_suite
from src.jira_processor import process_jira_candidates
from src.semantic_diff import mark_testcase_coverage_semantic

def load_config():
    with open("config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def update_config_path(key, subkey, new_path):
    if not new_path: return
    config = load_config()
    config[key][subkey] = str(new_path)
    with open("config.yaml", "w") as f:
        yaml.dump(config, f)

def run_rag_pipeline(query: str, rebuild_index: bool = False, pdf_paths: list = None, jira_path: str = None, existing_tests_path: str = None):
    
    if jira_path: update_config_path("paths", "jira_candidates", jira_path)
    if existing_tests_path: update_config_path("paths", "existing_tests", existing_tests_path)
    config = load_config()

    # 1. DOCS
    chunks_file = config["paths"]["chunks_file"]
    if rebuild_index and pdf_paths:
        print(f"\n🔄 REBUILDING INDEX with {len(pdf_paths)} manuals...")
        if Path(chunks_file).exists(): os.remove(chunks_file)
        current_chunk_id = 0
        for index, pdf_path in enumerate(pdf_paths):
            print(f"   📄 Processing: {Path(pdf_path).name}")
            clean_output_path = Path("data/cleaned") / f"cleaned_{index}_{Path(pdf_path).stem}.txt"
            extract_and_clean_pdf(pdf_path, str(clean_output_path))
            current_chunk_id = create_chunks(str(clean_output_path), chunks_file, "a", current_chunk_id)

    if not Path(chunks_file).exists():
        print("❌ Error: No chunks found.")
        return
    all_chunks = [json.loads(line)["text"] for line in open(chunks_file, encoding="utf-8")]
    print(f"✅ Knowledge Base: {len(all_chunks)} manual chunks loaded.")

    # 2. JIRA
    jira_csv = config["paths"]["jira_candidates"]
    jira_normalized = config["paths"]["jira_normalized"]
    if jira_path or (Path(jira_csv).exists() and not Path(jira_normalized).exists()):
        print("\n🛠 Processing Jira Tickets...")
        process_jira_candidates(jira_csv, jira_normalized)

    # 3. GENERATION
    print(f"\n🚀 Starting Generation Pipeline for: '{query}'")
    
    # A. Functional
    df_functional_raw = generate_functional_tests(query, all_chunks, Path(config["paths"]["partial_results"]))

    # B. Consolidate
    df_functional_refined = consolidate_test_suite(df_functional_raw)

    # C. Regression
    if Path(jira_normalized).exists():
        df_regression = generate_regression_tests(jira_normalized)
    else:
        df_regression = pd.DataFrame()

    # D. Merge
    print(f"\n🔗 Merging Streams:")
    print(f"   - Functional: {len(df_functional_raw)} raw -> {len(df_functional_refined)} consolidated")
    print(f"   - Regression: {len(df_regression)}")
    
    final_df = pd.concat([df_functional_refined, df_regression], ignore_index=True)

    output_path = config["paths"]["output_file"]
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(output_path, index=False)
    print(f"✅ Combined Test Suite saved to {output_path}")

    # 4. COVERAGE (UPDATED)
    existing_tests = config["paths"]["existing_tests"]
    if existing_tests and Path(existing_tests).exists():
        print(f"\n📊 Running Coverage Analysis...")
        output_with_coverage = str(output_path).replace(".csv", "_with_coverage.csv")
        
        # --- FIX: Passing the Jira Count ---
        mark_testcase_coverage_semantic(
            existing_tests, 
            output_path, 
            output_with_coverage,
            jira_count=len(df_regression) 
        )