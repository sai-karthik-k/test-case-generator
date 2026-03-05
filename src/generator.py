import ollama
from ollama import Client
import pandas as pd
from typing import List
import yaml
from pathlib import Path
import json
import re
import os

# -------------------------------------------------
# UTILS
# -------------------------------------------------
def load_config():
    with open("config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def get_progress_file(stream_name: str) -> Path:
    return Path(f"output/progress_{stream_name}.txt")

def load_last_batch_index(stream_name: str) -> int:
    p_file = get_progress_file(stream_name)
    if p_file.exists():
        try: return int(p_file.read_text().strip())
        except: return 0
    return 0

def save_batch_progress(stream_name: str, batch_idx: int):
    get_progress_file(stream_name).parent.mkdir(parents=True, exist_ok=True)
    get_progress_file(stream_name).write_text(str(batch_idx))

def parse_json_garbage_collection(text: str):
    try: return json.loads(text)
    except: pass
    try:
        match = re.search(r'\[.*\]', text, re.DOTALL)
        if match: return json.loads(match.group())
    except: pass
    try:
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match: return [json.loads(match.group())]
    except: pass
    return None

def normalize_keys(case: dict) -> dict:
    key_map = {
        "title": "Title", "test case": "Title", "testcase": "Title", 
        "name": "Title", "summary": "Title", "test title": "Title",
        "steps": "Steps", "procedure": "Steps", "actions": "Steps", "test steps": "Steps",
        "expected result": "Expected Result", "expected": "Expected Result", 
        "outcome": "Expected Result", "expected outcome": "Expected Result",
        "type": "Type", "priority": "Priority", "section": "Section"
    }
    return {key_map.get(k.lower(), k): v for k, v in case.items()}

# -------------------------------------------------
# HELPER: Run LLM & Parse (Now with Timeout Protection)
# -------------------------------------------------
def _run_llm_batch(model, prompt, final_df, seen_titles, columns, log_msg):
    print(f"   ⏳ Processing {log_msg}...", end=" ", flush=True)
    
    try:
        # 1. Initialize custom client with a timeout
        client = Client(host='http://localhost:11434', timeout=1800.0)
        
        # 2. Call generate using the client
        response = client.generate(
            model=model, 
            prompt=prompt, 
            format='json', 
            options={"temperature": 0.0, "num_ctx": 4096}
        )["response"]
        
        parsed = parse_json_garbage_collection(response)
        
        if parsed:
            if isinstance(parsed, dict):
                first_key = next(iter(parsed))
                if isinstance(parsed[first_key], list):
                    parsed = parsed[first_key]
                else:
                    parsed = [parsed]

            new_rows = []
            keys_found = set()
            
            for case in parsed:
                if not isinstance(case, dict): continue
                keys_found.update(case.keys())
                case = normalize_keys(case)
                title = str(case.get("Title", "")).strip()
                
                if title and title.lower() not in seen_titles:
                    row = {col: case.get(col, "") for col in columns}
                    new_rows.append(row)
                    seen_titles.add(title.lower())
            
            if new_rows:
                new_df = pd.DataFrame(new_rows)
                for _, row in new_df.iterrows():
                    final_df.loc[len(final_df)] = row
                print(f"✅ Saved {len(new_rows)} cases.")
            else:
                 print(f"⚪ No unique cases.")
        else:
            print(f"⚪ Invalid JSON.")
            
    except Exception as e:
        # 3. If the timeout triggers, it gets caught here. 
        # The script prints the error and safely continues to the next batch.
        print(f"❌ Error: {e} (Batch skipped)")

# -------------------------------------------------
# STREAM A: FUNCTIONAL GENERATOR
# -------------------------------------------------
def generate_functional_tests(query: str, all_chunks: List[str], partial_csv_path: Path) -> pd.DataFrame:
    config = load_config()
    llm_model = config["models"]["llm"]
    batch_size = config["generation"]["batch_size"]
    columns = config["generation"]["testrail_columns"]
    
    start_batch = load_last_batch_index("functional")
    
    if start_batch > 0 and partial_csv_path.exists():
        print(f"\n🔄 RESUMING Functional Stream from Batch {start_batch + 1}...")
        final_df = pd.read_csv(partial_csv_path)
        seen_titles = set(final_df['Title'].str.lower().dropna().tolist())
    else:
        print(f"\n📘 [Stream A] Generating FUNCTIONAL tests from {len(all_chunks)} manual chunks...")
        final_df = pd.DataFrame(columns=columns)
        seen_titles = set()

    total_batches = (len(all_chunks) - 1) // batch_size + 1
    
    for i in range(start_batch, total_batches):
        batch = all_chunks[i*batch_size : (i+1)*batch_size]
        batch_text = "\n\n".join(batch)
        
        prompt = f"""
        You are a Senior QA Engineer.
        Generate FUNCTIONAL Test Cases based on this documentation.
        DOCUMENTATION BATCH:
        {batch_text}
        TASK:
        1. Analyze for features related to: "{query}".
        2. Create Positive and Negative test cases.
        3. STRICTLY return a JSON Object with a "tests" key.
        SCHEMA:
        {{
          "tests": [
            {{
              "Title": "Verify [Feature]...",
              "Type": "Functional",
              "Priority": "High",
              "Steps": "1. Step one...",
              "Expected Result": "Result..."
            }}
          ]
        }}
        """
        _run_llm_batch(llm_model, prompt, final_df, seen_titles, columns, f"Batch {i+1}/{total_batches}")
        
        partial_csv_path.parent.mkdir(parents=True, exist_ok=True)
        final_df.to_csv(partial_csv_path, index=False)
        save_batch_progress("functional", i + 1)

    return final_df

# -------------------------------------------------
# STREAM B: REGRESSION GENERATOR (Optimized Payload)
# -------------------------------------------------
from pathlib import Path
import pandas as pd

def generate_regression_tests(jira_csv_path: str) -> pd.DataFrame:
    config = load_config()
    llm_model = config["models"]["llm"]
    columns = config["generation"]["testrail_columns"]
    resume_csv = Path("output/partial_regression.csv")
    
    if not Path(jira_csv_path).exists():
        print("⚠️ No Jira CSV found. Skipping regression stream.")
        return pd.DataFrame(columns=columns)

    df_jira = pd.read_csv(jira_csv_path)
    processed_tickets = []
    
    # 1. Prepare Data (Optimized for minimal token usage)
    for _, row in df_jira.iterrows():
        # Aggressively truncate the description. 800-1000 characters is usually 
        # enough to capture the core issue without overloading the context window.
        desc = str(row.get('description', ''))[:800] 
        
        # Keep strictly to Key, Summary, and short Description
        text = f"ID: {row['jira_key']}\nSummary: {row['summary']}\nDescription: {desc}"
        
        processed_tickets.append((row['jira_key'], text))
    
    # 2. Setup Batching
    start_batch = load_last_batch_index("regression")
    if start_batch > 0 and resume_csv.exists():
        print(f"\n🔄 RESUMING Regression Stream from Batch {start_batch + 1}...")
        final_df = pd.read_csv(resume_csv)
        seen_titles = set(final_df['Title'].str.lower().dropna().tolist())
    else:
        print("\n🐞 [Stream B] Generating REGRESSION tests (Consolidated)...")
        final_df = pd.DataFrame(columns=columns)
        seen_titles = set()
    
    jira_batch_size = 5
    total_batches = (len(processed_tickets) - 1) // jira_batch_size + 1

    for i in range(start_batch, total_batches):
        batch_items = processed_tickets[i*jira_batch_size : (i+1)*jira_batch_size]
        batch_ids = [item[0] for item in batch_items]
        batch_texts = [item[1] for item in batch_items]
        
        batch_text = "\n\n".join(batch_texts)
        ids_str = ", ".join(batch_ids)
        
        # 3. PROMPT
        prompt = f"""
        You are a QA Architect.
        I have a list of resolved bugs. Your goal is to create a Regression Suite.
        
        INPUT BUGS:
        {batch_text}
        
        INSTRUCTIONS:
        1. **Consolidate IF Possible:** Group bugs ONLY IF they clearly affect the exact same feature or component. Write one comprehensive test case for that shared feature.
        2. **Fallback (Independent Tests):** If the bugs in this batch are completely unrelated to each other, DO NOT force them together. Write a separate, independent test case for EACH individual bug.
        3. **Title:** Use natural language (e.g., "Verify Bin Sorting Logic"). DO NOT include Jira IDs in the Title.
        4. **Steps:** Ensure steps explicitly cover the failure points and workflows mentioned in the bugs.
        5. **Preconditions:** Explicitly list the Jira IDs covered in that specific test case (e.g., "Covers: BUG-123, BUG-456").
        6. **Strict JSON Output:** Output ONLY valid JSON matching the schema below. Do not include any introductory text, explanations, apologies, or markdown outside of the JSON block.
        
        SCHEMA: 
        {{
          "tests": [
            {{
                "Title": "Verify [Feature Name] stability", 
                "Type": "Regression", 
                "Preconditions": "Covers bugs: [List Jira IDs covered by this test]",
                "Steps": "1. [Step to provoke bug A]... 2. [Step to provoke bug B]...", 
                "Expected Result": "System handles workflows correctly without issues..."
            }},
            {{
                "Title": "Verify [Different Feature] stability", 
                "Type": "Regression", 
                "Preconditions": "Covers bugs: [List Jira IDs covered]",
                "Steps": "1. [Step to provoke bug C]...", 
                "Expected Result": "System processes input correctly..."
            }}
          ]
        }}
        """
        _run_llm_batch(llm_model, prompt, final_df, seen_titles, columns, f"Batch {i+1}/{total_batches} [{ids_str}]")
        
        resume_csv.parent.mkdir(parents=True, exist_ok=True)
        final_df.to_csv(resume_csv, index=False)
        save_batch_progress("regression", i + 1)

    return final_df

# -------------------------------------------------
# STREAM C: CONSOLIDATOR (Aggressive Deduplication)
# -------------------------------------------------
def consolidate_test_suite(df_raw: pd.DataFrame) -> pd.DataFrame:
    if df_raw.empty: return df_raw

    config = load_config()
    llm_model = config["models"]["llm"]
    columns = config["generation"]["testrail_columns"]
    resume_csv = Path("output/partial_consolidated.csv")
    
    start_batch = load_last_batch_index("consolidate")
    raw_cases = df_raw.to_dict(orient="records")
    
    # --- UPDATED: Increased Chunk Size for Context ---
    chunk_size = 30 
    total_chunks = (len(raw_cases) - 1) // chunk_size + 1
    
    if start_batch > 0 and resume_csv.exists():
        print(f"\n🔄 RESUMING Consolidation from Batch {start_batch + 1}...")
        consolidated_df = pd.read_csv(resume_csv)
        seen_titles = set(consolidated_df['Title'].str.lower().dropna().tolist())
    else:
        print(f"\n🌪️  [Stream C] Consolidating {len(df_raw)} raw test cases...")
        consolidated_df = pd.DataFrame(columns=columns)
        seen_titles = set()
    
    for i in range(start_batch, total_chunks):
        chunk = raw_cases[i*chunk_size : (i+1)*chunk_size]
        
        input_text = ""
        for idx, c in enumerate(chunk):
            input_text += f"\n[Test {idx+1}] Title: {c.get('Title')}\n   Steps: {c.get('Steps')}\n"

        # --- UPDATED: Aggressive Prompt ---
        prompt = f"""
        You are a QA Lead auditing a test suite. 
        Your goal is to REDUCE the number of test cases by merging granular tests into logical workflows.
        
        INPUT LIST ({len(chunk)} tests):
        {input_text}
        
        INSTRUCTIONS:
        1. Identify "Atomic" tests (e.g., "Check Play", "Check Stop") and MERGE them into one "Workflow" test.
        2. Identify duplicates and keep only one.
        3. The output list MUST be shorter than the input list.
        
        SCHEMA: 
        {{
          "tests": [
            {{
                "Title": "Verify [Workflow Name]...", 
                "Type": "Functional", 
                "Steps": "1. [Merged Step A]... 2. [Merged Step B]...", 
                "Expected Result": "All controls function as expected..."
            }}
          ]
        }}
        """
        _run_llm_batch(llm_model, prompt, consolidated_df, seen_titles, columns, f"Group {i+1}/{total_chunks}")
        
        resume_csv.parent.mkdir(parents=True, exist_ok=True)
        consolidated_df.to_csv(resume_csv, index=False)
        save_batch_progress("consolidate", i + 1)
        
    return consolidated_df