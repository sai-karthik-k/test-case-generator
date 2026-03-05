import pandas as pd
import re
import yaml
from pathlib import Path

def load_config():
    config_path = Path(__file__).parent.parent / "config.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def clean_text(text: str) -> str:
    if not text or pd.isna(text): return ""
    text = str(text)
    text = re.sub(r'\r\n|\r', ' ', text)
    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r'\{.*?\}', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def process_jira_candidates(input_csv: str, output_csv: str):
    df = pd.read_csv(input_csv, keep_default_na=False)

    expected_col = None
    possible_names = ["Custom field (Expected Result)", "Expected Result", "Expected Results"]
    for col in df.columns:
        if col in possible_names:
            expected_col = col
            break
    
    print(f"   🔎 Expected Result Column Found: {expected_col if expected_col else 'None'}")

    rows = []
    for _, r in df.iterrows():
        summary = clean_text(r.get("Summary", ""))
        description = clean_text(r.get("Description", ""))
        expected_val = clean_text(r.get(expected_col, "")) if expected_col else ""
        
        combined_parts = [f"Summary: {summary}", f"Description: {description}"]
        if expected_val: combined_parts.append(f"Expected Result: {expected_val}")
        combined_text = " | ".join(combined_parts)

        rows.append({
            "jira_key": r.get("Issue key", ""),
            "summary": summary,
            "description": description,
            "expected_result": expected_val,
            "priority": r.get("Priority", ""),
            "issue_type": r.get("Issue Type", ""),
            "combined_text": combined_text
        })

    out_df = pd.DataFrame(rows)
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_csv, index=False, encoding="utf-8")
    print(f"   ✅ Normalized {len(out_df)} Jira tickets.")

if __name__ == "__main__":
    config = load_config()
    process_jira_candidates(config["paths"]["jira_candidates"], config["paths"]["jira_normalized"])