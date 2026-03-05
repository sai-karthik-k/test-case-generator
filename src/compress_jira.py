import pandas as pd
import ollama
from tqdm import tqdm
from pathlib import Path
import yaml

def load_config():
    with open("config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def compress_jira_data():
    config = load_config()
    
    # --- Load Config Values ---
    input_csv = config["paths"]["jira_normalized"]
    output_txt = config["jira"]["summary_output_path"]
    batch_size = config["jira"]["compression_batch_size"]
    llm_model = config["models"]["llm"]
    
    # 1. Load Data
    print(f"📉 Loading Jira tickets from {input_csv}...")
    if not Path(input_csv).exists():
        print("❌ Jira normalized CSV not found.")
        return

    df = pd.read_csv(input_csv)
    df['text'] = "Ticket: " + df['summary'].fillna('') + " | Details: " + df['description'].fillna('')
    all_texts = df['text'].tolist()

    print(f"🔨 Compressing {len(all_texts)} tickets using model: {llm_model}...")

    # 2. Map Phase
    mini_summaries = []
    
    for i in tqdm(range(0, len(all_texts), batch_size)):
        batch = all_texts[i : i + batch_size]
        batch_text = "\n".join(batch)
        
        prompt = f"""
        Analyze these {len(batch)} Jira tickets.
        Identify recurrent bugs and edge cases.
        Output a concise bulleted list.
        
        DATA:
        {batch_text}
        """
        
        try:
            # Note: No format='json' here, we want text summary
            response = ollama.generate(model=llm_model, prompt=prompt)["response"]
            mini_summaries.append(response)
        except Exception as e:
            print(f"⚠️ Error processing batch {i}: {e}")

    # 3. Reduce Phase
    print("🧠 Generating Master Knowledge Base...")
    full_text = "\n".join(mini_summaries)
    
    final_prompt = f"""
    You are a QA Lead. 
    Create a "Known Issues & Risks" cheat sheet from these notes.
    Group by component. Keep it under 1500 words.
    
    NOTES:
    {full_text}
    """
    
    master_summary = ollama.generate(model=llm_model, prompt=final_prompt)["response"]
    
    Path(output_txt).parent.mkdir(parents=True, exist_ok=True)
    with open(output_txt, "w", encoding="utf-8") as f:
        f.write(master_summary)
        
    print(f"✅ Saved Master Jira Summary to {output_txt}")

if __name__ == "__main__":
    compress_jira_data()