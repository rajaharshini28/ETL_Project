import os
import pandas as pd
from supabase import create_client, Client
from dotenv import load_dotenv


# ---------- Supabase Client ----------
def get_supabase_client() -> Client:
    load_dotenv()
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_KEY")

    if not url or not key:
        raise ValueError("Missing SUPABASE_URL or SUPABASE_KEY in .env")

    return create_client(url, key)


# ---------- Load to Supabase ----------
def load_to_supabase(staged_path: str, table_name: str = "iris_data", batch_size: int = 50):

    # Convert to absolute path if needed
    if not os.path.isabs(staged_path):
        base_dir = os.path.dirname(__file__)
        staged_path = os.path.abspath(os.path.join(base_dir, staged_path))

    print(f"Looking for the data file at: {staged_path}")

    if not os.path.exists(staged_path):
        print("❌ Data file not found.")
        print("Run transform_iris.py first.")
        return

    try:
        supabase = get_supabase_client()

        # Read CSV
        df = pd.read_csv(staged_path)

        
        df.rename(columns={"petal_islong": "is_petal_long"}, inplace=True)

        print(f"Columns sent to Supabase: {df.columns.tolist()}")

        total_rows = len(df)
        print(f"Loading {total_rows} rows into '{table_name}'")

        for i in range(0, total_rows, batch_size):
            batch = df.iloc[i:i + batch_size].copy()

            # Replace NaN with None for PostgreSQL
            batch = batch.where(pd.notnull(batch), None)

            records = batch.to_dict(orient="records")

            try:
                supabase.table(table_name).insert(records).execute()
                end = min(i + batch_size, total_rows)
                print(f"Inserted rows {i + 1} – {end}")
            except Exception as e:
                print(f"Error in batch {(i // batch_size) + 1}: {e}")

        print(f"Finished loading data into '{table_name}'")

    except Exception as e:
        print(f"Loading failed: {e}")


# ---------- Run Script ----------
if __name__ == "__main__":
    staged_csv_path = os.path.join("..", "data", "staged", "iris_transformed.csv")
    load_to_supabase(staged_csv_path)
