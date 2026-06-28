# scheduler.py
# Runs the full RAG pipeline every day at midnight
# RUN: python scheduler.py   (keep this terminal open)

import schedule
import time
import subprocess
import sys

def run_pipeline():
    print("\n" + "="*50)
    print("Running RAG pipeline...")
    print("="*50)

    scripts = [
        "01_ingestion.py",
        "02_chunker.py",
        "embedder03.py",
        "05_monitor.py",
    ]

    for script in scripts:
        print(f"\nRunning {script}...")
        result = subprocess.run(
            [sys.executable, script],
            capture_output=True,
            text=True
        )
        print(result.stdout)
        if result.returncode != 0:
            print(f"ERROR in {script}:")
            print(result.stderr)
            break
    else:
        print("\nPipeline completed successfully!")

# Schedule it to run every day at midnight
schedule.every().day.at("00:00").do(run_pipeline)

# Run once immediately so you can test it
print("Running pipeline now for initial test...")
run_pipeline()

print("\nScheduler is running. Pipeline will run again at midnight.")
print("Keep this terminal open. Press Ctrl+C to stop.")

while True:
    schedule.run_pending()
    time.sleep(60)   # check every minute