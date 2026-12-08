"""
EdgePlantAI - Extract Latest Compressed Model Utility
Automatically finds and unpacks the most recently compressed model package.
"""
import os
import sys
import glob
import zipfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "backend" / "storage" / "processed"

def main():
    target_dir = sys.argv[1] if len(sys.argv) > 1 else "latest_compressed_model"
    out_path = Path(target_dir).resolve()

    pattern = str(PROCESSED_DIR / "*" / "compressed_*.zip")
    zips = glob.glob(pattern)

    if not zips:
        print("[Error] No compressed models found in backend storage yet.")
        print("Please upload and compress a model in the web studio first.")
        sys.exit(1)

    # Sort by modification time to get the newest compressed model
    zips.sort(key=lambda x: -os.path.getmtime(x))
    latest_zip = Path(zips[0])

    print("=" * 65)
    print("  EdgePlantAI – Extracting Latest Compressed Package")
    print("=" * 65)
    print(f"Source Package: {latest_zip.name}")
    print(f"Destination   : {out_path}")
    print("-" * 65)

    with zipfile.ZipFile(latest_zip, "r") as z:
        z.extractall(out_path)
        contents = z.namelist()

    print(f"[Success] Extracted {len(contents)} files into '{out_path.name}'.")
    print("\nTo run your compressed model:")
    print(f"  cd \"{out_path}\"")
    print("  .\\run.bat")
    print("=" * 65)

if __name__ == "__main__":
    main()

