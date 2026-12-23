# -*- coding: utf-8 -*-
"""
Downloads LOL-v1 dataset from the official Google Drive link in Multinex README.md
(file id: 1vhJg75hIpYvsmryyaxdygAWeHuiY_HWu) with automatic HTTP Range resume & retries.
"""
import os
import re
import time
import requests
from tqdm import tqdm

FILE_ID = "1vhJg75hIpYvsmryyaxdygAWeHuiY_HWu"
OUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "LOLv1.zip")


def download_gdrive_resumable(file_id: str, dest: str, max_retries: int = 8):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    session = requests.Session()
    url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"

    for attempt in range(1, max_retries + 1):
        existing = os.path.getsize(dest) if os.path.exists(dest) else 0
        headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
        try:
            print(f"[Attempt {attempt}/{max_retries}] Connecting (resume offset: {existing:,} bytes)...")
            resp = session.get(url, headers=headers, stream=True, timeout=30)

            if resp.status_code == 416:
                print("File already completely downloaded!")
                return

            content_type = resp.headers.get("Content-Type", "")
            if "text/html" in content_type:
                html = resp.text
                uuid_match = re.search(r'name="uuid"\s+value="([^"]+)"', html)
                confirm_match = re.search(r'name="confirm"\s+value="([^"]+)"', html)
                params = {"id": file_id, "export": "download", "confirm": confirm_match.group(1) if confirm_match else "t"}
                if uuid_match:
                    params["uuid"] = uuid_match.group(1)
                resp = session.get("https://drive.usercontent.google.com/download", params=params, headers=headers, stream=True, timeout=30)

            resp.raise_for_status()

            is_partial = (resp.status_code == 206 and existing > 0)
            mode = "ab" if is_partial else "wb"
            chunk_len = int(resp.headers.get("Content-Length", 0))
            total = (existing + chunk_len) if is_partial else chunk_len
            initial = existing if is_partial else 0

            with open(dest, mode) as f, tqdm(total=total, initial=initial, unit="B", unit_scale=True, unit_divisor=1024) as bar:
                for chunk in resp.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        f.write(chunk)
                        bar.update(len(chunk))

            final_size = os.path.getsize(dest)
            if total == 0 or final_size >= total:
                print(f"Download complete! Final size: {final_size / (1024 * 1024):.2f} MB")
                return
        except Exception as e:
            print(f"[Warn] Interrupted ({e}), retrying in 2s...")
            time.sleep(2)

    raise RuntimeError("Exceeded max_retries while downloading LOLv1.zip")


if __name__ == "__main__":
    download_gdrive_resumable(FILE_ID, OUT_PATH)
