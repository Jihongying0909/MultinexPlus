# -*- coding: utf-8 -*-
"""
Prepares `pretrained_weights/vgg19_features16.pth` (~7.1 MB) so VGGPerceptualLoss
in HybridLoss / EnhancedHybridLoss runs 100% OFFLINE on GPU servers without
downloading the 548 MB full VGG19 classifier checkpoint at training time.
"""
import io
import os
import pickle
import zipfile
import requests
import torch
import torchvision.models as models
from tqdm import tqdm

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_FILE = os.path.join(ROOT, "pretrained_weights", "vgg19_features16.pth")
VGG19_URL = models.VGG19_Weights.IMAGENET1K_V1.url


class HTTPRangeReader(io.RawIOBase):
    def __init__(self, url: str, session: requests.Session):
        self.url = url
        self.session = session
        r = session.get(url, headers={"Range": "bytes=0-0"}, timeout=20)
        r.raise_for_status()
        cr = r.headers.get("Content-Range", "")
        self.size = int(cr.split("/")[-1]) if "/" in cr else int(r.headers["Content-Length"])
        self.pos = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        if self.pos >= self.size:
            return b""
        end = (self.size - 1) if (n < 0 or self.pos + n > self.size) else (self.pos + n - 1)
        r = self.session.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=30)
        r.raise_for_status()
        data = r.content
        self.pos += len(data)
        return data


def load_zip_selective(url: str, session: requests.Session):
    """Reads ONLY conv feature tensors (<= 2.5M floats) from remote PyTorch ZIP, skipping 410MB FC layers!"""
    reader = HTTPRangeReader(url, session)
    with zipfile.ZipFile(reader, "r") as zf:
        names = zf.namelist()
        pkl_name = [n for n in names if n.endswith("data.pkl")][0]
        prefix = pkl_name[:-len("data.pkl")]
        storages = {}

        class SelectiveUnpickler(pickle.Unpickler):
            def persistent_load(self, pid):
                # pid = ('storage', storage_cls, key, location, numel)
                _, storage_cls, key, _, numel = pid
                if key not in storages:
                    # In features[:16], largest conv weight is 256*256*3*3 = 589,824 floats.
                    # Skip reading giant classifier FC weights (e.g. 25088*4096 = 102,760,448 floats)!
                    if numel <= 1_000_000:
                        raw = zf.read(f"{prefix}data/{key}")
                        t = torch.frombuffer(bytearray(raw), dtype=torch.float32)
                        storages[key] = t.untyped_storage()
                    else:
                        storages[key] = torch.UntypedStorage(0)
                return torch.TypedStorage(wrap_storage=storages[key], dtype=torch.float32, _internal=True)

        # Monkeypatch rebuild_tensor_v2 safety for skipped dummy storages
        orig_rebuild = torch._utils._rebuild_tensor_v2
        def safe_rebuild(storage, storage_offset, size, stride, requires_grad, backward_hooks, metadata=None):
            if storage.size() == 0 and sum(size) > 0:
                return torch.empty(0)
            return orig_rebuild(storage, storage_offset, size, stride, requires_grad, backward_hooks)

        torch._utils._rebuild_tensor_v2 = safe_rebuild
        try:
            state = SelectiveUnpickler(io.BytesIO(zf.read(pkl_name))).load()
        finally:
            torch._utils._rebuild_tensor_v2 = orig_rebuild
        return state


def main():
    if os.path.isfile(OUT_FILE) and os.path.getsize(OUT_FILE) > 1_000_000:
        print(f"Already exists: {OUT_FILE} ({os.path.getsize(OUT_FILE)/(1024*1024):.2f} MB)")
        return

    session = requests.Session()
    r_magic = session.get(VGG19_URL, headers={"Range": "bytes=0-3"}, timeout=20)
    magic = r_magic.content

    state = None
    if magic == b"PK\x03\x04":
        try:
            print("Extracting VGG19 features[:16] via selective HTTP Range (~7 MB instead of 548 MB)...")
            state = load_zip_selective(VGG19_URL, session)
        except Exception as e:
            print(f"Selective zip fallback ({e}), streaming full archive...")

    if state is None:
        tmp_full = os.path.join(ROOT, ".torch_cache", "vgg19_tmp.pth")
        os.makedirs(os.path.dirname(tmp_full), exist_ok=True)
        for attempt in range(1, 8):
            try:
                existing = os.path.getsize(tmp_full) if os.path.exists(tmp_full) else 0
                headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
                resp = session.get(VGG19_URL, headers=headers, stream=True, timeout=30)
                if resp.status_code != 416:
                    resp.raise_for_status()
                    is_partial = (resp.status_code == 206 and existing > 0)
                    total = (existing if is_partial else 0) + int(resp.headers.get("Content-Length", 0))
                    with open(tmp_full, "ab" if is_partial else "wb") as f, tqdm(
                        total=total, initial=(existing if is_partial else 0), unit="B", unit_scale=True, unit_divisor=1024
                    ) as bar:
                        for chunk in resp.iter_content(chunk_size=256 * 1024):
                            if chunk:
                                f.write(chunk)
                                bar.update(len(chunk))
                break
            except Exception as e:
                print(f"[Warn] Resume attempt {attempt} interrupted ({e}), retrying...")
        state = torch.load(tmp_full, map_location="cpu")
        os.remove(tmp_full)

    feat16 = models.vgg19(weights=None).features[:16]
    sub_state = {
        k.replace("features.", "", 1): v
        for k, v in state.items()
        if k.startswith("features.") and int(k.split(".")[1]) < 16 and v.numel() > 0
    }
    feat16.load_state_dict(sub_state, strict=True)
    torch.save(feat16.state_dict(), OUT_FILE)
    print(f"Saved offline VGG19 features[:16] to {OUT_FILE} ({os.path.getsize(OUT_FILE)/(1024*1024):.2f} MB)!")


if __name__ == "__main__":
    main()
