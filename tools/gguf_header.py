"""Read GGUF tensor tables from headers only (local file or HTTP range request).

Usage:
  python tools/gguf_header.py URL_OR_PATH [URL_OR_PATH ...] [--json out.json]

Sizes come from consecutive tensor data offsets (no per-type block table needed);
the last tensor in each file is sized up to the end of the file.
Groups tensors by role so memory placement (GPU vs host) can be planned without
downloading weights.
"""
import json
import re
import struct
import sys
import urllib.request
from collections import defaultdict

GGUF_VALUE = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


class Src:
    def __init__(self, loc, chunk=8 << 20):
        self.loc, self.chunk, self.buf, self.size = loc, chunk, b"", None
        self._fill(chunk)

    def _fill(self, n):
        if self.loc.startswith("http"):
            req = urllib.request.Request(self.loc, headers={"Range": f"bytes={len(self.buf)}-{len(self.buf) + n - 1}",
                                                            "User-Agent": "gguf-header-reader"})
            with urllib.request.urlopen(req) as r:
                cr = r.headers.get("Content-Range", "")
                if "/" in cr:
                    self.size = int(cr.rsplit("/", 1)[1])
                self.buf += r.read()
        else:
            with open(self.loc, "rb") as f:
                f.seek(0, 2); self.size = f.tell(); f.seek(len(self.buf))
                self.buf += f.read(n)

    def need(self, end):
        while end > len(self.buf):
            self._fill(max(self.chunk, end - len(self.buf)))


def parse(loc):
    s = Src(loc); p = 0

    def rd(fmt):
        nonlocal p
        n = struct.calcsize(fmt); s.need(p + n)
        v = struct.unpack_from(fmt, s.buf, p); p += n
        return v[0]

    def rstr():
        nonlocal p
        n = rd("<Q"); s.need(p + n)
        v = s.buf[p:p + n].decode("utf-8", "replace"); p += n
        return v

    def rval(t):
        if t in GGUF_VALUE:
            return rd(GGUF_VALUE[t])
        if t == 8:
            return rstr()
        if t == 9:
            et, n = rd("<I"), rd("<Q")
            vals = [rval(et) for _ in range(n)]
            return vals if n <= 64 else f"<array {n}>"
        raise ValueError(f"bad gguf type {t}")

    assert s.buf[:4] == b"GGUF", "not a GGUF file"
    p = 4
    version, n_t, n_kv = rd("<I"), rd("<Q"), rd("<Q")
    kv = {}
    for _ in range(n_kv):
        k = rstr(); kv[k] = rval(rd("<I"))
    tensors = []
    for _ in range(n_t):
        name = rstr(); nd = rd("<I")
        dims = [rd("<Q") for _ in range(nd)]
        tensors.append({"name": name, "dims": dims, "type": rd("<I"), "offset": rd("<Q")})
    align = kv.get("general.alignment", 32)
    data_start = (p + align - 1) // align * align
    s_size = s.size
    order = sorted(tensors, key=lambda t: t["offset"])
    for i, t in enumerate(order):
        nxt = order[i + 1]["offset"] if i + 1 < len(order) else (s_size - data_start)
        t["bytes"] = nxt - t["offset"]
    return {"version": version, "kv": kv, "tensors": tensors, "file_bytes": s_size}


def role(name):
    if re.search(r"ffn_(gate|up|down)_exps", name):
        return "routed_experts"
    if re.search(r"ffn_(gate|up|down)_shexp|shexp", name):
        return "shared_expert"
    if name.startswith("blk.") and "ffn_gate_inp" in name:
        return "router"
    if name.startswith("blk.") and re.search(r"attn|ssm|linear|conv|delta|indexer", name):
        return "attention/linear_attn"
    if name.startswith("blk."):
        return "other_per_layer"
    if "token_embd" in name:
        return "token_embd"
    if name.startswith("output") or name == "output.weight":
        return "output_head"
    return "global:" + name.split(".")[0]


def main(argv):
    out = None
    if "--json" in argv:
        i = argv.index("--json"); out = argv[i + 1]; argv = argv[:i] + argv[i + 2:]
    groups, total, kvs = defaultdict(int), 0, {}
    per_layer = defaultdict(int)
    for loc in argv:
        g = parse(loc)
        kvs.update({k: v for k, v in g["kv"].items() if not str(v).startswith("<array")})
        for t in g["tensors"]:
            groups[role(t["name"])] += t["bytes"]; total += t["bytes"]
            m = re.match(r"blk\.(\d+)\.", t["name"])
            if m:
                per_layer[int(m.group(1))] += t["bytes"]
    gib = lambda b: round(b / 2**30, 3)  # noqa: E731
    report = {"total_GiB": gib(total), "by_role_GiB": {k: gib(v) for k, v in sorted(groups.items(), key=lambda x: -x[1])},
              "per_layer_GiB": {k: gib(v) for k, v in sorted(per_layer.items())},
              "kv": {k: v for k, v in kvs.items() if not k.startswith("tokenizer.")}}
    print(json.dumps({k: report[k] for k in ("total_GiB", "by_role_GiB")}, indent=2))
    if per_layer:
        vals = list(per_layer.values())
        print(f"layers: {len(vals)}  min {gib(min(vals))} GiB  max {gib(max(vals))} GiB")
    if out:
        with open(out, "w") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main(sys.argv[1:])
