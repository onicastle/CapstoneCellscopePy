"""Build static/cellscope.wasm from wasm/cellscope.c.

clang (wasm32 target) compiles the C to a relocatable object. No wasm-ld is
needed because the kernels are freestanding: no function imports and no static
data, so function indices are already final. This script rewrites the object
into a standalone module: it replaces the imports with a defined memory and a
defined __stack_pointer global, and exports every public function.
"""
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "cellscope.c")
OUT = os.path.join(HERE, "..", "static", "cellscope.wasm")
STACK_TOP = 65536  # shadow stack occupies [0, 64 KiB); the JS arena starts after it


def find_clang():
    for cand in (os.environ.get("CLANG"), shutil.which("clang"), "/usr/local/opt/llvm/bin/clang",
                 "/opt/homebrew/opt/llvm/bin/clang"):
        if cand and os.path.exists(cand):
            out = subprocess.run([cand, "--print-targets"], capture_output=True, text=True).stdout
            if "wasm32" in out:
                return cand
    sys.exit("No clang with the wasm32 target found (set CLANG=/path/to/clang).")


def uleb(n):
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def read_uleb(buf, pos):
    result = shift = 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not b & 0x80:
            return result, pos
        shift += 7


def sections(data):
    pos = 8
    while pos < len(data):
        sid = data[pos]
        size, p = read_uleb(data, pos + 1)
        yield sid, data[p:p + size]
        pos = p + size


def exported_functions(linking):
    pos = 0
    _, pos = read_uleb(linking, pos)  # version
    while pos < len(linking):
        sub = linking[pos]
        size, p = read_uleb(linking, pos + 1)
        body = linking[p:p + size]
        pos = p + size
        if sub != 8:
            continue
        count, q = read_uleb(body, 0)
        found = []
        for _ in range(count):
            kind = body[q]
            flags, q = read_uleb(body, q + 1)
            if kind == 0:  # function
                idx, q = read_uleb(body, q)
                undefined = flags & 0x10
                if not undefined:
                    n, q = read_uleb(body, q)
                    name = body[q:q + n].decode()
                    q += n
                    if not flags & 0x02:  # not local
                        found.append((name, idx))
            elif kind == 1:  # data
                n, q = read_uleb(body, q)
                q += n
                if not flags & 0x10:
                    _, q = read_uleb(body, q)
                    _, q = read_uleb(body, q)
                    _, q = read_uleb(body, q)
            elif kind == 2:  # global
                idx, q = read_uleb(body, q)
                if not flags & 0x10:
                    n, q = read_uleb(body, q)
                    q += n
            else:
                sys.exit(f"unsupported symbol kind {kind}")
        return found
    return []


def section(sid, payload):
    return bytes([sid]) + uleb(len(payload)) + payload


def main():
    clang = find_clang()
    with tempfile.TemporaryDirectory() as tmp:
        obj = os.path.join(tmp, "cellscope.o")
        subprocess.run([clang, "--target=wasm32", "-O3", "-ffreestanding", "-nostdlib", "-fno-builtin",
                        "-fno-math-errno", "-mbulk-memory", "-c", SRC, "-o", obj], check=True)
        data = open(obj, "rb").read()
    secs = {sid: payload for sid, payload in sections(data) if sid != 0}
    custom = [payload for sid, payload in sections(data) if sid == 0]
    linking = next(c for c in custom if c[1:1 + c[0]] == b"linking")
    linking = linking[1 + linking[0]:]
    imports = secs[2]
    count, p = read_uleb(imports, 0)
    for _ in range(count):  # only memory + __stack_pointer imports are permitted
        for _ in range(2):
            n, p = read_uleb(imports, p)
            name = imports[p:p + n]
            p += n
        kind = imports[p]
        if kind == 0:
            sys.exit("object imports a function; kernels must stay freestanding")
        if kind == 2:  # memory limits
            flag, p = read_uleb(imports, p + 1)
            _, p = read_uleb(imports, p)
            if flag & 1:
                _, p = read_uleb(imports, p)
        elif kind == 3:  # global type
            p += 3
        else:
            sys.exit("unexpected import kind")
    exports = exported_functions(linking)
    export_payload = uleb(len(exports) + 1)
    export_payload += uleb(6) + b"memory" + b"\x02" + uleb(0)
    for name, idx in exports:
        export_payload += uleb(len(name)) + name.encode() + b"\x00" + uleb(idx)
    memory = uleb(1) + b"\x00" + uleb(2)  # one memory, min 2 pages
    glob = uleb(1) + b"\x7f\x01" + b"\x41" + bytes([0x80, 0x80, 0x04]) + b"\x0b"  # i32 mut = 65536
    assert STACK_TOP == 65536
    out = b"\x00asm\x01\x00\x00\x00"
    out += section(1, secs[1]) + section(3, secs[3]) + section(5, memory) + section(6, glob)
    out += section(7, export_payload) + section(10, secs[10])
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "wb") as f:
        f.write(out)
    print(f"wrote {os.path.normpath(OUT)} ({len(out)} bytes), exports: {', '.join(n for n, _ in exports)}")


if __name__ == "__main__":
    main()
