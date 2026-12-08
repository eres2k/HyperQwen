#!/usr/bin/env python3
"""Get the vLLM build with Qwen4 support as a wheel: fetch_wheel.py WORKDIR

vllm-project/vllm#71659 is not in a release yet. The official image vllm/vllm-openai:qwen4 carries a built wheel,
installed in one 252 MB layer. This downloads that layer from Docker Hub (pinned by digest, checked), unpacks the vllm
package and packs it as a wheel again. Needs no Docker. Prints the path of the wheel."""
import hashlib, json, os, shutil, subprocess, sys, tarfile, urllib.request

REPO = "vllm/vllm-openai"
LAYER = "sha256:bd5b5a3d2a3a73eb250041f821be1e681afbba9f113bd66dec26af723556d825"
WHEEL = "vllm-0.1.dev26393+gf247de72b-cp38-abi3-linux_x86_64.whl"


class NoAuth(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return urllib.request.Request(newurl)  # the CDN must not get the registry token


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return "sha256:" + h.hexdigest()


def fetch(path):
    url = f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{REPO}:pull"
    token = json.load(urllib.request.urlopen(url, timeout=60))["token"]
    req = urllib.request.Request(f"https://registry-1.docker.io/v2/{REPO}/blobs/{LAYER}", headers={"Authorization": f"Bearer {token}"})
    with urllib.request.build_opener(NoAuth).open(req, timeout=60) as r, open(path + ".part", "wb") as f:
        shutil.copyfileobj(r, f, 1 << 22)
    if sha256(path + ".part") != LAYER:
        sys.exit(f"{path}.part: wrong digest, delete it and run again")
    os.replace(path + ".part", path)


def main():
    work = os.path.abspath(sys.argv[1])
    os.makedirs(work, exist_ok=True)
    wheel, layer, src = (os.path.join(work, n) for n in (WHEEL, "vllm-wheel-layer.tar.gz", "wheel-src"))
    if not os.path.exists(wheel):
        if not os.path.exists(layer) or sha256(layer) != LAYER:
            print(f"downloading the vLLM layer of {REPO}:qwen4 (252 MB)", file=sys.stderr)
            fetch(layer)
        shutil.rmtree(src, ignore_errors=True)
        with tarfile.open(layer) as t:
            for m in t:
                head, sep, rest = m.name.partition("/dist-packages/")
                if sep and rest.startswith("vllm") and "__pycache__" not in rest and not rest.endswith(("/INSTALLER", "/REQUESTED", "/direct_url.json", "/RECORD")):
                    m.name = rest
                    t.extract(m, src, filter="data")
        subprocess.run([sys.executable, "-m", "wheel", "pack", src, "-d", work], check=True, stdout=sys.stderr)
        shutil.rmtree(src)
    print(wheel)


main()
