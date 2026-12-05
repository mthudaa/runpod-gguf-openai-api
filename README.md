# RunPod GGUF OpenAI API

Deploy Hugging Face GGUF models on a RunPod GPU Pod with `llama.cpp`. The Pod serves an OpenAI-compatible API for OpenCode, the OpenAI SDK, and `curl`.

**Default:** [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), using the [official llama.cpp GGUF conversion](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF), Q4_K_M. Other compatible Hugging Face GGUF repositories are supported. The official Qwen repo contains Transformers weights; this script downloads the GGUF conversion required by llama.cpp.

## Requirements

- RunPod GPU Pod with NVIDIA runtime, SSH access, and disk space for the model and runtime.
- Exposed `8000/http` port for the public proxy, or SSH access for a private tunnel.
- A GGUF model supported by the selected `llama.cpp` release. This script does not convert safetensors.
- For gated Hugging Face models, a token with repository access.

Mount a RunPod Network Volume at `/workspace` if model files must persist beyond the Pod's container disk lifecycle. Storage persistence and Pod billing are controlled by RunPod.

## Quick start

Copy the setup script to the Pod over SSH:

```bash
./push_runpod_script.sh <SSH_HOST> <SSH_PORT> [SSH_KEY]
```

Or copy `setup_runpod_gguf.sh` to `/workspace` using another method. Then run in the Pod terminal:

```bash
chmod +x /workspace/setup_runpod_gguf.sh
/workspace/setup_runpod_gguf.sh setup
```

Defaults: Qwen4-35B-A3B Q4_K_M, its Q8_0 multimodal projector, 262144-token context, and API port 8000. Qwen4 supports up to a 1M-token context, but the script defaults to 256K to reduce memory use. Actual memory use depends on context, concurrency, quantization, and GPU; reduce `CTX_SIZE` if needed.

Each user gets their own random API key when they run setup; it is stored inside their Pod at `/workspace/llama-api-key` with restrictive permissions. The key is not printed during setup. To retrieve it, open the Pod's **Web terminal** in RunPod and run:

```bash
cat /workspace/llama-api-key
```

Alternatively, from your PC, use the SSH host and port shown under **Connect → SSH over exposed TCP**:

```bash
ssh -i ~/.ssh/id_ed25519 -p <SSH_PORT> root@<SSH_HOST> 'cat /workspace/llama-api-key'
```

Copy the resulting value into the client as its API key, or export it in the shell that starts the client with `export LLAMA_API_KEY="<paste-key-here>"`. Never put the key in a URL, share it, or commit it. Restarting the server keeps the existing key as long as the file remains on the Pod's workspace volume.

## Use another Hugging Face GGUF

```bash
HF_REPO="owner/repository-GGUF" \
HF_MODEL_FILE="model-Q4_K_M.gguf" \
MODEL_ALIAS="my-model" \
CTX_SIZE=32768 \
/workspace/setup_runpod_gguf.sh setup
```

For split GGUF models, set the first shard as `HF_MODEL_FILE` and list the rest in `HF_EXTRA_FILES`:

```bash
HF_REPO="owner/repository-GGUF" \
HF_MODEL_FILE="model-00001-of-00002.gguf" \
HF_EXTRA_FILES="model-00002-of-00002.gguf" \
/workspace/setup_runpod_gguf.sh setup
```

For multimodal models set `HF_MMPROJ_FILE`; use `HF_MMPROJ_FILE=none` for text-only models when needed. For gated repos, export `HF_TOKEN` before setup. `HF_REVISION` can pin a branch, tag, or commit. The script auto-selects files for Qwen4, Qwen3.8, and legacy Inkling repos; other repos need `HF_MODEL_FILE`.

```bash
/workspace/setup_runpod_gguf.sh --help
```

## API access

With `PUBLIC_HTTP=1` (default), expose port `8000/http`. RunPod proxy URLs follow this pattern:

```text
https://<POD_ID>-8000.proxy.runpod.net/v1
```

Send the API key as a Bearer token:

```bash
export BASE_URL="https://<POD_ID>-8000.proxy.runpod.net/v1"
export LLAMA_API_KEY="<retrieve-over-SSH>"

curl "$BASE_URL/models" -H "Authorization: Bearer $LLAMA_API_KEY"
curl "$BASE_URL/chat/completions" \
  -H "Authorization: Bearer $LLAMA_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Hello"}],"max_tokens":256}'
```

OpenAI Python SDK:

```python
import os
from openai import OpenAI

client = OpenAI(base_url=os.environ["BASE_URL"], api_key=os.environ["LLAMA_API_KEY"])
response = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{"role": "user", "content": "Hello"}],
    max_tokens=128,
)
print(response.choices[0].message.content)
```

The public proxy is internet-accessible. Protect the API key and stop the Pod when unused. For SSH-only access, start with `PUBLIC_HTTP=0` and create a tunnel from your PC:

```bash
ssh -N -L 18000:127.0.0.1:8000 -i ~/.ssh/id_ed25519 -p <SSH_PORT> root@<SSH_HOST>
```

Use `http://127.0.0.1:18000/v1` as the base URL while the tunnel runs.

## OpenCode

Copy `opencode.example.json` into your OpenCode config. Replace `<POD_ID>` and set `LLAMA_API_KEY` in OpenCode's environment. The example alias is `qwen4-35b-a3b`; update `modelID` and model selection when using a different `MODEL_ALIAS`.

Qwen4 accepts reasoning effort `off`, `low`, `high`, or `xhigh`; the example defaults to `xhigh`. Other models may differ.

### Multiple simultaneous users

`PARALLEL` sets the number of inference slots; the default is `1`. The configured context pool is shared across slots, so with `CTX_SIZE=262144`, three slots get about 87K tokens each and five slots about 52K each. For a starting point of roughly 64K context per user, use three slots with `CTX_SIZE=196608`; for five users, use `CTX_SIZE=327680`:

```bash
PARALLEL=3 CTX_SIZE=196608 /workspace/setup_runpod_gguf.sh setup
# or, for five simultaneous requests:
PARALLEL=5 CTX_SIZE=327680 /workspace/setup_runpod_gguf.sh setup
```

These are starting settings, not a VRAM guarantee. More slots share GPU compute and KV-cache memory, so generation can slow down or fail if memory runs out. Begin with three slots, monitor Pod VRAM and server logs under concurrent requests, then try five. Set OpenCode's `limit.context` to the per-slot context (about 65536 for these examples). Keep using `PARALLEL` and `CTX_SIZE` when running `start` so the server restarts with the same settings.

## Server commands and options

```bash
/workspace/setup_runpod_gguf.sh status
/workspace/setup_runpod_gguf.sh stop
/workspace/setup_runpod_gguf.sh start
```

When restarting a non-default model, provide the same model environment variables used during setup. Important variables include `HF_REPO`, `HF_MODEL_FILE`, `HF_EXTRA_FILES`, `HF_MMPROJ_FILE`, `HF_REVISION`, `MODEL_ALIAS`, `QUANT`, `CTX_SIZE`, `UBATCH_SIZE`, `PORT`, `HOST`, `PUBLIC_HTTP`, `WORKSPACE`, and `LLAMA_VERSION`. Run `--help` for defaults.

## License and model terms

Repository scripts and documentation are MIT licensed. Model files, Hugging Face repositories, RunPod, CUDA, and llama.cpp have separate terms; review them before use or redistribution.

---

# Bahasa Indonesia

Deploy model GGUF Hugging Face di RunPod GPU Pod dengan `llama.cpp`. Pod menyediakan API kompatibel OpenAI untuk OpenCode, OpenAI SDK, dan `curl`.

**Default:** [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), menggunakan [konversi GGUF resmi untuk llama.cpp](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF), quant Q4_K_M. Repo Hugging Face lain yang berisi GGUF kompatibel juga didukung. Repo resmi Qwen berisi bobot Transformers; skrip ini mengunduh konversi GGUF yang dibutuhkan llama.cpp.

## Persyaratan dan instalasi

- RunPod GPU Pod dengan NVIDIA runtime, SSH, serta ruang disk yang cukup.
- Ekspos port `8000/http` untuk proxy publik atau gunakan SSH tunnel untuk akses privat.
- Model harus berformat GGUF dan didukung oleh versi `llama.cpp`; skrip tidak mengonversi safetensors.
- Untuk repo gated, gunakan token Hugging Face dengan akses ke repo.

Pasang Network Volume di `/workspace` jika file model harus tetap ada melampaui siklus container disk Pod. Persistensi dan biaya storage/Pod mengikuti pengaturan RunPod.

Salin skrip menggunakan SSH:

```bash
./push_runpod_script.sh <SSH_HOST> <SSH_PORT> [SSH_KEY]
```

Atau salin `setup_runpod_gguf.sh` ke `/workspace`, lalu jalankan di terminal Pod:

```bash
chmod +x /workspace/setup_runpod_gguf.sh
/workspace/setup_runpod_gguf.sh setup
```

Default-nya Qwen4-35B-A3B Q4_K_M beserta projector multimodal Q8_0, context 262144 token, dan API port 8000. Qwen4 mendukung context hingga 1 juta token, tetapi default skrip 256K untuk mengurangi kebutuhan memori. Pemakaian sebenarnya bergantung pada context, concurrency, quantization, dan GPU; turunkan `CTX_SIZE` bila perlu.

Setiap pengguna mendapat API key acak miliknya sendiri saat menjalankan setup. Key disimpan di Pod pada `/workspace/llama-api-key` dengan izin terbatas dan tidak dicetak. Untuk mengambilnya, buka **Web terminal** Pod di RunPod lalu jalankan:

```bash
cat /workspace/llama-api-key
```

Atau dari PC, gunakan host dan port pada **Connect → SSH over exposed TCP**:

```bash
ssh -i ~/.ssh/id_ed25519 -p <SSH_PORT> root@<SSH_HOST> 'cat /workspace/llama-api-key'
```

Masukkan nilai yang muncul ke client sebagai API key, atau set `LLAMA_API_KEY` di terminal tempat client dijalankan. Jangan taruh key di URL, bagikan, atau commit. Restart server mempertahankan key selama file masih ada di workspace Pod.

## Mengganti model

Set `HF_REPO` dan `HF_MODEL_FILE` seperti contoh di bagian bahasa Inggris. Untuk model shard, isi `HF_EXTRA_FILES`; untuk multimodal isi `HF_MMPROJ_FILE`. Repo gated membutuhkan `HF_TOKEN`; `HF_REVISION` dapat mengunci branch/tag/commit. Nama file otomatis dipilih untuk Qwen4, Qwen3.8, dan Inkling lama; repo lain harus mengisi `HF_MODEL_FILE`.

## Akses API dan OpenCode

Dengan `PUBLIC_HTTP=1` (default), ekspos port `8000/http`; format URL `https://<POD_ID>-8000.proxy.runpod.net/v1`. Kirim API key melalui header Bearer. Contoh `curl` dan OpenAI SDK tersedia di bagian bahasa Inggris.

Untuk akses privat, jalankan server dengan `PUBLIC_HTTP=0`, buat SSH tunnel dari PC, lalu gunakan `http://127.0.0.1:18000/v1` selama koneksi SSH aktif. Proxy publik dapat diakses dari internet, jadi jaga API key dan hentikan Pod saat tidak dipakai.

Salin `opencode.example.json` ke konfigurasi OpenCode, ganti `<POD_ID>`, dan set environment variable `LLAMA_API_KEY`. Jika mengganti `MODEL_ALIAS`, samakan `modelID` dan model selection. Qwen4 menerima reasoning `off`, `low`, `high`, atau `xhigh`; default contoh adalah `xhigh`.

### Beberapa pengguna bersamaan

`PARALLEL` menentukan jumlah slot inference; default-nya `1`. Context yang dikonfigurasi dibagi ke semua slot. Dengan `CTX_SIZE=262144`, tiga slot mendapat sekitar 87K token per slot dan lima slot sekitar 52K. Untuk mulai dengan context sekitar 64K per pengguna, gunakan tiga slot dengan `CTX_SIZE=196608`, atau lima slot dengan `CTX_SIZE=327680`:

```bash
PARALLEL=3 CTX_SIZE=196608 /workspace/setup_runpod_gguf.sh setup
# atau untuk lima request bersamaan:
PARALLEL=5 CTX_SIZE=327680 /workspace/setup_runpod_gguf.sh setup
```

Ini nilai awal; kapasitas VRAM tidak dijamin. Slot tambahan berbagi komputasi GPU dan memori KV-cache. Mulai dengan tiga slot, pantau VRAM Pod dan log saat ada request bersamaan, lalu coba lima. Atur `limit.context` OpenCode sesuai context per slot (sekitar 65536 token pada contoh ini). Saat menjalankan `start`, berikan lagi `PARALLEL` dan `CTX_SIZE` agar server memakai konfigurasi yang sama.

Perintah server: `status`, `stop`, dan `start`. Saat `start` untuk model non-default, isi kembali environment variable model yang digunakan saat setup. Jalankan `--help` untuk daftar dan default parameter.

## Lisensi

Skrip dan dokumentasi repo ini berlisensi MIT. File model, repo Hugging Face, RunPod, CUDA, dan llama.cpp memiliki ketentuan terpisah; tinjau sebelum digunakan atau dibagikan.
