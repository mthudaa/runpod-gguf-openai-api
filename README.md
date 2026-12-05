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

Defaults: Qwen4-35B-A3B Q4_K_M, its Q8_0 multimodal projector, 400000 tokens per inference slot, and API port 8000. The total context pool is calculated as `CTX_PER_SLOT × PARALLEL`. By default, model layers and the KV cache use VRAM; set `KV_OFFLOAD=0` to place the KV cache in system RAM, and set `GPU_LAYERS` to control how many model layers are placed in VRAM. CPU/RAM offloading can reduce VRAM use but may slow inference. `CTX_SIZE` can still be set to override the total pool directly.

Setup creates one random API key by default. Set `API_KEY_COUNT=3` to ensure three unique keys are present in `/workspace/llama-api-key`; each non-comment line is a separate key accepted by the same API URL. The file has restrictive permissions, and keys are not printed during setup. To retrieve them, open the Pod's **Web terminal** in RunPod and run:

```bash
cat /workspace/llama-api-key
```

Alternatively, from your PC, use the SSH host and port shown under **Connect → SSH over exposed TCP**:

```bash
ssh -i ~/.ssh/id_ed25519 -p <SSH_PORT> root@<SSH_HOST> 'cat /workspace/llama-api-key'
```

Give a different line to each user as that client's API key, or set it in the shell that starts the client with `export LLAMA_API_KEY="<paste-key-here>"`. Never put a key in a URL or commit it. If adding keys to an already running server, restart the server so it loads the updated file. Restarting otherwise keeps the keys as long as the file remains on the Pod's workspace volume.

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

`CTX_PER_SLOT` sets the context for each inference slot; the default is `400000`. `PARALLEL` sets the number of simultaneous slots; the default is `1`. The script calculates the total pool by multiplying these values. For three simultaneous users at 400K each, the pool is 1.2M tokens; for five, it is 2M:

```bash
KV_OFFLOAD=0 GPU_LAYERS=auto PARALLEL=3 CTX_PER_SLOT=400000 /workspace/setup_runpod_gguf.sh setup
# or, for five simultaneous requests:
KV_OFFLOAD=0 GPU_LAYERS=auto PARALLEL=5 CTX_PER_SLOT=400000 /workspace/setup_runpod_gguf.sh setup
```

The 400K setting is per slot, not a promise that every Pod can serve it. `KV_OFFLOAD=0` moves the KV cache to host RAM; `GPU_LAYERS=auto` lets llama.cpp choose a VRAM layer count. These settings can make a large context more feasible, but still use GPU scratch memory and host RAM, and may reduce speed. A 2M-token pool for five slots can exhaust the Pod's RAM as well. If startup fails, lower `CTX_PER_SLOT` or `PARALLEL`, or leave more model layers on the CPU by setting a smaller `GPU_LAYERS` value. Set OpenCode's `limit.context` to `400000` for each client. Reuse the same memory and concurrency variables when running `start`; an explicit `CTX_SIZE` overrides the calculated pool.

## Server commands and options

```bash
/workspace/setup_runpod_gguf.sh status
/workspace/setup_runpod_gguf.sh stop
/workspace/setup_runpod_gguf.sh start
```

When restarting a non-default model, provide the same model environment variables used during setup. Important variables include `HF_REPO`, `HF_MODEL_FILE`, `HF_EXTRA_FILES`, `HF_MMPROJ_FILE`, `HF_REVISION`, `MODEL_ALIAS`, `QUANT`, `CTX_PER_SLOT`, `CTX_SIZE`, `PARALLEL`, `GPU_LAYERS`, `KV_OFFLOAD`, `API_KEY_COUNT`, `UBATCH_SIZE`, `PORT`, `HOST`, `PUBLIC_HTTP`, `WORKSPACE`, and `LLAMA_VERSION`. Run `--help` for defaults.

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

Default-nya Qwen4-35B-A3B Q4_K_M beserta projector multimodal Q8_0, context 400000 token untuk setiap slot inference, dan API port 8000. Total context pool dihitung dari `CTX_PER_SLOT × PARALLEL`. Default-nya layer model dan KV cache memakai VRAM; set `KV_OFFLOAD=0` untuk menaruh KV cache di RAM sistem, dan atur `GPU_LAYERS` untuk menentukan jumlah layer model di VRAM. Offload ke CPU/RAM dapat mengurangi pemakaian VRAM, tetapi bisa memperlambat inference. `CTX_SIZE` tetap bisa dipakai untuk mengatur total pool secara langsung.

Setup membuat satu API key acak secara default. Set `API_KEY_COUNT=3` untuk memastikan ada tiga key unik di `/workspace/llama-api-key`; setiap baris selain komentar adalah key terpisah yang diterima oleh URL API yang sama. File memiliki izin terbatas dan key tidak dicetak saat setup. Untuk mengambilnya, buka **Web terminal** Pod di RunPod lalu jalankan:

```bash
cat /workspace/llama-api-key
```

Atau dari PC, gunakan host dan port pada **Connect → SSH over exposed TCP**:

```bash
ssh -i ~/.ssh/id_ed25519 -p <SSH_PORT> root@<SSH_HOST> 'cat /workspace/llama-api-key'
```

Berikan baris yang berbeda kepada tiap pengguna sebagai API key client-nya, atau set nilainya ke `LLAMA_API_KEY` di terminal tempat client dijalankan. Jangan taruh key di URL atau commit. Jika menambahkan key ketika server sedang aktif, restart server agar memuat file terbaru. Restart server mempertahankan key selama file masih ada di workspace Pod.

## Mengganti model

Set `HF_REPO` dan `HF_MODEL_FILE` seperti contoh di bagian bahasa Inggris. Untuk model shard, isi `HF_EXTRA_FILES`; untuk multimodal isi `HF_MMPROJ_FILE`. Repo gated membutuhkan `HF_TOKEN`; `HF_REVISION` dapat mengunci branch/tag/commit. Nama file otomatis dipilih untuk Qwen4, Qwen3.8, dan Inkling lama; repo lain harus mengisi `HF_MODEL_FILE`.

## Akses API dan OpenCode

Dengan `PUBLIC_HTTP=1` (default), ekspos port `8000/http`; format URL `https://<POD_ID>-8000.proxy.runpod.net/v1`. Kirim API key melalui header Bearer. Contoh `curl` dan OpenAI SDK tersedia di bagian bahasa Inggris.

Untuk akses privat, jalankan server dengan `PUBLIC_HTTP=0`, buat SSH tunnel dari PC, lalu gunakan `http://127.0.0.1:18000/v1` selama koneksi SSH aktif. Proxy publik dapat diakses dari internet, jadi jaga API key dan hentikan Pod saat tidak dipakai.

Salin `opencode.example.json` ke konfigurasi OpenCode, ganti `<POD_ID>`, dan set environment variable `LLAMA_API_KEY`. Jika mengganti `MODEL_ALIAS`, samakan `modelID` dan model selection. Qwen4 menerima reasoning `off`, `low`, `high`, atau `xhigh`; default contoh adalah `xhigh`.

### Beberapa pengguna bersamaan

`CTX_PER_SLOT` mengatur context setiap slot inference; default-nya `400000`. `PARALLEL` menentukan jumlah slot bersamaan; default-nya `1`. Skrip mengalikan keduanya untuk menghitung total context pool. Untuk tiga pengguna bersamaan dengan 400K token per pengguna, pool-nya 1,2 juta token; untuk lima pengguna, 2 juta:

```bash
KV_OFFLOAD=0 GPU_LAYERS=auto PARALLEL=3 CTX_PER_SLOT=400000 /workspace/setup_runpod_gguf.sh setup
# atau untuk lima request bersamaan:
KV_OFFLOAD=0 GPU_LAYERS=auto PARALLEL=5 CTX_PER_SLOT=400000 /workspace/setup_runpod_gguf.sh setup
```

Angka 400K berlaku per slot dan tidak menjamin semua Pod mampu menjalankannya. `KV_OFFLOAD=0` menaruh KV cache di RAM sistem; `GPU_LAYERS=auto` membiarkan llama.cpp memilih jumlah layer di VRAM. Pengaturan ini dapat membantu context panjang, tetapi tetap membutuhkan memori kerja GPU dan RAM sistem, serta bisa memperlambat inference. Pool 2 juta token untuk lima slot dapat menghabiskan RAM Pod. Jika startup gagal, turunkan `CTX_PER_SLOT` atau `PARALLEL`, atau kurangi nilai `GPU_LAYERS` agar lebih banyak layer model berada di CPU. Atur OpenCode `limit.context` menjadi `400000` di tiap client. Saat menjalankan `start`, berikan lagi nilai konfigurasi memori dan concurrency; `CTX_SIZE` eksplisit akan mengesampingkan pool hasil perkalian.

Perintah server: `status`, `stop`, dan `start`. Saat `start` untuk model non-default, isi kembali environment variable model yang digunakan saat setup. Jalankan `--help` untuk daftar dan default parameter.

## Lisensi

Skrip dan dokumentasi repo ini berlisensi MIT. File model, repo Hugging Face, RunPod, CUDA, dan llama.cpp memiliki ketentuan terpisah; tinjau sebelum digunakan atau dibagikan.
