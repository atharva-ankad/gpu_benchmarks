# Phase 7A.1 | Run the laptop benchmark

Use the same two files on the RTX 3050 and RTX 4050. They are **Phase7A1.zip** and **Phase7A1.sha256**. Keep them together. This is a private research package with model weights, embeddings, test queries, judgments and 42 benchmark images. Keep the package on the participating machines. Return only the small results ZIP.

**Plan for 25 GB free space** on the Windows drive holding WSL, in addition to any space Windows needs for updates. The package is about 3.6 GB. Unpacking takes another 3.6 GB. The dedicated Python environment is about 7 GB and needs temporary installation space. Fresh Python wheel downloads total about 3.64 GB. WSL, Ubuntu and OS prerequisites are separate downloads. The RTX 2050 completed its 124 jobs in 26 minutes and 3 seconds. Allow about 30-50 minutes for the benchmark after setup. Actual times depend on the laptop. No dataset, model or Python downloads occur during the benchmark.

## 1. Prepare the laptop

- Use the normal charger. Plug it in before setup and leave it plugged in through the final ZIP. Keep the laptop ventilated, lid open and awake. Disable automatic sleep while plugged in for the run and restore the setting afterwards.
- Use the normal balanced power profile on every laptop where available. Close browsers, games, other GPU applications, downloads and extra WSL sessions. Do not change performance profiles mid-run. Let the device cool to idle. Record the selected Windows and manufacturer performance modes separately if you know them.
- Create a folder named **BenchTransfer** directly under the C drive in File Explorer. Copy the two files into it. Keep the ZIP unopened in Windows. Use the same package on both machines.
- If the machine already has a working Ubuntu 24.04 WSL2 distribution, skip installation and check it with the commands below. The package runs in Linux. It uses Linux file locking, durable directory writes and process counters.

## 2. Install or check WSL2 on Windows

Open the Start menu, type **PowerShell**, right-click and choose **Run as administrator**. Check for the NVIDIA GPU and an existing WSL installation.

```powershell
nvidia-smi
wsl --list --verbose
```

If WSL or Ubuntu 24.04 is missing, run the following command. Restart if prompted, launch Ubuntu 24.04 from Start and create the requested Linux username and password. Characters stay invisible while entering the password.

```powershell
wsl --install -d Ubuntu-24.04
```

Back in PowerShell, confirm that the **VERSION** column beside Ubuntu-24.04 is **2**. If the name differs, use the installed name. For version 1, follow Microsoft's [WSL conversion guidance](https://learn.microsoft.com/en-us/windows/wsl/basic-commands#set-wsl-version-to-1-or-2) after backing up that distribution. Use **WSL2** for this study.

```powershell
wsl --list --verbose
wsl -d Ubuntu-24.04
```

All remaining commands run in **Ubuntu**, where the prompt usually ends with a dollar sign. Check the GPU and free resources.

```bash
cd ~
nvidia-smi || /usr/lib/wsl/lib/nvidia-smi
df -h .
free -h
```

The expected GPU is the laptop's RTX 3050 or 4050. If neither command can see it, stop and check the Windows driver and WSL2 setup. Use `wsl --update` from PowerShell if WSL itself is outdated. Do not install a Linux NVIDIA display driver inside WSL. No system CUDA toolkit is required. A Windows machine with 16 GB of RAM commonly exposes about 8 GB to WSL2. The reported guest value is expected to differ from Windows.

## 3. Verify, extract and set up once

In Ubuntu, install the two prerequisites if missing. This does not upgrade the NVIDIA driver. The Python environment lives inside the extracted folder.

```bash
sudo apt-get update
sudo apt-get install -y unzip python3.12-venv
cd /mnt/c/BenchTransfer
sha256sum -c Phase7A1.sha256
```

Continue only if the last line says **Phase7A1.zip: OK**. A failed checksum means the copy needs to be replaced. For a first extraction, use a new directory. Existing users of this same bundle can return to the extracted folder without extracting again.

```bash
mkdir ~/phase7a1
unzip -q Phase7A1.zip -d ~/phase7a1
cd ~/phase7a1/bench
bash hardware/setup.sh
```

The setup creates a Linux Python 3.12 virtual environment, installs hash-pinned Linux wheels, checks package versions and input hashes, then prints the GPU and free memory. It needs network access only during installation. No Hugging Face token or account is required. If interrupted during installation, repeat the setup command. Use the Linux home folder for both inputs and results. A Windows-mounted folder such as `/mnt/c` changes file I/O timings.

## 4. Run the benchmark once per machine

From `~/phase7a1/bench` in Ubuntu, run this **one command**.

```bash
.bench-env/bin/python -B -m hardware.run
```

The first check reads several GB. Then the terminal shows progress from 1/124 through 124/124. Each step starts a fresh process. Some steps can take a minute. Leave the terminal open and the machine idle. The program runs the pilot and all five experiments, checks raw events, regenerates tables and verifies the results ZIP. Wait for the final summary and a return to the shell prompt.

## 5. Return the results

```bash
ls -lh exports
explorer.exe .
```

Open the **exports** folder in the File Explorer window. Copy the new file ending in **-validated.zip** into **C:\BenchTransfer**. Send that ZIP back to the experiment owner unchanged. If Explorer interop is unavailable, copy by name from Ubuntu using `cp exports/NAME-OF-YOUR-FILE.zip /mnt/c/BenchTransfer/`. Keep local files until acceptance. Do not send the `trials` directory, console logs, Python environment or the package itself.

If the run says power is unknown, include a note confirming the charger state. If power was interrupted, mark the run ineligible and start a fresh run only after power is stable. A clean rerun creates a new timestamped folder. Never combine parts of two runs.

### Troubleshooting

- **Failed ZIP, validation error or terminal closed.** Keep the files. Note the job number and error. A ZIP ending in `-failed.zip` is diagnostic and cannot enter comparisons. A hard interruption can leave only local records. Logs may include local paths. Share only the diagnostic ZIP or a redacted error.
- **AC loss detected.** The controller stops on a detected offline reading. WSL interop may not expose the power source. A missing reading is unknown. Keep the charger connected even when monitoring is unavailable.
- **Controlled OOM in a validated run.** This is a measured allocation outcome under an intentionally small test budget. It does not mean the ordinary run failed.
- **Missing NVML values.** WSL2 support varies by Windows driver. Keep missing values blank. Do not substitute whole-device use for process memory.
- **Package mismatch.** Check the ZIP checksum and re-extract into a fresh Linux directory. Never substitute newer packages or regenerate the embeddings. If CUDA remains unavailable after setup, collect the Windows and Ubuntu GPU names and driver versions.
- **Checking a returned ZIP again.** From the extracted folder run `.bench-env/bin/python -B -m hardware.validate exports/NAME-OF-YOUR-FILE.zip`. A completed local session with a failed export can be processed using `.bench-env/bin/python -B -m hardware.validate --export trials/SESSION_ID`. Export never overwrites an existing output ZIP.

## For the experiment owner

Native x86-64 Linux with Python 3.12 follows the same steps starting at extraction. The project owner can reuse the exact pinned environment in `transfer/bench` via `bash hardware/setup.sh --existing ../../.venv-gpu/bin/python`. The corresponding single execution command is `../../.venv-gpu/bin/python -B -m hardware.run`. A new setup uses `.bench-env/bin/python`. The optional `--pilot-only` flag produces a pilot archive ineligible for the main comparison.

Collect validated ZIPs in the same extracted package. Run the following with actual paths and a new output folder. The RTX 2050 is D1 when its file comes first.

```bash
../../.venv-gpu/bin/python -B -m hardware.validate \
  exports/RTX2050-FILE.zip exports/RTX3050-FILE.zip exports/RTX4050-FILE.zip \
  --out comparison-01
```

The comparison revalidates each archive against the original local input hashes, workload code, recorded configuration and reference rankings. See `devices.csv` for device mapping, `comparison.csv` for matched values and later-device minus D1 differences, `NOTES.txt` for caveats and the per-device tables for raw units and repeats. Inspect the device mapping to confirm that three distinct intended laptops participated. The package intentionally omits machine serials and GPU UUIDs. Do not interpret the Linux versus WSL2 difference as a GPU-only effect.

## Compatibility references

- [Microsoft WSL installation](https://learn.microsoft.com/en-us/windows/wsl/install) and [Linux filesystem placement](https://learn.microsoft.com/en-us/windows/wsl/filesystems)
- [WSL2 memory defaults](https://learn.microsoft.com/en-us/windows/wsl/wsl-config) and [NVIDIA CUDA on WSL2 limitations](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)
- [Official PyTorch 2.9.1 and torchvision 0.24.1 CUDA 12.6 wheels](https://pytorch.org/get-started/previous-versions/) and [PyTorch allocator fractions](https://docs.pytorch.org/docs/2.9/generated/torch.cuda.memory.set_per_process_memory_fraction.html)
- Pinned model cards for [ColModernVBERT](https://huggingface.co/ModernVBERT/colmodernvbert-merged/tree/a8b921f15ec3c8ba4264d40e1dbd7d77ea1336f0) and [SigLIP](https://huggingface.co/google/siglip-base-patch16-224/tree/7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed). Dataset identifiers and revisions are recorded in the four packaged dataset manifests and baseline catalog.
