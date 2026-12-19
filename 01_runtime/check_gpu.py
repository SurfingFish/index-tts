import json
import platform
import re
import subprocess
import sys
from typing import Any

try:
    import torch
except Exception as exc:  # pragma: no cover
    torch = None
    TORCH_IMPORT_ERROR = str(exc)
else:
    TORCH_IMPORT_ERROR = None


PROJECT_RECOMMENDED_CUDA = "12.4"


def run_command(command: list[str]) -> tuple[bool, str]:
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="ignore",
            check=False,
        )
    except Exception as exc:
        return False, str(exc)

    output = (completed.stdout or "").strip()
    error = (completed.stderr or "").strip()
    if completed.returncode != 0:
        return False, error or output or f"exit code {completed.returncode}"
    return True, output


def detect_nvidia_smi() -> dict[str, Any]:
    info: dict[str, Any] = {
        "available": False,
        "driver_version": None,
        "cuda_version": None,
        "gpus": [],
        "raw": None,
    }
    ok, output = run_command(["nvidia-smi"])
    if not ok:
        info["error"] = output
        return info

    info["available"] = True
    info["raw"] = output

    header_match = re.search(
        r"Driver Version:\s*([0-9.]+)\s+CUDA Version:\s*([0-9.]+)",
        output,
    )
    if header_match:
        info["driver_version"] = header_match.group(1)
        info["cuda_version"] = header_match.group(2)

    ok, query = run_command(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader",
        ]
    )
    if ok:
        for line in query.splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) >= 3:
                info["gpus"].append(
                    {
                        "name": parts[0],
                        "driver_version": parts[1],
                        "memory_total": parts[2],
                    }
                )
    return info


def detect_windows_video_controllers() -> list[str]:
    if platform.system() != "Windows":
        return []

    commands = [
        [
            "powershell",
            "-NoProfile",
            "-Command",
            "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name",
        ],
        [
            "wmic",
            "path",
            "win32_VideoController",
            "get",
            "name",
        ],
    ]

    for command in commands:
        ok, output = run_command(command)
        if not ok or not output:
            continue
        names = []
        for line in output.splitlines():
            text = line.strip()
            if not text or text.lower() == "name":
                continue
            names.append(text)
        if names:
            return names
    return []


def detect_torch() -> dict[str, Any]:
    info: dict[str, Any] = {
        "available": torch is not None,
        "version": None,
        "cuda_build": None,
        "cuda_available": False,
        "device_count": 0,
        "devices": [],
        "error": TORCH_IMPORT_ERROR,
    }
    if torch is None:
        return info

    info["version"] = torch.__version__
    info["cuda_build"] = torch.version.cuda
    info["cuda_available"] = torch.cuda.is_available()
    info["device_count"] = torch.cuda.device_count()

    if info["cuda_available"]:
        for index in range(info["device_count"]):
            properties = torch.cuda.get_device_properties(index)
            memory_gb = round(properties.total_memory / 1024 / 1024 / 1024, 2)
            info["devices"].append(
                {
                    "index": index,
                    "name": torch.cuda.get_device_name(index),
                    "memory_gb": memory_gb,
                    "capability": f"{properties.major}.{properties.minor}",
                }
            )
    return info


def infer_vendor(gpu_names: list[str]) -> str:
    text = " ".join(gpu_names).lower()
    if "nvidia" in text or "geforce" in text or "rtx" in text or "gtx" in text:
        return "NVIDIA"
    if "amd" in text or "radeon" in text:
        return "AMD"
    if "intel" in text:
        return "Intel"
    if not gpu_names:
        return "Unknown"
    return "Other"


def build_recommendation(torch_info: dict[str, Any], smi_info: dict[str, Any], gpu_names: list[str]) -> dict[str, str]:
    vendor = infer_vendor(gpu_names)
    recommendation = {
        "vendor": vendor,
        "recommended_cuda": "Not applicable",
        "status": "",
        "details": "",
    }

    if vendor != "NVIDIA":
        recommendation["status"] = "No NVIDIA CUDA GPU detected."
        recommendation["details"] = (
            "This project can still run on CPU, but it will be much slower. "
            "CUDA installation is only relevant for NVIDIA GPUs."
        )
        return recommendation

    torch_cuda = torch_info.get("cuda_build")
    nvidia_cuda = smi_info.get("cuda_version")
    recommended = torch_cuda or nvidia_cuda or PROJECT_RECOMMENDED_CUDA
    recommendation["recommended_cuda"] = recommended

    if torch_info.get("cuda_available"):
        recommendation["status"] = "CUDA is already available for PyTorch on this machine."
        recommendation["details"] = (
            f"Current PyTorch build uses CUDA {torch_cuda}. "
            f"For this project, CUDA {recommended} is the right target version."
        )
        return recommendation

    recommendation["status"] = "NVIDIA GPU detected, but PyTorch cannot use CUDA yet."
    recommendation["details"] = (
        f"Install or align to CUDA {recommended}. "
        "After installation, make sure the NVIDIA driver and the PyTorch CUDA build match."
    )
    return recommendation


def main() -> None:
    torch_info = detect_torch()
    smi_info = detect_nvidia_smi()
    windows_gpu_names = detect_windows_video_controllers()

    gpu_names = windows_gpu_names[:]
    if not gpu_names and smi_info.get("gpus"):
        gpu_names = [gpu["name"] for gpu in smi_info["gpus"]]
    if not gpu_names and torch_info.get("devices"):
        gpu_names = [gpu["name"] for gpu in torch_info["devices"]]

    recommendation = build_recommendation(torch_info, smi_info, gpu_names)

    report = {
        "system": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
        },
        "gpu_names": gpu_names,
        "torch": torch_info,
        "nvidia_smi": {
            "available": smi_info.get("available"),
            "driver_version": smi_info.get("driver_version"),
            "cuda_version": smi_info.get("cuda_version"),
            "gpus": smi_info.get("gpus"),
        },
        "recommendation": recommendation,
    }

    print("=== GPU Check Report ===")
    print(f"System: {report['system']['platform']}")
    print(f"Python: {report['system']['python']}")
    print()

    if gpu_names:
        print("Detected GPU(s):")
        for name in gpu_names:
            print(f"  - {name}")
    else:
        print("Detected GPU(s): None")

    print()
    if torch_info["available"]:
        print(f"PyTorch version: {torch_info['version']}")
        print(f"PyTorch CUDA build: {torch_info['cuda_build']}")
        print(f"torch.cuda.is_available(): {torch_info['cuda_available']}")
        print(f"CUDA device count: {torch_info['device_count']}")
        for device in torch_info["devices"]:
            print(
                "  - GPU {index}: {name} | {memory_gb} GB | capability {capability}".format(
                    **device
                )
            )
    else:
        print(f"PyTorch unavailable: {torch_info['error']}")

    print()
    if smi_info["available"]:
        print(f"NVIDIA driver version: {smi_info['driver_version']}")
        print(f"nvidia-smi CUDA version: {smi_info['cuda_version']}")
    else:
        print(f"nvidia-smi unavailable: {smi_info.get('error', 'unknown error')}")

    print()
    print(f"Recommended CUDA version: {recommendation['recommended_cuda']}")
    print(f"Status: {recommendation['status']}")
    print(f"Details: {recommendation['details']}")
    print()
    print("=== JSON ===")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
