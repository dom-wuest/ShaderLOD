import subprocess
import re
import platform

prefix = ""
if platform.system() == "Linux":
    prefix = "sudo "


def get_supported_clocks():
    """
    Fetch supported GPU and memory clocks from 'nvidia-smi -q -d SUPPORTED_CLOCKS'.
    Returns a dict: { memory_clock_in_MHz: [list_of_supported_gpu_clocks_in_MHz], ... }
    """
    # if linux we should add sudo

    cmd = prefix + "nvidia-smi -q -d SUPPORTED_CLOCKS"
    result = subprocess.run(cmd, capture_output=True, text=True, shell=True)

    if result.returncode != 0:
        print(
            "Error fetching GPU clocks. Make sure nvidia-smi is installed and on your PATH."
        )
        return {}

    lines = result.stdout.split("\n")
    memory_clocks = {}  # e.g. {11201: [3105, 3090, ...], 10801: [...], ...}

    current_mem_clock = None
    for line in lines:
        line = line.strip()
        # Look for lines like 'Memory : 11201 MHz'
        if "Memory" in line and "MHz" in line:
            match = re.search(r"(\d+)\s*MHz", line)
            if match:
                current_mem_clock = int(match.group(1))
                memory_clocks[current_mem_clock] = []
        # Look for lines like 'Graphics : 3105 MHz' (valid only if we have a current_mem_clock)
        elif "Graphics" in line and "MHz" in line and current_mem_clock is not None:
            match = re.search(r"(\d+)\s*MHz", line)
            if match:
                gpu_clock = int(match.group(1))
                memory_clocks[current_mem_clock].append(gpu_clock)

    return memory_clocks


def select_stable_clocks(mem_to_gpu_dict):
    """
    Select a stable GPU and memory clock pair:
    1. Choose the highest memory clock from the dictionary.
    2. From that memory clock's GPU clock list, pick the second-highest GPU clock
       (to avoid the top “turbo” frequency). If there's only one GPU clock, pick that one.
    Returns (gpu_clock, mem_clock).
    """
    if not mem_to_gpu_dict:
        return None, None

    # Highest memory clock
    max_mem_clock = max(mem_to_gpu_dict.keys())
    # Sort GPU clocks descending for that memory frequency
    gpu_clocks_desc = sorted(mem_to_gpu_dict[max_mem_clock], reverse=True)

    # If there's only one GPU clock, we use it; otherwise use the second-highest.
    if len(gpu_clocks_desc) == 1:
        stable_gpu_clock = gpu_clocks_desc[0]
    else:
        stable_gpu_clock = gpu_clocks_desc[1]  # second-highest

    return stable_gpu_clock, max_mem_clock


def lock_clocks(gpu_clock, mem_clock):
    """
    Lock the GPU and memory clock using nvidia-smi.
    Example commands:
      nvidia-smi -lgc 2500,2500
      nvidia-smi -lmc 9000,9000
    """
    if gpu_clock is None or mem_clock is None:
        print("No valid clock pair to lock. Exiting.")
        return

    print(f"Locking GPU to {gpu_clock} MHz, Memory to {mem_clock} MHz...")
    # Lock GPU clock
    subprocess.run(f"{prefix} nvidia-smi -lgc {gpu_clock},{gpu_clock}", shell=True)
    # Lock Memory clock
    subprocess.run(f"{prefix} nvidia-smi -lmc {mem_clock},{mem_clock}", shell=True)

    print("Successfully locked GPU frequency.\n")


def main():
    print("Reading supported clocks from nvidia-smi...")
    mem_to_gpu = get_supported_clocks()

    print("Selecting stable GPU/Memory clocks...")
    gpu_clock, mem_clock = select_stable_clocks(mem_to_gpu)

    if gpu_clock and mem_clock:
        lock_clocks(gpu_clock, mem_clock)
    else:
        print("Could not find any supported GPU/memory clocks.")


if __name__ == "__main__":
    main()
