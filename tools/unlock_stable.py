import subprocess

import platform

prefix = ""
if platform.system() == "Linux":
    prefix = "sudo "


def unlock_gpu_clocks():
    """
    Resets the GPU and memory clocks to default using:
      nvidia-smi -rgc (reset GPU clocks)
      nvidia-smi -rmc (reset memory clocks)
    """
    print("Resetting GPU and memory clocks to defaults...")
    subprocess.run(prefix + "nvidia-smi -rgc", shell=True)
    subprocess.run(prefix + "nvidia-smi -rmc", shell=True)
    print("GPU frequencies unlocked (default behavior restored).\n")


def main():
    unlock_gpu_clocks()


if __name__ == "__main__":
    main()
