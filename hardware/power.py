"""Sample physical mains state without collecting user or machine identifiers."""
import platform
import select
import subprocess
from contextlib import contextmanager
from pathlib import Path


def native_ac():
    try:
        devices = [p for p in Path("/sys/class/power_supply").glob("*")
                   if (p / "type").read_text().strip() == "Mains"]
        if devices:
            return any((p / "online").read_text().strip() == "1" for p in devices)
    except OSError:
        pass
    return None


@contextmanager
def monitor():
    if "microsoft" not in platform.release().lower():
        yield native_ac
        return
    # One persistent Windows process. WSL may report a virtual battery.
    cmd = """Add-Type -AssemblyName System.Windows.Forms
    while ($null -ne [Console]::ReadLine()) {
        [Console]::WriteLine([System.Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus)
    }"""
    try:
        child = subprocess.Popen(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", cmd],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 stderr=subprocess.DEVNULL)
    except OSError:
        yield lambda: None
        return

    def read():
        if child.poll() is None:
            try:
                child.stdin.write(b"power\n")
                child.stdin.flush()
                if select.select([child.stdout], [], [], 5)[0]:
                    return {b"Online":True, b"Offline":False}.get(child.stdout.readline().strip())
                child.terminate()
            except OSError:
                pass
        return None
    try:
        yield read
    finally:
        child.stdin.close()
        try:
            child.wait(timeout=2)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
        child.stdout.close()
