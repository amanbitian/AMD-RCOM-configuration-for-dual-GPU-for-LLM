"""Print HIP ordinal to PCI address mappings in the server runtime's environment."""

import ctypes
import json
import os
import sys
from pathlib import Path


def addresses() -> dict[int, str]:
    directories = [Path(path) for path in sys.argv[1:]]
    if os.name == "nt":
        handles = [os.add_dll_directory(str(path)) for path in directories if path.is_dir()]
        names = [str(path) for directory in directories for path in sorted(directory.glob("amdhip64*.dll"))]
        names.append("amdhip64.dll")
    else:
        handles = []
        names = ["libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6"]
    try:
        for name in names:
            try:
                hip = ctypes.CDLL(name)
                count = ctypes.c_int()
                if hip.hipGetDeviceCount(ctypes.byref(count)) != 0:
                    continue
                result = {}
                for ordinal in range(count.value):
                    address = ctypes.create_string_buffer(32)
                    if hip.hipDeviceGetPCIBusId(address, len(address), ordinal) == 0:
                        result[ordinal] = address.value.decode("ascii")
                return result
            except (OSError, AttributeError):
                continue
        return {}
    finally:
        for handle in handles:
            handle.close()


if __name__ == "__main__":
    print(json.dumps(addresses()))
