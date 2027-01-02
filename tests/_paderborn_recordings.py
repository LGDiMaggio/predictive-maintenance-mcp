"""Synthetic recordings in the file layout of the Paderborn dataset.

Shared by the ``test_paderborn_benchmark_*`` modules. No real data: the
signals are generated, and the archives are built byte by byte, because no
free program writes RAR.
"""

import io
import re
import struct
import zlib
from typing import Optional

import numpy as np
from scipy.io import savemat

from benchmarks.paderborn.records import OpsRecord

FS = 64000

#: A bearing code, the part of the dataset's names that gives the damage away.
BEARING_CODE = re.compile(r"K[0ABI]\d\d")


def ops_record(number: int = 1, condition: str = "N15_M07_F10") -> OpsRecord:
    """The ops record ``pu_<number>``."""
    return OpsRecord(
        opaque_id=f"pu_{number:03d}",
        channel="vibration_1",
        condition=condition,
        fs_hz=FS,
        nominal_rpm=900 if condition.startswith("N09") else 1500,
    )


def mat_file(
    vibration: Optional[np.ndarray],
    variable: str = "N15_M07_F10_KA04_1",
    more: Optional[dict] = None,
) -> bytes:
    """A ``.mat`` file with one recording: force, vibration, time stamps.

    Args:
        vibration: Samples of the channel ``vibration_1``; ``None`` leaves the
            channel out.
        variable: Name of the MATLAB variable, bearing code included.
        more: Further variables of the file.
    """
    channels = [("force", np.full(3, -7.0))]
    if vibration is not None:
        channels.append(("vibration_1", vibration))
    recording = {
        # Stamps that cover 1 s, whatever the number of samples.
        "X": np.array(
            [("HostService", np.linspace(0.0, 1.0, 5))],
            dtype=[("Raster", object), ("Data", object)],
        ),
        "Y": np.array(channels, dtype=[("Name", object), ("Data", object)]),
    }
    sink = io.BytesIO()
    savemat(sink, {variable: recording, **(more or {})})
    return sink.getvalue()


def rar4_block(member: str, content: bytes) -> bytes:
    """The block of one stored (not compressed) file in a RAR 4 archive."""
    name = member.encode("ascii")
    header = struct.pack(
        "<BHHIIBIIBBHI",
        0x74,  # block type: file
        0x8000,  # flags: the content follows the header
        32 + len(name),  # header size
        len(content),  # packed size
        len(content),  # unpacked size
        3,  # host system: Unix
        zlib.crc32(content),
        0x00210000,  # time stamp: 1 January 1980
        20,  # format version needed to unpack
        0x30,  # method: stored
        len(name),
        0o100644,  # file attributes
    )
    header += name
    return struct.pack("<H", zlib.crc32(header) & 0xFFFF) + header + content
